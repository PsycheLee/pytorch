import dataclasses
import itertools as it
import enum
import importlib.util
from collections import defaultdict
from typing import List, Set, Dict, DefaultDict, Optional, Tuple, Iterator, cast, Any

from typing_extensions import Literal
import json
import numpy as np
import matplotlib.pyplot as plt
from base64 import b64encode
from os import remove
from tempfile import NamedTemporaryFile
import torch
from torch._C import FunctionSchema
from torch.profiler._utils import traverse_dfs

import torch_npu
import torch_npu.npu
from torch_npu.profiler.analysis.prof_common_func._constant import print_error_msg
from torch_npu.profiler.analysis.prof_parse._event_tree_parser import (
    EventTree,
    _EventType,
    _RecordScope,
    _DeviceType,
    _ExtraFields_TorchOp,
    _ExtraFields_Allocation,
    _TensorMetadata,
    _ProfilerEvent,
)

__all__ = []


class Category(enum.Enum):
    INPUT = enum.auto()
    TEMPORARY = enum.auto()
    ACTIVATION = enum.auto()
    GRADIENT = enum.auto()
    AUTOGRAD_DETAIL = enum.auto()
    PARAMETER = enum.auto()
    OPTIMIZER_STATE = enum.auto()


class Action(enum.Enum):
    PREEXISTING = enum.auto()
    CREATE = enum.auto()
    INCREMENT_VERSION = enum.auto()
    DESTROY = enum.auto()


_CATEGORY_TO_COLORS = {
    Category.PARAMETER: "darkgreen",
    Category.OPTIMIZER_STATE: "goldenrod",
    Category.INPUT: "black",
    Category.TEMPORARY: "mediumpurple",
    Category.ACTIVATION: "red",
    Category.GRADIENT: "mediumblue",
    Category.AUTOGRAD_DETAIL: "royalblue",
    None: "grey",
}
_CATEGORY_TO_INDEX = {c: i for i, c in enumerate(_CATEGORY_TO_COLORS)}
_ACTION_TO_INDEX = {i: i.value for i in Action}
_DEVICE_DICT = {
    "cpu": _DeviceType.CPU.value,
    "npu": _DeviceType.NPU.value,
}
_B_TO_GB = 1024**3


KeyAndID = Tuple["Key", int]
TensorAndID = Tuple["TensorKey", int]


@dataclasses.dataclass(eq=True, unsafe_hash=False, frozen=True)
class Key:
    """Bundle device type and device index."""
    device_type: int
    device_index: int


@dataclasses.dataclass
class _Storage:
    """Bundle storage pointer and id."""
    allocation_id: int
    ptr: int

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Storage) and self.allocation_id == other.allocation_id
    
    def __hash__(self) -> int:
        return hash(self.allocation_id)


@dataclasses.dataclass(eq=True, unsafe_hash=True, frozen=True)
class TensorKey(Key):
    """Hashable identifier for a storage which has been asigned an tensor ID."""
    id: int
    storage: _Storage

    def __lt__(self, other: "TensorKey") -> bool:
        return self._as_sortable < other._as_sortable
    
    @staticmethod
    def _make(
        tensor_id: Optional[int],
        allocation_id: Optional[int],
        storage_ptr: Optional[int],
        device_type: int,
        device_index: int,
    ) -> Optional["TensorKey"]:
        if tensor_id is not None and storage_ptr is not None and allocation_id is not None:
            return TensorKey(device_type, device_index, tensor_id, _Storage(allocation_id, storage_ptr))
        return None
    
    @classmethod
    def from_allocation(cls, alloc: _ExtraFields_Allocation) -> Optional["TensorKey"]:
        return cls._make(alloc.tensor_id, alloc.allocation_id, alloc.ptr, alloc.device_type, alloc.device_index)
    
    @classmethod
    def from_tensor(cls, t: Optional[_TensorMetadata]) -> Optional["TensorKey"]:
        if t is not None:
            return cls._make(t.tensor_id, t.allocation_id, t.ptr, t.device_type, t.device_index)
        return None
    
    @property
    def _as_sortable(self) -> Tuple[int, int, int, int]:
        return tuple(self.id, self.storage.allocation_id, self.device_type, self.device_index)


def _extract_parameters_and_gradients(
    node: _ProfilerEvent
) -> Iterator[Tuple[Optional[TensorKey], Optional[TensorKey]]]:
    # AccumulateGrad is used to handle gradient updates. In Windows platform,
    # the AccumulateGrad will add a "struct" prefix.
    # 1) For a newly created gradient Tensor, there is nothing to accumulate,
    #    so autograd simply detaches the Tensor in (aten::detach) op.
    # 2) For a preexisting gradient Tensor, using (aten:: add_) op to add update.
    children = node.children
    if (node.tag == _EventType.TorchOp
        and node.extra_fields.scope == _RecordScope.BACKWARD_FUNCTION.value
        and node.name in ("torch::autograd::AccumulateGrad", "struct torch::autograd::AccumulateGrad")
        and children
        and children[0].tag == _EventType.TorchOp
        and children[0].name in ("aten::detach", "aten::add_")
        and children[0].extra_fields.inputs
        and isinstance(children[0].extra_fields.inputs[0], _TensorMetadata)
    ):
        yield None, TensorKey.from_tensor(children[0].extra_fields.inputs[0])
    
    # Tensor in `torch.nn.Module` and `torch.optim.Optimizer`
    elif node.tag == _EventType.PyCall:
        typed_fields = node.extra_fields
        if typed_fields.module_parameters is not None:
            for p in typed_fields.module_parameters:
                yield TensorKey.from_tensor(p.tensor), TensorKey.from_tensor(p.grad)
        
        if typed_fields.optimizer_parameters is not None:
            for p in typed_fields.optimizer_parameters:
                yield TensorKey.from_tensor(p.tensor), TensorKey.from_tensor(p.grad)


def extract_parameters(event: _ProfilerEvent) -> Iterator[TensorKey]:
    for p, _ in _extract_parameters_and_gradients(event):
        if p is not None:
            yield p


def extract_gradients(event: _ProfilerEvent) -> Iterator[Tuple[Optional[TensorKey], TensorKey]]:
    for p, p_grad in _extract_parameters_and_gradients(event):
        if p_grad is not None:
            yield p, p_grad


def get_scopes(event: Optional[_ProfilerEvent]) -> Tuple[_RecordScope, ...]:
    scopes = []
    while event:
        if event.tag == _EventType.TorchOp:
            scopes.append(event.extra_fields.scope)
        event = event.parent
    return tuple(scopes)


def get_children_or_empty(e: _ProfilerEvent, leaf_events: List[_ProfilerEvent]) -> List[_ProfilerEvent]:
    if ((e.tag == _EventType.TorchOp and (
        e.extra_fields.scope == _RecordScope.BACKWARD_FUNCTION.value
        or bool(SchemaMatcher.match_schemas(e.extra_fields))))
        or e.tag == _EventType.Allocation
    ):
        leaf_events.append(e)
        return []
    return e.children


def get_device_info(device_str: str) -> Optional[Tuple[int, int]]:
    # The device str should be like "cpu:0", "npu:0".
    device_str_list = device_str.strip().split(":")
    if len(device_str_list) != 2:
        print_error_msg(f"{device_str} is not a valid form.")
        return None
    
    device_type = _DEVICE_DICT.get(device_str_list[0])
    if device_type is None:
        print_error_msg(f"{device_str} is not a valid form.")
        return None
    
    try:
        device_index = int(device_str_list[1])
    except ValueError:
        return None
    
    return device_type, device_index


class SizeMap:
    def __init__(self, sorted_events: List[_ProfilerEvent]):
        self._values: Dict[TensorKey, int] = {}

        for ev in sorted_events:
            if ev.tag == _EventType.TorchOp:
                for t in self._flat_tensor_inputs(ev.extra_fields):
                    self._update_values(t)
            
            elif ev.tag == _EventType.PyCall:
                if ev.extra_fields.module_parameters is not None:
                    for p in ev.extra_fields.module_parameters:
                        self._update_values(p.tensor)
                        self._update_values(p.grad)
                elif ev.extra_fields.optimizer_parameters is not None:
                    for p in ev.extra_fields.optimizer_parameters:
                        self._update_values(p.tensor)
                        self._update_values(p.grad)
                        for _, t in p.state:
                            self._update_values(t)
        
        allocations: Dict[TensorKey, int] = {}
        for ev in sorted_events:
            if ev.tag == _EventType.Allocation:
                key = TensorKey.from_allocation(ev.extra_fields)
                if key is not None:
                    allocations.setdefault(key, abs(ev.extra_fields.alloc_size))
        
        self._values.update(allocations)

    def _update_values(self, t: Optional[_TensorMetadata]) -> None:
        key = TensorKey.from_tensor(t)
        if key is not None and t is not None:
            num_bytes = t.dtype_size
            for size in t.sizes:
                num_bytes *= size
            
            self._values[key] = max(self._values.get(key, 0), num_bytes)
    
    @staticmethod
    def _flat_tensor_inputs(op: _ExtraFields_TorchOp) -> Iterator[_TensorMetadata]:
        for i in op.inputs:
            if isinstance(i, _TensorMetadata):
                yield i
    
    def __getitem__(self, key: TensorKey):
        return self._values[key]


class SchemaMatcher:
    """Lookup torch operation schema based on its name. When profiling the schema
    is not recorded which is required for analysis. Fortunately, the name and
    arguments can be used to look up registered schema."""
    @classmethod
    def inputs_are_mutable(cls, t: _ExtraFields_TorchOp) -> Tuple[Optional[bool], ...]:
        mutable: Optional[List[bool]] = None
        for schema in cls.match_schemas(t):
            mutable = mutable or [False for _ in schema.arguments]
            for i, arg in enumerate(schema.arguments):
                mutable[i] |= getattr(arg.alias_info, "is_write", False)
        
        return tuple(mutable or (None for _ in t.inputs))
    
    @classmethod
    def match_schemas(cls, t: _ExtraFields_TorchOp) -> Tuple[FunctionSchema, ...]:
        signature = tuple(
            TensorKey.from_tensor(i) if isinstance(i, _TensorMetadata)  # Tensor
            else i                                                      # Scalar or uncaptured inputs
            for i in t.inputs
        )

        schemas_with_same_name = cls.lookup_schemas(t.name)
        schemas_with_same_pattern: List[FunctionSchema] = []
        if schemas_with_same_name is not None:
            for schema in schemas_with_same_name:
                if len(schema.arguments) == len(signature) and all(
                    cls._types_match(observed, schema_arg.type)
                    for observed, schema_arg in zip(signature, schema.arguments)
                ):
                    schemas_with_same_pattern.append(schema)
        
        return tuple(schemas_with_same_pattern)
    
    @classmethod
    def _types_match(cls, observed, schema_type) -> bool:
        if isinstance(schema_type, torch._C.OptionalType):
            schema_type = schema_type.getElementType()
            return observed == "None" or cls._types_match(observed, schema_type)
        if isinstance(schema_type, torch._C.AnyType):
            return True
        if isinstance(schema_type, torch._C.TensorType):
            return isinstance(observed, TensorKey)
        
        return not isinstance(observed, TensorKey)
    
    @staticmethod
    def lookup_schemas(name: str) -> Optional[Tuple[FunctionSchema, ...]]:
        try:
            if "::" not in name:
                return None
            return tuple(torch._C._jit_get_schemas_for_operator(name))
        except RuntimeError:
            return None


@dataclasses.dataclass()
class DataFlowEdge:
    input_version: Optional[int] = None
    mutated: Optional[bool] = False

    @property
    def is_allocation(self) -> bool:
        return self.input_version is None
    
    @property
    def is_deletion(self) -> bool:
        return self.mutated is None


class DataFlowNode:
    def __init__(self, event: _ProfilerEvent, graph: "DataFlowGraph"):
        self._event = event
        self._graph = graph
        self._edges: Dict[TensorKey, DataFlowEdge] = self._determine_edges()

        for key, edge in self._edges.items():
            if edge.mutated and not edge.is_allocation:
                if not self._graph.increase_version(key):
                    return
        
        # Validate: make sure the version increasing behavior matches what we expect.
        versions = {k: (v, self._graph.lookup(k)) for k, v in self.outputs.items()}
        if not all(i == j for i, j in versions.values()):
            print_error_msg(f"Error in data flow graph: version of {self._event.name} output is wrong.")
            return
    
    def _determine_edges(self) -> Optional[Dict[TensorKey, DataFlowEdge]]:
        subtree = tuple(traverse_dfs([self._event]))

        # Firstly, populating edges from op input tensors.
        mutable_by_key: Dict[Optional[TensorKey], Set[Optional[bool]]] = {}
        for op in (i.extra_fields for i in subtree if i.tag == _EventType.TorchOp):
            for op_input, mutable in zip(op.inputs, SchemaMatcher.inputs_are_mutable(op)):
                if isinstance(op_input, _TensorMetadata):
                    key = TensorKey.from_tensor(op_input)
                    mutable_by_key.setdefault(key, set()).add(mutable)
        
        edges: DefaultDict[Optional[TensorKey], DataFlowEdge]
        edges = defaultdict(DataFlowEdge)
        for key, mutable_set in mutable_by_key.items():
            if key is not None:
                edges[key].input_version = self._graph.lookup(key) if key else -1
                mutated = (True in mutable_set) or (tuple(mutable_set) == (None,))
                edges[key].mutated = mutated
        
        # Then handle deletions. Note that deleting a Tensor implicitly adds it as an input edge.
        for i in subtree:
            if i.tag == _EventType.Allocation and i.extra_fields.alloc_size < 0:
                key = TensorKey.from_allocation(i.extra_fields)
                edge = edges[key]
                if key is not None and edge.mutated is None:
                    print_error_msg("Error in data flow graph: double delete.")
                    return None
                edge.mutated = None
                edge.input_version = self._graph.lookup(key) if key else -1
        
        # Finally handle allocations. This step must be last, because the
        # previous two steps optimistically add input edges.
        for i in subtree:
            if i.tag == _EventType.Allocation and i.extra_fields.alloc_size > 0:
                edges[TensorKey.from_allocation(i.extra_fields)].input_version = None
        
        return dict(sorted((k, v) for k, v in edges.items() if k is not None))
    
    @property
    def inputs(self) -> Dict[TensorKey, Tuple[bool, int]]:
        return {
            k: (bool(v.mutated), cast(int, v.input_version))
            for k, v in self._edges.items()
            if not v.is_allocation
        }
    
    @property
    def outputs(self) -> Dict[TensorKey, int]:
        return {
            k: 0 if v.input_version is None else v.input_version + 1
            for k, v in self._edges.items()
            if (v.is_allocation and not v.is_deletion) or v.mutated
        }
    
    @property
    def intermediates(self) -> Tuple[TensorKey, ...]:
        return tuple(k for k, v in self._edges.items() if v.is_allocation and v.is_deletion)
    
    @property
    def start_time(self) -> int:
        return self._event.start_time_ns


class DataFlowGraph:
    def __init__(self, root_nodes: List[_ProfilerEvent]):
        self._root_nodes = root_nodes
        self._leaf_events = self._extract_leaf_events(self._root_nodes)
        self._active_version: Dict[TensorKey, Optional[int]] = {}
        self._flow_nodes = [DataFlowNode(e, self) for e in self.leaf_events]
        self._flow_nodes.sort(key=lambda x: x.start_time)
        self.validate()
    
    @property
    def flow_nodes(self) -> Tuple[DataFlowNode, ...]:
        return tuple(self._flow_nodes)
    
    def validate(self):
        # Check that each (Tensor, version) pair has a unique creation node.
        outputs: Set[Tuple[TensorKey, int]] = set()
        for node in self.flow_nodes:
            node_outputs = set(node.outputs.items())
            duplicates = outputs & node_outputs
            if duplicates:
                print_error_msg(f"Error in data flow graph: duplicated output {duplicates} in {node._event.name}.")
                return
            outputs |= node_outputs
        
        # And check that `self._nodes` forms a valid topologically sorted DAG.
        tensor_versions: Dict[TensorKey, int] = {}
        for node in self.flow_nodes:
            for key, (_, version) in node.inputs.items():
                expected = tensor_versions.get(key, 0)
                if expected != version:
                    print_error_msg(f"Error in data flow graph: DAG order error in {node._event.name}.")
                    return
            
            for key, version in node.outputs.items():
                prior_version = tensor_versions.get(key, version)
                if version < prior_version:
                    print_error_msg(f"Error in data flow graph: DAG order error in {node._event.name}.")
                    return
                tensor_versions[key] = version

    @property
    def leaf_events(self) -> Tuple[_ProfilerEvent, ...]:
        return self._leaf_events
    
    @staticmethod
    def _extract_leaf_events(root_nodes: List[_ProfilerEvent]) -> Tuple[_ProfilerEvent, ...]:
        leaf_events: List[_ProfilerEvent] = []
        for _ in traverse_dfs(root_nodes, children_fn=lambda e: get_children_or_empty(e, leaf_events)):
            pass

        return tuple(sorted(leaf_events, key=lambda x: x.start_time_ns))
    
    def lookup(self, key: TensorKey) -> int:
        version = self._active_version.setdefault(key, 0)
        return version
    
    def increase_version(self, key: TensorKey) -> bool:
        prior_version = self._active_version.get(key)
        if prior_version is None:
            print_error_msg("Error in data flow graph: no prior version.")
            return False
        
        self._active_version[key] = prior_version + 1
        return True