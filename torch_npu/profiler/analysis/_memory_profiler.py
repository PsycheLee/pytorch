import collections
from dataclasses import dataclass
from enum import Enum
from typing import cast, DefaultDict, Dict, List, Optional, Set, Tuple
from .prof_common_func._utils import traverse_dfs
from .prof_common_func._constant import print_error_msg


__all__ = []


class _EventType(Enum):
    ...


class _ExtraFields_PyCall:
    ...


class _TensorMetadata:
    ...


class _ExtraFields_TorchOp:
    ...


class _ExtraFields_Allocation:
    ...


class _ProfilerEvent:
    ...


class OpTree:
    ...


class _RecordScope:
    ...


class SchemaMatcher:
    @classmethod
    def inputs_are_mutable(cls, t: _ExtraFields_TorchOp) -> Tuple[Optional[bool], ...]:
        return tuple((True for _ in t.inputs))

    @classmethod
    def match_schemas(cls, t: _ExtraFields_TorchOp) -> bool:
        return True


@dataclass(eq=True, unsafe_hash=True, frozen=True)
class TensorKey:
    """
    Hashable identifier for a storage which has been asigned an ID.
    """
    id: int
    ptr: int
    allocation_id: int
    device_type: int
    device_index: int

    def __repr__(self) -> str:
        return f"id={self.id} ptr={hex(self.ptr)} allocation_id={self.allocation_id} device_index={self.device_index}"

    def __lt__(self, other: "TensorKey") -> bool:
        return ((self.id, self.allocation_id, self.device_type, self.device_index) <
                (other.id, other.allocation_id, other.device_type, other.device_index))

    @staticmethod
    def _make(
        tensor_id: Optional[int],
        storage_ptr: Optional[int],
        allocation_id: Optional[int],
        device_type: int,
        device_index: int,
    ) -> Optional["TensorKey"]:
        if (
            tensor_id is not None
            and storage_ptr is not None
            and allocation_id is not None
        ):
            return TensorKey(tensor_id, storage_ptr, allocation_id, device_type, device_index)
        return None

    @classmethod
    def from_allocation(cls, alloc: _ExtraFields_Allocation) -> Optional["TensorKey"]:
        return cls._make(alloc.id, alloc.ptr, alloc.allocation_id, alloc.device_type, alloc.device_index)

    @classmethod
    def from_tensor(cls, t: Optional[_TensorMetadata]) -> Optional["TensorKey"]:
        if t is not None:
            return cls._make(t.id, t.ptr, t.allocation_id, t.device_type, t.device_index)
        return None


@dataclass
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
    def __init__(self, event: _ProfilerEvent, graph: "DataFlowGraph") -> None:
        self._event = event
        self._graph = graph
        self._edges: Dict[TensorKey, DataFlowEdge] = self._determine_edges()

        for key, edge in self._edges.items():
            if edge.mutated and not edge.is_allocation:
                self._graph.bump(key)

        # Make sure the version bumping behavior matches what we expect.
        versions = {k: (v, self._graph.lookup(k)) for k, v in self.outputs.items()}
        if not all(i == j for i, j in versions.values()):
            print_error_msg(f"Version mismatch in data flow: {versions}, {self._edges}")

    def _determine_edges(self) -> Dict[TensorKey, DataFlowEdge]:
        subtree = tuple(traverse_dfs([self._event]))

        # Start by populating edges from op inputs and outputs.
        mutable_by_key: Dict[Optional[TensorKey], Set[Optional[bool]]] = {}
        for op in (i.extra_fields for i in subtree if i.tag == _EventType.TorchOp):
            for op_input, mutable in zip(
                op.inputs, SchemaMatcher.inputs_are_mutable(op)
            ):
                # Tensor
                if isinstance(op_input, _TensorMetadata):
                    key = TensorKey.from_tensor(op_input)
                    mutable_by_key.setdefault(key, set()).add(mutable)

                # TensorList
                elif isinstance(op_input, list):
                    for op_input_i in op_input:
                        key = TensorKey.from_tensor(op_input_i)
                        mutable_by_key.setdefault(key, set()).add(mutable)

        edges: DefaultDict[Optional[TensorKey], DataFlowEdge]
        edges = collections.defaultdict(DataFlowEdge)
        for key, mutable_set in mutable_by_key.items():
            if key is not None:
                edges[key].input_version = self._graph.lookup(key) if key else -1

                # We consider an op to be mutated if we encounter a schema where it
                # is a mutable argument OR if it is ambiguous. (We never explicitly
                # see it in any schema.)
                mutated = (True in mutable_set) or (tuple(mutable_set) == (None,))
                edges[key].mutated = mutated

        # Then handle deletions. Note that deleting a Tensor implicitly adds
        # it as an input edge.
        for i in subtree:
            if i.tag == _EventType.Allocation and i.extra_fields.alloc_size < 0:
                key = TensorKey.from_allocation(i.extra_fields)
                edge = edges[key]
                if key is not None and edge.mutated is None:
                    print_error_msg(f"Double delete detected with tensor, key: {key}")
                    return {}
                edge.mutated = None
                edge.input_version = self._graph.lookup(key) if key else -1

        # And finally handle allocations. This step must be last, because the
        # previous two steps optimistically add input edges.
        for i in subtree:
            if i.tag == _EventType.Allocation and i.extra_fields.alloc_size > 0:
                edges[TensorKey.from_allocation(i.extra_fields)].input_version = None

        # We don't need to sort the inputs, but it makes debugging and unit tests nicer.
        return dict(sorted((k, v) for k, v in edges.items() if k is not None))

    @property
    def inputs(self) -> Dict[TensorKey, Tuple[bool, int]]:
        return {
            # MyPy can't see through `is_allocation` to know that
            # `v.input_version` is not None.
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
        return tuple(
            k for k, v in self._edges.items() if v.is_allocation and v.is_deletion
        )

    @property
    def start_time(self) -> int:
        return self._event.start_time_ns


class DataFlowGraph:
    def __init__(self, op_tree: OpTree) -> None:
        self._op_tree = op_tree
        self._leaf_events = self._extract_leaf_events(op_tree)
        self._active_version: Dict[TensorKey, Optional[int]] = {}
        self._flow_nodes = [DataFlowNode(e, self) for e in self.leaf_events]
        self._flow_nodes.sort(key=lambda x: x.start_time)
        self.validate()

    @property
    def flow_nodes(self) -> Tuple[DataFlowNode, ...]:
        return tuple(self._flow_nodes)

    def validate(self):
        # Check that each (Tensor, version) pair has a unique creation node
        outputs: Set[Tuple[TensorKey, int]] = set()
        for node in self.flow_nodes:
            node_outputs = set(node.outputs.items())
            duplicates = outputs & node_outputs
            if duplicates:
                print_error_msg(f"Duplicate creation detected for tensor versions: "
                                f"{duplicates} in node {node._event.name} with edges {node._edges}")
                return
            outputs |= node_outputs

        # And check that `self._nodes` forms a valid topologically sorted DAG.
        tensor_versions: Dict[TensorKey, int] = {}
        for node in self.flow_nodes:
            for key, (_, version) in node.inputs.items():
                expected = tensor_versions.get(key, 0)
                if expected != version:
                    print_error_msg(f"Version mismatch for tensor key {key}: expected version {expected}, "
                                    f"but got version {version}")
                    return

            for key, version in node.outputs.items():
                prior_version = tensor_versions.get(key, version)
                if version < prior_version:
                    print_error_msg(f"Tensor version regression for key {key}: new version {version} "
                                    f"is smaller than prior version {prior_version}")
                    return
                tensor_versions[key] = version

    @property
    def leaf_events(self) -> Tuple[_ProfilerEvent, ...]:
        return self._leaf_events

    @staticmethod
    def _extract_leaf_events(op_tree: OpTree) -> Tuple[_ProfilerEvent, ...]:
        """Partially traverse the op tree and extract top level ops.

        Consider the following code:
        ```
        with record_function("My annotation"):
            x.zero_()
            y.zero_()
        ```

        The op tree (assuming no Autograd) will look like:
          <Python context>
            TorchOp: "My annotation"
              TorchOp: zero_
                TorchOp: fill_
              TorchOp: zero_
                TorchOp: fill_

        The recursive structure of operator calls makes data flow unwieldy.
        In order to simplify analysis we would like to select the highest level
        ops to represent in the graph. In this case those are the `zero_` ops;
        the fact that `fill_` is called is an implementation detail. We also
        do not want to group everything under "My annotation" as this could
        create overly coarse bundles and lose critical semantics.

        To address this issue we walk over the graph and select the topmost
        torch ops ** which match at least one operator schema **. These form
        the leaves of the first through the op tree. (As well as any allocations
        or frees which do are not part of a kernel.) These events form the
        logical nodes in our data flow graph.
        """

        leaf_events: List[_ProfilerEvent] = []

        def leaf_op(e: _ProfilerEvent) -> bool:
            return e.tag == _EventType.TorchOp and (
                e.extra_fields.scope == _RecordScope.BACKWARD_FUNCTION
                or bool(SchemaMatcher.match_schemas(e.extra_fields))
            )

        def children_fn(e: _ProfilerEvent):
            if leaf_op(e) or e.tag == _EventType.Allocation:
                leaf_events.append(e)
                return []

            return e.children

        for _ in op_tree.dfs(children_fn=children_fn):
            continue

        return tuple(sorted(leaf_events, key=lambda x: x.start_time_ns))

    def lookup(self, key: TensorKey) -> int:
        version = self._active_version.setdefault(key, 0)
        if version is None:
            print_error_msg(f"Error in DataFlowGraph lookup: Key '{key}' not found.")
        return version

    def bump(self, key: TensorKey) -> None:
        prior_version = self._active_version.get(key, None)
        if prior_version is None:
            print_error_msg(f"Error in DataFlowGraph bump: Key '{key}' not found.")
            return
        self._active_version[key] = prior_version + 1

    def delete(self, key: TensorKey) -> None:
        if self._active_version.setdefault(key, 0) is None:
            print_error_msg(f"Error in DataFlowGraph delete: Key '{key}' not found.")
            return
        self._active_version[key] = None
