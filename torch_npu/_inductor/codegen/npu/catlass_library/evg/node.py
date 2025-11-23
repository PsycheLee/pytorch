from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Tuple

from ..library import DataType, LayoutType
from .node_impl import TopoVisitorImpl

if TYPE_CHECKING:
    from ..evg_extension import EpilogueVisitorGraph
    from ..library import EpilogueOp


@dataclass
class NodeMetadata:
    op: str = ""
    element: DataType = DataType.invalid
    layout: LayoutType = LayoutType.RowMajor
    shape: Tuple[int, ...] = ()


class NodeBase:
    def __init__(self, name: str, metadata: NodeMetadata):
        self.name = name  # unique name for the node
        self.metadata = metadata
        self.disabled = False
        self.impl = None  # the underlying impl of this node

    @property
    def type_name(self) -> str:
        return self.impl.type_name

    def __repr__(self) -> str:
        return f"<Node {self.name} | {self.metadata.op}>"

    def __hash__(self) -> int:
        return hash(self.name)

    def __eq__(self, other: NodeBase) -> bool:
        return isinstance(other, NodeBase) and self.name == other.name

    def __lt__(self, other: NodeBase) -> bool:
        return self.name < other.name


class ComputeNode(NodeBase):
    def __init__(self, name: str, metadata: NodeMetadata, fn: EpilogueOp):
        super().__init__(name, metadata)
        self.fn = fn


class CastNode(NodeBase):
    def __init__(
        self, name: str, metadata: NodeMetadata, from_element, to_element, round_type
    ):
        super().__init__(name, metadata)
        self.from_element = from_element
        self.to_element = to_element
        self.round_type = round_type


class ReduceNode(NodeBase):
    def __init__(self, name: str, metadata: NodeMetadata, reduce_fn):
        super().__init__(name, metadata)
        self.reduce_fn = reduce_fn


class LoadNode(NodeBase):
    def __init__(self, name: str, metadata: NodeMetadata):
        super().__init__(name, metadata)


class StoreNode(NodeBase):
    def __init__(self, name: str, metadata: NodeMetadata):
        super().__init__(name, metadata)


class BroadcastNode(NodeBase):
    def __init__(self, name: str, metadata: NodeMetadata):
        super().__init__(name, metadata)


class TopoVisitorNode(NodeBase):
    def __init__(
        self,
        name: str,
        metadata: NodeMetadata,
        subgraph: EpilogueVisitorGraph,
        output_node: NodeBase,
    ):
        super().__init__(name, metadata)
        self.metadata.op = "topo_visitor"
        self.subgraph = subgraph
        self.output_node = output_node
        self.impl = TopoVisitorImpl(self)
