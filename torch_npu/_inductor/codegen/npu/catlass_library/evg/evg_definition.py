from __future__ import annotations

from copy import deepcopy
from typing import Any, Callable, List, Set, Union

from sympy import Expr

from ..evg_extension import EpilogueVisitorGraph, PythonEVGParser
from ..library import DataType, TileDescription
from .node import BroadcastNode, LoadNode, NodeBase, StoreNode, TopoVisitorNode
from .node_impl import (
    AccLoadImpl,
    AuxLoadImpl,
    AuxStoreImpl,
    CastImpl,
    ColBroadCastImpl,
    ComputeImpl,
    RowBroadCastImpl,
    RowReduceImpl,
)

"""
Transform a DAG to Tree by fusing subgraphs containing nodes with multiple outputs.
"""


def DAG2Tree(dag: EpilogueVisitorGraph):
    def _find_lca(node: NodeBase):
        output_nodes = list(dag.get_outputs(node))
        if not output_nodes:
            return None, None

        reachable_nodes = []
        for s_node in output_nodes:
            reachable_nodes.append(set(dag.all_reachable_nodes(s_node)))
        common_nodes = set.intersection(*reachable_nodes)
        if not common_nodes:
            return None, None

        topo_nodes = dag.topological_nodes()
        lca = min(common_nodes, key=lambda node: topo_nodes.index(node))
        nodes_to_fuse = set.union(*reachable_nodes).difference(common_nodes)
        nodes_to_fuse.add(lca)
        return lca, nodes_to_fuse

    def _fuse_subgraph(nodes_to_fuse: Set[NodeBase], lca: NodeBase):
        """
        Fuse the nodes between node and lca into a single TopoVisitorNode.
        """
        # Get all the immediate inputs & outputs of the nodes_to_fuse
        all_input_nodes = set()
        all_output_nodes = set()
        for node in nodes_to_fuse:
            all_input_nodes.update(dag.get_inputs(node))
            all_output_nodes.update(dag.get_outputs(node))
        new_subgraph_nodes = set.union(nodes_to_fuse, all_input_nodes, all_output_nodes)

        subgraph_ = dag._graph.subgraph(new_subgraph_nodes)
        subgraph = EpilogueVisitorGraph()
        for node in subgraph_.nodes:
            new_node = deepcopy(node)
            if node not in nodes_to_fuse:
                new_node.disabled = True
            subgraph.add_node(new_node)
        for edge in subgraph_.edges:
            src_node = [node for node in subgraph.topological_nodes() if node.name == edge[0].name][0]
            dst_node = [node for node in subgraph.topological_nodes() if node.name == edge[1].name][0]
            subgraph.add_edge(src_node, dst_node, dag.get_edge_pos(edge[0], edge[1]))

        tv_node = TopoVisitorNode(
            name=f"tv_{lca.name}",
            metadata=lca.metadata,
            subgraph=subgraph,
            output_node=lca,
        )
        dag.add_node(tv_node)

        # Add input edges
        for idx, node in enumerate(all_input_nodes):
            dag.add_edge(node, tv_node, pos=idx)

        # Replace all uses of lca with TopoVisitorNode
        for node in dag.get_outputs(lca):
            pos = dag.get_edge_pos(lca, node)
            dag.add_edge(tv_node, node, pos)
            dag.remove_edge(lca, node)
        dag.remove_node(lca)

        # Replace all fused nodes
        nodes_to_fuse.remove(lca)
        for node in nodes_to_fuse:
            dag.remove_node(node)

    multiple_output_nodes = [
        node for node in dag.topological_nodes() if dag.out_degree(node) > 1
    ]

    for node in multiple_output_nodes:
        if not (dag.has_node(node) and dag.out_degree(node) > 1):
            continue

        # Find LCA, nodes_to_fuse
        lca, nodes_to_fuse = _find_lca(node)

        if not lca:
            raise NotImplementedError("No LCA found.")

        _fuse_subgraph(nodes_to_fuse, lca)


"""
Map each node of the EVG to the underlying node impl.
"""


def GetNodeImpl(dag: EpilogueVisitorGraph):
    Op2ImplMaps = {
        "accload": AccLoadImpl,
        "auxload": AuxLoadImpl,
        "auxstore": AuxStoreImpl,
        "cast": CastImpl,
        "row_broadcast": RowBroadCastImpl,
        "col_broadcast": ColBroadCastImpl,
        "row_reduce": RowReduceImpl,
        "compute": ComputeImpl,
    }
    for node in dag.topological_nodes():
        # get the underlying impl of each node according to node.metadata.op
        op = node.metadata.op.lower()
        if op not in Op2ImplMaps:
            raise NotImplementedError(f"No implementation for {op}")
        node.impl = Op2ImplMaps[op](node)


class EVGDef:
    def __init__(self, dag: EpilogueVisitorGraph):
        self.dag = dag
        # GetNodeImpl must be called before DAG2Tree
        GetNodeImpl(self.dag)
        DAG2Tree(self.dag)

    def get_visitor_name(self, node: NodeBase) -> str:
        if not isinstance(node, TopoVisitorNode) and self.dag.in_degree(node) > 0:
            return f"EVG{node.type_name}"
        return node.type_name

    def definition(self):
        nodes = self.dag.topological_nodes()
        evg_str = ""
        # Define 1. individual node type decl
        #        2. epilogue tree node
        #        3. topovisitor node
        for node in nodes:
            if not node.disabled:
                evg_str += self.def_node(node)
            if isinstance(node, TopoVisitorNode):
                evg_str += self.def_subgraph_node(node)
            else:
                # Tree visitor node
                evg_str += self.def_tree_node(node)

        callback_name = self.get_visitor_name(nodes[-1])
        return evg_str, callback_name

    def def_node(self, node: NodeBase):
        if isinstance(node, TopoVisitorNode):
            node_str = ""
            for inner_node in node.subgraph.topological_nodes():
                if not inner_node.disabled:
                    node_str += self.def_node(inner_node)
            return node_str
        return node.impl.type_decl

    def def_tree_node(self, node: NodeBase):
        if self.dag.in_degree(node) == 0:
            return ""

        sorted_input_nodes = self.dag.get_sorted_inputs(node)
        inputs_str_list = [
            f"    {self.get_visitor_name(i_node)}" for i_node in sorted_input_nodes
        ]
        inputs_str = ",\n".join(inputs_str_list)
        tree_node_str = f"""
using EVG{node.type_name} = Catlass::Epilogue::Fusion::TreeVisitor<
    {node.type_name},
{inputs_str}
>;
"""
        return tree_node_str

    def def_subgraph_node(self, node: NodeBase):
        subgraph = node.subgraph
        subgraph_nodes = subgraph.topological_nodes()

        # define the edge tuple
        edges_str = "tla::tuple<\n"
        for snode in subgraph_nodes[:-1]:
            sorted_input_nodes = subgraph.get_sorted_inputs(snode)
            sorted_input_ids = [
                str(subgraph_nodes.index(i_node)) for i_node in sorted_input_nodes
            ]
            edge_str = "        tla::seq<" + ", ".join(sorted_input_ids) + ">,\n"
            edges_str += edge_str
        parts = edges_str.rsplit(",", 1)
        edges_str = parts[0] + "\n"
        edges_str += "    >"

        # define the nodes list
        tv_nodes_str_list = []
        for snode in subgraph_nodes[:-1]:
            if snode.disabled:
                tv_nodes_str_list.append(f"    {self.get_visitor_name(snode)}")
            else:
                tv_nodes_str_list.append(f"    {snode.type_name}")

        tv_nodes_str = ",\n".join(tv_nodes_str_list)

        subgraph_str = f"""
using {node.type_name} = Catlass::Epilogue::Fusion::TopologicalVisitor<
    {edges_str},
{tv_nodes_str}
>;
"""
        return subgraph_str


class EVGArg:
    def __init__(self, dag: EpilogueVisitorGraph):
        self.dag = dag

    def generate_graph_args(self) -> str:
        """
        Return Arg Infos and ArgRename for the EVG
        """
        # find output nodes
        output_nodes = [
            node
            for node in self.dag.topological_nodes()
            if self.dag.out_degree(node) == 0
        ]
        output_nodes = [node for node in output_nodes if isinstance(node, StoreNode)]

        if not output_nodes:
            raise ValueError("Cannot find output node in EVG")

        if len(output_nodes) > 1:
            raise ValueError(
                "Find more than one node in EVG, currently, only support one output"
            )

        output_node = output_nodes[0]

        # generate arguments for the given EVG
        final_args = f"typename EVG{output_node.type_name}::Arguments evg_args"
        final_args += self.generate_node_args(output_node, self.dag)
        final_args = self._replace_last_comma_with_semicolon(final_args)

        return (
            final_args,
            None,
        )  # TODO: Currently, not sure what needs to return for arg_rename

    def generate_compute_length(self) -> str:
        """
        Return the compute length arg for the given DAG, which is used as tiling infos
        """
        return f"""
// constexpr uint32_t computeLength = ArchTag::UB_SIZE / operation_node_num / 2 / sizeof(ElementC);
constexpr uint32_t computeLength = 216*1024 / {self.dag.operation_node_num} / 2 / sizeof(ElementC);
"""

    def _get_node_args(
        self, node: NodeBase, graph: EpilogueVisitorGraph
    ):  # graph is no longer needed, while broadcast argument is fixed
        if isinstance(node, LoadNode):
            if node.metadata.op == "AuxLoad":
                name = node.name.rsplit("_", 1)[0]
                layout = f"layout{node.type_name}"
                return "{" + f"{name}_ptr, {layout}" + "}"
        if isinstance(node, StoreNode):
            if node.metadata.op == "AuxStore":
                name = "deviceC"
                layout = f"layout{node.type_name}"
                return "{" + f"{name}, {layout}" + "}"
        if isinstance(node, BroadcastNode):  # will be eliminated in the future
            node_input = graph.get_inputs(node)[0]
            if not (
                isinstance(node_input, LoadNode) and node_input.metadata.op == "AuxLoad"
            ):
                raise ValueError("Broadcast get ptr error")
            name = node_input.name.rsplit("_", 1)[0]
            layout = f"layout{node.type_name}"
            return "{" + f"{name}, {layout}" + "}"
        return "{}"

    def generate_node_args(
        self, node: NodeBase, graph: EpilogueVisitorGraph, hierarchical_count=0
    ) -> str:
        """
        Genrate arg infos for the given node

        Args:
            node: input node
            graph: Input EVG graph

        Returns:
            Arg infos
        """
        if isinstance(node, TopoVisitorNode):
            topo_inputs = graph.get_sorted_inputs(node)
            tree_result_list = []
            for node_i in topo_inputs:
                tree_result_list.append(
                    self.generate_node_args(node_i, graph, hierarchical_count + 1)
                )
            topo_result = self.generate_topo_visitor_args(
                node, topo_inputs, hierarchical_count + 1
            )
            for i, value in enumerate(tree_result_list):
                topo_result = topo_result.replace(
                    f"{topo_inputs[i].name}", tree_result_list[i]
                )
            return topo_result

        return self.generate_regular_node_args(node, graph, hierarchical_count)

    def generate_regular_node_args(
        self, node: NodeBase, graph: EpilogueVisitorGraph, hierarchical_count
    ) -> str:
        """generate tree node args"""
        input_nodes = graph.get_sorted_inputs(node)
        result = ""
        if input_nodes:
            result += self._generate_indent(hierarchical_count) + "{\n"

        for i, input_node in enumerate(input_nodes):
            input_arg = self.generate_node_args(
                input_node, graph, hierarchical_count + 1
            )
            result += input_arg
        result += (
            self._generate_indent(hierarchical_count + 1)
            + self._get_node_args(node, graph)
            + ",\n"
        )
        if input_nodes:
            result = self._remove_last_comma(result)
            result += self._generate_indent(hierarchical_count) + "},\n"
        return result

    def generate_topo_visitor_args(
        self, node: TopoVisitorNode, topo_inputs, hierarchical_count
    ) -> str:
        """generating the topo graph's arguments"""
        subgraph = node.subgraph
        output_node = node.output_node

        # find all reachable nodes in the topo subgraphs
        reachable_nodes = subgraph.topological_nodes()[:-1]
        result = self._generate_indent(hierarchical_count - 1) + "{\n"
        for node_i in reachable_nodes:
            if node_i not in topo_inputs:
                result += (
                    self._generate_indent(hierarchical_count)
                    + self._get_node_args(node, subgraph)
                    + ",\n"
                )
            else:
                result += f"{node_i.name}"
        result = self._remove_last_comma(result)
        result += self._generate_indent(hierarchical_count - 1) + "},\n"

        return result

    def _replace_last_comma_with_semicolon(self, s):
        parts = s.rsplit(",", 1)
        if len(parts) == 1:
            return s

        return ";".join(parts)

    def _remove_last_comma(self, s):
        parts = s.rsplit(",", 1)
        if len(parts) == 1:
            return s

        return parts[0] + parts[1]

    def _generate_indent(self, hierarchical_count: int) -> str:
        return " " * hierarchical_count * 4


def trace(
    fn_src: str,
    example_tensors,
    accum_type: DataType,
    output_type: DataType,
    tile_description: TileDescription,
    name_to_buffer: dict[str, Buffer],
    size_hint_fn: Callable[[Union[Expr, int]], int],
    **kwargs: dict[str, Any],
) -> tuple[str, str, str, EVGArgRenames]:
    # TODO: Needs to make sure whether this function is efficient or not, highly different with torch

    # Transfer python_func to a DAG
    parser = PythonEVGParser(example_tensors)
    parser.parse_function(fn_src)

    # Generate Catlass EVG definition
    evg_def = EVGDef(parser)
    evg_str, callback_name = evg_def.definition()

    # Generate Catlass EVG arguments
    evg_arg = EVGArg(parser)
    evg_args, arg_renames = evg_arg.generate_graph_args()

    # Generate compute node length, which is used as "vector tiling"
    evg_compute_length = evg_arg.generate_compute_length()

    # combine evg args and evg_compute_length as the entire args
    evg_args += evg_compute_length

    return callback_name, evg_args, evg_str, arg_renames
