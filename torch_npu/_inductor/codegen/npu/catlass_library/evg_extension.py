"""
Base class for Python EVG fronted
"""

from __future__ import annotations

import ast
from typing import Callable, Dict, List, Optional, Set, Tuple, Union

import networkx as nx
from sympy import Expr

from ..catlass_utils import torch_dtype_to_catlass_type
from .evg.node import (
    BroadcastNode,
    CastNode,
    ComputeNode,
    LoadNode,
    NodeBase,
    NodeMetadata,
    StoreNode,
)
from .library import *

"""
Helper class for constructing a DAG from Python EVG function
"""


class EpilogueVisitorGraph:
    def __init__(self):
        self._graph = nx.DiGraph()
        self.node_counter = 0
        self.operation_node_num = (
            0  # The number of nodes that allocate computeLength * sizeof(element) UB
        )

    def add_node(self, node: NodeBase) -> None:
        self.check_not_exist(node)
        self._graph.add_node(node)
        self.node_counter += 1

    def add_edge(self, src_node: NodeBase, dst_node: NodeBase, pos: int = 0):
        self.check_exist(src_node)
        self.check_exist(dst_node)
        self._graph.add_edge(src_node, dst_node, weight=pos)

    def remove_node(self, node: NodeBase):
        self._graph.remove_node(node)
        self.node_counter -= 1

    def remove_edge(self, src_node: NodeBase, dst_node: NodeBase):
        self._graph.remove_edge(src_node, dst_node)

    def has_node(self, node: NodeBase) -> bool:
        return self._graph.has_node(node)

    def check_not_exist(self, node: NodeBase):
        if self.has_node(node):
            raise SyntaxError(f"Variable '{node.name}' is already defined before")

    def check_exist(self, node: NodeBase):
        if not self.has_node(node):
            raise SyntaxError(f"Variable '{node.name}' is used before definiton")

    def to_networkx(self) -> nx.DiGraph:
        return self._graph

    def topological_nodes(self) -> List[NodeBase]:
        return list(nx.lexicographical_topological_sort(self._graph))

    def in_degree(self, node: NodeBase) -> int:
        return self._graph.in_degree(node)

    def out_degree(self, node: NodeBase) -> int:
        return self._graph.out_degree(node)

    def get_outputs(self, node: NodeBase) -> List[NodeBase]:
        return list(self._graph.successors(node))

    def get_inputs(self, node: NodeBase) -> List[NodeBase]:
        return list(self._graph.predecessors(node))

    def get_sorted_inputs(self, node: NodeBase) -> List[NodeBase]:
        input_nodes = {
            self.get_edge_pos(pnode, node): pnode for pnode in self.get_inputs(node)
        }
        return [input_nodes[key] for key in sorted(input_nodes.keys())]

    def all_reachable_nodes(self, node: NodeBase) -> List[NodeBase]:
        return list(nx.dfs_preorder_nodes(self._graph, source=node))

    def get_edge_pos(self, src_node: NodeBase, dst_node: NodeBase) -> int:
        return self._graph.get_edge_data(src_node, dst_node)["weight"]

    def add_load_node(self, node: NodeBase):
        pass

    def add_imm_node(self, node: NodeBase) -> str:
        pass

    def add_store_node(self, node: NodeBase):
        pass

    def add_compute_node(self, node: NodeBase):
        pass


DTYPE_PRECEDENCE = {
    DataType.u8: 1,
    DataType.u16: 2,
    DataType.u32: 3,
    DataType.u64: 4,
    DataType.s8: 5,
    DataType.s16: 6,
    DataType.s32: 7,
    DataType.s64: 8,
    DataType.f16: 9,
    DataType.bf16: 10,
    DataType.f32: 11,
    DataType.f64: 12,
}


"""
Transform a Python EVG function to DAG
"""


class PythonEVGParser(EpilogueVisitorGraph, ast.NodeVisitor):
    def __init__(self, input_dict=None):
        """
        e.g. input_dict = {
            "accum": CatlassTensor(),
            ...
        }
        """
        super().__init__()
        self.input_dict = input_dict or {}
        self.var_to_node: Dict[str, NodeBase] = {}
        self.input_nodes: Set[NodeBase] = set()
        self.output_nodes: Set[NodeBase] = set()
        self.identity_inplace_dict: Dict[str, str] = {}

    def parse_function(self, func_code: str) -> nx.DiGraph:
        """Analysis the given function"""
        try:
            tree = ast.parse(func_code)
        except SyntaxError as e:
            raise e

        func_def = tree.body[0]
        return self.parse(func_def)

    def parse(self, func_def: ast.FunctionDef) -> nx.DiGraph:
        """analysis the given function"""
        self.visit(func_def)
        return self.to_networkx()

    def visit_FunctionDef(self, node: ast.FunctionDef):
        """Rewrite visit_FunctionDef in ast.NodeVisiter"""
        # processs
        for arg in node.args.args:
            self._process_arg(arg)

        # process statements
        for stmt in node.body:
            self._process_statement(stmt)

        # process returns
        if node.returns:
            self._process_return(node.returns)

    def _process_statement(self, stmt):
        """process statement"""
        if isinstance(stmt, ast.Assign):
            self._process_assignment(stmt)
        elif isinstance(stmt, ast.Return):
            self._process_return(stmt)
        elif isinstance(stmt, ast.Expr):
            # process statement
            if isinstance(stmt.value, ast.Call):
                self._process_function_call(stmt.value, None)

    def _process_arg(self, node: ast.arg):
        """process input args"""
        arg_name = node.arg
        op_type = "AccLoad" if arg_name == "accum" else "AuxLoad"

        # Get shape, element(dtype), and stride info for the given input arg
        shape = self.input_dict.get(arg_name, {}).shape
        element = self.input_dict.get(arg_name, {}).element
        stride = self.input_dict.get(arg_name, {}).stride
        metadata = NodeMetadata(
            op=op_type,
            element=element,
            layout=self._infer_layout(stride),
            shape=shape,
        )

        load_node = LoadNode(f"{arg_name}_{self.node_counter}", metadata)
        self.add_node(load_node)
        self.operation_node_num += 1
        self.var_to_node[arg_name] = load_node
        self.input_nodes.add(load_node)

    def _process_assignment(self, node: ast.Assign):
        """process assignment"""
        target_var = node.targets[0].id

        if isinstance(node.value, ast.BinOp):
            self._process_binop(node.value, target_var)
        elif isinstance(node.value, ast.Call):
            self._process_function_call(node.value, target_var)
        elif isinstance(node.value, ast.Name):
            self._process_variable_reference(node.value, node.targets)

    def _process_return(self, node: ast.Return):
        """process return"""
        if isinstance(node.value, ast.Tuple):
            for elt in node.value.elts:
                if isinstance(elt, ast.Name):
                    var_name = self._identity_inplace(elt.id)
                    if var_name in self.var_to_node:
                        src_node = self.var_to_node[var_name]

                        # create store node
                        metadata = NodeMetadata(
                            op="AuxStore",
                            element=src_node.metadata.element,
                            layout=LayoutType.RowMajor,
                            shape=src_node.metadata.shape,
                        )
                        store_node = StoreNode(
                            f"AuxStore_{var_name}_{self.node_counter}", metadata
                        )
                        self.add_node(store_node)
                        self.add_edge(src_node, store_node)

                        self.output_nodes.add(store_node)
        elif isinstance(node.value, ast.Name):
            var_name = self._identity_inplace(node.value.id)
            if var_name in self.var_to_node:
                src_node = self.var_to_node[var_name]

                # create store node
                metadata = NodeMetadata(
                    op="AuxStore",
                    element=src_node.metadata.element,
                    layout=LayoutType.RowMajor,
                    shape=src_node.metadata.shape,
                )
                store_node = StoreNode(
                    f"AuxStore_{var_name}_{self.node_counter}", metadata
                )
                self.add_node(store_node)
                self.add_edge(src_node, store_node)

                self.output_nodes.add(store_node)

    def _process_binop(self, binop: ast.BinOp, target_var: str):
        """process BinOp"""
        op_map = {
            ast.Add: EpilogueOp.Add,
            ast.Sub: EpilogueOp.Minus,
            ast.Mult: EpilogueOp.Multiplies,
            ast.Div: EpilogueOp.Divides,
        }

        op_type = op_map.get(type(binop.op), EpilogueOp.Unknown)

        # process left operand
        left_node = self._process_operand(binop.left)

        # process right operand
        right_node = self._process_operand(binop.right)

        # process broadcast
        left_node, right_node = self._handle_broadcast(left_node, right_node)

        # create compute node
        compute_metadata = NodeMetadata(
            op="Compute",
            element=self._infer_element(
                op_type, [left_node.metadata.element, right_node.metadata.element]
            ),
            layout=LayoutType.RowMajor,
            shape=self._infer_shape(
                op_type, [left_node.metadata.shape, right_node.metadata.shape]
            ),
        )

        compute_node = ComputeNode(
            f"Compute_{self.node_counter}", compute_metadata, op_type
        )
        self.add_node(compute_node)
        self.operation_node_num += 1
        self.add_edge(left_node, compute_node, pos=0)
        self.add_edge(right_node, compute_node, pos=1)
        self.var_to_node[target_var] = compute_node
        return compute_node

    def _process_function_call(self, call: ast.Call, target_var: str):
        """process function"""
        func_name = call.func.id if isinstance(call.func, ast.Name) else "unknown"

        op_map = {
            "gelu": EpilogueOp.Gelu,
            "leaky_relu": EpilogueOp.LeakyRelu,
            "relu": EpilogueOp.Relu,
            "sigmoid": EpilogueOp.Sigmoid,
            "silu": EpilogueOp.Silu,
            "tanh": EpilogueOp.Tanh,
        }

        func_op = op_map.get(func_name, EpilogueOp.Unknown)

        # process operand
        input_nodes = []
        for i, arg in enumerate(call.args):
            arg_node = self._process_operand(arg)
            input_nodes.append(arg_node)

        # create compute node
        compute_metadata = NodeMetadata(
            op=f"Compute",
            element=self._infer_element(
                func_op, [node.metadata.element for node in input_nodes]
            ),
            layout=LayoutType.RowMajor,
            shape=self._infer_shape(
                func_op, [node.metadata.shape for node in input_nodes]
            ),
        )

        compute_node = ComputeNode(
            f"Compute_{self.node_counter}", compute_metadata, func_op
        )
        self.add_node(compute_node)
        self.operation_node_num += 1

        for i, input_node in enumerate(input_nodes):
            self.add_edge(input_node, compute_node, pos=i)

        self.var_to_node[target_var] = compute_node
        return compute_node

    def _process_variable_reference(self, name_node: ast.Name, node_targets):
        """process reference"""
        src_var = name_node.id
        node_targets[0].id = src_var

    def _identity_inplace(self, var_name: str) -> str:
        if var_name in self.identity_inplace_dict:
            return self.identity_inplace_dict[var_name]
        else:
            return var_name

    def _process_operand(self, operand) -> NodeBase:
        """Process operand"""
        if isinstance(operand, ast.Name):
            var_name = self._identity_inplace(operand.id)
            if var_name in self.var_to_node:
                return self.var_to_node[var_name]
            else:
                raise ValueError(f"No valid input found for an given operand")
        else:
            target_var = f"tmp_{self.intermediate_node_count}"
            self.intermediate_node_count += 1
            if isinstance(operand, ast.BinOp):
                return self._process_binop(operand, target_var)
            elif isinstance(operand, ast.Call):
                return self._process_function_call(operand, target_var)
        return None

    def _handle_broadcast(
        self, left_node: NodeBase, right_node: NodeBase
    ) -> Tuple[NodeBase, NodeBase]:
        """Process broadcast"""
        try:
            left_shape_extend, right_shape_extend, broadcast_shape = (
                self._broadcast_shapes(
                    left_node.metadata.shape, right_node.metadata.shape
                )
            )
            broadcast_type_left = self._get_broadcast_type(
                left_shape_extend, broadcast_shape
            )
            broadcast_type_right = self._get_broadcast_type(
                right_shape_extend, broadcast_shape
            )
        except ValueError:
            return left_node, right_node

        # Check wether the left node needs to broadcast.
        if broadcast_type_left != "unknown":
            left_node = self._add_broadcast_node(
                left_node, broadcast_type_left, broadcast_shape
            )

        # Check wether the right node needs to broadcast.
        if broadcast_type_right != "unknown":
            right_node = self._add_broadcast_node(
                right_node, broadcast_type_right, broadcast_shape
            )

        return left_node, right_node

    def _broadcast_shapes(self, shape1, shape2):
        """Establish broadcast rule, same as pytorch"""
        s1 = list(reversed(shape1))
        s2 = list(reversed(shape2))

        # make sure the len of inputs' shapes are same, padding with 1
        max_len = max(len(s1), len(s2))
        s1.extend([1] * (max_len - len(s1)))
        s2.extend([1] * (max_len - len(s2)))

        # calculate the output shape after broadcast
        result_shape = []
        for dim1, dim2 in zip(s1, s2):
            if dim1 == 1:
                result_shape.append(dim2)
            elif dim2 == 1:
                result_shape.append(dim1)
            elif dim1 == dim2:
                result_shape.append(dim1)
            else:
                raise ValueError(
                    f"Cound not broadcast {shape1} with {shape2}: dimension {dim1} and {dim2} could not implement broadcast"
                )

        # reverse it to get correct shape
        return s1, s2, tuple(reversed(result_shape))

    def _add_broadcast_node(
        self, input_node: NodeBase, broadcast_type: str, target_shape: Tuple[int, ...]
    ) -> NodeBase:
        """Create Broadcast node"""

        broadcast_metadata = NodeMetadata(
            op=broadcast_type,
            element=input_node.metadata.element,
            layout=LayoutType.RowMajor,
            shape=target_shape,
        )

        broadcast_node = BroadcastNode(
            f"{broadcast_type}_{self.node_counter}", broadcast_metadata
        )
        self.add_node(broadcast_node)
        self.operation_node_num += 1

        # Connect InputNode to BroadcastNode
        self.add_edge(input_node, broadcast_node)
        return broadcast_node

    def _get_broadcast_type(self, original_shape, target_shape) -> str:
        """Get the broadcast type, note: No need to broadcast is also presented as unknown"""
        if len(original_shape) != len(target_shape):
            return "unknown"

        row_broadcast = False
        col_broadcast = False

        for i, (orig_dim, target_dim) in enumerate(zip(original_shape, target_shape)):
            if orig_dim == 1 and target_dim > 1:
                if i == 0:
                    col_broadcast = True
                elif i == 1:
                    row_broadcast = True
                else:
                    return "unknown"

        if row_broadcast and col_broadcast:
            return "unknown"
        elif row_broadcast:
            return "row_broadcast"
        elif col_broadcast:
            return "col_broadcast"
        else:
            return "unknown"

    def _infer_shape(
        self, operation: EpilogueOp, input_shapes: List[Tuple[int, ...]]
    ) -> Tuple[int, ...]:
        """Infer the output shape with the given operation and inputs"""
        try:
            if operation in {
                EpilogueOp.Add,
                EpilogueOp.Divides,
                EpilogueOp.Minus,
                EpilogueOp.Multiplies,
            }:  # BinOp
                if len(input_shapes) != 2:
                    raise ValueError(f"BinOp {operation} need 2 shapes")
                _, _, result_shape = self._broadcast_shapes(
                    input_shapes[0], input_shapes[1]
                )
                return result_shape
            elif operation in {
                EpilogueOp.Gelu,
                EpilogueOp.LeakyRelu,
                EpilogueOp.Relu,
                EpilogueOp.Sigmoid,
                EpilogueOp.Silu,
                EpilogueOp.Tanh,
            }:  # Activation Op
                if len(input_shapes) != 1:
                    raise ValueError(f"Activation Op {operation} need 1 shape")
                return input_shapes[0]
            elif operation == "constant":  # TODO: cast
                if len(input_shapes) != 1:
                    raise ValueError(f"Constant operation needs one input shape")
                return input_shapes[0]

            else:
                # Maintain origin shape in default
                if len(input_shapes) == 1:
                    return input_shapes[0]
                elif len(input_shapes) > 1:
                    # Attemping broadcast for multi-inputs
                    result_shape = input_shapes[0]
                    for shape in input_shapes[1:]:
                        _, _, result_shape = self._broadcast_shapes(result_shape, shape)
                    return result_shape
                else:
                    return ()  # scalar
        except Exception:
            return input_shapes[0] if input_shapes else ()

    @staticmethod
    def _get_lowest_dtype(dtype1, dtype2):
        """return lower precision one"""
        if dtype1 not in DTYPE_PRECEDENCE:
            return dtype2
        if dtype2 not in DTYPE_PRECEDENCE:
            return dtype1

        prec1 = DTYPE_PRECEDENCE[dtype1]
        prec2 = DTYPE_PRECEDENCE[dtype2]
        return dtype1 if prec1 <= prec2 else dtype2

    def _infer_element(
        self, operation: EpilogueOp, input_dtypes: List[DataType]
    ) -> DataType:
        """Infer the output element"""
        try:
            if operation in [
                EpilogueOp.Add,
                EpilogueOp.Divides,
                EpilogueOp.Minus,
                EpilogueOp.Multiplies,
            ]:  # BinOp
                if len(input_dtypes) != 2:
                    raise ValueError(f"BinOp {operation} need 2 dtypes")
                return self._get_lowest_dtype(input_dtypes[0], input_dtypes[1])

            elif operation in {
                EpilogueOp.Gelu,
                EpilogueOp.LeakyRelu,
                EpilogueOp.Relu,
                EpilogueOp.Sigmoid,
                EpilogueOp.Silu,
                EpilogueOp.Tanh,
            }:  # Activation Op
                if len(input_dtypes) != 1:
                    raise ValueError(f"Activation Op {operation} need 1 dtype")
                return input_dtypes[0]

            elif operation == "constant":  # TODO: cast
                if len(input_dtypes) != 1:
                    raise ValueError(f"Cast Op need 1 dtype")
                return input_dtypes[0]

            else:
                # Return lowest precision dtype
                if not input_dtypes:
                    return DataType.f32  # default dtype

                result_dtype = input_dtypes[0]
                for dtype in input_dtypes[1:]:
                    result_dtype = self._get_lowest_dtype(result_dtype, dtype)
                return result_dtype
        except Exception:
            return input_dtypes[0] if input_dtypes else DataType.f32

    def _infer_layout(self, stride) -> Optional[LayoutType]:
        """
        Converts an ir.Layout instance into the corresponding catlass layout str
        (RowMajor, ColumnMajor, or None if no matching value is found ).

        Args:
            stride : The layout that needs to be looked up.

        Returns:
            str: The converted layout corresponding to the `stride` or None if no matching
            value is found.
        """

        if len(stride) < 2:
            return LayoutType.VectorLayout

        if stride[-1] == 1:
            return LayoutType.RowMajor
        elif stride[-2] == 1:
            return LayoutType.ColumnMajor
        else:
            return None


class CatlassTensor:
    def __init__(self, element, shape, stride):
        self.element = element
        self.shape = shape
        self.stride = stride


def create_example_tensors(
    var_name_to_buffer_name: dict[str, str],
    name_to_buffer: dict[str, Buffer],
    size_hint_fn: Callable[[Union[Expr, int]], int],
) -> dict[str, CatlassTensor]:
    def catlass_tensor_from_buffer(buffer: Buffer) -> CatlassTensor:
        shape = buffer.get_layout().size
        stride = buffer.get_layout().stride
        shape = tuple(size_hint_fn(x) for x in shape)
        stride = tuple(size_hint_fn(x) for x in stride)
        return CatlassTensor(
            element=torch_dtype_to_catlass_type(buffer.get_layout().dtype),
            shape=shape,
            stride=stride,
        )

    return {
        key: catlass_tensor_from_buffer(name_to_buffer[name])
        for key, name in var_name_to_buffer_name.items()
    }


class EVGArgRenames:
    """Handles mapping buffer names to variable names in the cpp kernel signature and body"""

    def __init__(self) -> None:
        self.buf_renames: dict[str, str] = {}

    def new_name(self, name: str) -> str:
        if name in self.buf_renames:
            return self.buf_renames[name]
        else:
            new_name = f"ptr_{len(self.buf_renames)}"
            self.buf_renames[name] = new_name
            return new_name

    def get(self, name: str) -> str:
        return self.buf_renames.get(name)
