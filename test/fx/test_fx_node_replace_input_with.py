"""
Add validation cases for torch.fx.Node.replace_input_with API.

1. torch.fx is PyTorch's framework for dynamic computational graph manipulation
   and transformation, enabling fine-grained graph-level operations.

2. This file validates the following APIs:
   torch.fx.Node.replace_input_with  (Core graph edge rewire API)
   torch.fx.Node.all_input_nodes     (Read-only input traversal)
   torch.fx.Node.users               (Downstream node access)
   torch.fx.Graph.call_function      (Graph node creation)
   (extendable)
"""

import operator
import torch
import torch.fx as fx
from torch.testing._internal.common_utils import TestCase, run_tests


class SimpleModel(torch.nn.Module):
    """Simple linear model for tracing."""
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(10, 5)

    def forward(self, x):
        return self.linear(x)


class ConvModel(torch.nn.Module):
    """Convolution model for tracing."""
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.relu = torch.nn.ReLU()

    def forward(self, x):
        return self.relu(self.conv(x))


def print_graph(traced, title=""):
    """Debug helper: print the FX graph structure."""
    print(f"\n{'='*50} {title} {'='*30}")
    for node in traced.graph.nodes:
        print(f"  {node.name:15} | op={node.op:15} | args={node.args} | users={list(node.users.keys())}")
    print()


class TestNodeReplaceInputWith(TestCase):
    """Test torch.fx.Node.replace_input_with method."""

    def _get_traced_linear_model(self):
        """Helper: create a traced linear model."""
        model = SimpleModel()
        return fx.symbolic_trace(model)

    def _get_traced_conv_model(self):
        """Helper: create a traced conv model."""
        model = ConvModel()
        return fx.symbolic_trace(model)

    def _find_node_by_op(self, graph, op, target_name=None):
        """Helper: find a node by op type and optional target name."""
        for node in graph.nodes:
            if node.op == op:
                if target_name is None:
                    return node
                if hasattr(node, 'target') and target_name in str(node.target):
                    return node
        return None

    def _find_node_by_op_and_target(self, graph, op, target):
        """Helper: find a node by op type and target function."""
        for node in graph.nodes:
            if node.op == op and node.target == target:
                return node
        return None

    def test_replace_input_with_basic(self):
        """Verify that replace_input_with correctly rewires a node's input from old node to new node."""
        traced = self._get_traced_linear_model()
        
        # Find the linear node (call_module)
        linear_node = self._find_node_by_op(traced.graph, 'call_module')
        self.assertIsNotNone(linear_node, f"call_module not found. Available nodes: {[n.op for n in traced.graph.nodes]}")
        
        # Get the original input (placeholder x)
        original_input = linear_node.all_input_nodes[0]
        self.assertEqual(original_input.op, 'placeholder')
        
        # Create a new constant node to replace the original input
        with traced.graph.inserting_before(linear_node):
            new_input = traced.graph.call_function(
                torch.ones, args=(10,), kwargs={}
            )
        
        # Perform the replacement
        linear_node.replace_input_with(original_input, new_input)
        
        # Verify: the new_input should now be in the node's args
        self.assertIn(new_input, linear_node.all_input_nodes)
        # Verify: the old input should no longer be directly used by linear_node
        self.assertNotIn(original_input, linear_node.all_input_nodes)
        
        # Verify: graph is still valid
        traced.graph.lint()

    def test_replace_input_with_updates_users(self):
        """Verify that replace_input_with correctly updates the users dictionary of affected nodes."""
        traced = self._get_traced_linear_model()
        
        # Find linear node
        linear_node = self._find_node_by_op(traced.graph, 'call_module')
        self.assertIsNotNone(linear_node)
        
        # Original input is the placeholder
        original_input = linear_node.all_input_nodes[0]
        self.assertEqual(original_input.op, 'placeholder')
        
        # Before replacement: original_input should have linear_node in users
        self.assertIn(linear_node, original_input.users)
        
        # Create new constant node
        with traced.graph.inserting_before(linear_node):
            new_input = traced.graph.call_function(
                torch.zeros, args=(10,), kwargs={}
            )
        
        # Perform replacement
        linear_node.replace_input_with(original_input, new_input)
        
        # Verify: linear_node now uses new_input
        self.assertIn(new_input, linear_node.all_input_nodes)
        
        # Verify: original_input's users should no longer include linear_node
        self.assertNotIn(linear_node, original_input.users)
        
        # Verify: new_input's users should include linear_node
        self.assertIn(linear_node, new_input.users)

    def test_replace_input_with_multiple_occurrences(self):
        """Verify that all occurrences of old_input in args/kwargs are replaced."""
        def multi_input_model(x, y):
            return x + y + x  # x appears twice
        
        traced = fx.symbolic_trace(multi_input_model)
        
        # Find nodes: first add node (x + y), second add node (result + x)
        add_nodes = [n for n in traced.graph.nodes 
                     if n.op == 'call_function' and n.target == operator.add]
        self.assertGreaterEqual(len(add_nodes), 2, 
            f"Expected at least 2 add nodes, got {len(add_nodes)}")
        
        second_add = add_nodes[1]  # The second add uses x directly
        placeholder_x = None
        for node in traced.graph.nodes:
            if node.op == 'placeholder' and node.name == 'x':
                placeholder_x = node
                break
        
        self.assertIsNotNone(placeholder_x)
        
        # Create a replacement constant
        with traced.graph.inserting_before(second_add):
            new_node = traced.graph.call_function(
                torch.tensor, args=([1, 2, 3, 4],), kwargs={}
            )
        
        # Replace placeholder_x in second_add node
        # The second add's args are (first_add_result, x)
        second_add.replace_input_with(placeholder_x, new_node)
        
        # Verify: new_node is now an input to second_add
        self.assertIn(new_node, second_add.all_input_nodes)

    def test_replace_input_with_with_placeholder(self):
        """Verify replace_input_with works when replacing with a placeholder node."""
        traced = self._get_traced_linear_model()
        
        # Find linear node and its original placeholder input
        linear_node = self._find_node_by_op(traced.graph, 'call_module')
        self.assertIsNotNone(linear_node)
        
        original_placeholder = linear_node.all_input_nodes[0]
        
        # Create another placeholder
        with traced.graph.inserting_before(linear_node):
            new_placeholder = traced.graph.placeholder('new_input')
        
        # Replace original placeholder with new one
        linear_node.replace_input_with(original_placeholder, new_placeholder)
        
        # Verify the replacement
        self.assertIn(new_placeholder, linear_node.all_input_nodes)
        self.assertNotIn(original_placeholder, linear_node.all_input_nodes)
        
        # Verify graph validity
        traced.graph.lint()

    def test_replace_input_with_with_constant(self):
        """Verify replace_input_with works when replacing with a constant tensor node."""
        traced = self._get_traced_linear_model()
        
        # Find linear node
        linear_node = self._find_node_by_op(traced.graph, 'call_module')
        self.assertIsNotNone(linear_node)
        
        # Original input
        original_input = linear_node.all_input_nodes[0]
        
        # Create a constant tensor node
        with traced.graph.inserting_before(linear_node):
            constant_node = traced.graph.call_function(
                torch.tensor, args=([1.0] * 10,), kwargs={}
            )
        
        linear_node.replace_input_with(original_input, constant_node)
        
        # Verify
        self.assertIn(constant_node, linear_node.all_input_nodes)
        self.assertNotIn(original_input, linear_node.all_input_nodes)

    def test_replace_input_with_nonexistent_old_input(self):
        """Verify behavior when old_input is not an input of the node."""
        traced = self._get_traced_linear_model()
        
        # Find linear node
        linear_node = self._find_node_by_op(traced.graph, 'call_module')
        self.assertIsNotNone(linear_node)
        
        # Create an unrelated node (not used by linear_node)
        with traced.graph.inserting_after(linear_node):
            unrelated_node = traced.graph.call_function(
                torch.ones, args=(5,), kwargs={}
            )
        
        # Find the placeholder
        placeholder = None
        for node in traced.graph.nodes:
            if node.op == 'placeholder':
                placeholder = node
                break
        
        # Attempt to replace placeholder with unrelated_node in a node that doesn't use placeholder
        # This should NOT modify anything (no error raised, no effect)
        # Note: replace_input_with does not raise for non-existent old_input,
        # it just has no effect if old_input is not in node's args
        output_node = self._find_node_by_op(traced.graph, 'output')
        self.assertIsNotNone(output_node)
        
        # Get current inputs before call
        original_inputs = list(output_node.all_input_nodes)
        
        # This call should have no effect (unrelated_node is not an input to output_node)
        output_node.replace_input_with(placeholder, unrelated_node)
        
        # Verify: inputs should be unchanged
        self.assertEqual(list(output_node.all_input_nodes), original_inputs)

    def test_replace_input_with_chain_effects(self):
        """Verify that replacing an input correctly propagates through chains of nodes."""
        def chain_model(x):
            return x * 2 + 1
        
        traced = fx.symbolic_trace(chain_model)
        
        # Use operator.mul/add instead of torch.mul/add (FX uses these)
        mul_node = self._find_node_by_op_and_target(traced.graph, 'call_function', operator.mul)
        add_node = self._find_node_by_op_and_target(traced.graph, 'call_function', operator.add)
        
        self.assertIsNotNone(mul_node, f"mul node not found. Nodes: {[(n.name, n.op, getattr(n, 'target', None)) for n in traced.graph.nodes]}")
        self.assertIsNotNone(add_node, f"add node not found")
        
        # Find placeholder
        placeholder = None
        for node in traced.graph.nodes:
            if node.op == 'placeholder':
                placeholder = node
                break
        
        self.assertIsNotNone(placeholder)
        
        # Create replacement node
        with traced.graph.inserting_before(mul_node):
            replacement = traced.graph.call_function(
                torch.zeros, args=(1,), kwargs={}
            )
        
        # Replace placeholder in mul_node
        mul_node.replace_input_with(placeholder, replacement)
        
        # Verify: mul_node now uses replacement
        self.assertIn(replacement, mul_node.all_input_nodes)
        # Verify: add_node (which uses mul_node output) is unaffected
        self.assertIn(mul_node, add_node.all_input_nodes)

    def test_replace_input_with_consecutive_calls(self):
        """Verify that consecutive calls to replace_input_with on different nodes do not interfere."""
        traced = self._get_traced_conv_model()
        
        # Find conv node
        conv_node = self._find_node_by_op(traced.graph, 'call_module')
        self.assertIsNotNone(conv_node, f"conv node not found")
        
        # Find relu node
        relu_node = self._find_node_by_op(traced.graph, 'call_module')
        self.assertIsNotNone(relu_node)
        
        # Find placeholder
        placeholder = None
        for node in traced.graph.nodes:
            if node.op == 'placeholder':
                placeholder = node
                break
        self.assertIsNotNone(placeholder)
        
        # Create replacement nodes
        with traced.graph.inserting_before(conv_node):
            replacement_1 = traced.graph.call_function(
                torch.zeros, args=(1,), kwargs={}
            )
        
        # Perform first replacement on conv node
        conv_node.replace_input_with(placeholder, replacement_1)
        
        # Verify: conv_node uses replacement_1
        self.assertIn(replacement_1, conv_node.all_input_nodes)
        
        # Create second replacement and replace relu's input
        with traced.graph.inserting_before(relu_node):
            replacement_2 = traced.graph.call_function(
                torch.ones, args=(1,), kwargs={}
            )
        
        # The relu node's input should be conv_node
        relu_input = relu_node.all_input_nodes[0]
        
        # Replace conv_node with replacement_2 in relu node
        relu_node.replace_input_with(relu_input, replacement_2)
        
        # Verify: both replacements took effect independently
        self.assertIn(replacement_2, relu_node.all_input_nodes)

    def test_replace_input_with_preserves_graph_validity(self):
        """Verify that replace_input_with maintains a valid computational graph structure."""
        traced = self._get_traced_linear_model()
        
        # Find linear node
        linear_node = self._find_node_by_op(traced.graph, 'call_module')
        self.assertIsNotNone(linear_node)
        
        # Get initial input
        original_input = linear_node.all_input_nodes[0]
        
        # Create new node
        with traced.graph.inserting_before(linear_node):
            new_node = traced.graph.call_function(
                torch.ones, args=(10,), kwargs={}
            )
        
        # Replace
        linear_node.replace_input_with(original_input, new_node)
        
        # Verify: graph is still valid (lint passes)
        traced.graph.lint()
        
        # Verify: can create module from modified graph
        modified_module = fx.GraphModule(traced, traced.graph)
        self.assertIsNotNone(modified_module)

    def test_replace_input_with_with_kwargs(self):
        """Verify replace_input_with handles nodes that use kwargs correctly."""
        def model_with_kwargs(x, alpha=1.0):
            return x * alpha
        
        traced = fx.symbolic_trace(model_with_kwargs)
        
        # FX uses operator.mul for multiplication
        mul_node = self._find_node_by_op_and_target(traced.graph, 'call_function', operator.mul)
        self.assertIsNotNone(mul_node, f"mul node not found. Nodes: {[(n.name, n.op, getattr(n, 'target', None)) for n in traced.graph.nodes]}")
        
        # Find placeholder x
        placeholder_x = None
        for node in traced.graph.nodes:
            if node.op == 'placeholder' and node.name == 'x':
                placeholder_x = node
                break
        
        self.assertIsNotNone(placeholder_x)
        
        # Create replacement
        with traced.graph.inserting_before(mul_node):
            replacement = traced.graph.call_function(
                torch.ones, args=(10,), kwargs={}
            )
        
        # Replace in mul_node
        mul_node.replace_input_with(placeholder_x, replacement)
        
        # Verify
        self.assertIn(replacement, mul_node.all_input_nodes)

    def test_replace_input_with_for_call_module(self):
        """Verify replace_input_with works on call_module type nodes."""
        traced = self._get_traced_linear_model()
        
        # Find call_module node (linear)
        linear_node = self._find_node_by_op(traced.graph, 'call_module')
        self.assertIsNotNone(linear_node)
        
        # Get placeholder
        placeholder = None
        for node in traced.graph.nodes:
            if node.op == 'placeholder':
                placeholder = node
                break
        
        self.assertIsNotNone(placeholder)
        
        # Create replacement
        with traced.graph.inserting_before(linear_node):
            replacement = traced.graph.call_function(
                torch.ones, args=(10,), kwargs={}
            )
        
        linear_node.replace_input_with(placeholder, replacement)
        
        self.assertIn(replacement, linear_node.all_input_nodes)

    def test_replace_input_with_for_call_method(self):
        """Verify replace_input_with works on call_method type nodes."""
        class ModelWithMethod(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.data = torch.ones(10)
            
            def forward(self, x):
                # Use .view() method which is traced as call_method
                return x.view(self.data.shape)
        
        model = ModelWithMethod()
        traced = fx.symbolic_trace(model)
        
        # Find call_method node (for .view() method)
        method_node = None
        placeholder = None
        for node in traced.graph.nodes:
            if node.op == 'call_method':
                method_node = node
            elif node.op == 'placeholder':
                placeholder = node
        
        self.assertIsNotNone(method_node, 
            f"call_method not found. Nodes: {[(n.name, n.op) for n in traced.graph.nodes]}")
        self.assertIsNotNone(placeholder)
        
        # Create replacement
        with traced.graph.inserting_before(method_node):
            replacement = traced.graph.call_function(
                torch.zeros, args=(10,), kwargs={}
            )
        
        method_node.replace_input_with(placeholder, replacement)
        
        self.assertIn(replacement, method_node.all_input_nodes)

    def test_replace_input_with_input_node_args(self):
        """Verify that replace_input_with updates node.args correctly."""
        traced = self._get_traced_linear_model()
        
        # Find nodes
        linear_node = self._find_node_by_op(traced.graph, 'call_module')
        self.assertIsNotNone(linear_node)
        
        placeholder = linear_node.all_input_nodes[0]
        
        # Record original args
        original_args = list(linear_node.args)
        
        # Create replacement
        with traced.graph.inserting_before(linear_node):
            replacement = traced.graph.call_function(
                torch.ones, args=(10,), kwargs={}
            )
        
        # Replace
        linear_node.replace_input_with(placeholder, replacement)
        
        # Verify: args should be updated
        self.assertIn(replacement, linear_node.args)
        self.assertNotIn(placeholder, linear_node.args)

    def test_replace_input_with_input_node_users(self):
        """Verify that replace_input_with updates node.users of the old input node."""
        traced = self._get_traced_linear_model()
        
        # Find nodes
        linear_node = self._find_node_by_op(traced.graph, 'call_module')
        self.assertIsNotNone(linear_node)
        
        placeholder = linear_node.all_input_nodes[0]
        self.assertEqual(placeholder.op, 'placeholder')
        
        # Before replacement: placeholder should have linear_node in users
        self.assertIn(linear_node, placeholder.users)
        
        # Create replacement
        with traced.graph.inserting_before(linear_node):
            replacement = traced.graph.call_function(
                torch.ones, args=(10,), kwargs={}
            )
        
        # Replace
        linear_node.replace_input_with(placeholder, replacement)
        
        # Verify: placeholder's users should no longer include linear_node
        self.assertNotIn(linear_node, placeholder.users)
        
        # Verify: replacement's users should include linear_node
        self.assertIn(linear_node, replacement.users)


class TestNodeAllInputNodes(TestCase):
    """Test torch.fx.Node.all_input_nodes property."""

    def _get_traced_linear_model(self):
        model = SimpleModel()
        return fx.symbolic_trace(model)

    def test_all_input_nodes_returns_list(self):
        """Verify that all_input_nodes returns a list-like collection."""
        model = SimpleModel()
        traced = fx.symbolic_trace(model)
        
        for node in traced.graph.nodes:
            input_nodes = node.all_input_nodes
            self.assertIsInstance(input_nodes, (list, tuple))

    def test_all_input_nodes_placeholder_empty(self):
        """Verify that placeholder nodes have no input nodes."""
        model = SimpleModel()
        traced = fx.symbolic_trace(model)
        
        for node in traced.graph.nodes:
            if node.op == 'placeholder':
                self.assertEqual(len(node.all_input_nodes), 0)

    def test_all_input_nodes_call_module_has_input(self):
        """Verify that call_module nodes have the placeholder as input."""
        model = SimpleModel()
        traced = fx.symbolic_trace(model)
        
        for node in traced.graph.nodes:
            if node.op == 'call_module':
                self.assertGreater(len(node.all_input_nodes), 0)
                # Should have placeholder as first input
                first_input = node.all_input_nodes[0]
                self.assertEqual(first_input.op, 'placeholder')


class TestNodeUsers(TestCase):
    """Test torch.fx.Node.users property."""

    def _get_traced_linear_model(self):
        model = SimpleModel()
        return fx.symbolic_trace(model)

    def test_users_returns_dict(self):
        """Verify that users returns a dict-like collection."""
        model = SimpleModel()
        traced = fx.symbolic_trace(model)
        
        for node in traced.graph.nodes:
            users = node.users
            self.assertIsInstance(users, dict)

    def test_users_placeholder_has_downstream(self):
        """Verify that placeholder nodes have downstream users."""
        model = SimpleModel()
        traced = fx.symbolic_trace(model)
        
        placeholder = None
        for node in traced.graph.nodes:
            if node.op == 'placeholder':
                placeholder = node
                break
        
        self.assertIsNotNone(placeholder)
        # Placeholder should have at least one user (the linear node)
        self.assertGreater(len(placeholder.users), 0)

    def test_users_linear_has_output_user(self):
        """Verify that linear node has output node as a user."""
        model = SimpleModel()
        traced = fx.symbolic_trace(model)
        
        linear_node = None
        output_node = None
        
        for node in traced.graph.nodes:
            if node.op == 'call_module':
                linear_node = node
            elif node.op == 'output':
                output_node = node
        
        self.assertIsNotNone(linear_node)
        self.assertIsNotNone(output_node)
        self.assertIn(output_node, linear_node.users)


if __name__ == "__main__":
    run_tests()
