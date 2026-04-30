"""
测试 torch.fx.Node.replace_all_uses_with 方法
replace_all_uses_with 替换所有使用当前节点的地方
"""

import torch
from torch import fx
from torch.testing._internal.common_utils import TestCase, run_tests
import torch_npu


class TestFxNodeReplaceAllUsesWith(TestCase):
    """测试 Node.replace_all_uses_with 方法功能"""

    def test_replace_all_uses_with(self):
        """测试替换所有使用该节点的引用"""
        graph = fx.Graph()

        original = graph.placeholder("original", torch.Tensor)
        replacement = graph.placeholder("replacement", torch.Tensor)
        call_node = graph.call_function(torch.neg, (original,))
        graph.output(call_node)

        self.assertIn(call_node, original.users)

        replaced_nodes = original.replace_all_uses_with(replacement)

        self.assertNotIn(call_node, original.users)

    def test_replace_with_propagate_meta(self):
        """测试带meta传播的替换"""
        graph = fx.Graph()

        original = graph.placeholder("original", torch.Tensor)
        replacement = graph.placeholder("replacement", torch.Tensor)
        call_node = graph.call_function(torch.neg, (original,))
        graph.output(call_node)

        original.meta["test_key"] = "test_value"

        original.replace_all_uses_with(replacement, propagate_meta=True)

        self.assertEqual(replacement.meta["test_key"], "test_value")

    def test_replace_with_delete_user_cb(self):
        """测试带删除回调的替换"""
        graph = fx.Graph()

        original = graph.placeholder("original", torch.Tensor)
        replacement = graph.placeholder("replacement", torch.Tensor)
        call_node = graph.call_function(torch.neg, (original,))
        graph.output(call_node)

        def keep_all_users(user):
            return False

        replaced_nodes = original.replace_all_uses_with(
            replacement, delete_user_cb=keep_all_users
        )

        self.assertEqual(len(replaced_nodes), 0)


if __name__ == '__main__':
    run_tests()