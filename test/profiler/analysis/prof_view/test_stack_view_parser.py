import unittest
from torch_npu.profiler.analysis.prof_view._stack_view_parser import StackViewPasrser


def run_test():
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    suite.addTests(loader.loadTestsFromTestCase(TestStackViewParser))

    runner = unittest.TextTestRunner(verbosity=2)
    runner.run(suite)


class TestStackViewParser(unittest.TestCase):
    def test_stack_view_parser_init(self):
        param_dict = {"metric": "cpu_time"}
        parser = StackViewPasrser("test_parser", param_dict)
        self.assertEqual(parser._metric, "cpu_time")
        self.assertEqual(parser._torch_op_node, [])
        self.assertEqual(parser._torch_op_data, [])
        self.assertEqual(parser._dequeue_data, [])
        self.assertIsNone(parser._root_node)
        self.assertEqual(parser._kernel_dict, [])


if __name__ == '__main__':
    run_test()
