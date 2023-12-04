import unittest
import os
import json

import torch

import torch_npu
from torch_npu.profiler.profiler_path_creator import ProfPathCreator
from torch_npu.utils.path_manager import PathManager
from torch_npu.testing.testcase import TestCase, run_tests


class TestActionController(TestCase):

    def setUp(self):
        pass

    def tearDown(self):
        pass

    def test_transit_action(self):
        pass


if __name__ == "__main__":
    run_tests()