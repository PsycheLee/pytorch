"""
Add validation cases for torch.hub APIs on NPU:
1. test/test_hub.py from PyTorch community lacks sufficient API validations for torch.hub.help and torch.hub._get_torch_home, so this file is added.
2. This file validates torch.hub.help, torch.hub._get_torch_home (extendable).
"""

import os
import tempfile
import unittest
import torch
import torch.hub as hub
from torch.testing._internal.common_utils import TestCase, run_tests, IS_SANDCASTLE


class TestHubHelp(TestCase):
    """Test torch.hub.help API"""

    def test_help_function_callable(self):
        """Verify help function exists and is callable."""
        self.assertTrue(hasattr(hub, "help"))
        self.assertTrue(callable(hub.help))

    @unittest.skipIf(IS_SANDCASTLE, "Sandcastle cannot ping external")
    def test_help_returns_none_without_docstring(self):
        """Verify help returns None when entrypoint has no docstring."""
        # NVIDIA/DeepLearningExamples repo's nvidia_convnets_processing_utils has no docstring
        docstring = hub.help(
            "NVIDIA/DeepLearningExamples",
            "nvidia_convnets_processing_utils",
            force_reload=False,
            skip_validation=True,
            trust_repo=True,
        )
        self.assertIsNone(docstring)

    @unittest.skipIf(IS_SANDCASTLE, "Sandcastle cannot ping external")
    def test_help_returns_docstring_with_content(self):
        """Verify help returns valid docstring when entrypoint has docstring."""
        # NVIDIA/DeepLearningExamples repo's nvidia_efficientnet has docstring
        docstring = hub.help(
            "NVIDIA/DeepLearningExamples",
            "nvidia_efficientnet",
            force_reload=False,
            skip_validation=True,
            trust_repo=True,
        )
        # Verify docstring is a non-empty string
        self.assertIsInstance(docstring, str)
        self.assertTrue(len(docstring) > 0)
        # Verify docstring contains expected keywords
        self.assertIn("EfficientNet", docstring)


class TestHubGetTorchHome(TestCase):
    """Test torch.hub._get_torch_home API"""

    def test_get_torch_home_returns_path(self):
        """Verify _get_torch_home returns a valid path string."""
        torch_home = hub._get_torch_home()
        # Verify return type is string
        self.assertIsInstance(torch_home, str)
        # Verify path is not empty
        self.assertTrue(len(torch_home) > 0)

    def test_get_torch_home_with_env_variable(self):
        """Verify _get_torch_home respects TORCH_HOME environment variable."""
        original_torch_home = os.environ.get("TORCH_HOME")

        with tempfile.TemporaryDirectory() as tmpdir:
            os.environ["TORCH_HOME"] = tmpdir
            torch_home = hub._get_torch_home()
            # Verify path matches the environment variable
            self.assertEqual(torch_home, tmpdir)

        # Restore original environment
        if original_torch_home is not None:
            os.environ["TORCH_HOME"] = original_torch_home
        else:
            os.environ.pop("TORCH_HOME", None)


if __name__ == "__main__":
    run_tests()