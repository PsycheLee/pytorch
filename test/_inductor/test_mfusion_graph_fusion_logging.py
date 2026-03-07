import logging
import os
import unittest
from unittest.mock import patch

try:
    import torch_npu._inductor.mfusion.graph_fusion as graph_fusion
    _GRAPH_FUSION_IMPORT_ERROR = None
except Exception as exc:
    graph_fusion = None
    _GRAPH_FUSION_IMPORT_ERROR = exc


@unittest.skipIf(
    graph_fusion is None,
    f"torch_npu._inductor.mfusion.graph_fusion unavailable: {_GRAPH_FUSION_IMPORT_ERROR}",
)
class TestMfusionGraphFusionLogging(unittest.TestCase):
    def test_log_level_defaults_to_warning(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(graph_fusion._MFUSION_LOG_LEVEL_ENV, None)
            self.assertEqual(
                graph_fusion._get_mfusion_graph_fusion_log_level(),
                logging.WARNING,
            )

    def test_log_level_honors_env(self):
        with patch.dict(
            os.environ,
            {graph_fusion._MFUSION_LOG_LEVEL_ENV: "debug"},
            clear=False,
        ):
            self.assertEqual(
                graph_fusion._get_mfusion_graph_fusion_log_level(),
                logging.DEBUG,
            )

    def test_log_level_invalid_env_falls_back_to_warning(self):
        with patch.dict(
            os.environ,
            {graph_fusion._MFUSION_LOG_LEVEL_ENV: "not-a-level"},
            clear=False,
        ):
            self.assertEqual(
                graph_fusion._get_mfusion_graph_fusion_log_level(),
                logging.WARNING,
            )


if __name__ == "__main__":
    unittest.main()
