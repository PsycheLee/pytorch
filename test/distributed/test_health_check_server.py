"""
Add validation cases for torch.distributed.elastic.agent.server.health_check_server APIs:
1. PyTorch community tests do not cover HealthCheckServer APIs, so this file is added.
2. This file validates HealthCheckServer, HealthCheckServer.start, HealthCheckServer.stop, and create_healthcheck_server (extendable).
"""

import logging
from unittest.mock import MagicMock

from torch.distributed.elastic.agent.server.health_check_server import (
    HealthCheckServer,
    create_healthcheck_server,
)
from torch_npu.testing.testcase import TestCase, run_tests

LOGGER_NAME = "torch.distributed.elastic.agent.server.health_check_server"


class TestHealthCheckServer(TestCase):
    def test_health_check_server_init(self):
        alive_callback = MagicMock(return_value=123)

        server = HealthCheckServer(alive_callback, 29400, 30)

        self.assertIs(server._alive_callback, alive_callback)
        self.assertEqual(server._port, 29400)
        self.assertEqual(server._timeout, 30)
        alive_callback.assert_not_called()

    def test_create_healthcheck_server(self):
        alive_callback = MagicMock(return_value=123)

        server = create_healthcheck_server(alive_callback, 29401, 45)

        self.assertIsInstance(server, HealthCheckServer)
        self.assertIs(server._alive_callback, alive_callback)
        self.assertEqual(server._port, 29401)
        self.assertEqual(server._timeout, 45)
        alive_callback.assert_not_called()

    def test_health_check_server_start_logs_warning(self):
        server = HealthCheckServer(lambda: 0, 29400, 30)

        with self.assertLogs(LOGGER_NAME, level=logging.WARNING) as captured:
            server.start()

        self.assertEqual(1, len(captured.output))
        self.assertIn("No health check server started", captured.output[0])

    def test_health_check_server_stop_logs_info(self):
        server = HealthCheckServer(lambda: 0, 29400, 30)

        with self.assertLogs(LOGGER_NAME, level=logging.INFO) as captured:
            server.stop()

        self.assertEqual(1, len(captured.output))
        self.assertIn("Stopping noop health check server.", captured.output[0])


if __name__ == "__main__":
    run_tests()
