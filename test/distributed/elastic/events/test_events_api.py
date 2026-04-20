"""
Add validation cases for torch.distributed.elastic.events.record API:

1. PyTorch community lacks direct test cases for torch.distributed.elastic.events.record
   in the standard test suite, so this file is added.

2. This file validates the following API:
   torch.distributed.elastic.events.record (This is a pure Python-level event logging API with no hardware dependency.)
   (extendable)
"""

import time
from unittest.mock import patch, MagicMock

import torch
from torch.distributed.elastic.events import record, get_logging_handler
from torch.distributed.elastic.events.api import Event, EventSource
from torch.testing._internal.common_utils import TestCase, run_tests


class TestEventsRecord(TestCase):
    """Test torch.distributed.elastic.events.record method."""

    DESTINATION_NULL = "null"
    DESTINATION_CONSOLE = "console"
    TEST_EVENT_PREFIX = "test_event_"

    def tearDown(self):
        """Clean up resources after each test case to ensure test isolation."""
        # CRITICAL: Clear the global logger cache to prevent MagicMock handlers
        # from leaking across test cases.
        from torch.distributed.elastic.events import _events_loggers
        _events_loggers.clear()

        if hasattr(get_logging_handler, "cache_clear"):
            get_logging_handler.cache_clear()
        super().tearDown()

    def test_record_null_destination(self):
        """Verify that record does not raise an exception when using the default null destination."""
        event = Event(
            name=f"{self.TEST_EVENT_PREFIX}null",
            source=EventSource.WORKER,
            metadata={"key": "value"}
        )
        # Default destination='null', should not raise an exception
        record(event)

    def test_record_console_destination(self):
        """Verify that record does not raise an exception when using the console destination."""
        event = Event(
            name=f"{self.TEST_EVENT_PREFIX}console",
            source=EventSource.AGENT,
            metadata={"stage": "init"}
        )
        record(event, destination=self.DESTINATION_CONSOLE)

    def test_record_with_timestamp(self):
        """Verify that record can correctly log an event with a custom or auto-generated timestamp."""
        # Test custom valid timestamp
        ts = int(time.time() * 1000)
        event = Event(
            name=f"{self.TEST_EVENT_PREFIX}timestamp_custom",
            source=EventSource.WORKER,
            timestamp=ts,
            metadata={"ts": ts}
        )
        record(event, destination=self.DESTINATION_NULL)
        self.assertEqual(event.timestamp, ts)
        self.assertIsInstance(event.timestamp, int)
        self.assertGreaterEqual(event.timestamp, 0)

        # Test auto-generated timestamp (if API fills it by default)
        event_no_ts = Event(
            name=f"{self.TEST_EVENT_PREFIX}timestamp_auto",
            source=EventSource.WORKER
        )
        record(event_no_ts)
        self.assertIsNotNone(event_no_ts.timestamp)
        self.assertIsInstance(event_no_ts.timestamp, int)
        self.assertGreaterEqual(event_no_ts.timestamp, 0)

    def test_record_with_various_metadata_types(self):
        """Verify that record supports multiple metadata value types (str/int/float/bool/None/nested)."""
        event = Event(
            name=f"{self.TEST_EVENT_PREFIX}metadata_types",
            source=EventSource.AGENT,
            metadata={
                "str_val": "hello",
                "int_val": 42,
                "float_val": 3.14,
                "bool_val": True,
                "none_val": None,
                "list_val": [1, 2, 3],
                "nested_dict": {"sub_key": "sub_val"}
            }
        )
        record(event)

    def test_record_multiple_events(self):
        """Verify that consecutive calls to record do not interfere with each other."""
        event1 = Event(
            name=f"{self.TEST_EVENT_PREFIX}multiple_1",
            source=EventSource.WORKER,
            metadata={"seq": 1}
        )
        event2 = Event(
            name=f"{self.TEST_EVENT_PREFIX}multiple_2",
            source=EventSource.WORKER,
            metadata={"seq": 2}
        )

        record(event1)
        record(event2)

        self.assertIn("seq", event1.metadata)
        self.assertEqual(event1.metadata["seq"], 1)
        self.assertIn("seq", event2.metadata)
        self.assertEqual(event2.metadata["seq"], 2)

    @patch("torch.distributed.elastic.events._get_or_create_logger")
    def test_record_calls_get_or_create_logger(self, mock_get_logger):
        """
        Verify that record internally calls _get_or_create_logger to obtain the logger,
        and then calls .info() on that logger with the serialized event.
        """
        mock_logger = MagicMock()
        mock_get_logger.return_value = mock_logger

        event = Event(
            name=f"{self.TEST_EVENT_PREFIX}mock",
            source=EventSource.WORKER
        )
        record(event, destination=self.DESTINATION_CONSOLE)

        mock_get_logger.assert_called_once_with(self.DESTINATION_CONSOLE)
        mock_logger.info.assert_called_once_with(event.serialize())

    def test_record_event_name_empty(self):
        """Verify that record does not raise an exception when the event name is an empty string."""
        event = Event(name="", source=EventSource.WORKER)
        # record itself does not validate the name content, it only forwards the event
        record(event)

    def test_record_all_event_sources(self):
        """Verify record compatibility with all EventSource enum values."""
        for source in EventSource:
            with self.subTest(source=source):
                event = Event(
                    name=f"{self.TEST_EVENT_PREFIX}source_{source.name.lower()}",
                    source=source,
                    metadata={"source_type": source.name}
                )
                record(event)
                self.assertEqual(event.source, source)
                self.assertIn("source_type", event.metadata)
                self.assertEqual(event.metadata["source_type"], source.name)


if __name__ == "__main__":
    run_tests()