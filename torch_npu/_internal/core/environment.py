import os


def is_sanitizer_enabled() -> bool:
    return "TORCH_NPU_SANITIZER" in os.environ


def get_transfer_to_npu_mode() -> str:
    return os.getenv("TORCH_TRANSFER_TO_NPU", "0")


def set_interactive_task_queue_default():
    os.environ["TASK_QUEUE_ENABLE"] = "0"
