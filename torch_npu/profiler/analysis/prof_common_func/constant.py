import os
import time


class Constant:
    INVALID_VALUE = -1

    # dir name
    FRAMEWORK_DIR = "FRAMEWORK"
    OUTPUT_DIR = "ASCEND_PROFILER_OUTPUT"

    # file authority
    FILE_AUTHORITY = 0o640
    DIR_AUTHORITY = 0o750
    MAX_FILE_SIZE = 1024 * 1024 * 1024
    MAX_CSV_SIZE = 1024 * 1024 * 1024

    # tlv constant struct
    CONSTANT_BYTES = "constant_bytes"

    # torch op range field name
    PROCESS_ID = "pid"
    START_NS = "start_us"
    END_NS = "end_us"
    START_THREAD_ID = "start_tid"
    END_THREAD_ID = "end_tid"
    SEQUENCE_UNMBER = "Sequence number"
    FORWORD_THREAD_ID = "Fwd thread id"
    IS_ASYNC = "is_async"
    OP_NAME = "op_name"
    INPUT_SHAPES = "Input Dims"
    INPUT_DTYPES = "Input type"
    CALL_STACK = "Call stack"
    MODULE_HIERARCHY = "Module Hierarchy"
    FLOPS = "flops"

    # torch op mark field name
    TIME_NS = "time"
    CATEGORY = "mark_category"
    CORRELATION_ID = "correlation_id"
    THREAD_ID = "tid"
    NAME = "name"

    # torch memory field name
    PTR = "ptr"
    ALLOC_SIZE = "alloc_size"
    TOTAL_ALLOCATED = "total_allocated"
    TOTAL_RESERVED = "total_reserved"
    DEVICE_TYPE = "device_type"
    DEVICE_INDEX = "device_index"
    PTA = "PTA"
    GE = "GE"

    # torch op acl relation field name
    ACL_START_TIME = "acl_start_time"

    # trace constant
    PROCESS_NAME = "process_name"
    PROCESS_LABEL = "process_labels"
    PROCESS_SORT = "process_sort_index"
    THREAD_NAME = "thread_name"
    THREAD_SORT = "thread_sort_index"

    # framework
    PYTORCH = "pytorch"
    MINDSPORE = "mindspore"

    ACL_OP_EXE_NAME = ("AscendCL@aclopCompileAndExecute", "AscendCL@aclopCompileAndExecuteV2")
    NPU_PID = "3_0"


def print_error(file_name: str, msg: str) -> None:
    print_msg = time.strftime("%a %d %b %Y %H:%M:%S", time.localtime()) + f"[ERROR] [{os.getpid()}] {file_name}: " + msg
    print(print_msg)


def print_info(msg: str) -> None:
    print_msg = time.strftime("%a %d %b %Y %H:%M:%S", time.localtime()) + f"[INFO] [{os.getpid()}] profiler.py: " + msg
    print(print_msg)


def print_warn(msg: str) -> None:
    print_msg = time.strftime("%a %d %b %Y %H:%M:%S", time.localtime()) + f"[WARN] [{os.getpid()}] profiler.py: " + msg
    print(print_msg)
