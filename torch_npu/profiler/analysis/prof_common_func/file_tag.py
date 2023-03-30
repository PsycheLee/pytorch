from enum import Enum


class FileTag(Enum):
    #pytorch file tag
    TORCH_OP = 1
    OP_MARK = 2
    MEMORY = 3

    #cann file tag
    MSPROF_TIMELINE = 101
    OP_SUMMARY = 102
    OP_STATISTIC = 103

