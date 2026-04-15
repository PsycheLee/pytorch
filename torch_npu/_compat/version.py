import torch


def _parse(version_str: str) -> tuple:
    parts = version_str.split("+")[0].split(".")
    return (int(parts[0]), int(parts[1]))


CURRENT_VERSION: tuple = _parse(torch.__version__)

# 退出旧版本时在此处提升，运行 tools/check_compat.py 找出所有过期的 COMPAT 块。
MIN_SUPPORTED_VERSION: tuple = (2, 10)
