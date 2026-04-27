from __future__ import annotations

from typing import TextIO


def get_cmake_cache_variables_from_file(cache_file: TextIO) -> dict[str, str | bool]:
    result: dict[str, str | bool] = {}
    for line in cache_file:
        line = line.strip()
        if not line or line.startswith(("#", "//")) or "=" not in line:
            continue
        key_type, value = line.split("=", 1)
        key = key_type.split(":", 1)[0]
        if value in {"ON", "TRUE"}:
            result[key] = True
        elif value in {"OFF", "FALSE"}:
            result[key] = False
        else:
            result[key] = value
    return result
