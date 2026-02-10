"""
NPU OpInfo extra dtype configuration.
"""

from __future__ import annotations

from typing import Any, Dict

# Schema (kept compatible with previous JSON layout):
# {
#   "<op_name>": {
#     "forward": {
#       "extra": ["int32", "int64", ...]   # names of torch dtypes
#     }
#   }
# }
NPU_OPINFO_DTYPES: Dict[str, Dict[str, Dict[str, Any]]] = {
    "__rmod__": {
        "forward": {
            "extra": [
                "int32",
                "int64",
            ]
        }
    }
}

