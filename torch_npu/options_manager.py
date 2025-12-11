import os
import logging
from typing import Optional, Dict, Set

_logger_env = logging.getLogger("torch_npu.env")

# ===== 1) 静态：Python侧环境变量列表 =====
_KNOWN_ENV_KEYS: Set[str] = {
    "ASCEND_RT_VISIBLE_DEVICES",
    "RANK",
    "LOCAL_RANK",
    "GROUP_RANK",
    "WORLD_SIZE",
    "LOCAL_WORLD_SIZE",
    "MASTER_ADDR",
    "MASTER_PORT",
    "HCCL_DETERMINISTIC",
}

# 动态访问过的 env 也会被加入这里
_registered_keys: Set[str] = set(_KNOWN_ENV_KEYS)

_env_dumped: bool = False
_initial_env_snapshot: Dict[str, str] = {}


def _register_key(name: str) -> None:
    if not name:
        return
    _registered_keys.add(name)


# ===== 2) 统一的 env 读取入口 =====
def _get_raw(name: str) -> Optional[str]:
    _register_key(name)
    return os.environ.get(name)


def get_str(name: str, default: Optional[str] = None) -> Optional[str]:
    val = _get_raw(name)
    if val is None or val == "":
        return default
    return val


def get_int(name: str, default: int = 0) -> int:
    val = _get_raw(name)
    if val is None or val == "":
        return default
    try:
        return int(val, 10)
    except ValueError:
        return default


def get_bool(name: str, default: bool = False) -> bool:
    val = _get_raw(name)
    if val is None:
        return default
    v = val.strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    return default


# ===== 3) 初始化时打印一次 Python 侧 env 快照（lazy init 时调用） =====
def _capture_initial_snapshot() -> None:
    _initial_env_snapshot.clear()
    for key in sorted(_registered_keys):
        val = os.environ.get(key)
        if val:
            _initial_env_snapshot[key] = val


def dump_env_once() -> None:
    """
    在 lazy init 时打印一次 Python 侧 NPU 相关 env。
    是否真正输出由 TORCH_NPU_LOGS=env 决定。
    """
    global _env_dumped
    if _env_dumped:
        return

    if not _logger_env.isEnabledFor(logging.INFO):
        _env_dumped = True
        return

    _capture_initial_snapshot()
    if not _initial_env_snapshot:
        _env_dumped = True
        return

    _logger_env.info("=== Python-side NPU/Dist Env (initial snapshot) ===")
    for k, v in _initial_env_snapshot.items():
        _logger_env.info("%s=%s", k, v)
    _logger_env.info("=== End of Python-side NPU/Dist Env ===")

    _env_dumped = True


# ===== 4) python 环境变量封装 =====
def get_rank(default: int = -1) -> int:
    return get_int("RANK", default)


def get_local_world_size(default: int = -1) -> int:
    return get_int("LOCAL_WORLD_SIZE", default)


def get_world_size(default: int = -1) -> int:
    return get_int("WORLD_SIZE", default)


def get_visible_devices_default(default: None) -> str:
    return get_str("ASCEND_RT_VISIBLE_DEVICES", default)
