# -*- coding: UTF-8 -*-
"""
测试耗时数据库管理模块（方案A/B 公共基础）

负责读取、更新和持久化各测试文件的历史执行耗时，
为 Bin-Packing 负载均衡算法提供耗时估算数据。

数据格式（master 主数据库 / 会话文件）：
{
    "test/npu/test_xxx.py": {
        "mean":      120.5,   # 指数加权平均耗时（秒）
        "runs":      10,      # 历史运行次数
        "timed_out": false    # 上次运行是否因超时截断
    },
    ...
}

持久化方案（OBS 对象存储）：
  ┌──────────────────────────────────────────────────────────────┐
  │  OBS bucket（由 PTA_TIMING_OBS_MASTER / SESSION_DIR 配置）   │
  │                                                              │
  │  ci-timing/master.json          ← 主数据库（合并后的历史）   │
  │  ci-timing/sessions/            ← 各容器会话目录             │
  │    session_<timestamp>_<rank>.json                           │
  └──────────────────────────────────────────────────────────────┘

工作流：
  每次 CI 容器运行：
    1. load()         → 从 OBS 下载 master.json 到本地，加载为历史 DB
    2. record()       → 记录实测耗时到内存 session 缓存
    3. flush_session() → 写本地 session 文件 + 推送到 OBS sessions/目录

  周期性合并（由 CI 管理员或 post-all 步骤触发）：
    python ci/update_timing.py  → 下载所有 session 文件，EMA 合并，更新 master.json

相关环境变量：
  PTA_TIMING_OBS_MASTER     OBS 主数据库路径，如 obs://bucket/ci-timing/master.json
  PTA_TIMING_OBS_SESSION_DIR OBS 会话目录路径，如 obs://bucket/ci-timing/sessions/
  PTA_TIMING_OBS_CMD        OBS 命令工具，默认 obsutil
  PTA_TIMING_OBS_TIMEOUT    OBS 命令超时秒数，默认 60
"""

import json
import logging
import os
import subprocess
import time
from pathlib import Path
from typing import Dict, Optional

logger = logging.getLogger(__name__)

# ────────────────── 常量 ──────────────────────────────────────────

# 本地主数据库文件名（从 OBS 下载后存放于 ci/ 目录，不提交 git）
_TIMING_DB_FILENAME = "test_timing.json"

# 本次运行的会话原始数据文件（唯一命名，推送到 OBS 后保留本地副本）
_SESSION_FILENAME_TPL = "test_timing_session_{ts}_{rank}.json"

# 无历史数据时的全局默认耗时估算（秒）
_DEFAULT_TIMING_FALLBACK = 120.0

# EMA 衰减因子：新数据权重 30%，历史权重 70%
_EMA_ALPHA = 0.3

# OBS 相关环境变量
_ENV_OBS_MASTER = "PTA_TIMING_OBS_MASTER"       # 主数据库 OBS 路径
_ENV_OBS_SESSION_DIR = "PTA_TIMING_OBS_SESSION_DIR"  # 会话文件 OBS 目录
_ENV_OBS_CMD = "PTA_TIMING_OBS_CMD"              # OBS 命令工具
_ENV_OBS_TIMEOUT = "PTA_TIMING_OBS_TIMEOUT"      # OBS 命令超时（秒）


def _get_obs_config():
    """读取 OBS 相关环境变量，返回 (master_path, session_dir, cmd, timeout)。"""
    master = os.getenv(_ENV_OBS_MASTER, "").strip()
    session_dir = os.getenv(_ENV_OBS_SESSION_DIR, "").strip()
    cmd = os.getenv(_ENV_OBS_CMD, "obsutil").strip()
    try:
        timeout = int(os.getenv(_ENV_OBS_TIMEOUT, "60"))
    except ValueError:
        timeout = 60
    return master, session_dir, cmd, timeout


# ────────────────── OBS 操作工具 ─────────────────────────────────

def obs_download(obs_path: str, local_path: Path, obs_cmd: str, timeout: int) -> bool:
    """
    从 OBS 下载单个文件到本地。

    Args:
        obs_path:   OBS 文件路径（如 obs://bucket/ci/master.json）
        local_path: 本地目标路径
        obs_cmd:    OBS 命令工具（如 obsutil）
        timeout:    命令超时秒数

    Returns:
        True 表示下载成功，False 表示失败（已记录日志）
    """
    local_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [obs_cmd, "cp", obs_path, str(local_path)]
    try:
        result = subprocess.run(
            cmd, timeout=timeout,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        if result.returncode != 0:
            logger.warning(
                "OBS 下载失败（返回码 %d）: %s → %s\n%s",
                result.returncode, obs_path, local_path,
                result.stderr.decode('utf-8', errors='ignore')
            )
            return False
        logger.info("OBS 下载成功: %s → %s", obs_path, local_path)
        return True
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError) as exc:
        logger.warning("OBS 下载异常（%s）: %s → %s", exc, obs_path, local_path)
        return False


def obs_upload(local_path: Path, obs_path: str, obs_cmd: str, timeout: int) -> bool:
    """
    将本地文件上传到 OBS。

    Args:
        local_path: 本地文件路径
        obs_path:   OBS 目标路径（如 obs://bucket/ci/sessions/session_xxx.json）
        obs_cmd:    OBS 命令工具
        timeout:    命令超时秒数

    Returns:
        True 表示上传成功，False 表示失败（已记录日志）
    """
    if not local_path.exists():
        logger.warning("OBS 上传失败：本地文件不存在 %s", local_path)
        return False
    cmd = [obs_cmd, "cp", str(local_path), obs_path]
    try:
        result = subprocess.run(
            cmd, timeout=timeout,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        if result.returncode != 0:
            logger.warning(
                "OBS 上传失败（返回码 %d）: %s → %s\n%s",
                result.returncode, local_path, obs_path,
                result.stderr.decode('utf-8', errors='ignore')
            )
            return False
        logger.info("OBS 上传成功: %s → %s", local_path, obs_path)
        return True
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError) as exc:
        logger.warning("OBS 上传异常（%s）: %s → %s", exc, local_path, obs_path)
        return False


# ────────────────── 核心类 ────────────────────────────────────────

class TimingManager:
    """
    测试耗时数据库管理器。

    职责：
    1. 加载历史耗时数据（从 OBS 下载 master.json，供 Bin-Packing 使用）
    2. 记录本次 CI 运行的实测耗时（含超时标记）
    3. 将本次会话数据写盘并推送到 OBS sessions/ 目录

    多容器并发设计：
    - 每个容器写唯一命名的会话文件（session_<ts>_<rank>.json），避免写竞争
    - 主数据库的更新由 update_timing.py 集中合并，不在容器内竞争写 master.json

    设计原则：
    - 所有 OBS/IO 失败均静默降级，不中断 CI 主流程
    - 超时文件以 EXEC_TIMEOUT 作为耗时上界记入数据库（合理的悲观估算）
    """

    def __init__(self, ci_dir: Path, rank: int = 0):
        """
        Args:
            ci_dir: CI 目录路径（用于存放本地临时文件）
            rank:   当前容器编号（用于生成唯一会话文件名）
        """
        self._ci_dir = ci_dir
        self._rank = rank
        self._db_path = ci_dir / _TIMING_DB_FILENAME
        # 唯一会话文件名：时间戳 + rank，保证多容器不冲突
        session_name = _SESSION_FILENAME_TPL.format(
            ts=int(time.time()), rank=rank
        )
        self._session_path = ci_dir / session_name
        # 历史耗时数据：key → {"mean": float, "runs": int, "timed_out": bool}
        self._db: Dict[str, dict] = {}
        # 本次运行实测数据：key → {"elapsed": float, "timed_out": bool, "timestamp": float}
        self._session: Dict[str, dict] = {}
        self._loaded = False

    # ──────────────────────────── 加载 ────────────────────────────

    def load(self) -> None:
        """
        加载历史耗时数据库。

        优先从 OBS 下载最新 master.json；OBS 未配置或下载失败时，
        退回读取 ci/ 目录下的本地文件；本地也不存在时静默使用空数据库。
        后续 get_estimated_time() 在无历史数据时返回默认值，不影响 CI 执行。
        """
        if self._loaded:
            return
        self._loaded = True

        obs_master, _, obs_cmd, obs_timeout = _get_obs_config()
        if obs_master:
            # 尝试从 OBS 下载最新主数据库（覆盖本地文件）
            obs_download(obs_master, self._db_path, obs_cmd, obs_timeout)

        self._load_local()

    def _load_local(self) -> None:
        """从本地文件加载耗时数据库。"""
        if not self._db_path.exists():
            logger.info("耗时数据库不存在，将使用默认估算值: %s", self._db_path)
            return
        try:
            with open(self._db_path, 'r', encoding='utf-8') as f:
                raw = json.load(f)
            if not isinstance(raw, dict):
                logger.warning("耗时数据库格式异常（非 dict），将重置: %s", self._db_path)
                return
            # 过滤格式不正确的条目，避免后续计算出错
            self._db = {
                k: v for k, v in raw.items()
                if isinstance(k, str) and isinstance(v, dict) and v.get("mean", 0) > 0
            }
            logger.info("已加载耗时数据库，共 %d 条有效记录", len(self._db))
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("加载耗时数据库失败（%s），将使用默认估算值", exc)

    # ────────────────────────── 耗时查询 ──────────────────────────

    def get_estimated_time(self, test_file: str) -> float:
        """
        获取测试文件的预估执行时间（秒）。

        查找优先级（从高到低）：
        1. 历史数据库中记录的 EMA 耗时
        2. 同目录其他文件的历史平均耗时（目录级 fallback）
        3. 全局默认值 _DEFAULT_TIMING_FALLBACK

        Args:
            test_file: 测试文件路径（绝对路径或相对路径均可）

        Returns:
            预估执行时间（秒），最小为 1.0
        """
        self.load()
        key = self._normalize_key(test_file)

        # 1. 数据库中有该文件的历史记录
        entry = self._db.get(key)
        if entry and isinstance(entry, dict):
            mean = entry.get("mean", 0)
            if mean > 0:
                return float(mean)

        # 2. 同目录其他文件的平均耗时
        dir_avg = self._get_dir_average(key)
        if dir_avg is not None:
            return dir_avg

        # 3. 全局默认值
        return _DEFAULT_TIMING_FALLBACK

    def _get_dir_average(self, key: str) -> Optional[float]:
        """返回同目录下其他已知文件的历史平均耗时；目录无数据时返回 None。"""
        target_dir = str(Path(key).parent)
        times = []
        for db_key, entry in self._db.items():
            if not isinstance(entry, dict):
                continue
            mean = entry.get("mean", 0)
            if mean <= 0:
                continue
            if str(Path(db_key).parent) == target_dir:
                times.append(float(mean))
        return sum(times) / len(times) if times else None

    # ──────────────────────────── 记录 ────────────────────────────

    def record(self, test_file: str, elapsed: float, timed_out: bool = False) -> None:
        """
        记录单次测试文件（或文件内某个类）的实测耗时（写入会话缓存，不立即写盘）。

        多次对同一文件调用 record() 时（方案B 类级调度场景），耗时会累加：
        文件总耗时 = 各类耗时之和，超时标记取任意类超时的 OR 值。
        这确保类级调度和文件级调度产生的耗时数据可以在同一个数据库 key 下合理合并。

        超时处理策略：
        - 超时时 elapsed 应传入实际等待上界（即 EXEC_TIMEOUT）
        - timed_out=True 标记该数据为截断值，后续分析可识别
        - 超时耗时作为悲观上界参与 EMA，驱使 Bin-Packing 对慢文件分配更多余量

        Args:
            test_file: 测试文件路径（不含 ::ClassName 后缀）
            elapsed:   实测执行时间（秒）；超时时传入 EXEC_TIMEOUT
            timed_out: 是否因超时终止
        """
        key = self._normalize_key(test_file)
        # 保证记录值为正数，避免异常耗时数据污染数据库
        recorded_time = max(1.0, float(elapsed))

        existing = self._session.get(key)
        if existing is not None:
            # 累加同文件多个类的耗时（方案B 类级调度），超时取 OR
            self._session[key] = {
                "elapsed": existing["elapsed"] + recorded_time,
                "timed_out": existing["timed_out"] or timed_out,
                "timestamp": time.time(),
            }
        else:
            self._session[key] = {
                "elapsed": recorded_time,
                "timed_out": timed_out,
                "timestamp": time.time(),
            }

    def flush_session(self) -> None:
        """
        将本次会话的实测耗时写盘，并推送到 OBS sessions/ 目录。

        写盘策略：
        - 写本地唯一会话文件（test_timing_session_<ts>_<rank>.json）
        - 若 PTA_TIMING_OBS_SESSION_DIR 已配置，将会话文件推送到 OBS

        注意：本方法不更新主数据库（master.json）。主数据库的 EMA 合并由
        ci/update_timing.py 统一完成，从而避免多容器并发写竞争。

        所有失败仅记录日志，不影响 CI 返回码。
        """
        if not self._session:
            return

        # 写本地会话文件
        self._safe_write(self._session_path, self._session)
        logger.info(
            "会话耗时已写入本地: %s（共 %d 条记录）",
            self._session_path, len(self._session)
        )

        # 推送到 OBS（若已配置）
        _, obs_session_dir, obs_cmd, obs_timeout = _get_obs_config()
        if obs_session_dir:
            # 确保 session 目录路径以 / 结尾
            session_dir = obs_session_dir.rstrip("/") + "/"
            obs_path = session_dir + self._session_path.name
            obs_upload(self._session_path, obs_path, obs_cmd, obs_timeout)

    # ──────────────────────────── 工具 ────────────────────────────

    @staticmethod
    def _normalize_key(test_file: str) -> str:
        """
        将测试文件路径规范化为统一的相对路径字符串（数据库 key）。

        规则：提取 "test/" 或 "third_party/" 之后的部分，路径分隔符统一为 "/"。
        保证在 Linux/Windows 容器间切换时 key 保持一致。

        示例：
          /home/pytorch/test/npu/test_add.py     → test/npu/test_add.py
          C:\\pytorch\\test\\npu\\test_add.py    → test/npu/test_add.py
          test/npu/test_add.py::TestAdd          → test/npu/test_add.py
        """
        # 去除类级后缀（形如 "file.py::ClassName"）
        raw = test_file.split("::")[0] if "::" in test_file else test_file
        p = Path(raw)
        parts = list(p.parts)

        for anchor in ("test", "third_party"):
            if anchor in parts:
                idx = parts.index(anchor)
                return "/".join(parts[idx:])

        # fallback：仅保留文件名，保证 key 非空且有意义
        return p.name

    @staticmethod
    def _safe_write(path: Path, data: dict) -> None:
        """
        原子写入 JSON 文件。

        先写 .tmp 临时文件，写完后用 os.replace() 原子替换目标文件，
        避免写入过程中断导致数据损坏。失败时仅记录日志，不抛异常。
        """
        tmp_path = path.with_suffix(".tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(tmp_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False, sort_keys=True)
            os.replace(str(tmp_path), str(path))
        except OSError as exc:
            logger.warning("写入耗时数据失败（%s）: %s", path, exc)
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass


# ────────────────── 合并工具（update_timing.py 使用）────────────

def merge_sessions_into_master(
    session_files,
    master_path: Path,
    alpha: float = _EMA_ALPHA
) -> dict:
    """
    将多个会话文件的实测耗时 EMA 合并入主数据库。

    Args:
        session_files: 会话文件路径列表（Iterable[Path]）
        master_path:   主数据库本地路径（若存在则读取为初始值）
        alpha:         EMA 衰减因子

    Returns:
        合并后的主数据库 dict
    """
    # 加载已有主数据库
    db = {}
    if master_path.exists():
        try:
            with open(master_path, 'r', encoding='utf-8') as f:
                raw = json.load(f)
            if isinstance(raw, dict):
                db = {
                    k: v for k, v in raw.items()
                    if isinstance(k, str) and isinstance(v, dict) and v.get("mean", 0) > 0
                }
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("读取主数据库失败（%s），将从空库开始合并", exc)

    # 转为列表，避免 generator 遍历后无法统计数量
    session_files = list(session_files)
    merged_count = 0
    for sf in session_files:
        try:
            with open(sf, 'r', encoding='utf-8') as f:
                session = json.load(f)
            if not isinstance(session, dict):
                continue
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("读取会话文件失败（%s）: %s", sf, exc)
            continue

        for key, entry in session.items():
            if not isinstance(entry, dict):
                continue
            elapsed = entry.get("elapsed", 0)
            timed_out = entry.get("timed_out", False)
            if elapsed <= 0:
                continue

            existing = db.get(key)
            if existing and isinstance(existing, dict) and existing.get("mean", 0) > 0:
                old_mean = float(existing["mean"])
                old_runs = int(existing.get("runs", 1))
                new_mean = alpha * elapsed + (1 - alpha) * old_mean
                db[key] = {
                    "mean": round(new_mean, 2),
                    "runs": old_runs + 1,
                    "timed_out": timed_out,
                }
            else:
                db[key] = {
                    "mean": round(float(elapsed), 2),
                    "runs": 1,
                    "timed_out": timed_out,
                }
            merged_count += 1

    logger.info("合并完成：处理 %d 个会话文件，更新 %d 条记录，数据库共 %d 条",
                len(session_files), merged_count, len(db))
    return db
