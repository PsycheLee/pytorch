# -*- coding: UTF-8 -*-
"""
测试耗时数据库合并脚本

将各 CI 容器上传到 OBS 的会话文件（session_*.json）下载到本地，
EMA 合并入主数据库（master.json），并将合并结果推送回 OBS。

由 CI 管理员定期执行，或在所有容器执行完毕后由 CI 汇总步骤触发。
每次合并后已处理的会话文件会被归档到 OBS sessions/archived/ 目录，
避免重复计入下次合并。

用法：
  # 仅合并本地会话文件（用于调试或离线测试）
  python ci/update_timing.py --sessions-dir /tmp/sessions/ --output ci/test_timing.json

  # 完整 OBS 工作流（需配置环境变量）
  export PTA_TIMING_OBS_MASTER=obs://bucket/ci-timing/master.json
  export PTA_TIMING_OBS_SESSION_DIR=obs://bucket/ci-timing/sessions/
  python ci/update_timing.py

相关环境变量：
  PTA_TIMING_OBS_MASTER        OBS 主数据库路径
  PTA_TIMING_OBS_SESSION_DIR   OBS 会话文件目录
  PTA_TIMING_OBS_CMD           OBS 命令工具（默认 obsutil）
  PTA_TIMING_OBS_TIMEOUT       OBS 命令超时秒数（默认 60）
"""

import argparse
import json
import logging
import os
import subprocess
import sys
import tempfile
from pathlib import Path

# 将 ci/ 目录添加到 path，使 access_control 包可导入
_CI_DIR = Path(__file__).absolute().parent
sys.path.insert(0, str(_CI_DIR.parent))

from access_control.timing_manager import (
    merge_sessions_into_master,
    obs_download, obs_upload,
    _get_obs_config, _TIMING_DB_FILENAME,
    TimingManager
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s'
)
logger = logging.getLogger(__name__)


def list_obs_files(obs_dir: str, obs_cmd: str, timeout: int):
    """
    列出 OBS 目录下的所有文件名（不含子目录）。

    Args:
        obs_dir: OBS 目录路径（如 obs://bucket/ci-timing/sessions/）
        obs_cmd: OBS 命令工具
        timeout: 命令超时秒数

    Returns:
        OBS 完整路径列表；失败时返回空列表
    """
    # obsutil ls <dir> -short 输出每行一个路径
    cmd = [obs_cmd, "ls", obs_dir.rstrip("/") + "/", "-short"]
    try:
        result = subprocess.run(
            cmd, timeout=timeout,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        if result.returncode != 0:
            logger.warning(
                "OBS 列目录失败（返回码 %d）: %s\n%s",
                result.returncode, obs_dir,
                result.stderr.decode('utf-8', errors='ignore')
            )
            return []
        lines = result.stdout.decode('utf-8', errors='ignore').splitlines()
        # 过滤出 session_*.json 文件（排除归档目录 archived/）
        files = [
            line.strip() for line in lines
            if line.strip().endswith('.json')
            and 'session_' in line
            and 'archived' not in line
        ]
        logger.info("OBS 目录 %s 下发现 %d 个会话文件", obs_dir, len(files))
        return files
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError) as exc:
        logger.warning("OBS 列目录异常（%s）: %s", exc, obs_dir)
        return []


def archive_obs_session(obs_path: str, obs_dir: str, obs_cmd: str, timeout: int) -> None:
    """将已处理的 OBS 会话文件移动到 archived/ 子目录。"""
    file_name = obs_path.rstrip("/").split("/")[-1]
    archived_path = obs_dir.rstrip("/") + "/archived/" + file_name
    cmd = [obs_cmd, "mv", obs_path, archived_path]
    try:
        result = subprocess.run(
            cmd, timeout=timeout,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        if result.returncode != 0:
            logger.warning("归档会话文件失败: %s → %s", obs_path, archived_path)
        else:
            logger.info("已归档: %s → %s", obs_path, archived_path)
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError) as exc:
        logger.warning("归档异常（%s）: %s", exc, obs_path)


def run_obs_workflow(work_dir: Path) -> int:
    """
    完整 OBS 工作流：下载会话 → 合并 → 上传主库 → 归档会话。

    Args:
        work_dir: 临时工作目录（用于存放下载的会话文件和主库）

    Returns:
        0 表示成功，1 表示失败
    """
    obs_master, obs_session_dir, obs_cmd, obs_timeout = _get_obs_config()

    if not obs_master or not obs_session_dir:
        logger.error(
            "OBS 配置不完整，请设置环境变量 %s 和 %s",
            "PTA_TIMING_OBS_MASTER", "PTA_TIMING_OBS_SESSION_DIR"
        )
        return 1

    # 1. 下载主数据库
    master_local = work_dir / _TIMING_DB_FILENAME
    logger.info("下载主数据库: %s", obs_master)
    obs_download(obs_master, master_local, obs_cmd, obs_timeout)
    # 下载失败时 master_local 不存在，merge_sessions_into_master 会从空库开始

    # 2. 列出并下载所有待处理会话文件
    obs_session_files = list_obs_files(obs_session_dir, obs_cmd, obs_timeout)
    if not obs_session_files:
        logger.info("没有新的会话文件需要合并，退出")
        return 0

    local_sessions = []
    for obs_file in obs_session_files:
        file_name = obs_file.rstrip("/").split("/")[-1]
        local_path = work_dir / file_name
        if obs_download(obs_file, local_path, obs_cmd, obs_timeout):
            local_sessions.append(local_path)
        else:
            logger.warning("跳过下载失败的会话文件: %s", obs_file)

    if not local_sessions:
        logger.warning("所有会话文件下载失败，合并中止")
        return 1

    # 3. EMA 合并
    logger.info("合并 %d 个会话文件...", len(local_sessions))
    merged_db = merge_sessions_into_master(local_sessions, master_local)

    # 4. 写合并结果到本地
    TimingManager._safe_write(master_local, merged_db)

    # 5. 上传合并后的主数据库到 OBS
    if not obs_upload(master_local, obs_master, obs_cmd, obs_timeout):
        logger.error("主数据库上传失败，本次合并未持久化到 OBS")
        return 1

    # 6. 归档已处理的会话文件（避免下次重复计入）
    for obs_file in obs_session_files:
        archive_obs_session(obs_file, obs_session_dir, obs_cmd, obs_timeout)

    logger.info("合并完成，主数据库已更新: %s", obs_master)
    return 0


def run_local_workflow(sessions_dir: Path, output_path: Path) -> int:
    """
    本地工作流：从本地目录读取会话文件合并，写入指定输出路径。
    用于调试或不使用 OBS 的场景。

    Args:
        sessions_dir: 包含 session_*.json 文件的目录
        output_path:  输出主数据库路径

    Returns:
        0 表示成功，1 表示失败
    """
    session_files = sorted(sessions_dir.glob("session_*.json"))
    if not session_files:
        logger.warning("目录 %s 下未找到 session_*.json 文件", sessions_dir)
        return 1

    logger.info("从本地目录读取 %d 个会话文件: %s", len(session_files), sessions_dir)
    merged_db = merge_sessions_into_master(session_files, output_path)
    TimingManager._safe_write(output_path, merged_db)
    logger.info("合并完成，结果已写入: %s（共 %d 条记录）", output_path, len(merged_db))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='合并 CI 容器会话耗时数据到主数据库'
    )
    parser.add_argument(
        '--sessions-dir',
        type=Path,
        default=None,
        help='本地会话文件目录（指定此参数时走本地工作流，不使用 OBS）'
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=_CI_DIR / _TIMING_DB_FILENAME,
        help='输出主数据库路径（本地工作流使用，默认 ci/test_timing.json）'
    )
    args = parser.parse_args()

    if args.sessions_dir:
        # 本地工作流
        ret = run_local_workflow(args.sessions_dir, args.output)
    else:
        # OBS 工作流
        with tempfile.TemporaryDirectory(prefix="ci_timing_") as tmpdir:
            ret = run_obs_workflow(Path(tmpdir))

    sys.exit(ret)
