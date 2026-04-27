from __future__ import annotations

import json
import multiprocessing
import os
import shutil
import subprocess
import sys
from pathlib import Path

from .env import BUILD_DIR, CMAKE_MINIMUM_VERSION_STRING, build_type, check_negative_env_flag


def _eprint(*args: object) -> None:
    print(*args, file=sys.stderr, flush=True)


def _cmake_version(command: str) -> tuple[int, ...] | None:
    try:
        output = subprocess.check_output(
            [command, "-E", "capabilities"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        version = json.loads(output).get("version", {}).get("string")
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError):
        version = None
    if version is None:
        try:
            output = subprocess.check_output([command, "--version"], text=True)
            first = output.splitlines()[0]
            version = first.rsplit(" ", 1)[-1]
        except (OSError, subprocess.CalledProcessError, IndexError):
            return None
    return tuple(int(part) for part in version.split(".")[:3] if part.isdigit())


def _minimum_version() -> tuple[int, ...]:
    return tuple(int(part) for part in CMAKE_MINIMUM_VERSION_STRING.split("."))


def get_cmake_command() -> str:
    candidates: list[tuple[tuple[int, ...], str]] = []
    for name in ("cmake3", "cmake"):
        command = shutil.which(name)
        if command is None:
            continue
        version = _cmake_version(command)
        if version is None:
            continue
        _eprint(f"-- Found {name}: {command} ({'.'.join(map(str, version))})")
        if version >= _minimum_version():
            candidates.append((version, name))
    if not candidates:
        raise RuntimeError(
            f"no cmake or cmake3 with version >= {CMAKE_MINIMUM_VERSION_STRING} found"
        )
    return max(candidates)[1]


USE_NINJA = bool(not check_negative_env_flag("USE_NINJA") and shutil.which("ninja"))
if "CMAKE_GENERATOR" in os.environ:
    USE_NINJA = os.environ["CMAKE_GENERATOR"].lower() == "ninja"


class CMake:
    def __init__(self, build_dir: str = BUILD_DIR) -> None:
        self.build_dir = Path(build_dir)
        self.command = get_cmake_command()

    @property
    def cache_file(self) -> Path:
        return self.build_dir / "CMakeCache.txt"

    @property
    def ninja_file(self) -> Path:
        return self.build_dir / "build.ninja"

    def generate(self, source_dir: str, cmake_args: list[str], rerun: bool) -> None:
        self.build_dir.mkdir(parents=True, exist_ok=True)
        if rerun:
            for path in (self.cache_file, self.ninja_file):
                if path.exists():
                    path.unlink()

        if self.cache_file.exists() and (not USE_NINJA or self.ninja_file.exists()):
            _eprint("-- Reusing existing CMake configuration. Set CMAKE_FRESH=1 to reconfigure.")
            return

        args = list(cmake_args)
        if USE_NINJA:
            os.environ["CMAKE_GENERATOR"] = "Ninja"
            if not any(arg.startswith("-G") for arg in args):
                args.append("-GNinja")
        args.append(source_dir)
        self.run(args)

    def build(self, target: str | None = None) -> None:
        args = ["--build", ".", "--config", build_type.build_type_string]
        if target:
            args.extend(["--target", target])

        max_jobs = os.getenv("MAX_JOBS")
        if max_jobs is not None or not USE_NINJA:
            args.extend(["-j", max_jobs or str(multiprocessing.cpu_count())])
        self.run(args)

    def run(self, args: list[str]) -> None:
        command = [self.command] + args
        _eprint("--", " ".join(command))
        try:
            subprocess.check_call(command, cwd=self.build_dir, env=os.environ)
        except (subprocess.CalledProcessError, KeyboardInterrupt):
            sys.exit(1)
