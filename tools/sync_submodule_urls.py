#!/usr/bin/env python3
import argparse
import re
import subprocess
from pathlib import Path


TENSORPIPE_PATH = Path("third_party") / "Tensorpipe"
TENSORPIPE_GITMODULES = TENSORPIPE_PATH / ".gitmodules"
LIBUV_SUBMODULE_NAME = "submodule.third_party/libuv.url"
GITEE_LIBUV_URL = "https://gitee.com/mirrors/libuv.git"
GITCODE_LIBUV_URL = "https://gitcode.com/gh_mirrors/li/libuv.git"
LIBUV_URL_PATTERN = re.compile(
    r'(\[submodule "third_party/libuv"\]\s+path = third_party/libuv\s+url = )([^\n\r]+)',
    re.MULTILINE,
)


def run_git(repo_root: Path, *args: str) -> None:
    subprocess.check_call(["git", *args], cwd=repo_root)


def ensure_tensorpipe_submodule(repo_root: Path) -> None:
    tensorpipe_root = repo_root / TENSORPIPE_PATH
    if tensorpipe_root.exists() and any(tensorpipe_root.iterdir()):
        return
    run_git(repo_root, "submodule", "update", "--init", str(TENSORPIPE_PATH))


def rewrite_tensorpipe_libuv_url(repo_root: Path) -> bool:
    gitmodules_path = repo_root / TENSORPIPE_GITMODULES
    if not gitmodules_path.exists():
        return False

    content = gitmodules_path.read_text(encoding="utf-8")
    updated, count = LIBUV_URL_PATTERN.subn(
        rf"\g<1>{GITCODE_LIBUV_URL}", content, count=1
    )
    if count == 0:
        updated = content.replace(GITEE_LIBUV_URL, GITCODE_LIBUV_URL)
    if updated == content:
        return False

    gitmodules_path.write_text(updated, encoding="utf-8", newline="\n")
    return True


def sync_tensorpipe_libuv_url(repo_root: Path) -> bool:
    ensure_tensorpipe_submodule(repo_root)
    changed = rewrite_tensorpipe_libuv_url(repo_root)

    tensorpipe_root = repo_root / TENSORPIPE_PATH
    run_git(tensorpipe_root, "config", LIBUV_SUBMODULE_NAME, GITCODE_LIBUV_URL)
    run_git(tensorpipe_root, "submodule", "sync", "--", "third_party/libuv")
    return changed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rewrite known broken nested submodule URLs to accessible mirrors."
    )
    parser.add_argument(
        "--repo-root",
        default=Path(__file__).resolve().parents[1],
        type=Path,
        help="Path to the repository root.",
    )
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    changed = sync_tensorpipe_libuv_url(repo_root)
    if changed:
        print(
            "Updated Tensorpipe libuv submodule URL to the GitCode mirror."
        )
    else:
        print("Tensorpipe libuv submodule URL is already up to date.")


if __name__ == "__main__":
    main()
