"""
torch_npu Spin Commands

提供 lint 相关的 spin 命令，基于 PyTorch 官方配置适配。
"""

import subprocess

import click
import spin


#: These linters are expected to need less than 3s cpu time total
VERY_FAST_LINTERS = {
    "NEWLINE",
    "NOQA",
    "SPACES",
    "TABS",
    "TYPEIGNORE",
    "EXEC",
    "TYPENOSKIP",
    # Recommended linters from PyTorch comparison
    "PYPIDEP",
    "ROOT_LOGGING",
    "DEPLOY_DETECTION",
    "CONTEXT_DECORATOR",
    # COPYRIGHT - disabled (grep_linter doesn't support inverse matching)
    "ONCE_FLAG",
    "CALL_ONCE",
    # NPU Ascend Runtime API checkers
    "RAWNPUDEVICE",
    "RAWNPUSTREAM",
}


#: These linters are expected to take a few seconds, but less than 10s cpu time total
FAST_LINTERS = {
    "CMAKE",
    "RUFF",
    "SHELLCHECK",
    "CODESPELL",
    "PYPROJECT",
    "LINTRUNNER_VERSION",
    "CMAKE_MINIMUM_REQUIRED",
    "GHA",
    "WORKFLOWSYNC",
    "NO_WORKFLOWS_ON_FORK",
    "TESTOWNERS",
    "HEADER_ONLY_LINTER",
    "NATIVEFUNCTIONS",
}


#: These linters are expected to take more than 10s cpu time total
SLOW_LINTERS = {
    "ACTIONLINT",
    "CLANGFORMAT",
    "CLANGTIDY",
    "FLAKE8",
    "PYFMT",
    "PYREFLY",
    "IMPORT_LINTER",
    "DOCSTRING_LINTER",
    "SET_LINTER",
    "TEST_HAS_MAIN",
    "TEST_DEVICE_BIAS",
}


ALL_LINTERS = VERY_FAST_LINTERS | FAST_LINTERS | SLOW_LINTERS


LINTRUNNER_BASE_CMD = [
    "uvx",
    "--python",
    "3.10",
    "lintrunner@0.12.7",
]


@click.command()
def setup_lint():
    """Set up lintrunner with current CI version."""
    cmd = LINTRUNNER_BASE_CMD + ["init"]
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def _check_linters():
    """Check if all configured linters are known."""
    cmd = LINTRUNNER_BASE_CMD + ["list"]
    ret = spin.util.run(cmd, output=False, stderr=subprocess.PIPE)
    linters = {l.strip() for l in ret.stdout.decode().strip().split("\n")[1:]}
    unknown_linters = linters - ALL_LINTERS
    missing_linters = ALL_LINTERS - linters
    if unknown_linters:
        click.secho(
            f"Unknown linters found; please add them to the correct category "
            f"in .spin/cmds.py: {', '.join(unknown_linters)}",
            fg="yellow",
        )
    if missing_linters:
        click.secho(
            f"Missing linters found; please update the corresponding category "
            f"in .spin/cmds.py: {', '.join(missing_linters)}",
            fg="yellow",
        )
    return unknown_linters, missing_linters


@click.command()
@click.pass_context
def lazy_setup_lint(ctx, **kwargs):
    """Set up lintrunner if needed."""
    click.echo("Setting up linting tools...")
    ctx.invoke(setup_lint)
    click.echo("Done.")
    _check_linters()


def _has_arg(args, arg_name):
    """Check if args contain a specific argument."""
    for arg in args:
        if arg == arg_name or arg.startswith(arg_name + "="):
            return True
    return False


@click.command()
@click.option("-a", "--apply-patches", is_flag=True)
@click.argument("lintrunner_args", metavar="", nargs=-1)
@click.pass_context
def lint(ctx, *, lintrunner_args, apply_patches, **kwargs):
    """Lint all files."""
    ctx.invoke(lazy_setup_lint)

    args = list(lintrunner_args)
    has_take = _has_arg(args, "--take")
    has_skip = _has_arg(args, "--skip")
    has_all_files = _has_arg(args, "--all-files")
    has_paths = any(not arg.startswith("-") for arg in args)

    # Build command with --apply-patches right after base command
    cmd = LINTRUNNER_BASE_CMD.copy()
    if apply_patches:
        cmd += ["--apply-patches"]
    cmd += args

    # If user specified --take or --skip, just run lintrunner directly
    if has_take or has_skip:
        if not has_all_files and not has_paths:
            cmd += ["--all-files"]
        ret = spin.util.run(cmd, sys_exit=False)
        if ret.returncode:
            click.secho("Lint failed!", fg="red")
            raise SystemExit(1)
        return

    # Default behavior: run fast linters on all files, slow linters on changed files
    fast_cmd = cmd + ["--take", ",".join(VERY_FAST_LINTERS | FAST_LINTERS)]
    if not has_all_files and not has_paths:
        fast_cmd += ["--all-files"]
    ret = spin.util.run(fast_cmd, sys_exit=False)
    if ret.returncode:
        click.secho("Lint failed!", fg="red")
        raise SystemExit(1)

    # Run slow linters on changed files only
    slow_cmd = LINTRUNNER_BASE_CMD.copy()
    if apply_patches:
        slow_cmd += ["--apply-patches"]
    slow_cmd += list(lintrunner_args) + ["--take", ",".join(SLOW_LINTERS)]
    ret = spin.util.run(slow_cmd, sys_exit=False)
    if ret.returncode:
        click.secho("Lint failed!", fg="red")
        raise SystemExit(1)


@click.command()
@click.argument("lintrunner_args", metavar="", nargs=-1)
@click.pass_context
def fixlint(ctx, *, lintrunner_args, **kwargs):
    """Autofix all files."""
    ctx.invoke(lint, lintrunner_args=lintrunner_args, apply_patches=True)


@click.command()
@click.option("-a", "--apply-patches", is_flag=True)
@click.argument("lintrunner_args", metavar="", nargs=-1)
@click.pass_context
def quicklint(ctx, *, lintrunner_args, apply_patches, **kwargs):
    """Lint changed files."""
    ctx.invoke(lazy_setup_lint)
    cmd = LINTRUNNER_BASE_CMD.copy()
    if apply_patches:
        cmd += ["--apply-patches"]
    cmd += list(lintrunner_args)
    spin.util.run(cmd)


@click.command()
@click.argument("lintrunner_args", metavar="", nargs=-1)
@click.pass_context
def quickfix(ctx, *, lintrunner_args, **kwargs):
    """Autofix changed files."""
    ctx.invoke(quicklint, apply_patches=True, lintrunner_args=lintrunner_args)
