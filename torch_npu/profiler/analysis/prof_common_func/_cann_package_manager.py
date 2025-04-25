import shutil
import subprocess

from ._constant import print_error_msg

__all__ = []


def check_cann_package_support_export_db() -> bool:
    err_msg = "Failed to check if current CANN package version support export db!"
    try:
        msprof_path = shutil.which("msprof")
        if not msprof_path:
            print_error_msg(f"{err_msg} msprof command not found!")
            return False
        COMMAND_SUCCESS = 0
        completed_process = subprocess.run([msprof_path, "--help"], capture_output=True, shell=False, text=True)
        if completed_process.returncode != COMMAND_SUCCESS:
            print_error_msg(f"{err_msg} Failed to run command: msprof --help!")
            return False
        return "--type" in completed_process.stdout
    except Exception:
        print_error_msg(err_msg)
        return False


class CannPackageManager:
    SUPPORT_EXPORT_DB = check_cann_package_support_export_db()
