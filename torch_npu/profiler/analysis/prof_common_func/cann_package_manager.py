import shutil
import subprocess

from .constant import print_error_msg

class CannPackageManager():
    def check_cann_package_support_export_db() -> None:
        err_msg = "Failed to check if current CANN package version support export db!"
        try:
            msprof_path = shutil.which("msprof")
            if not msprof_path:
                print_error_msg(f"{err_msg} msprof command not found!")
                raise RuntimeError(f"{err_msg} msprof command not found!")
            
            COMMAND_SUCCESS = 0
            completed_process = subprocess.run([msprof_path, "--help"], capture_output=True, shell=False, text=True)
            if completed_process.returncode != COMMAND_SUCCESS:
                print_error_msg(f"{err_msg} Failed to run command: msprof --help!")
                raise RuntimeError(f"{err_msg} Failed to run command: msprof --help!")
            if "--type" not in completed_process.stdout:
                unsupported_msg = "Current CANN package version does not support export db, \
                    you cann install supported version or set type in experimental_config to text."
                print_error_msg(unsupported_msg)
                raise RuntimeError(unsupported_msg)
        except Exception:
            print_error_msg(err_msg)
            raise RuntimeError(err_msg)