import csv
import json
import os.path

from prof_common_func.constant import Constant, print_error


class FileManager:
    @classmethod
    def file_read_all(cls, file_path: str, mode: str = "r") -> any:
        if not os.path.isfile(file_path):
            return
        file_size = os.path.getsize(file_path)
        if file_size <= 0:
            return
        if file_size > Constant.MAX_FILE_SIZE:
            print_error(os.path.basename(__file__),
                        f"The file size exceeds the preset value {Constant.MAX_FILE_SIZE / 1024 / 1024}MB, "
                        f"please check the file: {file_path}")
            return
        try:
            with open(file_path, mode) as file:
                return file.read()
        except (OSError, SystemError, PermissionError, ValueError, TypeError, RuntimeError) as err:
            print_error(os.path.basename(__file__), f"Failed to read the file: {file_path}")

    @classmethod
    def read_csv_file(cls, file_path: str, class_bean: any) -> list:
        if not os.path.isfile(file_path):
            return
        file_size = os.path.getsize(file_path)
        if file_size <= 0:
            return
        if file_size > Constant.MAX_CSV_SIZE:
            print_error(os.path.basename(__file__),
                        f"The file size exceeds the preset value {Constant.MAX_FILE_SIZE / 1024 / 1024}MB, "
                        f"please check the file: {file_path}")
            return
        result_data = []
        try:
            with open(file_path, newline="") as csv_file:
                reader = csv.DictReader(csv_file)
                for row in reader:
                    result_data.append(class_bean(row))
        except (OSError, SystemError, PermissionError, ValueError, TypeError, RuntimeError) as err:
            print_error(os.path.basename(__file__), f"Failed to read the file: {file_path}")
        return result_data

    @classmethod
    def create_csv_file(cls, profiler_path: str, data: list, file_name: str, headers: list = None) -> None:
        if not data:
            return
        if cls._make_dir_and_remove_file(profiler_path, file_name):
            file_path = os.path.join(profiler_path, Constant.OUTPUT_DIR, file_name)
            try:
                with open(file_path, "w", newline='') as file:
                    os.chmod(file_path, Constant.FILE_AUTHORITY)
                    writer = csv.writer(file)
                    if headers:
                        writer.writerow(headers)
                    writer.writerows(data)
            except (OSError, SystemError, PermissionError, ValueError, TypeError, RuntimeError) as err:
                print_error(os.path.basename(__file__), str(err))

    @classmethod
    def create_json_file(cls, profiler_path: str, data: list, file_name: str) -> None:
        if not data:
            return
        if cls._make_dir_and_remove_file(profiler_path, file_name):
            file_path = os.path.join(profiler_path, Constant.OUTPUT_DIR, file_name)
            try:
                with open(file_path, "w") as file:
                    os.chmod(file_path, Constant.FILE_AUTHORITY)
                    json.dump(data, file)
            except (OSError, SystemError, PermissionError, ValueError, TypeError, RuntimeError) as err:
                print_error(os.path.basename(__file__), f"Failed to write the file: {file_path}")

    @classmethod
    def create_json_file_by_path(cls, output_path: str, data: list) -> None:
        try:
            with open(output_path, "w") as file:
                os.chmod(output_path, Constant.FILE_AUTHORITY)
                json.dump(data, file)
        except (OSError, SystemError, PermissionError, ValueError, TypeError, RuntimeError) as err:
            print_error(os.path.basename(__file__), f"Failed to write the file: {output_path}")

    @classmethod
    def _make_dir_and_remove_file(cls, profiler_path: str, file_name: str) -> bool:
        output_path = os.path.join(profiler_path, Constant.OUTPUT_DIR)
        if not os.path.exists(output_path):
            try:
                os.makedirs(output_path)
            except OSError as err:
                print_error(os.path.basename(__file__), str(err))
                return False
            os.chmod(output_path, Constant.DIR_AUTHORITY)
        file_path = os.path.join(output_path, file_name)
        if os.path.exists(file_path) and os.path.isfile(file_path):
            try:
                os.remove(file_path)
            except OSError as err:
                print_error(os.path.basename(__file__), str(err))
                return False
        return True
