import tempfile
import os

from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.utils._path_manager import PathManager


class TestPathManager(TestCase):

    def test_make_dir_safety_existing_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            PathManager.make_dir_safety(tmpdir)

    def test_create_file_safety_symlink(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            symlink_path = os.path.join(temp_dir, "symlink_to_file")
            target_file = os.path.join(temp_dir, "target_file")
            os.makedirs(target_file, exist_ok=True)
            os.symlink(target_file, symlink_path)

            with self.assertRaises(RuntimeError) as context:
                PathManager.create_file_safety(symlink_path)
            self.assertIn("Failed to create file:", str(context.exception))

    def test_remove_file_safety_symlink(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            symlink_path = os.path.join(temp_dir, "symlink_to_file")
            target_file = os.path.join(temp_dir, "target_file")
            with open(target_file, "w") as f:
                f.write("test")
            os.symlink(target_file, symlink_path)

            with self.assertRaises(RuntimeError) as context:
                PathManager.remove_file_safety(symlink_path)
            self.assertIn("Failed to remove file:", str(context.exception))

    def test_check_input_directory_path_long_filename(self):
        long_filename = "a" * 256
        invalid_path = f"/path/{long_filename}"
        with self.assertRaises(RuntimeError) as context:
            PathManager.check_input_directory_path(invalid_path)
        self.assertIn("Length of input path exceeds the limit", str(context.exception))

    def test_remove_file_safety_nonexistent(self):
        fake_file = "/fake/path/that/does/not/exist"
        PathManager.remove_file_safety(fake_file)

    def test_check_directory_path_writeable_nonexistent(self):
        fake_file = "/fake/path/that/does/not/exist"
        with self.assertRaises(RuntimeError) as context:
            PathManager.check_directory_path_writeable(fake_file)
        self.assertIn("The path does not exist", str(context.exception))

    def test_remove_path_safety_symlink(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            symlink_path = os.path.join(temp_dir, "symlink_to_file")
            target_file = os.path.join(temp_dir, "target_file")
            with open(target_file, "w") as f:
                f.write("test")
            os.symlink(target_file, symlink_path)
            with self.assertRaises(RuntimeError) as context:
                PathManager.remove_path_safety(symlink_path)
            self.assertIn("Failed to remove path:", str(context.exception))

    def test_check_input_file_path_directory(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.assertRaises(RuntimeError) as context:
                PathManager.check_input_file_path(tmp_dir)
            self.assertIn("Invalid input path is a directory path", str(context.exception))

    def test_check_input_directory_path_file(self):
        with tempfile.NamedTemporaryFile() as tmp_file:
            with self.assertRaises(RuntimeError) as context:
                PathManager.check_input_directory_path(tmp_file.name)
            self.assertIn("Invalid input path is a file path", str(context.exception))

    def test_check_path_owner_consistent_nonexistent(self):
        non_existent_path = "/non/existent/path"
        with self.assertRaises(RuntimeError) as context:
            PathManager.check_path_owner_consistent(non_existent_path)
        self.assertIn("The path does not exist", str(context.exception))

    def test_check_input_file_path_valid_file(self):
        with tempfile.NamedTemporaryFile(delete=False) as temp_file:
            temp_file_path = temp_file.name

        try:
            PathManager.check_input_file_path(temp_file_path)
            non_existent_file = os.path.join(os.path.dirname(temp_file_path), "non_existent.txt")
            PathManager.check_input_file_path(non_existent_file)
        finally:
            if os.path.exists(temp_file_path):
                os.unlink(temp_file_path)

    def test_check_input_directory_path_valid_dir(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            PathManager.check_input_directory_path(temp_dir)

            non_existent_dir = os.path.join(temp_dir, "non_existent")
            PathManager.check_input_directory_path(non_existent_dir)

if __name__ == "__main__":
    run_tests()