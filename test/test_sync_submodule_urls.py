import tempfile
import unittest
from pathlib import Path

from tools.sync_submodule_urls import (
    GITCODE_LIBUV_URL,
    GITEE_LIBUV_URL,
    rewrite_tensorpipe_libuv_url,
)


class TestSyncSubmoduleUrls(unittest.TestCase):
    def test_rewrite_tensorpipe_libuv_url_updates_gitee_mirror(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            repo_root = Path(tmpdir)
            gitmodules_path = repo_root / "third_party" / "Tensorpipe" / ".gitmodules"
            gitmodules_path.parent.mkdir(parents=True)
            gitmodules_path.write_text(
                "\n".join(
                    [
                        '[submodule "third_party/libuv"]',
                        "\tpath = third_party/libuv",
                        f"\turl = {GITEE_LIBUV_URL}",
                        "",
                    ]
                ),
                encoding="utf-8",
                newline="\n",
            )

            changed = rewrite_tensorpipe_libuv_url(repo_root)

            self.assertTrue(changed)
            updated = gitmodules_path.read_text(encoding="utf-8")
            self.assertIn(GITCODE_LIBUV_URL, updated)
            self.assertNotIn(GITEE_LIBUV_URL, updated)

    def test_rewrite_tensorpipe_libuv_url_normalizes_noncanonical_url(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            repo_root = Path(tmpdir)
            gitmodules_path = repo_root / "third_party" / "Tensorpipe" / ".gitmodules"
            gitmodules_path.parent.mkdir(parents=True)
            gitmodules_path.write_text(
                "\n".join(
                    [
                        '[submodule "third_party/libuv"]',
                        "\tpath = third_party/libuv",
                        "\turl = https://example.com/custom/libuv.git",
                        "",
                    ]
                ),
                encoding="utf-8",
                newline="\n",
            )

            changed = rewrite_tensorpipe_libuv_url(repo_root)

            self.assertTrue(changed)
            updated = gitmodules_path.read_text(encoding="utf-8")
            self.assertIn(GITCODE_LIBUV_URL, updated)
            self.assertNotIn("https://example.com/custom/libuv.git", updated)

    def test_rewrite_tensorpipe_libuv_url_is_noop_when_already_updated(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            repo_root = Path(tmpdir)
            gitmodules_path = repo_root / "third_party" / "Tensorpipe" / ".gitmodules"
            gitmodules_path.parent.mkdir(parents=True)
            gitmodules_path.write_text(
                "\n".join(
                    [
                        '[submodule "third_party/libuv"]',
                        "\tpath = third_party/libuv",
                        f"\turl = {GITCODE_LIBUV_URL}",
                        "",
                    ]
                ),
                encoding="utf-8",
                newline="\n",
            )

            changed = rewrite_tensorpipe_libuv_url(repo_root)

            self.assertFalse(changed)


if __name__ == "__main__":
    unittest.main()
