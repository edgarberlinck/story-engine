import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.release import next_version
from service import cli, integrate


class ReleaseVersionTests(unittest.TestCase):
    def test_first_release_uses_base_version(self):
        self.assertEqual(next_version("1.0.0\n", []), "1.0.0")

    def test_bumps_patch_of_latest_tag(self):
        self.assertEqual(next_version("1.0.0", ["v1.0.0", "v1.0.9", "v1.0.10", "junk"]), "1.0.11")

    def test_raised_base_version_starts_new_line(self):
        self.assertEqual(next_version("1.1.0", ["v1.0.7"]), "1.1.0")


class CliTests(unittest.TestCase):
    def test_semver_ordering(self):
        self.assertGreater(cli.parse_version("v1.0.10"), cli.parse_version("1.0.9"))
        self.assertGreater(cli.parse_version("1.0.0"), cli.parse_version("1.0.0-local"))

    def test_prune_keeps_current_and_newest(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = Path(tmp)
            for index, name in enumerate(["1.0.0", "1.0.1", "1.0.2", "1.0.3"]):
                (app / name).mkdir()
                os.utime(app / name, (index, index))
            (app / "current").symlink_to("1.0.0")
            with mock.patch.multiple(cli, APP_DIR=app, CURRENT=app / "current"):
                cli.prune_versions(keep=2)
            self.assertEqual(sorted(p.name for p in app.iterdir()), ["1.0.0", "1.0.2", "1.0.3", "current"])

    def test_no_command_prints_help(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cli.main([])
        self.assertIn("usage: story-engine", out.getvalue())
        self.assertIn("man story-engine", out.getvalue())

    def test_manual_documents_every_command_and_operation(self):
        from api.media import OPERATIONS

        manual = (cli.ROOT / "docs" / "story-engine.1").read_text()
        commands = cli.build_parser()._subparsers._group_actions[0].choices
        for name in [*commands, *OPERATIONS]:
            self.assertRegex(manual, rf"\n\.B(R)? {name}\b", name)


class IntegrateTests(unittest.TestCase):
    def test_replaces_and_removes_codex_section(self):
        text = (
            'model = "x"\n\n[mcp_servers.story-engine]\ncommand = "old"\n\n'
            '[mcp_servers.other]\ncommand = "keep"\n'
        )
        updated = integrate.set_toml_section(text, "mcp_servers.story-engine", 'command = "new"\n')
        self.assertNotIn("old", updated)
        self.assertIn('[mcp_servers.other]\ncommand = "keep"', updated)
        self.assertTrue(updated.endswith('[mcp_servers.story-engine]\ncommand = "new"\n'))
        removed = integrate.set_toml_section(updated, "mcp_servers.story-engine", None)
        self.assertNotIn("story-engine", removed)
        self.assertIn('model = "x"', removed)


if __name__ == "__main__":
    unittest.main()
