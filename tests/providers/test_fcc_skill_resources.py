"""Contract tests using only synthetic skills and the standard library."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from free_claude_code.providers.openai_responses import skill_resources as resources


class ResourceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.folder = self.base / "prompt-optimizer"
        self.folder.mkdir()
        self.manifest = self.folder / "SKILL.md"
        self.manifest.write_text("---\nname: prompt-optimizer\n---\n")
        self.put("SPEC.md")
        self.put("SOURCES.md")
        self.put("references/sub/notes.md", "Referência 🎉".encode())
        self.put("references/core-patterns.md")
        self.put("examples/example.txt")

    def put(self, relative, data=b"fixture"):
        path = self.folder / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def read(self, relative):
        return resources.read_resource(self.manifest, relative)

    def test_discovery_does_not_open_files_or_preload(self):
        self.put(".unrelated.md")
        self.put("run.py")
        self.put("not-registered/sub.md")
        self.put("assets/icon.png")
        calls = []
        open_ = os.open

        def directory_access_only(name, flags, **kwargs):
            self.assertTrue(flags & os.O_DIRECTORY, name)
            calls.append(name)
            return open_(name, flags, **kwargs)

        with patch.object(resources.os, "open", directory_access_only):
            self.assertEqual(resources.resource_paths(self.manifest), [
                "SOURCES.md", "SPEC.md", "examples/example.txt",
                "references/core-patterns.md", "references/sub/notes.md",
            ])
        self.assertNotIn("SKILL.md", calls)

    def test_reads_exactly_one_without_decoding_siblings(self):
        self.put("references/unrelated.md", b"\xff")
        original = os.open
        calls = []

        def track(name, flags, **kwargs):
            if not flags & os.O_DIRECTORY:
                calls.append(name)
            return original(name, flags, **kwargs)

        with patch.object(resources.os, "open", track):
            self.assertEqual(self.read("references/sub/notes.md"), "Referência 🎉")
        self.assertEqual(calls, ["notes.md"])

    def test_rejects_paths_outside_document_contract(self):
        for value in (None, 42, {}, "", str(self.manifest), "../SOURCES.md", "references/../SPEC.md",
                      "references/./file.md", "references//file.md", "refs/file.md/", "SKILL.md",
                      "config/settings.md", "assets/demo.py", "references/.hidden.md",
                      "C:\\outside.md", "refs/f\x00.md", "refs/" + "x/" * 8 + "tail.md"):
            with self.subTest(path=value), self.assertRaises(ValueError):
                self.read(value)

    def test_blocks_links_and_special_files(self):
        outside = self.base / "outside"
        outside.mkdir()
        external = outside / "notes.md"
        external.write_text("outside fixture")
        ref = self.folder / "references"
        (ref / "doc-link.md").symlink_to(external)
        (ref / "linked-dir").symlink_to(outside, target_is_directory=True)
        rejected = ["references/doc-link.md", "references/linked-dir/notes.md"]
        # Termux Python does not export every POSIX fixture primitive.
        if hasattr(os, "link"):
            os.link(external, ref / "hardlink.md")
            rejected.append("references/hardlink.md")
        if hasattr(os, "mkfifo"):
            os.mkfifo(ref / "not-text.md")
            rejected.append("references/not-text.md")
        actual = resources.resource_paths(self.manifest)
        for rel in rejected:
            with self.subTest(rel=rel):
                self.assertNotIn(rel, actual)
                with self.assertRaises(ValueError):
                    self.read(rel)
        (self.base / "alias").symlink_to(self.folder, target_is_directory=True)
        with self.assertRaises(ValueError):
            resources.read_resource(self.base / "alias/SKILL.md", "SPEC.md")

    def test_utf8_limits_and_errors(self):
        for data in (b"\xef", b"doc\x00text", b"doc\x07", b"x" * (resources.MAX_BYTES + 1)):
            with self.subTest(prefix=data[:6]):
                self.put("refs/sample.md", data)
                with self.assertRaises(ValueError):
                    self.read("refs/sample.md")
        self.assertNotIn("refs/sample.md", resources.resource_paths(self.manifest))
        self.put("refs/sample.md", b"x" * resources.MAX_BYTES)
        self.assertEqual(len(self.read("refs/sample.md")), resources.MAX_BYTES)
        for bad_manifest in (None, Path("SKILL.md"), self.folder / "SPEC.md", self.base / "SKILL.md"):
            with self.subTest(manifest=bad_manifest), self.assertRaises(ValueError):
                resources.resource_paths(bad_manifest)
        with self.assertRaises(ValueError):
            self.read("references/missing.md")

    def test_inventory_budget_is_explicit(self):
        for limit in ("MAX_ENTRIES", "MAX_RESOURCES"):
            with self.subTest(limit=limit), patch.object(resources, limit, 1), self.assertRaises(ValueError):
                resources.resource_paths(self.manifest)


if __name__ == "__main__":
    unittest.main()
