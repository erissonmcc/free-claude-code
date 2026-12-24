"""Tests for custom Markdown slash commands."""

from __future__ import annotations

from pathlib import Path

import pytest

from free_claude_code.api.code_commands import (
    delete_custom_command,
    list_custom_commands,
    save_custom_command,
)


def test_empty_dirs_return_empty_list(tmp_path: Path) -> None:
    home = tmp_path / "home"
    proj = tmp_path / "proj"
    home.mkdir()
    proj.mkdir()
    assert list_custom_commands(str(proj), "claude", home=home) == []
    assert list_custom_commands(str(proj), "codex", home=home) == []


def test_save_precedence_frontmatter_and_delete(tmp_path: Path) -> None:
    home = tmp_path / "home"
    proj = tmp_path / "proj"
    home.mkdir()
    proj.mkdir()

    user_cmd = save_custom_command(
        scope="user",
        cwd=str(proj),
        harness="claude",
        name="deploy",
        description="Deploy global",
        content="Rode deploy global para $ARGUMENTS",
        home=home,
    )
    proj_cmd = save_custom_command(
        scope="project",
        cwd=str(proj),
        harness="claude",
        name="deploy",
        description="Deploy local",
        content="Rode deploy local para $ARGUMENTS",
        home=home,
    )
    listed = list_custom_commands(str(proj), "claude", home=home)
    assert len(listed) == 2
    assert listed[0]["scope"] == "project" and listed[0]["active"] is True
    assert listed[1]["scope"] == "user" and listed[1]["active"] is False

    # Raw markdown file without YAML frontmatter uses first non-empty line.
    raw_file = proj / ".claude" / "commands" / "notes.md"
    raw_file.write_text("# Resumo rápido\n\nAnalise as notas do projeto.\n", encoding="utf-8")
    listed2 = list_custom_commands(str(proj), "claude", home=home)
    notes = next(c for c in listed2 if c["name"] == "notes")
    assert notes["description"] == "Resumo rápido"

    assert delete_custom_command(proj_cmd["root"], proj_cmd["relativePath"], "claude", home=home) is True
    assert delete_custom_command(user_cmd["root"], user_cmd["relativePath"], "claude", home=home) is True


def test_rejects_invalid_and_reserved_names(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    with pytest.raises(ValueError):
        save_custom_command(scope="user", cwd="", harness="claude", name="../evil", description="", content="x", home=home)
    with pytest.raises(ValueError):
        save_custom_command(scope="user", cwd="", harness="claude", name="a/b", description="", content="x", home=home)
    with pytest.raises(RuntimeError):
        save_custom_command(scope="user", cwd="", harness="claude", name="plan", description="", content="x", home=home)


def test_conflict_detection_on_stale_mtime(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    saved = save_custom_command(scope="user", cwd="", harness="codex", name="audit", description="d", content="c", home=home)
    with pytest.raises(RuntimeError):
        save_custom_command(
            scope="user",
            cwd="",
            harness="codex",
            name="audit",
            description="d",
            content="c2",
            expected_modified_ms=saved["modifiedMs"] - 1000,
            home=home,
        )
