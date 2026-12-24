"""Tests for subagent definition discovery and CRUD."""

from __future__ import annotations

from pathlib import Path

import pytest

from free_claude_code.api.code_subagents import (
    delete_subagent_definition,
    list_subagent_definitions,
    save_subagent_definition,
)


def test_claude_md_subagent_roundtrip_and_invalid_frontmatter(tmp_path: Path) -> None:
    home = tmp_path / "home"
    proj = tmp_path / "proj"
    home.mkdir()
    proj.mkdir()

    saved = save_subagent_definition(
        scope="project",
        cwd=str(proj),
        harness="claude",
        name="reviewer",
        description="Revisa diffs e testes.",
        model="sonnet",
        tools=["Read", "Grep"],
        instructions="Revise apenas o diff fornecido.",
        home=home,
    )
    assert saved["tools"] == ["Read", "Grep"]
    assert saved["error"] is None

    # Broken frontmatter must be isolated with error, not crash listing.
    broken = proj / ".claude" / "agents" / "broken.md"
    broken.write_text("---\nname: broken\nsem fechamento", encoding="utf-8")

    res = list_subagent_definitions(str(proj), "claude", home=home)
    assert res["supportsCustomDefinitions"] is True
    by_name = {d["name"]: d for d in res["definitions"]}
    assert by_name["reviewer"]["scope"] == "project"
    assert by_name["broken"]["error"] is not None

    assert delete_subagent_definition(saved["root"], saved["relativePath"], "claude", home=home) is True


def test_codex_toml_subagent_roundtrip_and_empty_tools_distinct(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    a1 = save_subagent_definition(
        scope="user", cwd="", harness="codex", name="planner",
        description="Planeja tarefas", model=None, tools=[], instructions="Retorne um plano.", home=home,
    )
    a2 = save_subagent_definition(
        scope="user", cwd="", harness="codex", name="helper",
        description="Ajuda geral", model="gpt-5", tools=None, instructions="Ajude com cuidado.", home=home,
    )
    assert a1["tools"] == []
    assert a2["tools"] is None
    assert a2["model"] == "gpt-5"

    bad = home / ".codex" / "agents" / "bad.toml"
    bad.write_text("name = [invalid", encoding="utf-8")
    res = list_subagent_definitions("", "codex", home=home)
    assert any(d["error"] for d in res["definitions"])


def test_antigravity_returns_readonly_builtins_and_rejects_writes(tmp_path: Path) -> None:
    res = list_subagent_definitions(str(tmp_path), "antigravity")
    assert res["supportsCustomDefinitions"] is False
    assert {d["name"] for d in res["definitions"]} == {"self", "research", "image-generator"}
    assert all(not d["editable"] for d in res["definitions"])
    with pytest.raises(ValueError):
        save_subagent_definition(
            scope="user", cwd="", harness="antigravity", name="x",
            description="", model=None, tools=None, instructions="y",
        )
