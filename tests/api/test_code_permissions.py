"""Tests for permission rules API."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from free_claude_code.api.code_permissions import (
    add_permission_rule,
    add_trusted_workspace,
    is_broad_permission_rule,
    read_permissions,
    remove_permission_rule,
)


def test_claude_permissions_preserve_sibling_keys_and_detect_conflicts(tmp_path: Path) -> None:
    cfg = tmp_path / ".claude" / "settings.json"
    cfg.parent.mkdir(parents=True)
    cfg.write_text(
        json.dumps({"env": {"MCP_TIMEOUT": "30000"}, "hooks": {"Stop": []}, "permissions": {"allow": ["Bash(git status)"]}}),
        encoding="utf-8",
    )
    snap = read_permissions("claude", home=tmp_path)
    assert snap["allow"] == ["Bash(git status)"]
    assert snap["supportsRuleLists"] is True

    # Idempotent add + broad warning.
    updated = add_permission_rule("claude", "allow", "Bash(git status)", snap["revision"], home=tmp_path)
    assert updated["allow"] == ["Bash(git status)"]

    updated2 = add_permission_rule("claude", "deny", "Bash(rm -rf *)", updated["revision"], home=tmp_path)
    assert updated2["deny"] == ["Bash(rm -rf *)"]
    assert updated2["broadRuleWarning"] is True
    assert is_broad_permission_rule("Bash(*)")
    assert not is_broad_permission_rule("Bash(git status)")

    # Stale revision -> RuntimeError (409).
    with pytest.raises(RuntimeError):
        remove_permission_rule("claude", "deny", "Bash(rm -rf *)", snap["revision"], home=tmp_path)

    raw_after = json.loads(cfg.read_text(encoding="utf-8"))
    assert raw_after["env"] == {"MCP_TIMEOUT": "30000"}
    assert "hooks" in raw_after


def test_invalid_json_is_never_overwritten(tmp_path: Path) -> None:
    cfg = tmp_path / ".claude" / "settings.json"
    cfg.parent.mkdir(parents=True)
    cfg.write_text("{broken json", encoding="utf-8")
    with pytest.raises(ValueError):
        read_permissions("claude", home=tmp_path)
    assert cfg.read_text(encoding="utf-8") == "{broken json"


def test_codex_readonly_and_agy_trusted_workspaces(tmp_path: Path) -> None:
    codex = tmp_path / ".codex" / "config.toml"
    codex.parent.mkdir(parents=True)
    codex.write_text('approval_policy = "on-request"\nsandbox_mode = "workspace-write"\n', encoding="utf-8")
    c_snap = read_permissions("codex", home=tmp_path)
    assert c_snap["supportsRuleLists"] is False
    assert c_snap["defaultMode"] == "on-request"
    assert c_snap["sandboxMode"] == "workspace-write"

    agy = tmp_path / ".gemini" / "antigravity-cli" / "settings.json"
    agy.parent.mkdir(parents=True)
    agy.write_text(json.dumps({"model": "gemini", "permissions": {"allow": []}}), encoding="utf-8")
    a_snap = read_permissions("antigravity", home=tmp_path)
    ws = tmp_path / "proj"
    ws.mkdir()
    a2 = add_trusted_workspace(str(ws), a_snap["revision"], home=tmp_path)
    assert str(ws.resolve()) in a2["trustedWorkspaces"]
    assert json.loads(agy.read_text(encoding="utf-8"))["model"] == "gemini"
