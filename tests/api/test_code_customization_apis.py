"""Tests for sanitized env, hooks, and plugins APIs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from free_claude_code.api.code_env import delete_env_var, read_env_vars, set_env_var
from free_claude_code.api.code_hooks import add_claude_hook, delete_claude_hook, read_hooks
from free_claude_code.api.code_plugins import read_plugins, toggle_plugin


def test_env_masks_secrets_and_blocks_protected_keys(tmp_path: Path) -> None:
    cfg = tmp_path / ".claude" / "settings.json"
    cfg.parent.mkdir(parents=True)
    cfg.write_text(
        json.dumps({"env": {"MCP_TIMEOUT": "30000", "OPENAI_API_KEY": "SUPER_SECRET_123"}}),
        encoding="utf-8",
    )
    snap = read_env_vars("claude", home=tmp_path)
    assert "SUPER_SECRET_123" not in json.dumps(snap)
    by_name = {e["name"]: e for e in snap["entries"]}
    assert by_name["MCP_TIMEOUT"]["value"] == "30000"
    assert by_name["OPENAI_API_KEY"]["masked"] is True
    assert by_name["OPENAI_API_KEY"]["value"] is None
    assert by_name["OPENAI_API_KEY"]["hasValue"] is True

    with pytest.raises(PermissionError):
        set_env_var("claude", "LD_PRELOAD", "/tmp/evil.so", snap["revision"], home=tmp_path)
    with pytest.raises(ValueError):
        set_env_var("claude", "SAFE_KEY", "line1\nline2", snap["revision"], home=tmp_path)

    updated = set_env_var("claude", "MY_CUSTOM_FLAG", "1", snap["revision"], home=tmp_path)
    assert any(e["name"] == "MY_CUSTOM_FLAG" and e["value"] == "1" for e in updated["entries"])
    deleted = delete_env_var("claude", "MY_CUSTOM_FLAG", updated["revision"], home=tmp_path)
    assert all(e["name"] != "MY_CUSTOM_FLAG" for e in deleted["entries"])


def test_hooks_marks_stop_ignored_and_detects_missing_script(tmp_path: Path) -> None:
    cfg = tmp_path / ".claude" / "settings.json"
    cfg.parent.mkdir(parents=True)
    cfg.write_text(
        json.dumps({"hooks": {"Stop": [{"hooks": [{"type": "command", "command": "/no/such/script.sh"}]}]}}),
        encoding="utf-8",
    )
    snap = read_hooks("claude", home=tmp_path)
    assert snap["events"][0]["event"] == "Stop"
    assert snap["events"][0]["appIgnored"] is True
    assert snap["events"][0]["groups"][0]["hooks"][0]["scriptStatus"] == "missing"

    added = add_claude_hook("SessionStart", "echo ok", snap["revision"], matcher="startup", timeout=15, home=tmp_path)
    assert any(e["event"] == "SessionStart" for e in added["events"])
    removed = delete_claude_hook("SessionStart", 0, 0, added["revision"], home=tmp_path)
    assert all(e["event"] != "SessionStart" for e in removed["events"])

    assert read_hooks("antigravity", home=tmp_path)["supported"] is False


def test_plugins_lists_orphans_and_toggles_installed_only(tmp_path: Path) -> None:
    plug_dir = tmp_path / "plug-a"
    (plug_dir / "skills" / "demo").mkdir(parents=True)
    (plug_dir / "skills" / "demo" / "SKILL.md").write_text("---\nname: demo\n---\n", encoding="utf-8")
    (tmp_path / ".claude" / "plugins").mkdir(parents=True)
    (tmp_path / ".claude" / "plugins" / "installed_plugins.json").write_text(
        json.dumps({"plugins": {"demo@official": [{"installPath": str(plug_dir), "version": "1.0.0", "scope": "user"}]}}),
        encoding="utf-8",
    )
    (tmp_path / ".claude" / "settings.json").write_text(
        json.dumps({"enabledPlugins": {"demo@official": True, "orphan@official": True}}),
        encoding="utf-8",
    )
    snap = read_plugins("claude", home=tmp_path)
    by_id = {p["id"]: p for p in snap["plugins"]}
    assert by_id["demo@official"]["installed"] is True
    assert by_id["demo@official"]["skillCount"] == 1
    assert by_id["orphan@official"]["installed"] is False

    with pytest.raises(KeyError):
        toggle_plugin("missing@official", False, snap["revision"], home=tmp_path)
    updated = toggle_plugin("demo@official", False, snap["revision"], home=tmp_path)
    assert next(p for p in updated["plugins"] if p["id"] == "demo@official")["enabled"] is False
