import json
from pathlib import Path

from free_claude_code.api.code_skills import list_available_skills


def _write_skill(root: Path, folder: str, content: str) -> None:
    skill_dir = root / folder
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(content, encoding="utf-8")


def test_discovers_project_user_and_enabled_plugin_skills_with_precedence(tmp_path: Path):
    home = tmp_path / "home"
    project = tmp_path / "project"
    plugin_enabled_dir = home / ".claude" / "plugins" / "cache" / "superpowers" / "7.0.2"
    plugin_disabled_dir = home / ".claude" / "plugins" / "cache" / "disabled-plugin" / "1.0.0"

    _write_skill(
        project / ".claude" / "skills",
        "brainstorming",
        '---\nname: brainstorming\ndescription: "Project override"\n---\n',
    )
    _write_skill(
        home / ".claude" / "skills",
        "design",
        "---\nname: design\ndescription: |\n  Multi-line\n  design description.\n---\n",
    )
    _write_skill(
        home / ".agents" / "skills",
        "humanizer",
        "---\nname: humanizer\ndescription: Rewrite AI prose\n---\n",
    )
    _write_skill(
        plugin_enabled_dir / "skills",
        "brainstorming",
        "---\nname: brainstorming\ndescription: Plugin version\n---\n",
    )
    _write_skill(
        plugin_enabled_dir / "skills",
        "tdd",
        "---\nname: test-driven-development\ndescription: Write tests first\n---\n",
    )
    _write_skill(
        plugin_disabled_dir / "skills",
        "hidden",
        "---\nname: hidden-skill\ndescription: Should not load\n---\n",
    )

    (home / ".claude").mkdir(parents=True, exist_ok=True)
    (home / ".claude" / "settings.json").write_text(
        json.dumps(
            {
                "enabledPlugins": {
                    "superpowers@official": True,
                    "disabled@official": False,
                }
            }
        ),
        encoding="utf-8",
    )
    (home / ".claude" / "plugins").mkdir(parents=True, exist_ok=True)
    (home / ".claude" / "plugins" / "installed_plugins.json").write_text(
        json.dumps(
            {
                "version": 2,
                "plugins": {
                    "superpowers@official": [{"installPath": str(plugin_enabled_dir)}],
                    "disabled@official": [{"installPath": str(plugin_disabled_dir)}],
                },
            }
        ),
        encoding="utf-8",
    )

    skills = list_available_skills(cwd=str(project), home=home)
    by_name = {item["name"]: item for item in skills}

    assert list(by_name.keys()) == [
        "brainstorming",
        "design",
        "humanizer",
        "test-driven-development",
    ]
    assert by_name["brainstorming"] == {
        "name": "brainstorming",
        "description": "Project override",
        "source": "project",
    }
    assert by_name["design"]["description"] == "Multi-line design description."
    assert by_name["design"]["source"] == "user"
    assert by_name["test-driven-development"]["source"] == "superpowers"
    assert "hidden-skill" not in by_name



def test_codex_picker_uses_published_names_and_never_uses_manifest_body_as_metadata(tmp_path, monkeypatch):
    from free_claude_code.api.code_skills import list_codex_skills
    from free_claude_code.providers.openai_responses import local_skills

    root = tmp_path / ".agents/skills"
    _write_skill(root, "valid", "---\nname: canonical\ndisable-model-invocation: true\n---\nUNLOADED_BODY")
    _write_skill(root, "no-picker", "---\nname: no-picker\nuser-invocable: false\n---\n")
    _write_skill(root, "lower", "---\nname: lower\n---\n")
    (root / "lower/SKILL.md").rename(root / "lower/skill.md")
    plugin = tmp_path / "plugin/skills"
    _write_skill(plugin, "alias", "---\nname: published\ndescription: plugin metadata\n---\n")
    monkeypatch.setattr(local_skills, "_roots", lambda ws: [(root, "", None), (plugin, "bundle", plugin.parent)])
    rows = list_codex_skills(str(tmp_path))
    assert [x["name"] for x in rows] == ["bundle:published", "canonical"]
    assert rows[1]["description"] == ""
    assert local_skills.manual_invocation({"input":"$bundle:published"}, str(tmp_path)) == {"skill":"bundle:published", "args":""}
    assert local_skills.manual_invocation({"input":"$canonical"}, str(tmp_path)) == {"skill":"canonical", "args":""}
