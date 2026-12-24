import json
import os
import shutil
import subprocess
import threading
from datetime import datetime, timezone
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from free_claude_code.cli.launchers.catalog_http import catalog_models_from_response
from free_claude_code.harnesses.codex import codex_config_args
from free_claude_code.harnesses.codex_model_catalog import (
    build_codex_model_catalog,
)
from free_claude_code.runtime.codex_catalog import write_codex_model_catalog
from tests.harnesses.test_codex_model_catalog import _models_payload


@pytest.fixture
def codex_binary() -> str:
    # The Termux shell wrapper replaces CODEX_HOME with the user's profile.
    if prefix := os.environ.get("PREFIX"):
        native = Path(prefix) / "libexec/codex/codex"
        if native.is_file() and os.access(native, os.X_OK):
            return str(native)
    codex_binary = shutil.which("codex")
    if codex_binary is None:
        pytest.skip("Codex CLI is not installed")

    return codex_binary


def test_launcher_config_composes_with_persistent_codex_config(
    tmp_path: Path, codex_binary: str,
) -> None:
    catalog_path = tmp_path / "codex-model-catalog.json"
    write_codex_model_catalog(
        catalog_path,
        build_codex_model_catalog(
            catalog_models_from_response(_models_payload("nvidia_nim/test-model"))
        ),
    )
    codex_home = tmp_path / "codex-home"
    codex_home.mkdir()
    (codex_home / "config.toml").write_text(
        "\n".join(
            (
                'model_provider = "fcc"',
                'model = "nvidia_nim/test-model"',
                f"model_catalog_json = {json.dumps(str(catalog_path))}",
                "",
                "[model_providers.fcc]",
                'name = "Free Claude Code"',
                'base_url = "http://127.0.0.1:8082/v1"',
                'wire_api = "responses"',
                "",
                "[model_providers.fcc.auth]",
                'command = "fcc-codex"',
                'args = ["--print-proxy-auth-token"]',
                "",
            )
        ),
        encoding="utf-8",
    )
    codex_env = os.environ.copy()
    for key in (
        "CODEX_THREAD_ID",
        "CODEX_INTERNAL_ORIGINATOR_OVERRIDE",
        "CODEX_SHELL",
        "CODEX_PERMISSION_PROFILE",
    ):
        codex_env.pop(key, None)
    codex_env["CODEX_HOME"] = str(codex_home)

    result = subprocess.run(
        [
            codex_binary,
            *codex_config_args(api_url="http://127.0.0.1:8082/v1"),
            "debug",
            "models",
        ],
        capture_output=True,
        check=False,
        encoding="utf-8",
        env=codex_env,
        errors="replace",
        text=True,
        timeout=10,
    )

    assert result.returncode == 0, result.stderr
    assert "nvidia_nim/test-model" in result.stdout


@pytest.mark.parametrize(("effort", "minutes"), [("high", None), ("persistent", None), ("persistent", 90)])
def test_astra_persistent_request(tmp_path: Path, codex_binary: str, effort: str, minutes: int | None) -> None:
    model = "openai/gpt-6.3-astra"
    catalog = tmp_path / "models.json"
    candidate = catalog_models_from_response(_models_payload(model))[0]
    if minutes:
        candidate = replace(candidate, persistent_minutes=minutes)
    write_codex_model_catalog(catalog, build_codex_model_catalog([candidate]))
    started = datetime.now(timezone.utc)
    requests = []

    class Capture(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            # Stop at the first request. Never contact a live provider in this test.
            self.send_error(400)

    with HTTPServer(("127.0.0.1", 0), Capture) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            subprocess.run(
                [
                    codex_binary,
                    "-c", f'model_catalog_json={json.dumps(str(catalog))}',
                    "-c", 'model_provider="probe"',
                    "-c", 'model_providers.probe.name="probe"',
                    "-c", f'model_providers.probe.base_url="http://127.0.0.1:{server.server_port}/v1"',
                    "-c", 'model_providers.probe.wire_api="responses"',
                    "-c", f'model_reasoning_effort="{effort}"',
                    "exec", "--ephemeral", "--skip-git-repo-check", "-m", model, "Reply OK",
                ],
                cwd=tmp_path,
                env={"PATH": os.environ["PATH"], "HOME": str(tmp_path), "CODEX_HOME": str(tmp_path)},
                timeout=20,
                check=False,
            )
        finally:
            server.shutdown()
            worker.join()

    assert len(requests) == 1
    body = requests[0]
    assert body["model"] == model
    inputs = json.dumps(body["input"])
    assert ("The task deadline is" in inputs) == (effort == "persistent")
    assert ("Be extremely persistent" in inputs) == (effort == "persistent")
    assert body["reasoning"] == {
        "effort": "disabled" if effort == "persistent" else "high",
        "context": "all_turns",
    }
    if effort == "persistent":
        stamp = inputs.split("The task deadline is ", 1)[1][:19]
        deadline = datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        assert abs((deadline - started).total_seconds() - (minutes or 1440) * 60) < 22
        if minutes:
            assert "24-hour time budget" not in inputs
            assert "90-minute time budget" in inputs
        tools = [
            tool
            for item in body["input"]
            if item.get("type") == "additional_tools"
            for tool in item["tools"]
        ]
        assert "clock" in {tool.get("name") for tool in tools}
