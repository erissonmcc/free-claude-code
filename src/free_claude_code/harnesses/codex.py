"""Shared Codex provider configuration and native launch preparation."""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from urllib.parse import urlsplit

from free_claude_code.application.model_catalog import (
    CatalogModel,
    catalog_wire_slug_for_ref,
)
from free_claude_code.config.server_urls import proxy_v1_url
from free_claude_code.harnesses.environment import client_environment

from .codex_model_catalog import build_codex_model_catalog
from .launch import PreparedLaunch
from .resources import LaunchResources

PRINT_PROXY_AUTH_TOKEN_FLAG = "--print-proxy-auth-token"
CODEX_INSTALL_HINT = "Install Codex with: npm install -g @openai/codex"
_STRIPPED_CODEX_ENV_KEYS = frozenset(
    {
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_API_BASE",
        "OPENAI_ORG_ID",
        "OPENAI_ORGANIZATION",
        "CODEX_API_KEY",
        "CODEX_INTERNAL_ORIGINATOR_OVERRIDE",
        "CODEX_PERMISSION_PROFILE",
        "CODEX_SHELL",
        "CODEX_THREAD_ID",
    }
)


def codex_config_values(
    *, api_url: str, model: str | None = None
) -> dict[str, str | list[str]]:
    """Shared configuration for the FCC Responses provider."""

    values: dict[str, str | list[str]] = {
        "model_provider": "fcc",
        "model_providers.fcc.name": "Free Claude Code",
        "model_providers.fcc.base_url": proxy_v1_url(api_url),
        "model_providers.fcc.auth.command": "fcc-codex",
        "model_providers.fcc.auth.args": [PRINT_PROXY_AUTH_TOKEN_FLAG],
        "model_providers.fcc.wire_api": "responses",
    }
    if model:
        values["model"] = model
    return values


def codex_config_args(*, api_url: str, model: str | None = None) -> list[str]:
    """Build native TOML overrides for the FCC Responses provider."""
    values = codex_config_values(api_url=api_url, model=model)
    return [
        arg
        for key, value in values.items()
        for arg in ("-c", f"{key}={json.dumps(value)}")
    ]


def prepare_codex_launch(
    *,
    binary_path: str,
    proxy_root_url: str,
    model: str,
    models: Sequence[CatalogModel],
    base_env: Mapping[str, str],
    args: Sequence[str],
    files: LaunchResources,
    work_visual_key: str | None = None,
) -> PreparedLaunch:
    catalog_path = files.write_json(
        "model-catalog.json", build_codex_model_catalog(models)
    )
    configuration = codex_config_args(
        api_url=proxy_root_url,
        model=catalog_wire_slug_for_ref(models, model),
    )
    # The app-server launcher is independent of the terminal fcc-codex wrapper.
    # Keep its local media opt-in private and confined to a loopback FCC server.
    local_env: dict[str, str] = {"FCC_CODEX_CHILDREN": "1"}
    if urlsplit(proxy_root_url).hostname in ("127.0.0.1", "localhost", "::1"):
        try:
            local_key = (Path.home() / ".fcc/local-video-client-key").read_text().strip()
        except OSError:
            local_key = ""
        if local_key:
            local_env["FCC_LOCAL_VIDEO_KEY"] = local_key
            header_env = '"X-FCC-Local-Video"="FCC_LOCAL_VIDEO_KEY"'
            if work_visual_key:
                local_env["FCC_WORK_VISUAL_KEY"] = work_visual_key
                header_env += ',"X-FCC-Work-Visual"="FCC_WORK_VISUAL_KEY"'
            configuration.extend(["-c", "model_providers.fcc.env_http_headers={" + header_env + "}"])
            # The local gateway advertises its own media functions for Astra 6.3.
            # Avoid offering the legacy MCP alongside them in this FCC process.
            if "gpt-6.3-astra" in model.lower():
                configuration.extend(["-c", "mcp_servers.video_inspector.enabled=false"])
    return PreparedLaunch(
        [
            binary_path,
            *configuration,
            "-c",
            f"model_catalog_json={json.dumps(str(catalog_path))}",
            *args,
        ],
        client_environment(
            base_env,
            proxy_root_url=proxy_root_url,
            remove_keys=(*_STRIPPED_CODEX_ENV_KEYS, "FCC_LOCAL_VIDEO_KEY", "FCC_WORK_VISUAL_KEY"),
            remove_prefixes=("OPENAI_",),
            updates=local_env,
        ),
    )
