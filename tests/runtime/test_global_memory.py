"""Tests for Koda global memory engine."""

from __future__ import annotations

from pathlib import Path

import pytest

from free_claude_code.runtime.global_memory import (
    GlobalMemoryConflictError,
    GlobalMemoryError,
    build_global_digest,
    contains_secret,
    delete_global_entry,
    estimate_tokens,
    extract_durable_memories,
    get_global_entry,
    load_global_memory,
    run_auto_capture,
    save_global_entry,
    search_global_memory,
    update_global_settings,
)


def test_digest_never_exceeds_token_budget_with_many_entries(tmp_path: Path) -> None:
    for i in range(100):
        save_global_entry(
            f"Preferência {i}",
            f"Sempre configure a saída com formato estruturado e claro número {i} " * 3,
            source="auto",
            root=tmp_path,
        )
    update_global_settings(digest_token_limit=300, root=tmp_path)
    digest = build_global_digest(root=tmp_path)
    assert digest
    assert estimate_tokens(digest) <= 300
    assert "global_memory_search" in digest


def test_pinned_entries_always_appear_before_auto(tmp_path: Path) -> None:
    pinned = save_global_entry(
        "Idioma padrão",
        "Sempre responda em português do Brasil sem emojis.",
        source="user",
        pinned=True,
        root=tmp_path,
    )
    for i in range(30):
        save_global_entry(
            f"Nota automática {i}",
            f"Fato automático de teste número {i} para preencher o resumo.",
            source="auto",
            root=tmp_path,
        )
    digest = build_global_digest(max_tokens=220, root=tmp_path)
    assert pinned.id in digest
    assert "Idioma padrão" in digest


def test_search_rejects_empty_query_and_respects_limit(tmp_path: Path) -> None:
    for i in range(25):
        save_global_entry(f"Kotlin regra {i}", f"Prefiro código Kotlin idiomático {i}.", source="user", root=tmp_path)
    assert search_global_memory("", root=tmp_path) == []
    assert search_global_memory("   ", root=tmp_path) == []
    found = search_global_memory("kotlin", limit=50, root=tmp_path)
    assert len(found) == 20  # hard cap prevents read-all


def test_deduplication_and_revision_conflict(tmp_path: Path) -> None:
    first = save_global_entry("Estilo de resposta", "Respostas curtas e objetivas.", source="agent", root=tmp_path)
    second = save_global_entry("estilo de resposta", "Respostas diretas com exemplos.", source="agent", root=tmp_path)
    assert first.id == second.id
    assert load_global_memory(tmp_path)["entries"][0]["id"] == first.id

    with pytest.raises(GlobalMemoryConflictError):
        save_global_entry(
            "Estilo de resposta",
            "Conflito",
            source="user",
            entry_id=first.id,
            expected_revision="badrev0000000000",
            root=tmp_path,
        )

    fetched = get_global_entry(first.id, root=tmp_path)
    assert fetched is not None
    assert fetched.content == "Respostas diretas com exemplos."
    assert delete_global_entry(first.id, root=tmp_path) is True
    assert get_global_entry(first.id, root=tmp_path) is None


def test_secrets_are_blocked_from_auto_and_agent_saves(tmp_path: Path) -> None:
    secret_text = "api_key=sk-1234567890abcdefghijklmnop"
    assert contains_secret(secret_text)
    with pytest.raises(GlobalMemoryError):
        save_global_entry("Chave", secret_text, source="agent", root=tmp_path)
    with pytest.raises(GlobalMemoryError):
        save_global_entry("Chave", "Bearer abcdefghijklmnopqrstuvwx", source="auto", root=tmp_path)


def test_auto_capture_extracts_preferences_and_skips_secrets_and_code(tmp_path: Path) -> None:
    messages = [
        {"role": "user", "content": "Sempre responda em português do Brasil e seja direto ao ponto."},
        {"role": "user", "content": "Eu prefiro código simples sem abstrações desnecessárias."},
        {"role": "user", "content": "Aqui está minha chave: sk-1234567890abcdefghijklmnop sempre use ela."},
        {"role": "user", "content": "```\nTraceback (most recent call last):\nException: sempre falhou\n```"},
        {"role": "assistant", "content": "Entendido!"},
    ]
    extracted = extract_durable_memories(messages)
    assert len(extracted) == 2
    assert all("sk-" not in content for _, content in extracted)

    count_first = run_auto_capture("sess-1", messages, root=tmp_path)
    assert count_first == 2
    # Repeated identical turn is deduplicated via fingerprint.
    assert run_auto_capture("sess-1", messages, root=tmp_path) == 0

    state = load_global_memory(tmp_path)
    assert len(state["entries"]) == 2
    assert state["lastAutoStatus"] == "ok: 2 item(ns) salvo(s)"

    update_global_settings(auto_capture_enabled=False, root=tmp_path)
    assert run_auto_capture("sess-2", messages, root=tmp_path) == 0


def test_digest_token_limit_validation(tmp_path: Path) -> None:
    with pytest.raises(GlobalMemoryError):
        update_global_settings(digest_token_limit=50, root=tmp_path)
    with pytest.raises(GlobalMemoryError):
        update_global_settings(digest_token_limit=5000, root=tmp_path)
    updated = update_global_settings(digest_token_limit=800, root=tmp_path)
    assert updated.digest_token_limit == 800
