import asyncio
import json
import time
from contextlib import asynccontextmanager

import httpx
import pytest

from free_claude_code.providers.openai_codex import auth
from tests.providers.test_openai_codex_auth import _credential_document


@asynccontextmanager
async def manager_with(tmp_path, handler, count=2):
    path = tmp_path / "accounts.json"
    base = _credential_document(expires_at=int(time.time()) + 86400)["credentials"]
    accounts = [dict(base, local_id=str(i), account_id=f"org-{i}") for i in range(count)]
    path.write_text(json.dumps(dict(version=2, accounts=accounts, active_account_id="0")))
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        manager = auth.OpenAIAuthManager(credential_path=path, lock_path=tmp_path/"lock", client=client)
        before = path.read_bytes()
        try:
            yield manager
        finally:
            assert path.read_bytes() == before
            assert manager.status().active_account_id == ("0" if count else None)
            await manager.close()


def test_evidence_never_uses_retry_or_non_full_windows():
    for limits in ({}, {"primary_window": {"used_percent": "100"}}, {"primary_window": []}):
        assert auth._quota_result(limits, 1000) == (None, None)
    assert auth._quota_result({"allowed": False, "reset_after_seconds": 60}, 1000) == (True, None)
    assert auth._quota_result({"allowed": False, "primary_window": {"used_percent": 50, "reset_at": 2000}}, 1000) == (True, None)
    for bad in (1000, None, True, "2000", 9_999_999_999_999):
        assert auth._quota_result({"primary_window": {"used_percent": 100, "reset_at": bad}}, 1000) == (True, None)


@pytest.mark.asyncio
async def test_pool_exhausted_later_window_then_earliest_account_singleflight(tmp_path):
    now = int(time.time())
    calls = []

    async def handle(request):
        assert request.method == "GET" and request.url.path == "/backend-api/wham/usage"
        account = request.headers["ChatGPT-Account-ID"]
        calls.append(account)
        await asyncio.sleep(.001)
        primary, secondary = (200, 500) if account == "org-0" else (300, 100)
        return httpx.Response(200, json={"rate_limit": {
            "primary_window": {"used_percent": 100, "reset_at": now + primary},
            "secondary_window": {"used_percent": 100, "reset_at": now + secondary},
        }})
    async with manager_with(tmp_path, handle) as manager:
        results = await asyncio.gather(*(manager.new_turn_quota() for _ in range(8)))
        assert results == [(True, (now + 300) * 1000)] * 8
        assert calls == ["org-0", "org-1"]
        assert manager._cooldowns == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(("case", "expected"), [
    ("available", False), ("throttled", None), ("unauthorized", None), ("malformed", None),
    ("blocked-unknown-reset", True),
])
async def test_partial_evidence_never_blocks_as_known_quota(tmp_path, case, expected):
    calls = []
    def handle(request):
        calls.append(request.headers["ChatGPT-Account-ID"])
        if calls[-1] == "org-0":
            return httpx.Response(200, json={"rate_limit": {"primary_window": {
                "used_percent": 100, "reset_at": int(time.time()) + 2222}}})
        if case in {"available", "blocked-unknown-reset"}:
            return httpx.Response(200, json={"rate_limit": {"allowed": case == "available"}})
        if case == "throttled":
            return httpx.Response(429, headers={"retry-after": "900"})
        if case == "unauthorized":
            return httpx.Response(401)
        return httpx.Response(200, json=[])
    async with manager_with(tmp_path, handle) as manager:
        assert await manager.new_turn_quota() == (expected, None)
        assert await manager.new_turn_quota() == (expected, None)
        assert calls == ["org-0", "org-1"]
        assert manager._cooldowns == {}


@pytest.mark.asyncio
async def test_does_not_bypass_cooldown_or_refresh_expired_credentials(tmp_path):
    calls = []
    def handle(request):
        calls.append(request)
        return httpx.Response(200, json={"rate_limit": {"allowed": True}})
    async with manager_with(tmp_path, handle) as manager:
        manager._accounts["1"] = auth.replace(manager._accounts["1"], expires_at=1)
        manager._cooldowns["0"] = end = time.time() + 300
        assert await manager.new_turn_quota() == (None, None)
        assert manager._cooldowns["0"] == end
        assert len(calls) == 1 and calls[0].method == "GET"


@pytest.mark.asyncio
async def test_deadline_and_unknown_cache(tmp_path, monkeypatch):
    calls = []
    async def handle(request):
        calls.append(request)
        await asyncio.sleep(2)
        raise AssertionError("probe must have been cancelled")
    monkeypatch.setattr(auth, "_QUOTA_PREFLIGHT_SECONDS", .02)
    async with manager_with(tmp_path, handle, count=1) as manager:
        async with asyncio.timeout(.5):
            assert await manager.new_turn_quota() == (None, None)
            assert await manager.new_turn_quota() == (None, None)
        assert len(calls) == 1


@pytest.mark.asyncio
async def test_waiting_turn_evidence_retains_real_reset_not_poll_interval(tmp_path):
    reset = int(time.time()) + 3610
    calls = []
    def handle(request):
        calls.append(request)
        return httpx.Response(200, json={"rate_limit": {"primary_window": {
            "used_percent": 100, "reset_at": reset}}})
    async with manager_with(tmp_path, handle, count=1) as manager:
        assert await manager.quota_resume_delay() == 60
        assert await manager.new_turn_quota() == (True, reset * 1000)
        assert len(calls) == 1
