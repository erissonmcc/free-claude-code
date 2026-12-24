"""Local fixtures only: never calls a live provider."""
import asyncio
import time
import unittest
from unittest.mock import patch
from email.utils import formatdate
from dataclasses import dataclass

import httpx

from free_claude_code.providers.openai_codex import account_usage as usage


@dataclass(frozen=True)
class Fake:
    key: str
    expires_at: int
    fedramp: bool = False
    email: str | None = None
    access_token: str = "fixture-only"

    @property
    def account_id(self) -> str:
        return "upstream-" + self.key


def windows():
    reset = int(time.time()) + 600
    return {"rate_limit": {
        "primary_window": {"limit_window_seconds": 604800, "used_percent": 81, "reset_at": reset},
        "secondary_window": {"limit_window_seconds": 18000, "used_percent": 35, "reset_at": reset},
    }}


class AccountUsageTests(unittest.IsolatedAsyncioTestCase):
    async def test_active_inactive_expired_and_partial_telemetry_and_cache(self):
        now = int(time.time())
        a = Fake("a", now + 120, email="a@example.invalid")
        b = Fake("b", now + 120, fedramp=True)
        c = Fake("expired", now - 1)
        accounts = {x.key: x for x in (a, b, c)}
        requests = []

        def get(req):
            requests.append(req)
            self.assertEqual(req.method, "GET")
            self.assertEqual(req.url.path, "/backend-api/wham/usage")
            self.assertEqual(req.headers["Authorization"], "Bearer fixture-only")
            if req.headers["ChatGPT-Account-ID"] == b.account_id:
                self.assertEqual(req.headers["X-OpenAI-Fedramp"], "true")
                return httpx.Response(401, json={"irrelevant": "private-body"})
            return httpx.Response(200, json=windows())

        async with httpx.AsyncClient(transport=httpx.MockTransport(get)) as client:
            service = usage.AccountUsageReader(client)
            result = await service.read(lambda: (accounts, a.key))
            again = await service.read(lambda: (accounts, b.key))

        self.assertEqual(len(requests), 2)
        self.assertEqual([row["account_id"] for row in result["accounts"]], ["a", "b", "expired"])
        self.assertTrue(result["accounts"][0]["active"])
        self.assertTrue(again["accounts"][1]["active"])
        self.assertEqual(result["accounts"][0]["limits"]["weekly"]["remaining"], 19)
        self.assertEqual(result["accounts"][0]["limits"]["five_hour"]["remaining"], 65)
        self.assertIsNone(result["accounts"][1]["limits"])
        self.assertIsNone(result["accounts"][2]["limits"])
        self.assertGreaterEqual(result["fetched_at"], now * 1000)
        self.assertNotIn("fixture-only", repr(result))
        self.assertNotIn("private-body", repr(result))

    async def test_retry_after_does_not_retry_and_unrelated_account_completes(self):
        a = Fake("a", int(time.time()) + 600)
        b = Fake("b", a.expires_at)
        calls = []

        def get(req):
            upstream = req.headers["ChatGPT-Account-ID"]
            calls.append(upstream)
            if upstream == a.account_id:
                return httpx.Response(429, headers={"Retry-After": "240"})
            return httpx.Response(200, json=windows())

        async with httpx.AsyncClient(transport=httpx.MockTransport(get)) as client:
            reader = usage.AccountUsageReader(client)
            snapshot = lambda: ({"a": a, "b": b}, "a")
            data = await reader.read(snapshot)
            hold, cached = reader._cache_hit(a)
            await reader.read(snapshot)
        self.assertGreater(hold - time.monotonic(), 230)
        self.assertIsNone(cached)
        self.assertEqual(calls.count(a.account_id), 1)
        self.assertIsNotNone(data["accounts"][1]["limits"])

    async def test_bounded_concurrency_and_logout_while_probing(self):
        accounts = {str(i): Fake(str(i), int(time.time()) + 600) for i in range(8)}
        pending = peak = 0

        async def get(req):
            nonlocal pending, peak
            pending += 1
            peak = max(peak, pending)
            await asyncio.sleep(0.01)
            if req.headers["ChatGPT-Account-ID"] == "upstream-0":
                accounts.pop("0", None)
            pending -= 1
            return httpx.Response(200, json=windows())

        async with httpx.AsyncClient(transport=httpx.MockTransport(get)) as client:
            reader = usage.AccountUsageReader(client)
            data = await reader.read(lambda: (accounts.copy(), "1"))
        self.assertEqual(peak, 3)
        self.assertEqual(len(data["accounts"]), 7)
        self.assertNotIn("0", [row["account_id"] for row in data["accounts"]])

    async def test_timeout_returns_other_accounts_without_launching_unbounded_workers(self):
        accounts = {str(i): Fake(str(i), int(time.time()) + 600) for i in range(20)}
        called = []

        async def get(req):
            account = req.headers["ChatGPT-Account-ID"]
            called.append(account)
            if account != "upstream-0":
                await asyncio.sleep(10)
            return httpx.Response(200, json=windows())

        async with httpx.AsyncClient(transport=httpx.MockTransport(get)) as client:
            reader = usage.AccountUsageReader(client)
            with patch.object(usage, "_BATCH_SECONDS", 0.04):
                data = await reader.read(lambda: (accounts, "0"))
        self.assertEqual(len(data["accounts"]), 20)
        self.assertIsNotNone(data["accounts"][0]["limits"])
        self.assertTrue(all(a["limits"] is None for a in data["accounts"][1:]))
        self.assertLess(len(called), 6)

    def test_retry_after_http_date(self):
        now = int(time.time())
        self.assertEqual(usage._retry_after(formatdate(now + 120, usegmt=True), now), 120)

    def test_no_inference_from_status_or_unknown_duration(self):
        self.assertIsNone(usage._parse_windows({"rate_limit": {"allowed": False}}, time.time()))
        self.assertIsNone(usage._parse_windows({"rate_limit": {"primary_window": {
            "limit_window_seconds": [], "used_percent": True,
        }}}, time.time()))

    async def test_stale_while_revalidate_and_active_first(self):
        now = int(time.time())
        a = Fake("a", now + 300)
        b = Fake("b", now + 300)
        order = []

        async def get(req):
            order.append(req.headers["ChatGPT-Account-ID"])
            await asyncio.sleep(0.02)
            return httpx.Response(200, json=windows())

        async with httpx.AsyncClient(transport=httpx.MockTransport(get)) as client:
            reader = usage.AccountUsageReader(client)
            snapshot = lambda: ({"a": a, "b": b}, "b")
            first = await reader.read(snapshot)
            self.assertEqual(order[0], "upstream-b")
            self.assertIsNotNone(first["accounts"][0]["limits"])
            # Force cache expiry while keeping stale limits.
            for k, (_, lim) in list(reader._cache.items()):
                reader._cache[k] = (time.monotonic() - 1.0, lim)
            t0 = time.monotonic()
            stale = await reader.read(snapshot)
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 0.015)
            self.assertIsNotNone(stale["accounts"][0]["limits"])
            self.assertIsNotNone(stale["accounts"][1]["limits"])
            if reader._refresh_task is not None:
                await reader._refresh_task
        self.assertEqual(len(order), 4)

    async def test_inflight_refresh_never_blanks_stale_limits(self):
        now = int(time.time())
        accounts = {str(i): Fake(str(i), now + 600) for i in range(4)}
        started = asyncio.Event()
        release = asyncio.Event()
        calls = 0

        async def get(req):
            nonlocal calls
            calls += 1
            if calls > len(accounts):
                started.set()
                await release.wait()
            return httpx.Response(200, json=windows())

        async with httpx.AsyncClient(transport=httpx.MockTransport(get)) as client:
            reader = usage.AccountUsageReader(client)
            snapshot = lambda: (accounts, "0")
            initial = await reader.read(snapshot)
            self.assertTrue(all(row["limits"] is not None for row in initial["accounts"]))
            for k, (_, lim) in list(reader._cache.items()):
                reader._cache[k] = (time.monotonic() - 1.0, lim)
            first_swr = await reader.read(snapshot)
            await started.wait()
            during = await reader.read(snapshot)
            release.set()
            if reader._refresh_task is not None:
                await reader._refresh_task
        self.assertTrue(all(row["limits"] is not None for row in first_swr["accounts"]))
        self.assertTrue(all(row["limits"] is not None for row in during["accounts"]))

    async def test_transient_error_and_429_keep_stale_but_401_clears(self):
        now = int(time.time())
        a = Fake("a", now + 600)
        b = Fake("b", now + 600)
        c = Fake("c", now + 600)
        accounts = {"a": a, "b": b, "c": c}
        phase = {"value": 1}
        second_calls = []

        async def get(req):
            if phase["value"] == 1:
                return httpx.Response(200, json=windows())
            uid = req.headers["ChatGPT-Account-ID"]
            second_calls.append(uid)
            if uid == a.account_id:
                return httpx.Response(500)
            if uid == b.account_id:
                return httpx.Response(429, headers={"Retry-After": "180"})
            return httpx.Response(401)

        async with httpx.AsyncClient(transport=httpx.MockTransport(get)) as client:
            reader = usage.AccountUsageReader(client)
            snapshot = lambda: (accounts, "a")
            await reader.read(snapshot)
            phase["value"] = 2
            for k, (_, lim) in list(reader._cache.items()):
                reader._cache[k] = (time.monotonic() - 1.0, lim)
            await reader.read(snapshot)
            if reader._refresh_task is not None:
                await reader._refresh_task
            after = await reader.read(snapshot)
        by_id = {row["account_id"]: row["limits"] for row in after["accounts"]}
        self.assertIsNotNone(by_id["a"])
        self.assertIsNotNone(by_id["b"])
        self.assertIsNone(by_id["c"])
        self.assertEqual(second_calls.count(b.account_id), 1)

    async def test_token_renewal_keeps_stale_and_refreshes_background(self):
        now = int(time.time())
        old = Fake("a", now + 300)
        renewed = Fake("a", now + 3600)
        seen = []

        async def get(req):
            seen.append(len(seen))
            await asyncio.sleep(0.02)
            return httpx.Response(200, json=windows())

        async with httpx.AsyncClient(transport=httpx.MockTransport(get)) as client:
            reader = usage.AccountUsageReader(client)
            await reader.read(lambda: ({"a": old}, "a"))
            t0 = time.monotonic()
            during = await reader.read(lambda: ({"a": renewed}, "a"))
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 0.015)
            self.assertIsNotNone(during["accounts"][0]["limits"])
            if reader._refresh_task is not None:
                await reader._refresh_task
        self.assertEqual(len(seen), 2)

    async def test_expired_stale_window_is_filtered_out(self):
        now = int(time.time())
        a = Fake("a", now + 600)
        short = {
            "rate_limit": {
                "primary_window": {"limit_window_seconds": 18000, "used_percent": 20, "reset_at": now + 10},
                "secondary_window": {"limit_window_seconds": 604800, "used_percent": 50, "reset_at": now + 600},
            }
        }
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda req: httpx.Response(200, json=short))
        ) as client:
            reader = usage.AccountUsageReader(client)
            await reader.read(lambda: ({"a": a}, "a"))
            filtered = reader._valid_stale(a, now + 20)
        self.assertIsNotNone(filtered)
        self.assertIsNone(filtered["five_hour"])
        self.assertEqual(filtered["weekly"]["remaining"], 50)

    async def test_ordering_prioritizes_missing_over_stale_and_skips_expired(self):
        now = int(time.time())
        active = Fake("active", now + 600)
        stale = Fake("stale", now + 600)
        fresh = Fake("fresh", now + 600)
        expired = Fake("expired", now - 10)
        order = []

        async def get(req):
            order.append(req.headers["ChatGPT-Account-ID"])
            return httpx.Response(200, json=windows())

        async with httpx.AsyncClient(transport=httpx.MockTransport(get)) as client:
            reader = usage.AccountUsageReader(client)
            await reader.read(lambda: ({"active": active, "stale": stale}, "active"))
            order.clear()
            for k, (_, lim) in list(reader._cache.items()):
                reader._cache[k] = (time.monotonic() - 1.0, lim)
            with patch.object(usage, "_WORKERS", 1):
                await reader.read(
                    lambda: ({"expired": expired, "stale": stale, "fresh": fresh, "active": active}, "active")
                )
        self.assertEqual(order, ["upstream-active", "upstream-fresh", "upstream-stale"])
