"""Display-only account windows, independent of auth and admission."""

import asyncio
import time
from collections.abc import Callable, Mapping
from datetime import timezone
from email.utils import parsedate_to_datetime
from typing import Protocol

import httpx

_URL = "https://chatgpt.com/backend-api/wham/usage"
_REQUEST_SECONDS = 2.5
_BATCH_SECONDS = 5.0
_WORKERS = 3
_SHORT_TTL = 5.0
_POSITIVE_TTL = 60.0
_STALE_TTL = 10 * 60.0
_LABELS = {18000: "five_hour", 604800: "weekly"}


class UsageAccount(Protocol):
    @property
    def key(self) -> str: ...
    @property
    def account_id(self) -> str: ...
    @property
    def email(self) -> str | None: ...
    @property
    def access_token(self) -> str: ...
    @property
    def expires_at(self) -> int: ...
    @property
    def fedramp(self) -> bool: ...


def _parse_windows(payload: object, now: float) -> dict | None:
    limits = payload.get("rate_limit") if isinstance(payload, dict) else None
    if not isinstance(limits, dict):
        return None
    windows = {"weekly": None, "five_hour": None}
    for field in ("primary_window", "secondary_window"):
        w = limits.get(field)
        if not isinstance(w, dict):
            continue
        seconds, used, reset = w.get("limit_window_seconds"), w.get("used_percent"), w.get("reset_at")
        if type(seconds) is not int or seconds not in _LABELS or type(used) not in (int, float) or not 0 <= used <= 100:
            continue
        if type(reset) is int and 0 < reset <= now:
            continue
        windows[_LABELS[seconds]] = {
            "remaining": 100 - used,
            "reset_at": reset if type(reset) is int and now < reset <= 253402300799 else None,
        }
    return windows if any(windows.values()) else None


def _retry_after(header: str | None, now: float) -> float:
    if header:
        if header.isascii() and header.isdecimal():
            try:
                return max(_SHORT_TTL, float(header))
            except (OverflowError, ValueError):
                pass
        try:
            date = parsedate_to_datetime(header)
            if date.tzinfo is None:
                date = date.replace(tzinfo=timezone.utc)
            return max(_SHORT_TTL, date.timestamp() - now)
        except (IndexError, OverflowError, OSError, TypeError, ValueError):
            pass
    return 60.0


def _active_windows(limits: dict | None, now: float) -> dict | None:
    if not limits:
        return None
    expired = [
        label for label, w in limits.items()
        if w and type(w.get("reset_at")) is int and 0 < w["reset_at"] <= now
    ]
    if not expired:
        return limits
    filtered = {label: (None if label in expired else w) for label, w in limits.items()}
    return filtered if any(filtered.values()) else None


class AccountUsageReader:
    """Bounded telemetry using only credentials already in memory."""

    def __init__(self, client: httpx.AsyncClient) -> None:
        self._client = client
        self._batch = asyncio.Lock()
        # Local ID, upstream ID, expiry. No tokens/emails/headers in cache.
        self._cache: dict[tuple[str, str, int], tuple[float, dict | None]] = {}
        # Last valid limits retained across refreshes, transient errors, and token renewals.
        self._stale: dict[tuple[str, str], tuple[float, dict]] = {}
        self._refresh_task: asyncio.Task[None] | None = None

    @staticmethod
    def _identity(a: UsageAccount) -> tuple[str, str, int]:
        return a.key, a.account_id, a.expires_at

    @staticmethod
    def _stale_key(a: UsageAccount) -> tuple[str, str]:
        return a.key, a.account_id

    def _cache_hit(self, a: UsageAccount) -> tuple[float, dict | None] | None:
        entry = self._cache.get(self._identity(a))
        return entry if entry and entry[0] > time.monotonic() else None

    def _valid_stale(self, a: UsageAccount, now: float) -> dict | None:
        if a.expires_at <= now:
            return None
        entry = self._stale.get(self._stale_key(a))
        if entry is None or time.monotonic() - entry[0] >= _STALE_TTL:
            return None
        return _active_windows(entry[1], now)

    def _prune(self, accounts: Mapping[str, UsageAccount]) -> None:
        allowed_cache = {self._identity(a) for a in accounts.values()}
        allowed_stale = {self._stale_key(a) for a in accounts.values()}
        mono = time.monotonic()
        self._cache = {k: v for k, v in self._cache.items() if k in allowed_cache}
        self._stale = {
            k: v for k, v in self._stale.items()
            if k in allowed_stale and mono - v[0] < _STALE_TTL
        }

    async def _probe(self, a: UsageAccount) -> None:
        key = self._identity(a)
        stale_key = self._stale_key(a)
        # Mark a short negative/in-flight slot so callers do not stampede upstream;
        # _format_accounts still falls back to valid _stale limits during this window.
        self._cache[key] = time.monotonic() + _SHORT_TTL, None
        if a.expires_at <= time.time():
            self._stale.pop(stale_key, None)
            return
        headers = {"Authorization": f"Bearer {a.access_token}", "ChatGPT-Account-ID": a.account_id}
        if a.fedramp:
            headers["X-OpenAI-Fedramp"] = "true"
        try:
            async with asyncio.timeout(_REQUEST_SECONDS):
                response = await self._client.get(
                    _URL, headers=headers, timeout=_REQUEST_SECONDS, follow_redirects=False,
                )
                now = time.time()
                if response.status_code == 429 or (response.status_code == 503 and "retry-after" in response.headers):
                    self._cache[key] = time.monotonic() + _retry_after(response.headers.get("retry-after"), now), None
                    return
                if response.status_code in (401, 403):
                    self._stale.pop(stale_key, None)
                response.raise_for_status()
                limits = _parse_windows(response.json(), now)
        except (httpx.HTTPError, TimeoutError, ValueError):
            return
        if limits:
            resets = [w["reset_at"] for w in limits.values() if w and w["reset_at"]]
            ttl = max(0.0, min([_POSITIVE_TTL, a.expires_at - now, *(max(_SHORT_TTL, r - now) for r in resets)]))
            mono = time.monotonic()
            self._cache[key] = mono + ttl, limits
            self._stale[stale_key] = mono, limits

    def _format_accounts(
        self, accounts: Mapping[str, UsageAccount], active_id: str | None, now: float
    ) -> dict:
        result = []
        for a in accounts.values():
            limits = None
            if a.expires_at > now:
                hit = self._cache_hit(a)
                cached = _active_windows(hit[1], now) if hit is not None else None
                limits = cached if cached is not None else self._valid_stale(a, now)
            result.append({
                "account_id": a.key, "email": a.email, "active": a.key == active_id,
                "limits": limits,
            })
        return {"accounts": result, "fetched_at": int(now * 1000)}

    async def _refresh_batch(
        self, snapshot: Callable[[], tuple[Mapping[str, UsageAccount], str | None]]
    ) -> None:
        try:
            async with asyncio.timeout(_BATCH_SECONDS), self._batch:
                accounts, active_id = snapshot()
                now = time.time()
                self._prune(accounts)
                # Active first, then accounts without valid stale limits, then stale ones.
                ordered = sorted(
                    (a for a in accounts.values() if a.expires_at > now and self._cache_hit(a) is None),
                    key=lambda a: (a.key != active_id, self._valid_stale(a, now) is not None),
                )
                pending = iter(ordered)

                async def worker() -> None:
                    for a in pending:
                        if self._cache_hit(a) is not None:
                            continue
                        await self._probe(a)

                async with asyncio.TaskGroup() as group:
                    for _ in range(min(_WORKERS, len(ordered))):
                        group.create_task(worker())
        except TimeoutError:
            pass

    def _schedule_background_refresh(
        self, snapshot: Callable[[], tuple[Mapping[str, UsageAccount], str | None]]
    ) -> None:
        if self._refresh_task is not None and not self._refresh_task.done():
            return

        async def run() -> None:
            try:
                await self._refresh_batch(snapshot)
            finally:
                self._refresh_task = None

        self._refresh_task = asyncio.get_running_loop().create_task(run())

    async def read(self, snapshot: Callable[[], tuple[Mapping[str, UsageAccount], str | None]]) -> dict:
        accounts, active_id = snapshot()
        now = time.time()
        self._prune(accounts)
        missing = [
            a for a in accounts.values()
            if a.expires_at > now and self._cache_hit(a) is None
        ]
        if missing and all(self._valid_stale(a, now) is not None for a in missing):
            # Serve last valid snapshot immediately and refresh in the background.
            self._schedule_background_refresh(snapshot)
            return self._format_accounts(accounts, active_id, now)
        if missing:
            await self._refresh_batch(snapshot)
        # Re-read metadata after await: logout and selection changes are reflected.
        accounts, active_id = snapshot()
        return self._format_accounts(accounts, active_id, time.time())
