"""FCC-owned ChatGPT credential lifecycle."""

import asyncio
import base64
import json
import logging
import os
import time
import uuid
from collections.abc import Awaitable
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import httpx

from free_claude_code.application.connected_accounts import (
    ConnectedAccountLoginMode,
    ConnectedAccountState,
    ConnectedAccountStatus,
)
from free_claude_code.config.paths import openai_auth_lock_path, openai_auth_path
from free_claude_code.core.interprocess_lock import InterprocessFileLock

from .account_usage import AccountUsageReader
from .login import (
    OPENAI_CODEX_ORIGINATOR,
    OPENAI_OAUTH_CLIENT_ID,
    OPENAI_REVOKE_URL,
    OPENAI_TOKEN_URL,
    AuthorizationGrant,
    BrowserAuthorization,
    OpenAILoginError,
    request_device_authorization,
    wait_for_device_grant,
)

REFRESH_EARLY_SECONDS = 5 * 60
_UNAUTHORIZED_REFRESH_TOTAL_ATTEMPTS = 2
_UNAUTHORIZED_REFRESH_RETRY_DELAY_SECONDS = 1.0
logger = logging.getLogger(__name__)


# Interactive admission must not spend a turn's latency budget polling accounts.
_QUOTA_PREFLIGHT_SECONDS = 1.5
_QuotaResult = tuple[bool | None, int | None]
_UNKNOWN_QUOTA: _QuotaResult = (None, None)


def _quota_result(limits: Any, now: float) -> _QuotaResult:
    """Return verified exhaustion and wall-clock reset in ms, never a retry interval."""
    if not isinstance(limits, dict):
        return _UNKNOWN_QUOTA
    windows = [limits[key] for key in ("primary_window", "secondary_window")
               if limits.get(key) is not None]
    valid = [w for w in windows if isinstance(w, dict) and
             type(w.get("used_percent")) in (int, float) and 0 <= w["used_percent"] <= 100]
    full = [w for w in valid if w["used_percent"] == 100]
    if full or limits.get("limit_reached") is True or limits.get("allowed") is False:
        resets = [w.get("reset_at") for w in full]
        # Both exhausted windows must reset before this account can work again.
        if (resets and len(valid) == len(windows) and all(
            type(t) is int and now < t <= 253402300799 for t in resets
        )):
            return True, max(resets) * 1000
        return True, None
    if limits.get("allowed") is True or (valid and len(valid) == len(windows)):
        return False, None
    return _UNKNOWN_QUOTA


class OpenAIReconnectRequired(RuntimeError):
    """The saved ChatGPT session is absent or no longer renewable."""


@dataclass(frozen=True, slots=True, repr=False)
class OpenAIAccess:
    """Current upstream authorization headers."""

    access_token: str
    account_id: str
    fedramp: bool
    local_id: str | None = None

    @property
    def key(self) -> str:
        return self.local_id or self.account_id


@dataclass(frozen=True, slots=True, repr=False)
class _Credentials:
    access_token: str
    refresh_token: str
    id_token: str
    account_id: str
    email: str | None
    expires_at: int
    fedramp: bool
    local_id: str | None = None

    @property
    def key(self) -> str:
        return self.local_id or self.account_id

    def user_id(self) -> str | None:
        claims = _optional_jwt_claims(self.access_token)
        auth = _mapping_claim(claims, "https://api.openai.com/auth")
        return _string_claim(auth, "chatgpt_user_id") or _string_claim(
            _jwt_claims(self.id_token), "sub"
        )

    @classmethod
    def from_tokens(
        cls,
        *,
        access_token: str,
        refresh_token: str,
        id_token: str,
    ) -> _Credentials:
        access_claims = _optional_jwt_claims(access_token)
        id_claims = _jwt_claims(id_token)
        auth_claims = _mapping_claim(
            access_claims, "https://api.openai.com/auth"
        ) or _mapping_claim(id_claims, "https://api.openai.com/auth")
        account_id = _string_claim(auth_claims, "chatgpt_account_id")
        if not account_id:
            raise OpenAILoginError(
                "OpenAI sign-in did not return a ChatGPT account identifier."
            )
        profile = _mapping_claim(id_claims, "https://api.openai.com/profile")
        email = _string_claim(id_claims, "email") or _string_claim(profile, "email")
        expires_at = _integer_claim(access_claims, "exp")
        if expires_at is None:
            expires_at = int(time.time()) + 8 * 24 * 60 * 60
        return cls(
            access_token=access_token,
            refresh_token=refresh_token,
            id_token=id_token,
            account_id=account_id,
            email=email,
            expires_at=expires_at,
            fedramp=auth_claims.get("chatgpt_account_is_fedramp") is True,
        )

    @classmethod
    def from_json(cls, payload: Any) -> _Credentials:
        if not isinstance(payload, dict):
            raise ValueError("credential document must be an object")
        required = ("access_token", "refresh_token", "id_token", "account_id")
        values = {key: payload.get(key) for key in required}
        if not all(isinstance(value, str) and value for value in values.values()):
            raise ValueError("credential document is missing a token field")
        expires_at = payload.get("expires_at")
        if not isinstance(expires_at, int) or isinstance(expires_at, bool):
            raise ValueError("credential document is missing expires_at")
        id_claims = _jwt_claims(values["id_token"])
        profile = _mapping_claim(id_claims, "https://api.openai.com/profile")
        email = _string_claim(id_claims, "email") or _string_claim(profile, "email")
        return cls(
            access_token=values["access_token"],
            refresh_token=values["refresh_token"],
            id_token=values["id_token"],
            account_id=values["account_id"],
            local_id=_string_claim(payload, "local_id"),
            email=email if isinstance(email, str) else None,
            expires_at=expires_at,
            fedramp=payload.get("fedramp") is True,
        )

    def as_json(self) -> dict[str, Any]:
        return {
            "access_token": self.access_token,
            "refresh_token": self.refresh_token,
            "id_token": self.id_token,
            "account_id": self.account_id,
            "local_id": self.local_id,
            "expires_at": self.expires_at,
            "fedramp": self.fedramp,
        }


def _read_saved_store(path: Path) -> tuple[dict[str, _Credentials], str | None]:
    if not path.is_file():
        return {}, None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("credential document must be an object")
        version = payload.get("version")
        if version == 1:
            creds = _Credentials.from_json(payload.get("credentials"))
            return {creds.key: creds}, creds.key
        if version == 2:
            raw_accounts = payload.get("accounts")
            if not isinstance(raw_accounts, list):
                raise ValueError("credential document is missing accounts list")
            accounts: dict[str, _Credentials] = {}
            for entry in raw_accounts:
                creds = _Credentials.from_json(entry)
                accounts[creds.key] = creds
            active_id = payload.get("active_account_id")
            if not isinstance(active_id, str) or active_id not in accounts:
                active_id = next(iter(accounts), None)
            return accounts, active_id
        raise ValueError("credential document has an unsupported schema")
    except (OSError, json.JSONDecodeError, OpenAILoginError, ValueError) as exc:
        raise ValueError("OpenAI credential file is invalid") from exc


def _read_saved_credentials(path: Path) -> _Credentials | None:
    accounts, active_id = _read_saved_store(path)
    if not accounts:
        return None
    if active_id and active_id in accounts:
        return accounts[active_id]
    return next(iter(accounts.values()))


def saved_connection_state() -> str:
    """Inspect saved credentials without creating a client or refreshing tokens."""
    try:
        return (
            "connected"
            if _read_saved_credentials(openai_auth_path())
            else "disconnected"
        )
    except OSError, ValueError:
        return "unavailable"


class OpenAIAuthManager:
    """Own credentials, interactive login, refresh, and revocation."""

    provider_id = "openai"

    def __init__(
        self,
        *,
        proxy: str | None = None,
        credential_path: Path | None = None,
        lock_path: Path | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._credential_path = credential_path or openai_auth_path()
        self._lock_path = lock_path or openai_auth_lock_path()
        self._client = client or httpx.AsyncClient(
            proxy=proxy,
            timeout=httpx.Timeout(30.0),
            headers={"originator": OPENAI_CODEX_ORIGINATOR},
        )
        self._owns_client = client is None
        self._account_usage = AccountUsageReader(self._client)
        self._accounts: dict[str, _Credentials] = {}
        self._active_account_id: str | None = None
        self._cooldowns: dict[str, float] = {}
        self._preflight_lock = asyncio.Lock()
        # Only non-secret account metadata survives a probe. Never retain tokens here.
        self._quota_evidence: dict[str, tuple[tuple[str, int], float, _QuotaResult]] = {}
        self._revision = 0
        self._operation_lock = asyncio.Lock()
        self._state_lock = asyncio.Lock()
        self._login_task: asyncio.Task[None] | None = None
        self._browser_login: BrowserAuthorization | None = None
        self._attempt_id: str | None = None
        self._mode: ConnectedAccountLoginMode | None = None
        self._authorization_url: str | None = None
        self._verification_url: str | None = None
        self._user_code: str | None = None
        self._expires_at: int | None = None
        self._last_error: str | None = None
        self._closed = False
        try:
            self._accounts, self._active_account_id = self._read_store()
        except ValueError:
            self._last_error = (
                "Saved OpenAI credentials are invalid. Disconnect and sign in again."
            )
        if self._credentials is not None:
            self._revision = 1

    @property
    def _credentials(self) -> _Credentials | None:
        if self._active_account_id and self._active_account_id in self._accounts:
            return self._accounts[self._active_account_id]
        return next(iter(self._accounts.values()), None)

    def is_connected(self) -> bool:
        """Return whether renewable credentials are present."""

        return self._credentials is not None

    def connected_provider_ids(self) -> tuple[str, ...]:
        """Return the provider availability contributed by this manager."""

        return (self.provider_id,) if self.is_connected() else ()

    def status(self) -> ConnectedAccountStatus:
        """Return a credential-free snapshot."""

        credentials = self._credentials
        active_id = credentials.key if credentials is not None else None
        connecting = self._login_task is not None and not self._login_task.done()
        if connecting:
            state = ConnectedAccountState.CONNECTING
        elif self._last_error:
            state = ConnectedAccountState.ERROR
        elif credentials is not None:
            state = ConnectedAccountState.CONNECTED
        else:
            state = ConnectedAccountState.DISCONNECTED
        account_summaries = tuple(
            {
                "account_id": acct.key,
                "email": acct.email,
                "active": acct.key == active_id,
            }
            for acct in self._accounts.values()
        )
        return ConnectedAccountStatus(
            provider_id=self.provider_id,
            state=state,
            connected=credentials is not None,
            revision=self._revision,
            attempt_id=self._attempt_id if connecting else None,
            email=credentials.email if credentials is not None else None,
            mode=self._mode if connecting else None,
            authorization_url=self._authorization_url if connecting else None,
            verification_url=self._verification_url if connecting else None,
            user_code=self._user_code if connecting else None,
            expires_at=self._expires_at if connecting else None,
            message=self._last_error,
            default_login_mode=ConnectedAccountLoginMode.BROWSER,
            supports_multi_account=True,
            active_account_id=active_id,
            accounts=account_summaries,
        )

    async def start_login(
        self, mode: ConnectedAccountLoginMode
    ) -> ConnectedAccountStatus:
        """Start browser PKCE or device authorization without exposing secrets."""

        async with self._operation_lock:
            async with self._state_lock:
                self._ensure_open()
                if self._login_task is not None and not self._login_task.done():
                    return self.status()
                self._clear_attempt()
                self._last_error = None
                self._attempt_id = f"login_{uuid.uuid4().hex}"
                self._mode = mode
            browser: BrowserAuthorization | None = None
            device = None
            try:
                if mode is ConnectedAccountLoginMode.BROWSER:
                    browser = await BrowserAuthorization.start()
                else:
                    device = await request_device_authorization(self._client)
                async with self._state_lock:
                    if browser is not None:
                        self._browser_login = browser
                        self._authorization_url = browser.auth_url
                        self._expires_at = int(time.time()) + 15 * 60
                        self._login_task = asyncio.create_task(
                            self._complete_browser_login(browser),
                            name="openai-browser-login",
                        )
                    else:
                        assert device is not None
                        self._verification_url = device.verification_url
                        self._user_code = device.user_code
                        self._expires_at = device.expires_at
                        self._login_task = asyncio.create_task(
                            self._complete_login(
                                wait_for_device_grant(self._client, device)
                            ),
                            name="openai-device-login",
                        )
                    return self.status()
            except asyncio.CancelledError:
                if browser is not None:
                    with suppress(Exception):
                        await browser.close()
                async with self._state_lock:
                    self._clear_attempt()
                raise
            except Exception:
                if browser is not None:
                    with suppress(Exception):
                        await browser.close()
                async with self._state_lock:
                    self._clear_attempt()
                    self._last_error = "OpenAI sign-in could not start."
                raise

    async def cancel_login(self) -> ConnectedAccountStatus:
        """Cancel a pending login while preserving current credentials."""

        async with self._operation_lock:
            async with self._state_lock:
                login = self._detach_login_locked()
                self._last_error = None
            await self._close_detached_login(*login)
            return self.status()

    async def select_account(self, account_id: str) -> ConnectedAccountStatus:
        """Switch the active OpenAI OAuth account."""

        async with self._operation_lock:
            async with self._state_lock:
                self._ensure_open()
                if account_id not in self._accounts:
                    raise KeyError(f"Unknown OpenAI account: {account_id}")
                self._active_account_id = account_id
                self._cooldowns.pop(account_id, None)
                await self._write_store(dict(self._accounts), self._active_account_id)
                self._revision += 1
                self._last_error = None
                return self.status()

    async def disconnect(self, account_id: str | None = None) -> ConnectedAccountStatus:
        """Best-effort revoke, then remove one or all FCC-owned credentials."""

        async with self._operation_lock:
            async with self._state_lock:
                self._ensure_open()
                login = self._detach_login_locked()
            await self._close_detached_login(*login)
            async with self._state_lock:
                if account_id is not None:
                    target = self._accounts.pop(account_id, None)
                    targets = [target] if target is not None else []
                    if self._active_account_id == account_id:
                        self._active_account_id = next(iter(self._accounts), None)
                else:
                    targets = list(self._accounts.values())
                    self._accounts.clear()
                    self._active_account_id = None
                for credentials in targets:
                    with suppress(httpx.HTTPError):
                        await self._client.post(
                            OPENAI_REVOKE_URL,
                            json={
                                "client_id": OPENAI_OAUTH_CLIENT_ID,
                                "token": credentials.refresh_token,
                                "token_type_hint": "refresh_token",
                            },
                        )
                if self._accounts:
                    await self._write_store(dict(self._accounts), self._active_account_id)
                else:
                    await self._delete_credentials()
                self._revision += 1
                self._last_error = None
                return self.status()

    async def usage_windows(self) -> dict:
        access = await self.access()
        for attempt in range(2):
            headers = {"Authorization": f"Bearer {access.access_token}",
                       "ChatGPT-Account-ID": access.account_id}
            if access.fedramp:
                headers["X-OpenAI-Fedramp"] = "true"
            response = await self._client.get(
                "https://chatgpt.com/backend-api/wham/usage", headers=headers,
                timeout=10, follow_redirects=False,
            )
            if response.status_code != 401 or attempt:
                break
            access = await self.recover_unauthorized(access.access_token)
        response.raise_for_status()
        limits = response.json().get("rate_limit") or {}
        windows = {}
        for name in ("primary_window", "secondary_window"):
            window = limits.get(name) or {}
            label = {18000: "five_hour", 604800: "weekly"}.get(window.get("limit_window_seconds"))
            used = window.get("used_percent")
            reset = window.get("reset_at")
            if label and type(used) in (int, float) and 0 <= used <= 100:
                windows[label] = {"remaining": 100 - used,
                                  "reset_at": reset if type(reset) is int and reset > 0 else None}
        return windows

    async def usage_accounts(self) -> dict:
        def snapshot() -> tuple[dict[str, _Credentials], str | None]:
            if self._closed:
                return {}, None
            active = self._credentials
            return self._accounts.copy(), active.key if active is not None else None

        return await self._account_usage.read(snapshot)

    def _remember_quota(
        self, credentials: _Credentials, result: _QuotaResult, *, ttl: float | None = None
    ) -> None:
        if self._accounts.get(credentials.key) is not credentials:
            return
        if ttl is None:
            # Unknown telemetry should not stall every send; availability is also brief.
            ttl = 5 if result[0] is None else 15
            if result[1] is not None:
                ttl = max(0, min(300, result[1] / 1000 - time.time()))
        identity = (credentials.account_id, credentials.expires_at)
        self._quota_evidence[credentials.key] = (identity, time.monotonic() + ttl, result)

    async def new_turn_quota(self) -> _QuotaResult:
        """Read usage only. Unknown (including timeout) is not a quota rejection."""
        try:
            async with asyncio.timeout(_QUOTA_PREFLIGHT_SECONDS), self._preflight_lock:
                if self._closed or not self._accounts:
                    return _UNKNOWN_QUOTA
                accounts = self._accounts.copy()
                for stale in self._quota_evidence.keys() - accounts.keys():
                    del self._quota_evidence[stale]
                results = []
                # Normally the active account answers in a single cached lookup/GET.
                for c in sorted(accounts.values(), key=lambda x: x.key != self._active_account_id):
                    cached = self._quota_evidence.get(c.key)
                    if (cached and cached[0] == (c.account_id, c.expires_at)
                            and cached[1] > time.monotonic()
                            and (cached[2][1] is None or cached[2][1] > time.time() * 1000)):
                        result = cached[2]
                    elif c.expires_at <= time.time():
                        result = _UNKNOWN_QUOTA  # Never refresh credentials just for admission.
                    else:
                        # Cache an indeterminate outcome first so timeout/cancel cannot cause
                        # back-to-back slow usage probes. No inference/credential store changes.
                        result = _UNKNOWN_QUOTA
                        self._remember_quota(c, result)
                        headers = {"Authorization": f"Bearer {c.access_token}",
                                   "ChatGPT-Account-ID": c.account_id}
                        if c.fedramp:
                            headers["X-OpenAI-Fedramp"] = "true"
                        try:
                            response = await self._client.get(
                                "https://chatgpt.com/backend-api/wham/usage", headers=headers,
                                timeout=_QUOTA_PREFLIGHT_SECONDS, follow_redirects=False,
                            )
                            if response.status_code == 429:
                                # Throttling the telemetry endpoint is not inference quota.
                                try:
                                    retry = int(response.headers.get("retry-after", "60"))
                                except ValueError:
                                    retry = 60
                                self._remember_quota(c, result, ttl=max(60, min(retry, 86400)))
                            else:
                                response.raise_for_status()
                                data = response.json()
                                if isinstance(data, dict):
                                    result = _quota_result(data.get("rate_limit"), time.time())
                                self._remember_quota(c, result)
                        except (httpx.HTTPError, ValueError):
                            pass
                    if self._accounts.get(c.key) is not c or self._closed:
                        return _UNKNOWN_QUOTA
                    if result[0] is False:
                        if self._cooldowns.get(c.key, 0) <= time.time():
                            return result
                        result = _UNKNOWN_QUOTA
                    results.append(result)
                if (accounts != self._accounts or any(r[0] is not True for r in results)):
                    return _UNKNOWN_QUOTA
                # Across accounts, the first available account can serve the turn.
                resets = [r[1] for r in results if r[1] is not None]
                if len(resets) == len(results) and min(resets) > time.time() * 1000:
                    return True, min(resets)
                return True, None
        except TimeoutError:
            return _UNKNOWN_QUOTA

    async def quota_resume_delay(self) -> float | None:
        """Check existing account availability without generating inference.

        None means a provider usage check confirmed availability. Otherwise
        return the delay before the next check, respecting known reset times.
        Never clear a provider-imposed cooldown to resume a waiting turn.
        """
        async with self._state_lock:
            self._ensure_open()
            now = time.time()
            keys = list(self._accounts)
            if self._active_account_id in keys:
                keys.remove(self._active_account_id)
                keys.insert(0, self._active_account_id)
            delays = []
            for key in keys:
                deadline = self._cooldowns.get(key, 0.0)
                if deadline > now:
                    delays.append(deadline - now)
                    continue
                credentials = self._accounts.get(key)
                if credentials is None:
                    continue
                try:
                    if credentials.expires_at <= int(time.time()) + REFRESH_EARLY_SECONDS:
                        credentials = await self._refresh_locked(credentials)
                    headers = {
                        "Authorization": f"Bearer {credentials.access_token}",
                        "ChatGPT-Account-ID": credentials.account_id,
                    }
                    if credentials.fedramp:
                        headers["X-OpenAI-Fedramp"] = "true"
                    response = await self._client.get(
                        "https://chatgpt.com/backend-api/wham/usage",
                        headers=headers, timeout=10, follow_redirects=False,
                    )
                    if response.status_code == 429:
                        try:
                            delay = max(60.0, float(response.headers.get("retry-after", "60")))
                        except ValueError:
                            delay = 60.0
                        self._remember_quota(credentials, _UNKNOWN_QUOTA, ttl=delay)
                        self._cooldowns[key] = time.time() + delay
                        delays.append(delay)
                        continue
                    response.raise_for_status()
                    limits = response.json().get("rate_limit") or {}
                    if not isinstance(limits, dict):
                        raise ValueError("Invalid quota information")
                    self._remember_quota(credentials, _quota_result(limits, time.time()))
                    windows = [limits.get(name) for name in ("primary_window", "secondary_window")]
                    windows = [w for w in windows if isinstance(w, dict)
                               and type(w.get("used_percent")) in (int, float)
                               and 0 <= w["used_percent"] <= 100]
                    exhausted = [w for w in windows if w["used_percent"] >= 100]
                    allowed = limits.get("allowed")
                    if limits.get("limit_reached") is True or allowed is False or exhausted:
                        reset_delays = [float(w["reset_at"]) - time.time() for w in exhausted
                                        if type(w.get("reset_at")) in (int, float)]
                        delay = max([60.0, *reset_delays])
                        self._cooldowns[key] = time.time() + delay
                        delays.append(delay)
                        continue
                    if allowed is not True and not windows:
                        delays.append(60.0)
                        continue
                    if self._active_account_id != key:
                        await self._write_store(dict(self._accounts), key)
                        self._active_account_id = key
                        self._revision += 1
                    return None
                except (httpx.HTTPError, ValueError, OpenAIReconnectRequired):
                    delays.append(60.0)
            # A small bounded interval permits accounts that are legitimately
            # reconnected to become visible; cooling accounts are not probed.
            return max(1.0, min([60.0, *delays]))

    async def seconds_until_account_available(self) -> float | None:
        """Return the shortest remaining cooldown across saved accounts."""

        async with self._state_lock:
            if not self._accounts:
                return None
            now = time.time()
            return max(
                0.0,
                min(self._cooldowns.get(key, 0.0) for key in self._accounts) - now,
            )

    async def rotate_on_rate_limit(
        self,
        exhausted_account_id: str,
        *,
        exclude_account_ids: frozenset[str] = frozenset(),
        cooldown_seconds: float | None = None,
    ) -> OpenAIAccess | None:
        """Rotate to another saved OpenAI account when the current one hits its limit."""

        async with self._state_lock:
            self._ensure_open()
            now = time.time()
            ttl = 900.0
            if cooldown_seconds is not None and cooldown_seconds > 0:
                ttl = max(30.0, float(cooldown_seconds))
            if exhausted_account_id:
                cached = self._quota_evidence.get(exhausted_account_id)
                if cached and cached[2][0] is False:
                    del self._quota_evidence[exhausted_account_id]
                self._cooldowns[exhausted_account_id] = max(
                    now + ttl, self._cooldowns.get(exhausted_account_id, 0.0)
                )
            excluded = set(exclude_account_ids)
            if exhausted_account_id:
                excluded.add(exhausted_account_id)
            chosen = next(
                (acct for acct in self._accounts.values()
                 if acct.key not in excluded and self._cooldowns.get(acct.key, 0.0) <= now),
                None,
            )
            if chosen is None:
                return None
            self._active_account_id = chosen.key
            self._last_error = None
            self._revision += 1
            await self._write_store(dict(self._accounts), self._active_account_id)
            if chosen.expires_at <= int(now) + REFRESH_EARLY_SECONDS:
                chosen = await self._refresh_locked(chosen)
            logger.info(
                "Auto-rotated OpenAI account after usage/rate limit (cooldown %.0fs)",
                ttl,
            )
            return OpenAIAccess(
                access_token=chosen.access_token,
                account_id=chosen.account_id,
                fedramp=chosen.fedramp,
                local_id=chosen.local_id,
            )

    async def access(self, *, force_refresh: bool = False) -> OpenAIAccess:
        """Return current request headers, refreshing once before expiry."""

        async with self._state_lock:
            self._ensure_open()
            credentials = self._credentials
            if credentials is None:
                raise OpenAIReconnectRequired(
                    "Connect an OpenAI ChatGPT account in the FCC Admin UI."
                )
            if force_refresh:
                credentials = await self._refresh_locked(credentials)
            elif credentials.expires_at <= int(time.time()) + REFRESH_EARLY_SECONDS:
                try:
                    credentials = await self._refresh_locked(credentials)
                except httpx.HTTPError as exc:
                    if not _is_transient_refresh_error(exc):
                        raise
            return OpenAIAccess(
                access_token=credentials.access_token,
                account_id=credentials.account_id,
                fedramp=credentials.fedramp,
                local_id=credentials.local_id,
            )

    async def recover_unauthorized(self, rejected_token: str) -> OpenAIAccess:
        """Reload cross-process state, then recover one rejected access token."""

        async with self._state_lock:
            current = self._credentials
            reloaded_accounts, reloaded_active = await asyncio.to_thread(self._read_store)
            if reloaded_accounts:
                self._accounts = reloaded_accounts
                if reloaded_active in reloaded_accounts:
                    self._active_account_id = reloaded_active
                elif self._active_account_id not in reloaded_accounts:
                    self._active_account_id = next(iter(reloaded_accounts), None)
                current = self._credentials
            if current is None:
                raise OpenAIReconnectRequired(
                    "OpenAI credentials are no longer available. Reconnect in Admin."
                )
            if current.access_token != rejected_token:
                return OpenAIAccess(
                    current.access_token, current.account_id, current.fedramp, current.local_id
                )
            refreshed = await self._recover_refresh_locked(current)
            return OpenAIAccess(
                refreshed.access_token, refreshed.account_id, refreshed.fedramp, refreshed.local_id
            )

    async def _recover_refresh_locked(self, current: _Credentials) -> _Credentials:
        """Retry one transient reactive refresh without repeating a provider call."""
        for attempt in range(_UNAUTHORIZED_REFRESH_TOTAL_ATTEMPTS):
            try:
                return await self._refresh_locked(current)
            except asyncio.CancelledError:
                raise
            except httpx.HTTPError as error:
                if (
                    not _is_transient_refresh_error(error)
                    or attempt + 1 == _UNAUTHORIZED_REFRESH_TOTAL_ATTEMPTS
                ):
                    raise
                await asyncio.sleep(_UNAUTHORIZED_REFRESH_RETRY_DELAY_SECONDS)
        raise RuntimeError("OpenAI refresh recovery ended without an outcome")

    async def close(self) -> None:
        """Cancel login resources and close the owned HTTP client."""

        async with self._operation_lock:
            async with self._state_lock:
                if self._closed:
                    return
                self._closed = True
                login = self._detach_login_locked()
            await self._close_detached_login(*login)
            if self._owns_client:
                await self._client.aclose()

    async def _complete_browser_login(self, browser: BrowserAuthorization) -> None:
        try:
            await self._complete_login(browser.wait())
        finally:
            await browser.close()

    async def _complete_login(
        self, grant_awaitable: Awaitable[AuthorizationGrant]
    ) -> None:
        try:
            grant = await grant_awaitable
            credentials = await self._exchange_code(grant)
            async with self._state_lock:
                updated = dict(self._accounts)
                # Different members can share the same upstream workspace ID.
                user = credentials.user_id()
                for saved in updated.values():
                    if saved.account_id != credentials.account_id:
                        continue
                    other = saved.user_id()
                    if user and other:
                        same = user == other
                    else:
                        same = bool(saved.email and saved.email == credentials.email)
                    if same:
                        credentials = replace(credentials, local_id=saved.local_id)
                        break
                else:
                    if credentials.account_id in updated:
                        credentials = replace(credentials, local_id=uuid.uuid4().hex)
                updated[credentials.key] = credentials
                await self._write_store(updated, credentials.key)
                self._accounts = updated
                self._active_account_id = credentials.key
                self._revision += 1
                self._last_error = None
        except asyncio.CancelledError:
            raise
        except Exception:
            async with self._state_lock:
                self._last_error = (
                    "OpenAI sign-in failed. Retry or use the device-code option."
                )
        finally:
            async with self._state_lock:
                if self._login_task is asyncio.current_task():
                    self._login_task = None
                    self._browser_login = None
                    self._clear_attempt()

    async def _exchange_code(self, grant: AuthorizationGrant) -> _Credentials:
        response = await self._client.post(
            OPENAI_TOKEN_URL,
            data={
                "grant_type": "authorization_code",
                "client_id": OPENAI_OAUTH_CLIENT_ID,
                "code": grant.code,
                "redirect_uri": grant.redirect_uri,
                "code_verifier": grant.code_verifier,
            },
        )
        response.raise_for_status()
        payload = response.json()
        return _credentials_from_token_response(payload)

    async def _refresh_locked(self, current: _Credentials) -> _Credentials:
        file_lock = InterprocessFileLock(self._lock_path)
        acquired = await asyncio.to_thread(file_lock.acquire, wait=True, timeout=30.0)
        if not acquired:
            raise OpenAIReconnectRequired(
                "Timed out waiting for another FCC process to refresh OpenAI."
            )
        try:
            reloaded_accounts, reloaded_active = await asyncio.to_thread(self._read_store)
            reloaded = reloaded_accounts.get(current.key)
            if reloaded is not None and (
                reloaded != current
                and reloaded.expires_at > int(time.time()) + REFRESH_EARLY_SECONDS
            ):
                self._accounts = reloaded_accounts
                if reloaded_active in reloaded_accounts:
                    self._active_account_id = reloaded_active
                return reloaded
            response = await self._client.post(
                OPENAI_TOKEN_URL,
                json={
                    "grant_type": "refresh_token",
                    "client_id": OPENAI_OAUTH_CLIENT_ID,
                    "refresh_token": current.refresh_token,
                },
            )
            if response.status_code in {400, 401, 403}:
                self._accounts.pop(current.key, None)
                if self._active_account_id == current.key:
                    self._active_account_id = next(iter(self._accounts), None)
                if self._accounts:
                    await asyncio.to_thread(
                        self._write_store_unlocked,
                        dict(self._accounts),
                        self._active_account_id,
                    )
                else:
                    await asyncio.to_thread(self._delete_credentials_unlocked)
                self._revision += 1
                self._last_error = (
                    "OpenAI sign-in expired. Reconnect the account in Admin."
                )
                raise OpenAIReconnectRequired(self._last_error)
            response.raise_for_status()
            payload = response.json()
            refreshed = _credentials_from_token_response(payload, previous=current)
            refreshed = replace(refreshed, local_id=current.key)
            self._accounts[current.key] = refreshed
            if self._active_account_id is None:
                self._active_account_id = current.key
            await asyncio.to_thread(
                self._write_store_unlocked,
                dict(self._accounts),
                self._active_account_id,
            )
            self._revision += 1
            return refreshed
        finally:
            await asyncio.to_thread(file_lock.release)

    async def _write_store(
        self, accounts: dict[str, _Credentials], active_account_id: str | None
    ) -> None:
        file_lock = InterprocessFileLock(self._lock_path)
        acquired = await asyncio.to_thread(file_lock.acquire, wait=True, timeout=30.0)
        if not acquired:
            raise OpenAILoginError("Could not lock the OpenAI credential file.")
        try:
            await asyncio.to_thread(
                self._write_store_unlocked, accounts, active_account_id
            )
        finally:
            await asyncio.to_thread(file_lock.release)

    def _write_store_unlocked(
        self, accounts: dict[str, _Credentials], active_account_id: str | None
    ) -> None:
        path = self._credential_path
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if os.name != "nt":
            os.chmod(path.parent, 0o700)
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            temporary.write_text(
                json.dumps(
                    {
                        "version": 2,
                        "active_account_id": active_account_id,
                        "accounts": [acct.as_json() for acct in accounts.values()],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            os.chmod(temporary, 0o600)
            os.replace(temporary, path)
            os.chmod(path, 0o600)
        finally:
            temporary.unlink(missing_ok=True)

    async def _delete_credentials(self) -> None:
        file_lock = InterprocessFileLock(self._lock_path)
        acquired = await asyncio.to_thread(file_lock.acquire, wait=True, timeout=30.0)
        if not acquired:
            raise OpenAIReconnectRequired("Could not lock the OpenAI credential file.")
        try:
            await asyncio.to_thread(self._delete_credentials_unlocked)
        finally:
            await asyncio.to_thread(file_lock.release)

    def _delete_credentials_unlocked(self) -> None:
        self._credential_path.unlink(missing_ok=True)

    def _read_store(self) -> tuple[dict[str, _Credentials], str | None]:
        return _read_saved_store(self._credential_path)

    def _read_credentials(self) -> _Credentials | None:
        return _read_saved_credentials(self._credential_path)

    def _detach_login_locked(
        self,
    ) -> tuple[asyncio.Task[None] | None, BrowserAuthorization | None]:
        task = self._login_task
        browser = self._browser_login
        self._login_task = None
        self._browser_login = None
        self._clear_attempt()
        return task, browser

    @staticmethod
    async def _close_detached_login(
        task: asyncio.Task[None] | None,
        browser: BrowserAuthorization | None,
    ) -> None:
        if task is not None and not task.done():
            task.cancel()
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)
        if browser is not None:
            await browser.close()

    def _clear_attempt(self) -> None:
        self._attempt_id = None
        self._mode = None
        self._authorization_url = None
        self._verification_url = None
        self._user_code = None
        self._expires_at = None

    def _ensure_open(self) -> None:
        if self._closed:
            raise OpenAIReconnectRequired("OpenAI authentication is shutting down.")


def _credentials_from_token_response(
    payload: Any,
    *,
    previous: _Credentials | None = None,
) -> _Credentials:
    if not isinstance(payload, dict):
        raise OpenAILoginError("OpenAI returned an invalid token response.")
    access_token = payload.get("access_token")
    refresh_token = payload.get("refresh_token")
    id_token = payload.get("id_token")
    if previous is not None:
        access_token = access_token or previous.access_token
        refresh_token = refresh_token or previous.refresh_token
        id_token = id_token or previous.id_token
    if not all(
        isinstance(value, str) and value
        for value in (access_token, refresh_token, id_token)
    ):
        raise OpenAILoginError("OpenAI token response is missing credentials.")
    return _Credentials.from_tokens(
        access_token=access_token,
        refresh_token=refresh_token,
        id_token=id_token,
    )


def _jwt_claims(token: str) -> dict[str, Any]:
    try:
        encoded = token.split(".")[1]
        encoded += "=" * (-len(encoded) % 4)
        payload = json.loads(base64.urlsafe_b64decode(encoded))
    except (IndexError, ValueError, json.JSONDecodeError) as exc:
        raise OpenAILoginError("OpenAI returned an invalid identity token.") from exc
    if not isinstance(payload, dict):
        raise OpenAILoginError("OpenAI returned invalid identity claims.")
    return payload


def _optional_jwt_claims(token: str) -> dict[str, Any]:
    try:
        return _jwt_claims(token)
    except OpenAILoginError:
        return {}


def _mapping_claim(payload: dict[str, Any], key: str) -> dict[str, Any]:
    value = payload.get(key)
    return value if isinstance(value, dict) else {}


def _string_claim(payload: dict[str, Any], key: str) -> str | None:
    value = payload.get(key)
    return value if isinstance(value, str) and value else None


def _integer_claim(payload: dict[str, Any], key: str) -> int | None:
    value = payload.get(key)
    return value if isinstance(value, int) else None


def _is_transient_refresh_error(error: httpx.HTTPError) -> bool:
    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code == 429 or error.response.status_code >= 500
    return isinstance(error, httpx.TransportError)
