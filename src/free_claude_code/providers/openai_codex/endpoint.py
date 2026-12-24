"""Request-scoped subscription credentials for the Codex backend."""

import asyncio
from collections.abc import Mapping

from free_claude_code.core import rate_limit_wait
from free_claude_code.core.failures import ExecutionFailure, FailureKind
from free_claude_code.providers.endpoint_types import HttpEndpoint

from .auth import OpenAIAccess, OpenAIAuthManager, OpenAIReconnectRequired

_MAX_RATE_LIMIT_WAIT_SECONDS = 1800.0


class CodexEndpointContext:
    """Borrow credentials and recover the token rejected by this request."""

    def __init__(
        self,
        auth: OpenAIAuthManager,
        *,
        base_url: str,
        headers: Mapping[str, str],
        session_id: str | None = None,
        wait_scope: tuple[str, str, str] | None = None,
    ) -> None:
        self._auth = auth
        self._wait_scope = wait_scope
        self._base_url = base_url
        self._headers = dict(headers)
        if session_id is not None:
            self._headers.update(
                {"session_id": session_id, "Accept": "text/event-stream"}
            )
        self._access: OpenAIAccess | None = None
        self._tried_accounts: set[str] = set()
        self._pending_rotation = False

    async def rotate_on_rate_limit(self, *, cooldown_seconds: float | None = None) -> bool:
        if self._access is None:
            return False
        try:
            await rate_limit_wait.report(self._wait_scope, 0)
            rotated = await self._auth.rotate_on_rate_limit(
                self._access.key,
                exclude_account_ids=frozenset(self._tried_accounts),
                cooldown_seconds=cooldown_seconds,
            )
            if rotated is None:
                # No other account is free: wait for the soonest cooldown to end,
                # then take whichever account is ready.
                waited = 0.0
                while waited < _MAX_RATE_LIMIT_WAIT_SECONDS:
                    remaining = await self._auth.seconds_until_account_available()
                    if remaining is None:
                        return False
                    await rate_limit_wait.report(self._wait_scope, max(1.0, remaining))
                    delay = min(max(remaining, 1.0), 30.0)
                    await asyncio.sleep(delay)
                    waited += delay
                    if remaining <= delay:
                        break
                else:
                    return False
                await rate_limit_wait.report(self._wait_scope, 0)
                rotated = await self._auth.rotate_on_rate_limit(
                    "", cooldown_seconds=cooldown_seconds
                )
                if rotated is None:
                    return False
            self._access = rotated
            self._pending_rotation = True
            return True
        finally:
            await rate_limit_wait.report(self._wait_scope, None)

    async def endpoint(self, *, force_refresh: bool = False) -> HttpEndpoint:
        try:
            if force_refresh:
                if self._access is None:
                    raise RuntimeError("Codex recovery requires a rejected credential.")
                access = await self._auth.recover_unauthorized(
                    self._access.access_token
                )
            elif self._pending_rotation and self._access is not None:
                access = self._access
            else:
                access = await self._auth.access()
        except OpenAIReconnectRequired as error:
            raise ExecutionFailure(
                FailureKind.AUTHENTICATION, 401, str(error), False
            ) from error
        self._access = access
        self._pending_rotation = False
        self._tried_accounts.add(access.key)
        headers = {
            **self._headers,
            "Authorization": f"Bearer {access.access_token}",
            "ChatGPT-Account-ID": access.account_id,
        }
        if access.fedramp:
            headers["X-OpenAI-Fedramp"] = "true"
        return HttpEndpoint(self._base_url, headers, account_id=access.account_id)
