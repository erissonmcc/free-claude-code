"""Shared request correction and authentication recovery decisions."""

import time
from collections.abc import Callable, Mapping
from typing import Any

from free_claude_code.core.failures import ExecutionFailure, FailureKind
from free_claude_code.core.history_replay import HistoryProtocol
from free_claude_code.core.json_types import JsonObject
from free_claude_code.providers.admission import (
    ProviderAttempt,
    ProviderCorrectionAction,
    ProviderExecution,
    ProviderOperationKind,
)
from free_claude_code.providers.endpoint import RequestEndpoint
from free_claude_code.providers.history_replay import history_retry_body
from free_claude_code.providers.reasoning_compatibility import ReasoningCorrection
from free_claude_code.providers.stream_recovery import RecoveryController


class RequestRecovery:
    """Authorize shared corrections within one execution and public stream."""

    def __init__(
        self,
        execution: ProviderExecution,
        *,
        endpoint: RequestEndpoint | None = None,
        stream: RecoveryController | None = None,
    ) -> None:
        self._execution = execution
        self._endpoint = endpoint
        self._stream = stream
        self._refreshed = False

    @property
    def execution(self) -> ProviderExecution:
        return self._execution

    @property
    def _committed(self) -> bool:
        return self._stream is not None and self._stream.committed

    async def _authorize(self, error: Exception, attempt: ProviderAttempt) -> bool:
        return (
            self.execution.can_attempt
            if attempt.accepted
            else await attempt.correct(error) is ProviderCorrectionAction.RETRY
        )

    async def retry_authentication(
        self, error: Exception, auth_status: int | None, attempt: ProviderAttempt
    ) -> bool:
        if (
            self._endpoint is None
            or auth_status not in {401, 403}
            or self._refreshed
            or self._committed
        ):
            return False
        if not await self._authorize(error, attempt):
            return False
        self._refreshed = True
        self._endpoint.request_refresh()
        return True

    async def retry_rate_limit_rotation(
        self, error: Exception, attempt: ProviderAttempt
    ) -> bool:
        if self._endpoint is None:
            return False
        is_rate_limit, cooldown_seconds = _extract_rate_limit_info(error)
        if not is_rate_limit:
            return False
        if not await self._endpoint.rotate_on_rate_limit(
            cooldown_seconds=cooldown_seconds
        ):
            return False
        if self._committed:
            # Content is already public, so replaying the body would duplicate
            # it. The account is rotated; the caller's mid-stream continuation
            # then resumes on the new account.
            return False
        if not await self._authorize(error, attempt):
            return False
        return True

    async def retry_request(
        self,
        error: Exception,
        auth_status: int | None,
        attempt: ProviderAttempt,
        body: JsonObject,
        *,
        operation_kind: ProviderOperationKind,
        propose_correction: Callable[[], JsonObject | None],
        normal_stop_seen: bool = False,
    ) -> JsonObject | None:
        delivery = self.execution.delivery
        if (
            normal_stop_seen
            and delivery is not None
            and (
                not delivery.content_released
                or operation_kind is ProviderOperationKind.CONTINUATION
            )
        ):
            return None
        if await self.retry_authentication(error, auth_status, attempt):
            return body
        if await self.retry_rate_limit_rotation(error, attempt):
            return body
        if (
            delivery.attempt_content_released
            if delivery is not None
            else operation_kind is ProviderOperationKind.GENERATION and self._committed
        ):
            return None
        # Correct only an attempt whose public content can still be replaced.
        corrected = propose_correction()
        if corrected is not None and await self._authorize(error, attempt):
            return corrected
        return None


class RequestCorrections:
    """Retain common and transport correction history for one request body."""

    def __init__(
        self,
        protocol: HistoryProtocol,
        reasoning: ReasoningCorrection | None = None,
    ) -> None:
        self._protocol = protocol
        self._reasoning = reasoning
        self._used_retry_kinds: set[str] = set()

    def next_body(
        self,
        history_error: Exception,
        body: JsonObject,
        *,
        sent_body: Mapping[str, Any],
        reasoning_error: Exception,
        reasoning_sent_body: Mapping[str, Any] | None = None,
        after_common: Callable[[set[str]], JsonObject | None] | None = None,
    ) -> JsonObject | None:
        corrected = history_retry_body(history_error, sent_body, self._protocol)
        if corrected is not None:
            return corrected
        if self._reasoning is not None and "reasoning" not in self._used_retry_kinds:
            corrected = self._reasoning.retry_body(
                reasoning_error, body, sent_body=reasoning_sent_body
            )
            if corrected is not None:
                self._used_retry_kinds.add("reasoning")
                return corrected
        return (
            after_common(self._used_retry_kinds) if after_common is not None else None
        )


def workspace_credit_limit(error: Exception) -> bool:
    """Recognize subscription workspace exhaustion without matching generic billing failures."""
    body = getattr(error, "body", None)
    if isinstance(body, Mapping):
        body = body.get("error", body)
    details = body if isinstance(body, Mapping) else {}
    code = getattr(error, "code", None) or details.get("code") or details.get("type")
    message = str(details.get("message") or error).casefold()
    return code == "workspace_out_of_credits" or "workspace is out of credits" in message


def _extract_rate_limit_info(error: Exception) -> tuple[bool, float | None]:
    """Return (is_rate_limit, cooldown_seconds) for HTTP 429 or usage-limit errors."""

    is_rl = workspace_credit_limit(error)
    cooldown: float | None = None

    if isinstance(error, ExecutionFailure):
        if error.kind is FailureKind.RATE_LIMIT or error.status_code == 429:
            is_rl = True

    status_code = getattr(error, "status_code", None)
    if status_code == 429:
        is_rl = True

    response = getattr(error, "response", None)
    if response is not None:
        if getattr(response, "status_code", None) == 429:
            is_rl = True
        headers = getattr(response, "headers", None)
        if headers is not None:
            retry_after = headers.get("retry-after") or headers.get("Retry-After")
            if isinstance(retry_after, str):
                try:
                    parsed = float(retry_after.strip())
                    if parsed > 0:
                        cooldown = parsed
                except ValueError:
                    pass

    body = getattr(error, "body", None)
    if isinstance(body, Mapping):
        err_obj = body.get("error") if isinstance(body.get("error"), Mapping) else body
        code = str(err_obj.get("code") or err_obj.get("type") or "").lower()
        if any(
            marker in code
            for marker in ("usage_limit", "rate_limit", "too_many_requests", "quota")
        ):
            is_rl = True
        resets_in = err_obj.get("resets_in_seconds")
        if isinstance(resets_in, (int, float)) and resets_in > 0:
            cooldown = float(resets_in)
        elif isinstance(err_obj.get("resets_at"), (int, float)):
            delta = float(err_obj["resets_at"]) - time.time()
            if delta > 0:
                cooldown = delta

    if not is_rl:
        code_attr = str(getattr(error, "code", "") or "").lower()
        msg = str(error).lower()
        if any(
            marker in code_attr
            for marker in ("usage_limit", "rate_limit", "429", "quota")
        ) or any(
            marker in msg
            for marker in (
                "usage_limit_reached",
                "usage limit",
                "rate_limit_exceeded",
                "rate limit reached",
                "too many requests",
            )
        ):
            is_rl = True

    return is_rl, cooldown
