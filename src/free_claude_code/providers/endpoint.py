"""Request-scoped endpoint resolution borrowed from provider account owners."""

from free_claude_code.providers.endpoint_types import EndpointContext, HttpEndpoint


class RequestEndpoint:
    """Resolve each attempt's snapshot, retaining a pending forced refresh."""

    def __init__(self, context: EndpointContext) -> None:
        self._context = context
        self._refresh_pending = False
        self.snapshot: HttpEndpoint | None = None

    def request_refresh(self) -> None:
        self._refresh_pending = True

    async def rotate_on_rate_limit(
        self, *, cooldown_seconds: float | None = None
    ) -> bool:
        rotator = getattr(self._context, "rotate_on_rate_limit", None)
        if rotator is None:
            return False
        return bool(await rotator(cooldown_seconds=cooldown_seconds))

    async def resolve(self) -> HttpEndpoint:
        endpoint = await self._context.endpoint(force_refresh=self._refresh_pending)
        self.snapshot = endpoint
        self._refresh_pending = False
        return endpoint
