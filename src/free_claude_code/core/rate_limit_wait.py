"""Scoped notification that a model request is checking or waiting for quota."""

from collections.abc import Awaitable, Callable


type WaitListener = Callable[[str, str, str, float | None], Awaitable[None]]

_listeners: list[WaitListener] = []


def add_listener(listener: WaitListener) -> Callable[[], None]:
    _listeners.append(listener)

    def remove() -> None:
        if listener in _listeners:
            _listeners.remove(listener)

    return remove


async def report(
    scope: tuple[str, str, str] | None, remaining_seconds: float | None,
) -> None:
    """0 means looking for quota, positive means waiting, None means ended."""
    if scope is None:
        return
    for listener in tuple(_listeners):
        try:
            await listener(*scope, remaining_seconds)
        except Exception:  # A broken observer must never stall a request.
            pass
