"""Bounded in-process fan-out for observable session state changes."""

import asyncio
from collections import deque
from collections.abc import AsyncIterator
from dataclasses import dataclass

from free_claude_code.core.json_types import JsonObject


@dataclass(frozen=True, slots=True)
class PublishedEvent:
    event: str
    id: int
    data: JsonObject


class EventOverflowError(Exception):
    """One slow observer must reconnect from an authoritative snapshot."""

    def __init__(self, cursor: int) -> None:
        super().__init__("Session event subscription overflowed.")
        self.cursor = cursor


_DEFAULT_QUEUE_SIZE = 128
_DEFAULT_HISTORY_SIZE = 512


class _Closed:
    pass


_CLOSED = _Closed()


class _Overflow:
    def __init__(self, cursor: int) -> None:
        self.cursor = cursor


type _QueueItem = PublishedEvent | _Overflow | _Closed


class EventSubscription:
    """One observer's independent view of the process-local session feed."""

    def __init__(
        self,
        publisher: EventPublisher,
        *,
        cursor: int,
        queue_size: int,
    ) -> None:
        self._publisher = publisher
        self._queue: asyncio.Queue[_QueueItem] = asyncio.Queue(maxsize=queue_size)
        self.cursor = cursor
        self._closed = False

    def __aiter__(self) -> AsyncIterator[PublishedEvent]:
        return self._events()

    async def next_event(self, timeout: float | None = None) -> PublishedEvent | None:
        try:
            if timeout is None:
                item = await self._queue.get()
            else:
                item = await asyncio.wait_for(self._queue.get(), timeout=timeout)
        except TimeoutError:
            return None
        if item is _CLOSED:
            raise StopAsyncIteration
        if isinstance(item, _Overflow):
            raise EventOverflowError(item.cursor)
        if isinstance(item, PublishedEvent):
            return item
        return None

    async def _events(self) -> AsyncIterator[PublishedEvent]:
        while True:
            try:
                event = await self.next_event()
            except StopAsyncIteration:
                return
            if event is not None:
                yield event

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._publisher.unsubscribe(self)
        self.signal(_CLOSED)

    def signal(self, item: _QueueItem) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        self._queue.put_nowait(item)


class EventPublisher:
    """Publish without allowing one observer to backpressure session work."""

    def __init__(
        self,
        *,
        queue_size: int = _DEFAULT_QUEUE_SIZE,
        history_size: int = _DEFAULT_HISTORY_SIZE,
    ) -> None:
        if queue_size <= 0:
            raise ValueError("session event queue size must be positive.")
        self._queue_size = queue_size
        self._sequence = 0
        self._history: deque[PublishedEvent] = deque(maxlen=max(1, history_size))
        self._subscriptions: set[EventSubscription] = set()
        self._closed = False

    @property
    def cursor(self) -> int:
        return self._sequence

    def subscribe(self) -> EventSubscription:
        if self._closed:
            raise RuntimeError("session event publisher is closed.")
        subscription = EventSubscription(
            self,
            cursor=self._sequence,
            queue_size=self._queue_size,
        )
        self._subscriptions.add(subscription)
        return subscription

    def subscribe_from(
        self, last_event_id: int | None
    ) -> tuple[EventSubscription, tuple[PublishedEvent, ...], bool]:
        """Subscribe and return missed durable events after last_event_id.

        Returns (subscription, replayed_events, resync_needed).
        """
        subscription = self.subscribe()
        if last_event_id is None or last_event_id <= 0:
            return subscription, (), False
        if last_event_id > self._sequence:
            # Cursor is ahead of current process sequence (server restarted).
            return subscription, (), True
        if last_event_id == self._sequence:
            return subscription, (), False
        if not self._history or self._history[0].id > last_event_id + 1:
            return subscription, (), True
        replayed = tuple(
            item for item in self._history if item.id > last_event_id
        )
        return subscription, replayed, False

    def publish(self, event: str, data: JsonObject) -> PublishedEvent:
        if self._closed:
            raise RuntimeError("session event publisher is closed.")
        self._sequence += 1
        published = PublishedEvent(event=event, id=self._sequence, data={**data})
        self._history.append(published)
        for subscription in tuple(self._subscriptions):
            try:
                subscription._queue.put_nowait(published)
            except asyncio.QueueFull:
                self._subscriptions.discard(subscription)
                subscription.signal(_Overflow(self._sequence))
        return published

    def publish_transient(self, event: str, data: JsonObject) -> PublishedEvent:
        """Push a live-only status without advancing the durable state cursor.

        A spinner/status update is not a persisted transcript change. Clients
        reconnect from the same cursor and receive the authoritative snapshot.
        """
        if self._closed:
            raise RuntimeError("session event publisher is closed.")
        published = PublishedEvent(event=event, id=self._sequence, data={**data})
        for subscription in tuple(self._subscriptions):
            try:
                subscription._queue.put_nowait(published)
            except asyncio.QueueFull:
                self._subscriptions.discard(subscription)
                subscription.signal(_Overflow(self._sequence))
        return published

    def unsubscribe(self, subscription: EventSubscription) -> None:
        self._subscriptions.discard(subscription)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.disconnect_subscribers()

    def disconnect_subscribers(self) -> None:
        """Finish observer feeds while allowing owned work to settle and publish."""
        subscriptions = tuple(self._subscriptions)
        self._subscriptions.clear()
        for subscription in subscriptions:
            subscription.signal(_CLOSED)
