"""Slow checkpoint I/O must leave the HTTP event loop available."""
import asyncio
import threading

import pytest

from free_claude_code.application.context_manager import (
    ContextCompactor, ContextPolicy, ContextRequest, InMemoryCheckpointStore,
    MessageGroup, StructuredSummary,
)


@pytest.mark.asyncio
@pytest.mark.parametrize('blocked_operation', ['get', 'put'])
async def test_checkpoint_wait_does_not_block_event_loop(blocked_operation):
    heartbeat = threading.Event()
    observed = []

    class Store(InMemoryCheckpointStore):
        def get(self, key):
            if blocked_operation == 'get':
                observed.append(heartbeat.wait(0.2))
            return super().get(key)

        def put(self, checkpoint):
            if blocked_operation == 'put':
                observed.append(heartbeat.wait(0.2))
            return super().put(checkpoint)

    class Generator:
        async def summarize(self, source_groups, *, target_tokens):
            return StructuredSummary(current_task='summary')

    groups = tuple(MessageGroup(messages=({'role': 'user', 'content': f'message {i}'},))
                   for i in range(3))
    request = ContextRequest(provider='openai', model='test', protocol='messages',
                             messages=tuple(m for g in groups for m in g.messages),
                             input_window_tokens=100, requested_output_tokens=10,
                             groups=groups)
    loop = asyncio.get_running_loop()
    timer = loop.call_later(0.05, heartbeat.set)
    try:
        result = await ContextCompactor(ContextPolicy(
            max_input_tokens=60, response_reserve_tokens=10,
            minimum_recent_messages=1,
        )).compact(request, groups, estimate_context=lambda groups, summary: 20 if summary else 100,
                   summary_generator=Generator(), checkpoint_store=Store(),
                   stable_prefix_digest='stable', scope_key='test', policy_version='1')
    finally:
        timer.cancel()
    assert not result.over_budget
    assert observed and all(observed), 'checkpoint I/O prevented the event-loop heartbeat'
