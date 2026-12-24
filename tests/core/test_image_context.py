"""Inline screenshots are visual inputs, not megabytes of prompt text."""

import pytest

from free_claude_code.application.context_manager import (
    MessageGroup,
    StructuredSummary,
    _summarize_in_bounded_batches,
    _summary_fragments,
)
from free_claude_code.application.context_runtime import RequestContextRuntime
from free_claude_code.core.image_payloads import redact_inline_images
from free_claude_code.core.openai_responses import (
    OpenAIResponsesRequest,
    estimate_responses_input_tokens,
)


SCREENSHOT = "A" * 600_000
IMAGE_BLOCK = {
    "type": "image",
    "source": {"type": "base64", "media_type": "image/png", "data": SCREENSHOT},
}
RESULT = {
    "role": "user",
    "content": [{
        "type": "tool_result",
        "tool_use_id": "read-image",
        "content": [IMAGE_BLOCK],
    }],
}


def test_image_payload_is_redacted_for_text_but_retained_in_original():
    cleaned, visual_tokens = redact_inline_images(RESULT)
    assert SCREENSHOT not in repr(cleaned)
    assert visual_tokens == 200
    assert RESULT["content"][0]["content"][0]["source"]["data"] == SCREENSHOT


def test_messages_context_estimate_does_not_tokenize_screenshot_base64():
    estimate = RequestContextRuntime._estimate_messages(({"messages": [RESULT]},))
    assert 200 <= estimate < 1000


def test_responses_estimate_does_not_tokenize_screenshot_data_url():
    request = OpenAIResponsesRequest(
        model="open_router/google/gemini-2.5-flash",
        input=[{"type": "input_image", "image_url": "data:image/png;base64," + SCREENSHOT}],
    )
    assert 200 <= estimate_responses_input_tokens(request) < 1000


@pytest.mark.asyncio
async def test_summary_fragments_keep_binary_out_of_model_prompt():
    group = MessageGroup(messages=(RESULT,), kind="tool")
    fragments = _summary_fragments(group, 4096)
    assert len(fragments) == 1
    assert SCREENSHOT not in repr(fragments)
    assert SCREENSHOT in repr(group)

    class Generator:
        calls = 0

        async def summarize(self, source_groups, *, target_tokens):
            self.calls += 1
            assert SCREENSHOT not in repr(source_groups)
            return StructuredSummary(current_task="review screenshot")

    generator = Generator()
    summary, calls = await _summarize_in_bounded_batches(
        (group,), summary_generator=generator,
        target_tokens=256, max_source_chars=4096, max_levels=0,
    )
    assert summary.current_task == "review screenshot"
    assert calls == generator.calls == 1



@pytest.mark.asyncio
async def test_agi_gateway_context_keeps_original_image_without_compaction():
    from free_claude_code.application.context_manager import InMemoryCheckpointStore
    from free_claude_code.config.settings import Settings

    async def resolver(_provider):
        raise AssertionError("small visual input must not request summary")

    runtime = RequestContextRuntime(
        Settings(context_max_input_tokens=5000, context_response_reserve_tokens=512),
        resolver,
        request_id="image-stays-visual",
        request_headers={},
        model_info_lookup=lambda *_: None,
        checkpoint_store=InMemoryCheckpointStore(),
    )
    body = {
        "model": "gemini-3.8-flash",
        "max_tokens": 128,
        "messages": [{"role": "user", "content": "What does this show?"}, RESULT],
    }
    prepared = await runtime.prepare("messages", body, "open_router")
    assert prepared == body
    assert prepared["messages"][1]["content"][0]["content"][0]["source"]["data"] == SCREENSHOT
