import asyncio
import base64
import hashlib
import json

import pytest

from free_claude_code.providers.openai_responses import work_preview as preview


def check(args):
    result = asyncio.run(preview.execute(args))
    return json.loads(result[0]["text"]), result[1:]


@pytest.mark.parametrize("args", [
    {"html": "https://unrelated.invalid"},
    {"html": "/some/file.html"},
    {"html": "<html>unfinished"},
    {"html": "<p>x</p>", "url": "https://invalid"},
    {"html": "<p>x</p>", "actions": [{"op": "eval", "selector": "p"}]},
    {"html": "<p>x</p>", "actions": [{"op": "click", "selector": "a >> iframe"}]},
    {"html": "<p>x</p>", "actions": [{"op": "expect_text", "selector": "p"}]},
    {"html": "<p>x</p>", "actions": [{}] * 9},
    {"html": "<p>" + ("x" * 128000)},
    {"html": "<p>\udcff</p>"},
])
def test_reject_before_browser(monkeypatch, args):
    monkeypatch.setattr(preview, "_commands", lambda: pytest.fail("launched on invalid input"))
    meta, images = check(args)
    assert not meta["ok"] and not images


def test_cannot_claim_preview_without_browser(monkeypatch):
    monkeypatch.setattr(preview, "_commands", lambda: None)
    source = "<main>🌞</main>\n"
    meta, images = check(json.dumps({"html": source}))
    assert meta["error"] == "browser_unavailable" and not images
    assert meta["digest"] == hashlib.sha256(source.encode()).hexdigest()


requires_browser = pytest.mark.skipif(not preview._commands(), reason="no local Playwright Chromium")
@requires_browser
def test_actual_mobile_capture_click_assertion():
    source = '<main><button id="b" onclick="this.textContent=2">1</button></main>'
    meta, images = check({"html": source, "actions": [
        {"op": "expect_visible", "selector": "#b"}, {"op": "click", "selector": "#b"},
        {"op": "expect_text", "selector": "#b", "text": "2"}]})
    assert meta["ok"], meta
    assert meta["checksPassed"] == 3 and meta["digest"] == hashlib.sha256(source.encode()).hexdigest()
    png = base64.b64decode(images[0]["image_url"].split(",")[1])
    assert png.startswith(b"\x89PNG") and int.from_bytes(png[16:20], "big") == 390


@requires_browser
def test_private_failure_keeps_screenshot_and_rejects_publication():
    meta, images = check({"html": "<main>off</main>", "actions": [
        {"op": "expect_text", "selector": "main", "text": "on"}]})
    assert not meta["ok"] and meta["error"] == "action_failed" and meta["failedAction"] == 1
    assert images


@requires_browser
def test_opaque_isolation_and_network_blocking():
    source = """<output id="s"></output><script>
        (async()=>{let cross, network, storage;
         try{parent.document.body;cross=true}catch(e){cross=false}
         try{localStorage.getItem('x');storage=true}catch(e){storage=false}
         try{await fetch('https://outside.invalid/');network=true}catch(e){network=false}
         s.textContent=[cross,storage,network,window.origin].join(',');
        })()</script>"""
    meta, _ = check({"html": source, "actions": [
        {"op": "expect_text", "selector": "output", "text": "false,false,false,null"}]})
    assert meta["checksPassed"] == 1, meta


@requires_browser
def test_actual_script_error_is_not_approved():
    meta, images = check({"html": '<p>bad</p><script>throw new ReferenceError("test")</script>'})
    assert not meta["ok"] and meta["error"] == "script_error" and meta["scriptError"] == "ReferenceError"
    assert images

