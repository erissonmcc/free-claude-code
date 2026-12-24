"""Compact native tag projection keeps the existing message/Android transport."""
import json
import pytest
from free_claude_code import graphics as g

IDS = ["slot_a", "slot_b"]
def project(parts, *, done=True):
    return g.composed_message_source(IDS, json.dumps({"parts":parts}), complete=done)
def widget(source):
    return json.loads(source.strip().splitlines()[2])
def test_badge_inline_vs_wrapped_and_source_text():
    badge = '<badge color="success">Concluído</badge>'
    out = project([{"text":badge+" "},{"id":"v2","markup":badge},{"text":"."}])
    assert out.startswith(badge+' <koda-span id="slot_b" color="success"')
    assert out.endswith('>Concluído</koda-span>.')
    wrapped=project([{"id":"v2","markup":"<ui>"+badge+"</ui>"}])
    assert '<ui id="slot_b">' in wrapped and 'koda-span' not in wrapped
    assert widget(wrapped)["children"][0] == {"type":"badge","color":"success","text":"Concluído"}

def test_html_source_and_legacy_definition_are_separate():
    html='<!DOCTYPE html><html><body><badge>Literal</badge></body></html>'
    out=project([{"id":"v1","miniapp":html}])
    assert html in out and "koda-span" not in out
    tree={"children":[{"type":"text","text":"<badge>source</badge>"}]}
    assert widget(project([{"id":"v1","widget":tree}])) == tree
    assert widget(g.native_ui_source("xyz",json.dumps({"definition":tree}),complete=True)) == tree
    assert widget(g.native_ui_source("xyz",json.dumps({"markup":"<text>Hello</text>"}),complete=True))["children"] == [{"type":"text","text":"Hello"}]

def test_stream_on_every_prefix_and_render_two_closed_nodes_before_finalization():
    first='<text color="muted">A &amp; B 🚀</text>'
    second='<text>Dois</text>'
    start='<ui>'+first
    call=json.dumps({"parts":[{"id":"v1","markup":start+second+'</ui>'}]},ensure_ascii=True)
    def preview(n):
        return g.composed_message_source(IDS,call[:n],complete=False)
    for n in range(len(call)+1):
        out=preview(n)
        assert '<text' not in out and '\ufffd' not in out
        if out:
            assert '<ui id="slot_a">' in out
    for xml,expected in [(start,["A & B 🚀"]),(start+second,["A & B 🚀","Dois"])]:
        encoded=json.dumps(xml)[1:-1]
        prefix=preview(call.index(encoded)+len(encoded))
        assert [node['text'] for node in widget(prefix)['children']] == expected
        assert '</ui>' not in prefix
    final=g.composed_message_source(IDS,call,complete=True)
    assert '<ui id="slot_a">' in final and '</ui>' in final

@pytest.mark.parametrize("value",[
    [{"id":"v1","markup":"<ui><text>Unclosed"}],
    [{"id":"v1","markup":"<html><body>no</body></html>"}],
    [{"id":"v1","markup":"<badge>ok</badge>"},{"id":"v1","markup":"<text>b</text>"}],
    [{"id":"v1","text":"<badge>not a visual</badge>"}],
    [{"id":"v1","markup":False}],
])
def test_bad_input_rejected(value):
    with pytest.raises(ValueError):
        project(value)

def test_one_representation_only_and_correct_guidance():
    with pytest.raises(ValueError):
        g.native_ui_source("xyz",json.dumps({"markup":"<text>A</text>","definition":{"children":[]}}),complete=True)
    assert "generate_ui" not in g.INSTANT_VISUAL_GUIDANCE
    assert '<badge color="success">Concluído</badge>' in g.COMPOSE_MESSAGE_GUIDANCE


def test_new_tool_schema_only_offers_tags_for_native_layout_and_badges():
    from free_claude_code.graphics import COMPOSE_MESSAGE_SCHEMA, INSTANT_VISUAL_GUIDANCE
    native_parts = COMPOSE_MESSAGE_SCHEMA["properties"]["parts"]["items"]
    assert "markup" in native_parts["properties"]
    assert "widget" not in native_parts["properties"]
    assert "badge" not in native_parts["properties"]
    assert any(case.get("required") == ["id", "markup"] for case in native_parts["oneOf"])
    assert "Generate native component layouts only in markup" in INSTANT_VISUAL_GUIDANCE


def test_compose_projects_flat_event_language_to_native_callbacks():
    markup = (
        '<ui><state radius="65"/><display expr="$radius"/>'
        '<slider min="15" max="80" value="$radius" event="resize"/>'
        '<events>resize: radius = $eventValue</events></ui>'
    )
    import json
    from free_claude_code import graphics
    output = graphics.composed_message_source(["native_radius"], json.dumps({
        "parts": [{"id": "v1", "markup": markup}],
    }), complete=True)
    body = json.loads(next(line for line in output.splitlines() if line.startswith("{")))
    assert body["runtime"]["state"] == {"radius": 65}
    assert body["events"]["resize"] == [{"do":"set","key":"radius","value":{"var":"eventValue"}}]
    assert "resize: radius = $eventValue" in graphics.INSTANT_VISUAL_GUIDANCE
