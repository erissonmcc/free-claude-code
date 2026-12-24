"""Wire-level contract for compact HTML: only miniapp parts become WebViews."""
import json

import pytest

from free_claude_code import graphics as g


def call(source, *, before="", after=""):
    parts = ([{"text": before}] if before else []) + [{"id":"v1", "miniapp":source}]
    return json.dumps({"parts":parts + ([{"text":after}] if after else [])}, ensure_ascii=False)


def render(args, final=True):
    return g.composed_message_source(["slot"], args, complete=final)


def test_fragment_streams_in_place_and_closes_once():
    frag = '<main><b>Olá</b></main><style>b{color:orange}</style><script>let n=1</script>'
    args = call(frag, before="Antes", after="Depois")
    idx = args.index(frag)
    final = render(args)
    for i in range(len(frag) + 1):
        partial = render(args[:idx+i], False)
        assert final.startswith(partial)
        assert "</body></html>" not in partial
        assert "\n</ui>\n" not in partial
        if i >= frag.index('</style>') + len('</style>'):
            assert partial.endswith(frag[:i])
        else:
            assert partial == "Antes"
    [(slot, doc)] = g._miniapp_blocks(final)
    assert slot == "slot" and doc.count("<!doctype html>") == 1
    assert doc.count("</html>") == 1 and "<body>" + frag + "</body>" in doc
    assert 'name="viewport"' in doc and "system-ui" in doc
    assert final.startswith("Antes") and final.endswith("Depois")
    assert g._valid_miniapp_source(doc)


@pytest.mark.parametrize("doc", [
    "<!DOCTYPE html><html><head></head><body>oi</body></html>",
    '<HTML lang="pt"><body>ok</body></HTML>',
])
def test_existing_documents_remain_verbatim_including_during_stream(doc):
    args = call(doc)
    assert list(g._miniapp_blocks(render(args))) == [("slot", doc)]
    start = args.index('miniapp": "') + len('miniapp": "')
    for i in range(start, len(args)):
        assert g._MINIAPP_HEAD not in render(args[:i], False)


@pytest.mark.parametrize("fragment", [
    "<button>Primeiro</button><p>Segundo</p>",
    '<canvas id="c"></canvas><script>const label=`jogo`;</script>',
    '<svg viewBox="0 0 4 4"><circle cx="2" cy="2" r="1"/></svg>',
])
def test_literal_text_and_multiple_top_level_nodes(fragment):
    args = call(fragment, before=fragment)
    out = render(args)
    assert out.startswith(fragment)
    assert list(g._miniapp_blocks(out))[0][1].endswith(fragment + '</body></html>')


@pytest.mark.parametrize("invalid", [
    "", "texto", "<h", "<html><div>incompleto", "<div>\x00</div>",
    "<main>ok</main>\r\n```", "<main>ok</main>\r~~~",
    "<main>ok</main>\n  </ui>\n", "<body>sem documento</body>",
])
def test_invalid_or_reserved_transport_is_not_a_miniapp(invalid):
    with pytest.raises(ValueError):
        render(call(invalid))


def test_actual_document_limit_counts_envelope_and_android_utf16():
    source = "<p>" + "🚀"*64_000 + "</p>"
    assert len(source) < 128_000
    with pytest.raises(ValueError, match="source limit"):
        render(call(source))
    budget = 128_000 - len(g._MINIAPP_HEAD + g._MINIAPP_END + "<p></p>")
    assert g._valid_miniapp_source(list(g._miniapp_blocks(render(call("<p>"+"a"*budget+"</p>"))))[0][1])
    with pytest.raises(ValueError, match="source limit"):
        render(call("<p>"+"a"*(budget+1)+"</p>"))


def test_instant_contract_requests_fragment_not_document():
    spec = g.COMPOSE_MESSAGE_SCHEMA["properties"]["parts"]["items"]["properties"]["miniapp"]
    assert spec["type"] == "string" and "fragment" in spec["description"]
    assert "compact HTML fragments" in g.INSTANT_VISUAL_GUIDANCE
    assert "complete document...</html>" not in g.COMPOSE_MESSAGE_GUIDANCE

@pytest.mark.parametrize("stylesheet", ["<style>h1{color:teal}</style>", "<style></style>"])
def test_css_first_shows_styled_partial_before_script_finishes(stylesheet):
    fragment = stylesheet + "<h1>Teste</h1><script>let x = 42;</script>"
    args = call(fragment)
    start = args.index(fragment)
    for i in range(len(stylesheet) + len("<h1>")):
        assert render(args[:start+i], False) == ""
    partial = render(args[:start + fragment.index("<script>")], False)
    assert partial.endswith(stylesheet + "<h1>Teste</h1>")
    assert "</body></html>" not in partial and "\n</ui>\n" not in partial
    assert render(args).startswith(partial)


@pytest.mark.parametrize("decoy", [
    "<!-- <style>p{color:red}</style> -->",
    "<script>let x = '<style>p{color:red}</style>';</script>",
    '<p title="<style></style>">attribute</p>',
    "<template><template><style>p{color:red}</style></template></template>",
    "<textarea><style></style></textarea>", "</style>", "<style/>",
])
def test_only_real_stylesheet_unlocks_preview(decoy):
    content = "<main>Teste</main>" + decoy
    assert not g._native_html_widget("slot", content, complete=False)
    assert g._native_html_widget("slot", content+"<style>p{color:teal}</style>", complete=False)


def test_plain_fragment_keeps_normal_final_even_without_css():
    fragment = "<button>Jogar</button>"
    args = call(fragment)
    assert not render(args[:args.index(fragment) + len(fragment)], False)
    assert list(g._miniapp_blocks(render(args))) == [("slot", g._MINIAPP_HEAD+fragment+g._MINIAPP_END)]


def test_preview_opt_in_can_reach_client_before_unmarked_script_is_complete():
    fragment = ("<style>canvas{width:100%}</style><canvas id='atlas'></canvas>"
                "<script data-koda-preview>document.querySelector('canvas').getContext('2d').fillRect(1,1,10,10)</script>"
                "<script>startGame()</script>")
    args = call(fragment)
    preview = render(args[:args.index("startGame()")], False)
    assert "<script data-koda-preview>" in preview
    assert ".fillRect(1,1,10,10)</script>" in preview
    assert "startGame()" not in preview
    assert "</body></html>" not in preview
    assert "<script>startGame()</script>" in render(args)
    assert "<script data-koda-preview>" in g.INSTANT_VISUAL_GUIDANCE
