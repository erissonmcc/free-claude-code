import pytest

from free_claude_code.koda_compact import parse_compact_widget


def parse(source):
    return parse_compact_widget(source, complete=True)


def test_bare_badge_is_exactly_the_native_node():
    assert parse('<badge color="success" icon="check">Concluído &amp; salvo</badge>') == {
        "children":[{"type":"badge","color":"success","icon":"check","text":"Concluído & salvo"}]}


def test_nested_streaming_never_waits_for_card_or_events_to_close():
    src = ('<ui><state>{"name":"A"}</state><card><title>Escolha</title>'
           '<dropdown options=\'["A","B"]\' value="$name" event="pick"/></card>'
           '<events>{"pick":[{"do":"set","key":"name","value":{"var":"eventValue"}}]}</events></ui>')
    title = {"type":"title","text":"Escolha"}
    at_title = src.index("</title>")+len("</title>")
    for boundary in range(at_title,len(src)):
        partial = parse_compact_widget(src[:boundary],complete=False)
        assert partial["children"][0]["children"][0] == title
        assert partial["runtime"]["state"] == {"name":"A"}
    result = parse(src)
    assert result["children"][0]["children"][1] == {"type":"dropdown","options":["A","B"],"value":{"var":"name"},"event":"pick"}
    assert "pick" in result["events"]


def test_native_canvas_and_slider():
    result = parse('''<ui tickMs="150"><state>{"time":20,"dots":[10,11]}</state>
      <canvas width="256" height="100"><each items="$dots" as="pos">
      <circle x="$pos" y="50" r="6" color="#FF00FF" shadow='{"color":"accent","blur":4}'/></each></canvas>
      <slider min="0" max="100" step="0.5" value="$time" event="adjust"/>
      <events>{"tick":[],"adjust":[]}</events></ui>''')
    assert result["tickMs"] == 150
    shape = result["children"][0]["draw"][0]["draw"][0]
    assert (shape["shape"],shape["x"],shape["shadow"]["blur"]) == ("circle",{"var":"pos"},4)
    assert result["children"][1]["step"] == .5


def test_pending_fragment_keeps_earlier_tree():
    partial = parse_compact_widget("<ui><card><badge>OK</badge><text>Parcial &am",complete=False)
    assert partial["children"][0]["children"] == [{"type":"badge","text":"OK"}]


@pytest.mark.parametrize("source",[
    '<ui><script/></ui>', '<badge onclick="x">OK</badge>', '<n:badge xmlns:n="test"/>',
    '<!DOCTYPE ui [<!ENTITY example "bad">]><badge>&example;</badge>', '<?start x?><badge/>',
    '<badge>&unknown;</badge>', '<badge/><text/>', '<text><badge/></text>', '<badge>bad',
    '<card><text padding="80">x</text></card>', '<badge color="unicorn">a</badge>',
    '<canvas width="3000" height="100"/>', '<ui><slider event="pick" value="2"/></ui>',
    '<ui><dropdown options=\'["A","A"]\' event="pick" value="A"/><events>{"pick":[]}</events></ui>',
    '<ui tickMs="0"/>', '<ui><state>{"x":1e99}</state><text>x</text></ui>',
])
def test_invalid_or_unsafe_complete_markup(source):
    with pytest.raises(ValueError):
        parse(source)


def test_static_form_and_escaping():
    assert parse('''<ui title="Notes"><fields>[{"id":"a","type":"text","label":"A"}]</fields>
                    <field ref="a"/><details text="Details"><text>2 &lt; 3</text></details></ui>''') == {
        "title":"Notes","fields":[{"id":"a","type":"text","label":"A"}],"children":[
            {"type":"field","ref":"a"},{"type":"details","text":"Details","children":[{"type":"text","text":"2 < 3"}]}]}


def test_automatic_form_without_explicit_children():
    definition = parse('<ui><fields>[{"id":"name","type":"text","label":"Nome"}]</fields></ui>')
    assert definition == {"fields":[{"id":"name","type":"text","label":"Nome"}]}


def test_blank_badge_is_not_renderable():
    with pytest.raises(ValueError,match="needs text"):
        parse("<badge>  </badge>")


_TAGS_SLIDER = '''<ui><state radius="65"/><card><display expr="$radius"/>
<slider min="15" max="80" value="$radius" event="resize"/></card>
<events>resize: radius = $eventValue</events></ui>'''


def test_no_json_slider_matches_legacy_and_streams_before_handler():
    out = parse(_TAGS_SLIDER)
    old = _TAGS_SLIDER.replace('<state radius="65"/>','<state>{"radius":65}</state>').replace(
        "resize: radius = $eventValue", '{"resize":[{"do":"set","key":"radius","value":{"var":"eventValue"}}]}')
    assert out == parse(old)
    for end in range(_TAGS_SLIDER.index("</card>"),len(_TAGS_SLIDER)):
        preview = parse_compact_widget(_TAGS_SLIDER[:end], complete=False)
        assert preview["children"] == out["children"]


def test_native_programs_and_nested_literals():
    out = parse('''<ui>
      <state n="0" running="true" text="ok" ids="'001'">
        <list name="colors"><item value="#fff"/><map><entry name="ok" value="true"/></map></list>
        <map name="planet"><list name="coords"><item value="3"/><item value="4"/></list></map>
      </state>
      <display expr="join($n, ' px')"/>
      <events>
        toggle: running = not($running); text = "a;b:ç"
        step: if gt($n, 0) { n = add($n, 1); text = 'ok' } else { reset }
        roll: n = randomInt(0, 10)
      </events></ui>''')
    assert out["runtime"]["state"] == {"n":0,"running":True,"text":"ok","ids":"001","colors":["#fff",{"ok":True}],"planet":{"coords":[3,4]}}
    assert out["children"][0]["expr"] == {"op":"join","args":[{"var":"n"}," px"]}
    assert out["events"]["toggle"][-1]["value"] == "a;b:ç"
    cond = out["events"]["step"][0]
    assert cond == {"do":"if","test":{"op":"gt","args":[{"var":"n"},0]},
                    "then":[{"do":"set","key":"n","value":{"op":"add","args":[{"var":"n"},1]}},
                            {"do":"set","key":"text","value":"ok"}],"else":[{"do":"reset"}]}


@pytest.mark.parametrize("program",[
    "resize: radius = add($radius)", "resize: radius = min(1,2,3,4,5,6,7,8,9)",
    "resize: missing = 1","resize: radius = $missing","resize: eventValue = 3",
    "resize: radius = 3\nresize: reset","resize: radius = 3\nbroken line","resize: reset; import os",
    "resize: radius = __import__('os')","resize: radius = eval('1')","resize: radius = 1 2",
    "resize: if true { reset", "resize: if true { reset } trailing",
    "resize: " + "if true { " * 9 + "reset" + " }" * 9,
    "resize: radius = " + "abs(" * 17 + "1" + ")" * 17,
    "resize: " + ";".join(["reset"] * 65), "resize: radius = 1e100",
    "resize: reset }","resize: for(1)", "resize: radius = 1\nother: doShell('true')",
])
def test_reject_invalid_dsl(program):
    with pytest.raises(ValueError):
        parse(_TAGS_SLIDER.replace("resize: radius = $eventValue", program))


@pytest.mark.parametrize("markup",[
    '<state radius="0"><entry name="radius" value="5"/></state>',
    '<state><list name="colors"><item name="x" value="1"/></list></state>',
    '<state><map name="m"><entry name="x"/></map></state>',
    '<state eventValue="oops"/>','<state><entry name="x" value="0"><item value="2"/></entry></state>',
    '<state radius="5">{"a":"other"}</state>',
    '<state><list name="a">' + '<item value="1"/>'*513 + '</list></state>',
])
def test_reject_invalid_markup_state(markup):
    with pytest.raises(ValueError):
        parse('<ui>'+markup+'<text>ok</text></ui>')


def test_dsl_timer_must_declare_tick_and_random_not_allowed_for_display():
    with pytest.raises(ValueError,match="tick"):
        parse(_TAGS_SLIDER.replace("<ui>",'<ui tickMs="250">'))
    with pytest.raises(ValueError,match="Randomness"):
        parse(_TAGS_SLIDER.replace('expr="$radius"','expr="randomInt(0, 1)"'))
