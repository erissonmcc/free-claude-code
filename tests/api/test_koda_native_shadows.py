"""Keep the agent-facing examples and argument projection aligned with the native app."""
import json
import re

from free_claude_code import graphics, koda_ui_contract


def _example(prefix: str) -> dict:
    match = re.search(re.escape(prefix) + r"(\{[^\n]+?\})\. ", graphics.NATIVE_RENDERER_CONTRACT)
    assert match is not None
    return json.loads(match[1])


def test_native_glow_is_documented_and_delivered_as_a_native_circle():
    assert koda_ui_contract.CANVAS_SHADOW_FIELDS == ["color", "blur", "dx", "dy", "opacity"]
    assert set(koda_ui_contract.CANVAS_SHAPES["circle"][-2:]) == {"edgeColor?", "shadow?"}
    assert "edgeColor?" not in koda_ui_contract.CANVAS_SHAPES["ellipse"]
    assert all("shadow?" in shape for shape in koda_ui_contract.CANVAS_SHAPES.values())
    circle = _example("Example: ")
    assert circle["shape"] == "circle"
    assert circle["shadow"]["color"] == "#FFAD32"
    spec = {
        "runtime": {"state": {}},
        "children": [{"type": "canvas", "width": 312, "height": 224, "draw": [circle]}],
        "events": {},
    }
    rendered = graphics.native_ui_source("solar_glow", json.dumps({"definition": spec}), complete=True)
    assert json.loads(rendered.splitlines()[2]) == spec


def test_slider_example_delivers_the_opt_in_thumb_shadow():
    slider = _example("Example slider field: ")
    assert slider["type"] == "slider"
    assert slider["thumbShadow"]["opacity"] == 0.35
    spec = {"fields": [slider], "children": [{"type": "field", "ref": slider["id"]}]}
    rendered = graphics.native_ui_source("slider_shadow", json.dumps({"definition": spec}), complete=True)
    assert json.loads(rendered.splitlines()[2]) == spec


def test_rounded_rail_properties_are_advertised_on_compatible_shapes():
    assert "radius?" in koda_ui_contract.CANVAS_SHAPES["rect"]
    assert "cap?" in koda_ui_contract.CANVAS_SHAPES["line"]
    assert "radius?" not in koda_ui_contract.CANVAS_SHAPES["line"]
    assert 'cap:"round"' in graphics.UI_GUIDANCE


def test_stateful_slider_uses_a_fixed_native_track_and_is_transported_as_a_control():
    assert set(koda_ui_contract.RUNTIME_NODES["slider"]) == {
        "value", "event", "min", "max", "step", "label", "thumbShadow",
    }
    slider = _example("Native slider example: ")
    assert slider["type"] == "slider" and slider["value"] == {"var": "t"}
    assert "track is always rounded with the fixed Koda style" in graphics.UI_GUIDANCE
    spec = {
        "runtime": {"state": {"t": 0}},
        "children": [slider],
        "events": {"seek": [{"do": "set", "key": "t", "value": {"var": "eventValue"}}]},
    }
    rendered = graphics.native_ui_source("orbit_slider", json.dumps({"definition": spec}), complete=True)
    assert json.loads(rendered.splitlines()[2]) == spec


def test_native_dropdown_binds_selection_and_keeps_the_options_in_the_tool():
    assert set(koda_ui_contract.RUNTIME_NODES["dropdown"]) == {"options", "value", "event", "label"}
    dropdown = _example("Native dropdown example: ")
    assert dropdown["type"] == "dropdown" and "Terra" in dropdown["options"]
    spec = {
        "runtime": {"state": {"planet": "Terra"}},
        "children": [dropdown],
        "events": {"pickPlanet": [{"do": "set", "key": "planet", "value": {"var": "eventValue"}}]},
    }
    rendered = graphics.native_ui_source("planet_select", json.dumps({"definition": spec}), complete=True)
    assert json.loads(rendered.splitlines()[2]) == spec
