"""Bounded, incremental translation of Koda native component tags (not HTML)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from xml.parsers import expat

from . import koda_ui_contract as contract

_CONTAINERS = {"row", "column", "card", "box", "details"}
_META = {"state", "events", "fields", "results", "submit"}
_SHAPES = set(contract.CANVAS_SHAPES) | {"each"}
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,39}")
_COLOR = re.compile(r"default|muted|success|warning|danger|info|accent|#[0-9a-fA-F]{6}")
_NUM = {"gap", "padding", "size", "height", "width", "radius", "weight", "min", "max",
        "step", "index", "tickMs", "x", "y", "r", "rx", "ry", "x2", "y2", "w", "h", "strokeWidth"}
_BOOL = {"border", "legend", "zero"}
_JSON = {"options", "shadow", "thumbShadow", "labels", "series"}
_RANGE = {"gap":(0,32), "padding":(0,32), "radius":(0,32), "weight":(.25,8), "tickMs":(33,5000)}
_ENUM = {"variant":contract.BUTTON_VARIANTS, "align":{"start","center","end"},
         "distribution":{"packed","equal"}, "fontWeight":{"normal","medium","semibold","bold"},
         "cap":{"round","butt"}}
_LIMIT = 192 * 1024


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _forbidden(*args):
    raise ValueError("Declarations, directives and external entities are not native UI.")


def _xml_parser():
    parser = expat.ParserCreate()
    for name in ("StartDoctypeDeclHandler", "EntityDeclHandler", "ExternalEntityRefHandler",
                 "ProcessingInstructionHandler", "XmlDeclHandler", "CommentHandler", "SkippedEntityHandler"):
        setattr(parser, name, _forbidden)
    return parser


def _json(raw):
    def pairs(entries):
        result = dict(entries)
        _require(len(result) == len(entries), "Repeated JSON property.")
        return result
    def check(v, depth=0):
        _require(depth <= 24, "Nested JSON is too deep.")
        if isinstance(v, (dict, list)):
            for item in v.values() if isinstance(v, dict) else v:
                check(item, depth + 1)
        elif type(v) in (int, float):
            _require(-1e12 <= v <= 1e12, "Number out of bounds.")
    try:
        value = json.loads(raw, object_pairs_hook=pairs, parse_constant=_forbidden)
        check(value)
        return value
    except (ValueError, RecursionError) as exc:
        raise ValueError("Invalid native JSON value: " + str(exc)[:150]) from exc


_NUMBER = r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?"
_TOKEN = re.compile(r"""\s*(?:(\$?[A-Za-z][A-Za-z0-9_]*)|(""" + _NUMBER +
                    r""")|("(?:[^"\\\r\n]|\\.)*"|'(?:[^'\\\r\n]|\\.)*')|([(),;={}]))""")
_EVENT_VARS = {"eventX", "eventY", "eventDirection", "eventValue"}


def _string(token):
    escapes = {"n":"\n", "r":"\r", "t":"\t", "\\":"\\", "'":"'", '"':'"'}
    def unescape(match):
        char = match[1]
        _require(char in escapes, "Unknown string escape.")
        return escapes[char]
    s = re.sub(r"\\(.)", unescape, token[1:-1])
    _require(len(s) <= 2000, "Literal string too long.")
    return s


class _Program:
    """Bounded parser for an expression or one handler body; never an evaluator."""
    def __init__(self, text, *, event=False):
        self.tokens = []
        self.i = 0
        self.event = event
        self.reads, self.writes = set(), set()
        source, cursor = text.strip(), 0
        while cursor < len(source):
            match = _TOKEN.match(source, cursor)
            _require(match, "Unexpected character in native expression or event.")
            self.tokens.append(match[match.lastindex])
            _require(len(self.tokens) <= 8192, "Native expression or event too large.")
            cursor = match.end()

    def peek(self):
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def take(self, token):
        if self.peek() == token:
            self.i += 1
            return True
        return False

    def expression(self, depth=0):
        t = self.peek()
        _require(depth <= 16 and t is not None, "Missing or deeply nested expression.")
        self.i += 1
        if t.startswith("$"):
            name = t[1:]
            _require(_NAME.fullmatch(name), "Invalid native variable name.")
            self.reads.add(name)
            return {"var":name}
        if t.startswith(("'",'"')):
            return _string(t)
        if t in ("true","false","null") or re.fullmatch(_NUMBER,t):
            return _json(t)
        _require(t in contract.RUNTIME_OPS and self.take("("), f"Unknown expression: {t[:50]}.")
        _require(self.event or t not in {"randomInt","randomExcept"}, "Randomness is only allowed in events.")
        args = []
        lo, hi = contract.RUNTIME_OPS[t]
        if not self.take(")"):
            while True:
                _require(len(args) < hi, f"Too many arguments in {t}.")
                args.append(self.expression(depth + 1))
                if self.take(")"): break
                _require(self.take(","), f"Expected comma or closing parenthesis in {t}.")
        _require(len(args) >= lo, f"Too few arguments in {t}.")
        return {"op":t, "args":args}

    def actions(self, depth=0):
        _require(depth <= 8, "Nested native actions too deep.")
        out = []
        while self.peek() not in {None,"}"}:
            _require(len(out) < 64, "Too many native actions.")
            key = self.peek()
            self.i += 1
            if self.take("="):
                _require(_NAME.fullmatch(key), "Invalid assignment target.")
                self.writes.add(key)
                out.append({"do":"set","key":key,"value":self.expression()})
            elif key == "reset":
                out.append({"do":"reset"})
            elif key == "if":
                cmd = {"do":"if", "test":self.expression()}
                _require(self.take("{"), "Expected '{' after if condition.")
                cmd["then"] = self.actions(depth + 1)
                _require(self.take("}"), "Missing '}' after if actions.")
                if self.take("else"):
                    _require(self.take("{"), "Expected '{' after else.")
                    cmd["else"] = self.actions(depth + 1)
                    _require(self.take("}"), "Missing '}' after else actions.")
                out.append(cmd)
            else:
                raise ValueError("Expected state assignment, if, or reset.")
            if not self.take(";"): break
        return out


def _events_dsl(body):
    handlers, reads, writes = {}, set(), set()
    for line in body.splitlines():
        if not line.strip(): continue
        key, sep, program = line.partition(":")
        key = key.strip()
        _require(sep and _NAME.fullmatch(key) and key not in handlers and len(handlers)<32,
                 "Invalid, repeated, or excessive native event name.")
        p = _Program(program, event=True)
        handlers[key] = p.actions()
        _require(p.peek() is None, "Expected ';' between actions or a new line between events.")
        reads.update(p.reads)
        writes.update(p.writes)
    return handlers, reads, writes


def _literal(text):
    if text.startswith(("'", '"')) and len(text) > 1 and text[-1] == text[0]:
        return _string(text)
    if re.fullmatch(_NUMBER,text) or text in ("true","false","null"):
        return _json(text)
    _require(len(text)<=2000, "Literal string too long.")
    return text


def _state_part(n):
    _require(not "".join(n.text).strip(), "Unexpected text in native state; use value attributes.")
    if n.tag in {"entry","item"}:
        _require("value" in n.attrs and not n.children, "Missing literal value.")
        return _literal(n.attrs["value"])
    if n.tag == "list":
        _require(len(n.children) <= 512, "State list too long.")
        return [_state_part(child) for child in n.children]
    obj = {k:_literal(v) for k,v in n.attrs.items()} if n.tag == "state" else {}
    for child in n.children:
        key = child.attrs.get("name")
        _require(key and _NAME.fullmatch(key) and key not in obj, "Invalid or duplicate state key.")
        obj[key] = _state_part(child)
    _require(len(obj)<=64, "Too many state keys.")
    return obj


def _state_measure(v):
    if isinstance(v, dict): return 1 + sum(_state_measure(val) for val in v.values())
    if isinstance(v, list): return 1 + sum(_state_measure(val) for val in v)
    return 1 + (len(v)//8 if isinstance(v,str) else 0)


def _attribute(tag, key, raw):
    shape = tag in _SHAPES
    expression = key in {"expr","value","when","items"} or shape and key in _NUM | {"color","edgeColor"}
    if expression and re.match(r"[A-Za-z][A-Za-z0-9_]*\s*\(", raw):
        p = _Program(raw)
        val = p.expression()
        _require(p.peek() is None, "Unexpected trailing expression.")
        return val
    if expression and raw.startswith("$"):
        _require(_NAME.fullmatch(raw[1:]), f"Invalid variable in {key}.")
        return {"var":raw[1:]}
    if (expression and raw.startswith(("{","["))) or key in _JSON:
        return _json(raw)
    if key in _NUM or key in _BOOL or key in {"value","when","expr","items"} and (
        tag != "dropdown" and (re.fullmatch(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?", raw)
                               or raw in {"true","false","null"})
    ):
        v = _json(raw)
        if key in _NUM:
            _require(type(v) in (int,float), f"{tag}.{key} needs a number.")
            if not shape:
                bounds = _RANGE.get(key)
                if key == "size":
                    bounds = (8,256) if tag in ("svg","icon") else (10,56)
                if tag == "canvas" and key in ("width","height"): bounds = (1,2048)
                if tag == "svg" and key in ("width","height"): bounds = (8,320)
                if bounds: _require(bounds[0] <= v <= bounds[1], f"{tag}.{key} out of range.")
                if key in {"gap","padding","radius","size","tickMs","index"}:
                    _require(int(v) == v, f"{tag}.{key} must be integral.")
        if key in _BOOL: _require(type(v) is bool, f"{tag}.{key} needs true or false.")
        return v
    if key in ("color","background","edgeColor"):
        _require(_COLOR.fullmatch(raw), f"Unknown {tag}.{key} color.")
    if key in _ENUM: _require(raw in _ENUM[key], f"Unknown {tag}.{key}.")
    if (tag,key) in {("icon","name"),("badge","icon")}:
        _require(raw in contract.ICONS, f"Unknown icon: {raw}.")
    if key in {"event","tap","swipe","drag","as"}:
        _require(_NAME.fullmatch(raw), f"Invalid {tag}.{key} name.")
    if key == "label": _require(len(raw) <= 120, "Label too long.")
    return raw


@dataclass
class _Tag:
    tag: str
    attrs: dict
    children: list = field(default_factory=list)
    text: list = field(default_factory=list)
    closed: bool = False


def _parse(source: str, *, complete: bool) -> dict | None:
    """Return the native definition or a preview of finished subtrees, never XML/HTML."""
    _require(isinstance(source, str) and len(source) <= _LIMIT, "Native markup too large.")
    root = None
    stack = []
    count = 0
    modes = {"static","runtime"}

    def start(tag, attrs):
        nonlocal root, count
        count += 1
        _require(count <= 4096 and len(stack) <= 12 and len(attrs) <= 32, "Native markup exceeds limits.")
        parent = stack[-1].tag if stack else None
        state_part = parent in {"state","map","list"}
        if state_part:
            list_item = parent == "list"
            _require(tag in ({"list","map","item"} if list_item else {"list","map","entry"}),
                     f"Invalid <{tag}> in <{parent}>.")
            allowed = set() if list_item else {"name"}
            if not list_item: _require(_NAME.fullmatch(attrs.get("name","")), "State entry needs a name.")
            if tag in {"item","entry"}: allowed = allowed | {"value"}
        elif tag == "ui":
            _require(parent is None, "Nested <ui> is not allowed.")
            allowed = {"tickMs","title","description"}
            if "tickMs" in attrs: modes.discard("static")
            if set(attrs) & {"title","description"}: modes.discard("runtime")
        elif tag in _META:
            _require(parent == "ui" and not any(c.tag == tag for c in stack[-1].children), f"Invalid or repeated <{tag}>.")
            modes.discard("static" if tag in {"state","events"} else "runtime")
            allowed = set(attrs) if tag == "state" else set()
            _require(all(_NAME.fullmatch(k) for k in allowed), "Invalid state key.")
        elif parent in {"canvas","each"}:
            _require(tag in _SHAPES, f"Not a canvas shape: {tag}.")
            allowed = ({"items","as"} if tag == "each" else
                       {s.rstrip("?") for s in contract.CANVAS_SHAPES[tag]} | {"color","when"})
        else:
            _require(parent in {None,"ui"} | _CONTAINERS, f"<{parent}> cannot contain <{tag}>.")
            rt = (set(contract.RUNTIME_NODES[tag]) | {"when","weight"}) if tag in contract.RUNTIME_NODES else set()
            st = set(contract.STATIC_NODES.get(tag, ()))
            allowed = (rt | st) - {"children","draw"}
            if tag not in contract.RUNTIME_NODES or not set(attrs) <= rt: modes.discard("runtime")
            if tag not in contract.STATIC_NODES or not set(attrs) <= st: modes.discard("static")
        _require(set(attrs) <= allowed, f"Unknown <{tag}> attributes: {', '.join(sorted(set(attrs)-allowed))}.")
        _require(modes, f"<{tag}> not supported in this native layout.")
        node = _Tag(tag, attrs if state_part or tag == "state" else {k:_attribute(tag,k,v) for k,v in attrs.items()})
        if stack: stack[-1].children.append(node)
        else: root = node
        stack.append(node)

    def end(tag):
        stack.pop().closed = True

    def chars(data):
        if stack: stack[-1].text.append(data)

    parser = _xml_parser()
    parser.StartElementHandler, parser.EndElementHandler, parser.CharacterDataHandler = start, end, chars
    try:
        parser.Parse(source, complete)
    except (expat.ExpatError, UnicodeError) as exc:
        raise ValueError("Invalid native markup: " + str(exc)) from exc
    if root is None: return None

    meta = {}
    events_used = set()
    dsl_reads, dsl_writes = set(), set()
    nodes = 0
    def convert(n, depth=0):
        nonlocal nodes
        tag, a = n.tag, dict(n.attrs)
        body = "".join(n.text).strip()
        if tag in _META:
            if n.closed:
                if tag == "state" and not body.startswith("{"):
                    val = _state_part(n)
                    _require(not _EVENT_VARS.intersection(val) and _state_measure(val)<=8192, "Invalid native state.")
                elif tag == "events" and not body.startswith("{"):
                    val, reads, writes = _events_dsl(body)
                    dsl_reads.update(reads)
                    dsl_writes.update(writes)
                else:
                    _require(not a and not n.children, "Cannot mix legacy data and state markup.")
                    val = _json(body)
                expected = list if tag in {"fields","results"} else dict
                _require(isinstance(val,expected), f"<{tag}> needs a JSON {expected.__name__}.")
                if tag in {"state","events"}:
                    _require(len(val) <= (64 if tag == "state" else 32)
                             and all(_NAME.fullmatch(k) for k in val), f"Invalid <{tag}> keys.")
                    if tag == "events": _require(all(isinstance(v,list) for v in val.values()), "Event commands must be arrays.")
                meta[tag] = val
            return None
        if tag == "ui" or tag in _CONTAINERS | {"canvas","each"}:
            _require(not body, f"Unexpected text in <{tag}>.")
            children = [v for c in n.children if (v := convert(c,depth+1)) is not None]
            cap = (64 if tag == "canvas" else
                   (4 if "runtime" in modes or a.get("distribution") != "packed" else 8) if tag == "row" else 32)
            _require(len(children) <= cap, f"Too many children in <{tag}>.")
            # Static forms can rely on the renderer’s automatic field/result layout.
            if tag == "ui" and not children and "static" in modes and (meta.get("fields") or meta.get("results")):
                return a
            if not children and not n.closed: return None
            key = "draw" if tag in {"canvas","each"} else "children"
            if key == "children": _require(children, f"<{tag}> needs visible children.")
            a[key] = children
        elif not n.closed: return None
        elif body:
            _require(tag in {"text","title","caption","display","badge","button","progress"} and
                     "text" not in a and "expr" not in a and len(body)<=2000,
                     f"Unexpected or duplicate text in <{tag}>.")
            a["text"] = body
        if tag == "ui": return a
        if tag == "badge":
            _require("expr" in a or isinstance(a.get("text"),str) and a["text"].strip(),
                     "<badge> needs text or an expression.")
        if tag in _SHAPES:
            required = {"items","as"} if tag == "each" else {s for s in contract.CANVAS_SHAPES[tag] if not s.endswith("?")} | {"color"}
            _require(required <= a.keys(), f"<{tag}> missing shape parameters.")
            return {"shape":tag, **a}
        nodes += 1
        _require(nodes <= 128 and depth <= 9, "Native component tree too large.")
        if tag in {"slider","dropdown"}:
            _require({"value","event"} <= a.keys(), f"<{tag}> needs value and event.")
        if tag == "dropdown":
            opts = a.get("options")
            _require(isinstance(opts,list) and 1 <= len(opts) <= 20 and
                     all(isinstance(v,str) and v.strip() and len(v)<=120 for v in opts) and
                     len(set(opts)) == len(opts), "Invalid dropdown options.")
        if tag == "slider":
            mi, ma, step = (a.get("min",0),a.get("max",100),a.get("step",1))
            _require(step>0 and ma>mi, "Invalid slider range.")
            intervals = (ma-mi)/step
            _require(1<=intervals<=1000 and abs(intervals-round(intervals))<1e-6, "Invalid slider step.")
        if tag == "canvas":
            _require({"width","height"} <= a.keys() and not {"drag","swipe"} <= a.keys(), "Invalid canvas.")
        if tag == "icon": _require("name" in a, "Icon needs name.")
        if tag == "svg": _require("source" in a, "SVG needs source.")
        for key in ("event","tap","swipe","drag"):
            if key in a: events_used.add(a[key])
        return {"type":tag, **a}

    result = convert(root)
    if result is None: return None
    if root.tag != "ui": result = {"children":[result]}
    if "static" not in modes:
        result = {"runtime":{"state":meta.pop("state",{})}, **result, "events":meta.pop("events",{})}
        if complete:
            state_keys = result["runtime"]["state"].keys()
            _require(dsl_reads <= state_keys | _EVENT_VARS and dsl_writes <= state_keys,
                     "Undeclared state variable in native event.")
            required = events_used | ({"tick"} if "tickMs" in result else set())
            _require(required <= result["events"].keys(), "Undeclared native event: " + ", ".join(sorted(required-result["events"].keys())))
    return {**result, **meta}


def parse_compact_widget(source: str, *, complete: bool) -> dict | None:
    """Compile a complete native widget or return the latest renderable partial tree."""
    try:
        return _parse(source, complete=complete)
    except ValueError:
        if complete:
            raise
        return None
