"""Refresh the model-facing field lists from the Koda Android parsers."""
import argparse
from pathlib import Path
import pprint
import re

def names(body):
    return re.findall(r'"([A-Za-z0-9_-]+)"', body)

def groups(source, scope, collection):
    block=source.split(scope,1)[1].split("else ->",1)[0]
    result={}
    for row in block.splitlines():
        ids, separator, rhs=row.partition("->")
        if not separator:
            continue
        body=re.search(rf"{collection}\(([^)]*)\)",rhs)
        if body is not None or "emptySet()" in rhs:
            for kind in names(ids):
                result[kind]=names(body[1]) if body is not None else []
    if not result:
        raise ValueError(f"No field lists found after {scope}")
    return result

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--koda",type=Path,required=True)
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    kotlin=args.koda/"nativeApp/src/main/kotlin/com/fcc/claude"
    runtime=(kotlin/"MiniAppRuntime.kt").read_text()
    static=(kotlin/"UiLayout.kt").read_text()
    art=(kotlin/"GeneratedNativeGraphic.kt").read_text()
    ops=runtime.split("private val appOps=mapOf(",1)[1].split("\n)",1)[0]
    fields=art.split("private val svgFields = mapOf(",1)[1].split("\n)",1)[0]
    painting=art.split("private val presentation = setOf(",1)[1].split("\n)",1)[0]
    icons=art.split("internal val generatedIconNames = setOf(",1)[1].split("\n)",1)[0]
    variants=(kotlin/"GeneratedUiStyle.kt").read_text()
    variants=re.search(r'\bval variants\s*=\s*setOf\(([^)]+)\)',variants)[1]
    canvas=groups(runtime,"val coords=when(kind)","listOf")
    assert 'if(o.has("strokeWidth")) listOf("strokeWidth")' in runtime
    canvas["ellipse"].append("strokeWidth?")
    effects=runtime.split("val effects=",1)[1].split("appKeys(o,",1)[0]
    per_shape=dict(re.findall(r'if\(kind=="([a-z]+)"\)\s*listOf\(([^)]*)\)',effects))
    generic=re.search(r'else\s+listOf\(([^)]*)\)',effects)
    if generic is None:
        raise ValueError("Default canvas effect fields not found in the Koda runtime parser.")
    for kind in canvas:
        canvas[kind].extend(f"{name}?" for name in names(per_shape.get(kind,generic[1])))
    match=re.search(r'appKeys\(shadow,\s*([^)]*)\)',runtime)
    if match is None:
        raise ValueError("Canvas shadow properties not found in the Koda runtime parser.")
    shadow=names(match[1])
    data={
        "RUNTIME_NODES":groups(runtime,"val allowed=when(type)","listOf"),
        "STATIC_NODES":groups(static,"val allowed=when(type)","setOf"),
        "RUNTIME_OPS":{key:(int(lo),int(hi)) for key,lo,hi in re.findall(r'"(\w+)" to (\d+)\.\.(\d+)',ops)},
        "CANVAS_SHAPES":canvas,
        "CANVAS_SHADOW_FIELDS":shadow,
        "SVG_ELEMENTS":{m[1]:names(m[2]) for m in re.finditer(r'"(\w+)" to (?:setOf|emptySet)\(([^)]*)\)',fields)},
        "SVG_PAINT":names(painting),
        "ICONS":names(icons),
        "BUTTON_VARIANTS":names(variants),
    }
    assert "canvas" in data["RUNTIME_NODES"] and "chart" in data["STATIC_NODES"] and "formatNumber" in data["RUNTIME_OPS"]
    assert "svg" in data["SVG_ELEMENTS"] and "check-circle" in data["ICONS"]
    result='"""Generated Koda parser contract. Refresh with scripts/export-koda-ui-contract.py."""\n\n'
    result+="\n\n".join(f"{key} = {pprint.pformat(value,sort_dicts=False)}" for key,value in data.items())+"\n"
    target=Path(__file__).resolve().parents[1]/"src/free_claude_code/koda_ui_contract.py"
    if args.check:
        if not target.exists() or target.read_text()!=result:
            raise SystemExit("The checked-in Koda contract needs refreshing.")
    else:
        target.write_text(result)

if __name__=="__main__":
    main()
