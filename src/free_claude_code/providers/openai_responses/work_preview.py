"""Private, disposable visual rehearsal. No registry, conversation writes or file inputs."""
import asyncio
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import tempfile

from free_claude_code.graphics import _native_html_widget

TOOL = {
    "type": "function", "name": "preview_miniapp",
    "description": "Privately run an inline HTML miniapp draft in an isolated mobile viewport. "
                   "Inspect the returned screenshot, test interactions, then fix and preview again if needed. "
                   "Nothing is published. Pass identical html to the final miniapp on success.",
    "parameters": {
        "type": "object", "additionalProperties": False, "required": ["html"], "properties": {
            "html": {"type": "string", "maxLength": 128000,
                     "description": "The exact self-contained HTML fragment or complete document, never a URL or path."},
            "actions": {"type": "array", "maxItems": 8, "items": {
                "type": "object", "additionalProperties": False, "required": ["op", "selector"],
                "properties": {
                    "op": {"type": "string", "enum": ["click", "expect_visible", "expect_text"]},
                    "selector": {"type": "string", "maxLength": 160, "description": "CSS selector inside the miniapp."},
                    "text": {"type": "string", "maxLength": 256,
                             "description": "Visible text substring, required for expect_text only."},
                }}},
        }},
}

# The trusted host is never given a real origin. Both documents are fulfilled
# from memory. The response header wins even if the miniapp supplies its own CSP.
_RUNNER = r"""
if(process.platform==='android')Object.defineProperty(process,'platform',{value:'linux'});
const fs=require('node:fs'), {chromium}=require(process.argv[1]);
const cfg=JSON.parse(fs.readFileSync(0,'utf8'));
const host='https://koda-preview.invalid/', child='https://koda-document.invalid/';
const policy="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data: blob:; font-src data:; media-src data: blob:; connect-src 'none'; frame-src 'none'; worker-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none'; sandbox allow-scripts";
let browser, stage='browser_unavailable', failed=null, checked=0, picture, actionIndex=null;
let runtimeError=null, denied=0, documentDelivered=false, hostDelivered=false;
async function run(){
 browser=await chromium.launch({executablePath:process.argv[2],headless:true,chromiumSandbox:true,
  timeout:6500,args:['--disable-gpu','--disable-background-networking','--disable-quic','--disable-dev-shm-usage',
   '--force-webrtc-ip-handling-policy=disable_non_proxied_udp','--proxy-server=http://127.0.0.1:0','--proxy-bypass-list=<-loopback>']});
 const ctx=await browser.newContext({viewport:{width:390,height:640},deviceScaleFactor:1,acceptDownloads:false,
  permissions:[],offline:true,colorScheme:'dark',isMobile:true,hasTouch:true});
 const page=await ctx.newPage();
 page.setDefaultTimeout(1400);
 await ctx.route('**/*',async route=>{
  const req=route.request();
  const headers={'content-type':'text/html; charset=utf-8','cache-control':'no-store','referrer-policy':'no-referrer',
   'x-dns-prefetch-control':'off','permissions-policy':'camera=(), microphone=(), geolocation=(), display-capture=(), usb=(), serial=(), payment=(), clipboard-read=(), clipboard-write=(), fullscreen=()'};
  if(req.isNavigationRequest()&&req.frame()===page.mainFrame()&&req.url()===host&&!hostDelivered){
   hostDelivered=true;
   headers['content-security-policy']="default-src 'none'; style-src 'unsafe-inline'; frame-src https://koda-document.invalid; base-uri 'none'; form-action 'none'";
   return route.fulfill({headers,body:'<!doctype html><meta name="viewport" content="width=device-width,initial-scale=1"><style>html,body,iframe{width:100%;height:100%;margin:0;border:0;display:block}body{background:#fff}</style><iframe sandbox="allow-scripts" referrerpolicy="no-referrer" src="'+child+'"></iframe>'});
  }
  if(req.isNavigationRequest()&&req.frame().parentFrame()===page.mainFrame()&&req.url()===child&&!documentDelivered){
   documentDelivered=true;headers['content-security-policy']=policy;
   return route.fulfill({headers,body:cfg.doc});
  }
  denied++;return route.abort('blockedbyclient');
 });
 if(ctx.routeWebSocket)await ctx.routeWebSocket('**/*',ws=>{denied++;ws.close()});
 page.on('pageerror',e=>{const names=['Error','TypeError','ReferenceError','RangeError','SyntaxError'];runtimeError=names.includes(e.name)?e.name:'Error'});
 page.on('dialog',d=>d.dismiss().catch(()=>{}));
 stage='render_failed';
 await page.goto(host,{waitUntil:'load',timeout:3800});
 const frame=page.frames().find(f=>f.url()===child);
 if(!documentDelivered||!frame)throw Error();
 // Check browser-enforced opaque origin, not URL appearance.
 if(!(await frame.evaluate(()=>window.origin==='null')))throw Error();
 for(const [i,a] of cfg.actions.entries()){
  actionIndex=i+1;stage='action_failed';
  const el=frame.locator('css='+a.selector).first();
  try{
   await el.waitFor({state:'visible'});
   if(a.op==='click')await el.click({timeout:1400});
   if(a.op==='expect_text'){
    const until=Date.now()+1000;let ok=false;
    do{if((await el.innerText({timeout:400})).includes(a.text)){ok=true;break}await new Promise(r=>setTimeout(r,70))}while(Date.now()<until);
    if(!ok)throw Error();
   }
   checked++;
  }catch(e){failed='action_failed';break}
 }
 stage='capture_failed';
 await page.waitForTimeout(120);
 if(frame.url()!==child||page.url()!==host){failed='navigation_blocked';return}
 // Browser pixels only. Do not return DOM/console logs or host diagnostics.
 picture=(await page.screenshot({type:'png',timeout:2200})).toString('base64');
 if(runtimeError&&!failed)failed='script_error';
 if(denied&&!failed)failed='network_blocked';
}
async function main(){
 try{await run()}catch(e){failed=stage}finally{if(browser)await browser.close().catch(()=>{})}
 process.stdout.write(JSON.stringify({ok:!failed,error:failed,runtimeError,checked,actionIndex,
  screenshot:picture||null}));
}
main().catch(()=>process.exitCode=1);
"""

_SLOTS = asyncio.Semaphore(1)
_MAX_PNG = 1_100_000


def _response(ok, error, digest, screenshot=None, **details):
    result = [{"type": "input_text", "text": json.dumps(
        {"ok": ok, "error": error, "digest": digest, **details}, separators=(",", ":"))}]
    if screenshot:
        result.append({"type": "input_image", "detail": "low",
                       "image_url": "data:image/png;base64," + screenshot})
    return result


def _prepare(args):
    if isinstance(args, str):
        if len(args) > 800000:
            raise ValueError("arguments_too_large")
        try:
            args = json.loads(args)
        except (ValueError, RecursionError):
            raise ValueError("invalid_arguments") from None
    if not isinstance(args, dict) or args.keys() - {"html", "actions"}:
        raise ValueError("invalid_arguments")
    source = args.get("html")
    if not isinstance(source, str) or not source or len(source) > 128000:
        raise ValueError("invalid_html")
    if not isinstance(args.get("actions", []), list) or len(args.get("actions", [])) > 8:
        raise ValueError("invalid_actions")
    actions = args.get("actions", [])
    for a in actions:
        if (not isinstance(a, dict) or a.keys() - {"op", "selector", "text"}
                or a.get("op") not in ("click", "expect_visible", "expect_text")
                or not isinstance(a.get("selector"), str) or not 1 <= len(a["selector"]) <= 160
                or ">>" in a["selector"] or re.search(r"[\x00-\x1f]", a["selector"])):
            raise ValueError("invalid_action")
        if (a["op"] == "expect_text" and
                (not isinstance(a.get("text"), str) or not 1 <= len(a["text"]) <= 256)
                or a["op"] != "expect_text" and "text" in a):
            raise ValueError("invalid_action")
    try:
        digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
        rendered = _native_html_widget("preview", source, complete=True)
        # Extract the envelope directly: unlike a line-based index this preserves
        # CRs etc. inside multiline JS/CSS exactly as the final WebView receives them.
        prefix, suffix = '\n\n```koda-ui\n<ui id="preview">\n', '\n</ui>\n```\n\n'
        if not rendered.startswith(prefix) or not rendered.endswith(suffix):
            raise ValueError()
        doc = rendered[len(prefix):-len(suffix)]
    except (ValueError, UnicodeError):
        raise ValueError("invalid_html") from None
    return digest, {"doc": doc, "actions": actions}


def _commands():
    node, cli = shutil.which("node"), shutil.which("playwright")
    chrome = next((x for name in ("headless_shell", "chromium", "chromium-browser", "google-chrome")
                   if (x := shutil.which(name))), None)
    if node and cli and chrome:
        module = Path(cli).resolve().parent
        if (module / "package.json").is_file():
            return node, str(module), chrome
    return None


async def _run(cmd, payload):
    node, module, chrome = cmd
    with tempfile.TemporaryDirectory(prefix="koda-preview-") as tmp:
        env = {k: os.environ[k] for k in ("PATH", "PREFIX", "LANG", "LD_LIBRARY_PATH",
                                         "ANDROID_ROOT", "ANDROID_DATA") if k in os.environ}
        env.update(HOME=tmp, TMPDIR=tmp, XDG_CACHE_HOME=tmp, XDG_CONFIG_HOME=tmp)
        proc = await asyncio.create_subprocess_exec(node, "-e", _RUNNER, module, chrome,
            env=env, cwd=tmp, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL, start_new_session=True)
        comm = asyncio.create_task(proc.communicate(json.dumps(payload).encode()))
        try:
            out, _ = await asyncio.wait_for(asyncio.shield(comm), 23)
        finally:
            if proc.returncode is None:
                # Playwright's SIGTERM handler closes its separately-owned browser group.
                try: os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError: pass
                try: await asyncio.wait_for(asyncio.shield(comm), 3)
                except asyncio.TimeoutError:
                    try: os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError: pass
                    await comm
        if proc.returncode != 0 or len(out) > 1_550_000:
            raise ValueError()
        return json.loads(out)


async def execute(arguments):
    """Returns only model-private Responses input parts, not assistant messages."""
    try:
        digest, payload = _prepare(arguments)
    except ValueError as exc:
        return _response(False, str(exc), None)
    cmd = _commands()
    if not cmd:
        return _response(False, "browser_unavailable", digest)
    try:
        await asyncio.wait_for(_SLOTS.acquire(), 8)
    except asyncio.TimeoutError:
        return _response(False, "preview_busy", digest)
    try:
        data = await _run(cmd, payload)
        png = data.get("screenshot")
        if png:
            raw = base64.b64decode(png, validate=True)
            if len(raw) > _MAX_PNG or not raw.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError()
        ok = data.get("ok") is True and bool(png)
        error = None if ok else data.get("error") or "capture_failed"
        return _response(ok, error, digest, png, checksPassed=data.get("checked", 0),
                         failedAction=data.get("actionIndex") if error == "action_failed" else None,
                         scriptError=data.get("runtimeError"))
    except asyncio.TimeoutError:
        return _response(False, "preview_timeout", digest)
    except (ValueError, OSError, AttributeError):
        return _response(False, "browser_unavailable", digest)
    finally:
        _SLOTS.release()

