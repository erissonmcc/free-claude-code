"""FCC-owned media functions. No MCP transport or upstream hosted video tool."""
import asyncio
import base64
import io
import math
import wave
import importlib.util
import json
import re
import secrets
import threading
import time
from collections import OrderedDict
from pathlib import Path
from functools import lru_cache
from loguru import logger

KEY_PATH = Path.home()/".fcc/local-video-client-key"
HEADER = "x-fcc-local-video"
ENGINE_PATH = Path.home()/".local/share/local-video-mcp/server.py"
PREFIX = "video_"
LEGACY_PREFIX = "fcc_video_"

_DIRECT_ENGINE_NAMES = frozenset({"video_view", "video_tool_info", "video_tool_mock_media"})

def wire_name(name):
    if name == "read_video":
        return "video_inspector"
    return name if name.startswith(PREFIX) else PREFIX + name

def engine_name(name):
    if name in ("video_inspector", "fcc_video_read"):
        return "read_video"
    if name in _DIRECT_ENGINE_NAMES:
        return name
    stripped = name.removeprefix(LEGACY_PREFIX)
    if stripped in _DIRECT_ENGINE_NAMES:
        return stripped
    return stripped.removeprefix(PREFIX)
MEDIA_INTENT = re.compile(r"v[ií]deos?|[aá]udios?|\.mp4\b|\.mkv\b|\.webm\b|\.mov\b|\.m4v\b|\.avi\b|\.3gp\b|\.wav\b|\.mp3\b|\.m4a\b|\.flac\b|\.ogg\b|assista|ouça|listen|watch|dublagem|frames?|media",re.I)
_LOCK=threading.Lock()

def local_key():
    try: return KEY_PATH.read_text().strip()
    except OSError: return ""

def enabled(headers):
    key=local_key()
    value=next((v for k,v in (headers or {}).items() if k.lower()==HEADER),"")
    valid = bool(key and isinstance(value,str) and secrets.compare_digest(key,value))
    if value: logger.info("FCC video local authorization: {}", valid)
    return valid

@lru_cache(maxsize=1)
def engine():
    spec=importlib.util.spec_from_file_location("_fcc_native_video_engine",ENGINE_PATH)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def user_texts(body):
    messages=body.get("input")
    if isinstance(messages,str): return [messages]
    result=[]
    for item in messages or []:
        if not isinstance(item,dict) or item.get("role")!="user": continue
        content=item.get("content",[])
        if isinstance(content,str): result.append(content)
        elif isinstance(content,list):
            result.append("\n".join(p.get("text","") for p in content
                                  if isinstance(p,dict) and p.get("type")=="input_text" and isinstance(p.get("text"),str)))
    return result

def setup(body,*,uploaded_only=False):
    texts=user_texts(body)
    if not texts or (not uploaded_only and not MEDIA_INTENT.search("\n".join(
        t for t in texts if not t.lstrip().startswith(("<subagent_notification>", "<turn_aborted>"))
    ))):
        return None
    logger.info("FCC native media request: model={}, tool_choice={}",body.get("model"),body.get("tool_choice"))
    if body.get("tool_choice") not in (None,"auto"): return None
    tools=body.get("tools") or []
    definitions={wire_name(t["name"]):t for t in engine().TOOLS if not uploaded_only or t["name"]=="video_view"}
    if any(isinstance(t,dict) and t.get("name") in definitions for t in tools): return None
    new=dict(body)
    new["tools"]=[*tools,*[{"type":"function","name":name,"description":t["description"],
         "parameters":t["inputSchema"],"strict":False} for name,t in definitions.items()]]
    return new,definitions,"\n".join(texts)

class AuthorizedMedia:
    def __init__(self,text,allowed_uploads=None):
        self.text=text
        self.refs=set()
        self.allowed_uploads=frozenset(allowed_uploads) if allowed_uploads is not None else None
    def _source(self,value,url=False):
        if self.allowed_uploads is not None and (url or not isinstance(value,str) or value not in self.allowed_uploads):
            raise ValueError("Choose the exact video path attached to this turn.")
        if isinstance(value,dict):
            if not url and set(value)=={"$ref"} and str(value["$ref"]).endswith(".source_ref"): return
            raise ValueError("Invalid source reference.")
        if not isinstance(value,str) or not value: raise ValueError("A media source is required.")
    def check(self,args):
        for name in ("path","source_ref","audio_source_ref","url"):
            if name in args:
                val = args[name]
                if isinstance(val, str) and val.lower().startswith("internal storage/"):
                    args[name] = "/storage/emulated/0/" + val[len("internal storage/"):]
                self._source(args[name],url=name=="url")
        if "steps" in args:
            for step in args["steps"]:
                if isinstance(step,dict) and isinstance(step.get("args"),dict): self.check(step["args"])
    def remember(self,meta):
        if isinstance(meta,dict):
            if isinstance(meta.get("source_ref"),str): self.refs.add(meta["source_ref"])
            for row in meta.get("results",[]):
                if isinstance(row,dict) and row.get("status")=="ok": self.remember(row.get("metadata"))

def call_key(name,args):
    """Stable per-inference identity; audio-only knobs cannot cause another read."""
    name=engine_name(name)
    if isinstance(args,dict):
        args=dict(args)
        if name in ("video_view","read_video","sample_video") and args.get("modalities")==["audio"]:
            name="audio_only"
            for key in ("fps","resolution","max_frames","compression","frame_layout","frame_selection"):
                args.pop(key,None)
            args.setdefault("start",0)
            args.setdefault("end",None)
            if isinstance(args.get("start"),(float,int)) and not isinstance(args.get("start"),bool):
                args["start"]=float(args["start"])
            if isinstance(args.get("end"),(float,int)) and not isinstance(args.get("end"),bool):
                args["end"]=float(args["end"])
        if args.get("cursor") is None: args.pop("cursor",None)
    return name,json.dumps(args,sort_keys=True,separators=(",",":"),ensure_ascii=False)


def duplicate_result(previous_call_id, prior_failed, metadata=None):
    return [{"type":"input_text","text":json.dumps({
        "status":"duplicate_skipped","previous_call_id":previous_call_id,
        "previous_result_failed":prior_failed,
        "previous_result":metadata or {},
        "message":"This identical local media operation has already returned a result earlier in the current inference. Use that result. Do not call again with unchanged arguments. If it failed, correct the arguments or report the error; if more data is needed, use a new interval or the returned next_cursor."
    },ensure_ascii=False)}]


def result_metadata(parts):
    for p in parts:
        if isinstance(p,dict) and p.get("type")=="input_text":
            try:
                obj=json.loads(p.get("text",""))
                if isinstance(obj,dict):return obj
            except (ValueError,TypeError):pass
    return {}


def audio_url_chars(parts):
    return sum(len(p.get("audio_url","")) for p in parts if p.get("type")=="input_audio")


def decoded_audio_bytes(part):
    """Estimate provider-normalized PCM16 mono 24 kHz bytes for WAV/PCM inputs."""
    url=part.get("audio_url")
    if not isinstance(url,str) or "," not in url: return None
    prefix,data=url.split(",",1)
    try:
        if prefix=="data:audio/wav;base64":
            # Local WAV headers are small; avoid decoding the complete Base64 payload.
            with wave.open(io.BytesIO(base64.b64decode(data[:16384])),"rb") as w:
                return math.ceil(w.getnframes()*engine().AUDIO_BUDGET_BYTES_PER_SECOND/w.getframerate())
        if prefix=="data:audio/pcm;base64":
            fmt=part.get("format") or {}; rate=fmt.get("sample_rate") if isinstance(fmt,dict) else None
            if isinstance(rate,int) and rate>0:
                raw=len(data)//4*3-(2 if data.endswith("==") else 1 if data.endswith("=") else 0)
                return math.ceil(raw*engine().AUDIO_BUDGET_BYTES_PER_SECOND/(2*rate))
    except (ValueError,EOFError,wave.Error,TypeError): pass
    return None


def fit_audio_history(history,local_call_ids,*,protected_call_ids=()):
    """Keep the newest local audio within budget; preserve all text and user audio."""
    limit=engine().AUDIO_REQUEST_MAX_DECODED_BYTES
    total=0; candidates=[]; unknown=0
    for i,item in enumerate(history):
        if not isinstance(item,dict): continue
        for field in ("content","output"):
            parts=item.get(field)
            if not isinstance(parts,list): continue
            for j,part in enumerate(parts):
                if not isinstance(part,dict) or part.get("type")!="input_audio": continue
                n=decoded_audio_bytes(part)
                if n is None: unknown+=1;continue
                total+=n
                if item.get("type")=="function_call_output" and item.get("call_id") in local_call_ids and item.get("call_id") not in protected_call_ids:
                    candidates.append((i,field,j,n))
    if total<=limit: return history,0,unknown
    result=list(history); retired=0
    for i,field,j,n in candidates:
        if total<=limit:break
        item=dict(result[i]); parts=list(item[field]); parts[j]={"type":"input_text","text":"[FCC audio budget: previously delivered audio block retired from this request to respect the 64 MiB decoded-audio limit. Original timing metadata and earlier text remain. Use saved findings; if exact audio is needed, request only that interval.]"};item[field]=parts;result[i]=item;total-=n;retired+=1
    if total>limit:
        raise ValueError("Audio context exceeds the 64 MiB decoded audio budget even after retiring older local audio. Use a smaller new interval or a new conversation.")
    return result,retired,unknown


def execute(name,args,auth,*,audio_page_seconds=None):
    try:
        if not isinstance(args,dict): raise ValueError("Expected object arguments.")
        auth.check(args)
        source=args.get("source_ref")
        if (engine_name(name) in {"read_video","sample_video"} and isinstance(source,str)
                and "/code-attachments/" in source and args.get("modalities")!=["audio"]):
            args.setdefault("frame_layout","sheets")
        with _LOCK:
            blocks=engine().call(engine_name(name),args,audio_page_seconds=audio_page_seconds)
        parts=[]
        for b in blocks:
            kind=b["type"]
            if kind=="text":
                try: auth.remember(json.loads(b["text"]))
                except (ValueError,TypeError): pass
                parts.append({"type":"input_text","text":b["text"]})
            elif kind=="image": parts.append({"type":"input_image","image_url":"data:"+b["mimeType"]+";base64,"+b["data"],"detail":"original"})
            elif kind=="audio":
                url="data:"+b["mimeType"]+";base64,"+b["data"]
                if len(url)>engine().AUDIO_URL_MAX_CHARS:
                    raise ValueError("Audio block exceeds provider audio_url length limit.")
                parts.append({"type":"input_audio","audio_url":url})
        return parts
    except Exception as e:
        return [{"type":"input_text","text":"FCC local media error: "+str(e)[:500]}]

class CapturePresenter:
    """Capture original response output while retaining the existing presentation."""
    def __init__(self,inner,native_protocol):
        self.inner=inner
        self.native_protocol=native_protocol
        self.output=[]
        self.success=False
    def __getattr__(self,name): return getattr(self.inner,name)
    def feed(self,kind,payload):
        if kind=="response.output_item.done" and isinstance(payload.get("item"),dict):
            self.output.append(payload["item"])
        if kind=="response.completed":
            self.success=True
            response=payload.get("response",{})
            if isinstance(response.get("output"),list):
                # Some subscription streams omit completed tool items from the
                # terminal snapshot. Preserve item.done data as authoritative.
                merged={i.get("id") or i.get("call_id"):i for i in self.output if isinstance(i,dict)}
                for i in response["output"]:
                    if isinstance(i,dict):
                        k=i.get("id") or i.get("call_id")
                        if k not in merged or i.get("arguments"):
                            merged[k]=i
                self.output=list(merged.values())
        return self.inner.feed(kind,payload)


_REQUEST_TOOL_SINKS: dict[str, tuple[str, object, str | None, str | None]] = {}
_REQUEST_UPLOADS: dict[str, tuple[str,...]] = {}
_REQUEST_VISUAL_SINKS = {}

def request_visual_sink(request_id):
    entry = _REQUEST_VISUAL_SINKS.get(request_id)
    return entry[0] if entry else None


def request_visual_scope(request_id):
    entry = _REQUEST_VISUAL_SINKS.get(request_id)
    return entry[1] if entry else None



def request_uploaded_paths(request_id):
    return _REQUEST_UPLOADS.get(request_id)

# The Codex client receives only the final/public response of an intercepted
# round. Reattach hidden call/output pairs at a verified public item anchor
# on the next request. Never use another session's entries or invent anchors.
_MEDIA_HISTORY = OrderedDict()
_HISTORY_LOCK = threading.Lock()
_HISTORY_TTL = 6 * 3600
_HISTORY_MAX_SESSIONS = 12
_HISTORY_MAX_GROUPS = 96
_HISTORY_MEDIA_CHARS = 96 * 1024 * 1024


def item_keys(item):
    if not isinstance(item,dict): return ()
    keys=[]
    if isinstance(item.get("id"),str) and item["id"]:keys.append(("id",item["id"]))
    if item.get("type") in ("function_call","custom_tool_call","function_call_output","custom_tool_call_output") and isinstance(item.get("call_id"),str):
        keys.append((item["type"],item["call_id"]))
    return tuple(keys)


def request_session(request_id):
    entry=_REQUEST_TOOL_SINKS.get(request_id)
    return entry[0] if entry is not None else None


def request_run(request_id):
    entry=_REQUEST_TOOL_SINKS.get(request_id)
    return entry[2] if entry is not None else None


def _media_chars(items):
    return sum(len(p.get("audio_url",p.get("image_url",""))) for item in items if isinstance(item,dict) for p in (item.get("output") if isinstance(item.get("output"),list) else []) if isinstance(p,dict) and p.get("type") in ("input_audio","input_image"))


def _retire_media(items):
    result=[]
    for item in items:
        if not isinstance(item,dict) or not isinstance(item.get("output"),list):result.append(item);continue
        parts=[{"type":"input_text","text":"[FCC media cache: old raw media retired; timing and result metadata remain. Reinspect only if the exact media is needed.]"} if isinstance(p,dict) and p.get("type") in ("input_audio","input_image") else p for p in item["output"]]
        result.append({**item,"output":parts})
    return result


def _prune_history(now):
    for sid,(ts,groups) in list(_MEDIA_HISTORY.items()):
        if now-ts>_HISTORY_TTL:_MEDIA_HISTORY.pop(sid,None)
    while len(_MEDIA_HISTORY)>_HISTORY_MAX_SESSIONS:_MEDIA_HISTORY.popitem(last=False)
    size=sum(_media_chars(items) for _,groups in _MEDIA_HISTORY.values() for _,items,_ in groups)
    if size>_HISTORY_MEDIA_CHARS:
        for sid,(ts,groups) in list(_MEDIA_HISTORY.items()):
            for i,(anchors,items,run_id) in enumerate(groups):
                n=_media_chars(items)
                if n:groups[i]=(anchors,_retire_media(items),run_id);size-=n
                if size<=_HISTORY_MEDIA_CHARS:return


def remember_media_history(request_id, public_items, hidden_items, *, prior_history=None):
    sid=request_session(request_id)
    anchors=tuple(dict.fromkeys(k for item in public_items for k in item_keys(item)))
    if not sid or not anchors or not hidden_items:return
    now=time.monotonic()
    with _HISTORY_LOCK:
        _prune_history(now)
        _,groups=_MEDIA_HISTORY.pop(sid,(now,[]))
        # Persist any prior budget retirements so retired raw media is not resurrected.
        if prior_history is not None:
            latest={k:item for item in prior_history for k in item_keys(item) if k[0]=="function_call_output"}
            groups=[(keys,[latest.get(("function_call_output",item.get("call_id")),item) if isinstance(item,dict) and item.get("type")=="function_call_output" else item for item in items],rid) for keys,items,rid in groups]
        groups=[(keys,items,rid) for keys,items,rid in groups if not set(keys).intersection(anchors)]
        groups.append((anchors,list(hidden_items),request_run(request_id)))
        _MEDIA_HISTORY[sid]=(now,groups[-_HISTORY_MAX_GROUPS:])
        _prune_history(now)


def restore_media_history(request_id, history):
    sid=request_session(request_id)
    if not sid or not isinstance(history,list):return history,set(),{}
    now=time.monotonic()
    with _HISTORY_LOCK:
        _prune_history(now)
        entry=_MEDIA_HISTORY.get(sid)
        if not entry:return history,set(),{}
        groups=list(entry[1]);_MEDIA_HISTORY.move_to_end(sid)
        _MEDIA_HISTORY[sid]=(now,entry[1])
    slots={};keys={k for item in history for k in item_keys(item)}
    for anchors,items,rid in groups:
        aset=set(anchors)
        match=next((i for i,item in enumerate(history) if aset.intersection(item_keys(item))),None)
        if match is not None:slots.setdefault(match,[]).extend((item,rid) for item in items)
    out=[]; local_ids=set(); seen={};pending={}
    for i,item in enumerate(history):
        for hidden,rid in slots.get(i,[]):
            hkeys=item_keys(hidden)
            if any(k in keys for k in hkeys):continue
            keys.update(hkeys);out.append(hidden)
            if hidden.get("type")=="function_call" and hidden.get("name","").startswith((PREFIX,LEGACY_PREFIX)):
                try:args=json.loads(hidden.get("arguments",""));pending[hidden["call_id"]]=call_key(hidden["name"],args)
                except (ValueError,TypeError,KeyError):pass
            if hidden.get("type")=="function_call_output" and hidden.get("call_id") in pending:
                cid=hidden["call_id"];local_ids.add(cid);parts=hidden.get("output",[]);meta=result_metadata(parts)
                # Only deduplicate across requests if the original media is still
                # available; a deliberate re-read of retired media remains valid.
                if rid is not None and rid==request_run(request_id) and any(isinstance(p,dict) and p.get("type") in ("input_audio","input_image") for p in parts):seen[pending[cid]]=(cid,False,meta)
        out.append(item)
        # Run ID, not the user role, distinguishes a new turn from Codex-injected context messages.
    return out,local_ids,seen



def request_workspace(request_id: str | None) -> str | None:
    entry = _REQUEST_TOOL_SINKS.get(request_id)
    return entry[3] if entry is not None else None


def bind_request_session(request_id: str | None, session_id: str, sink, *, run_id=None, workspace=None, allowed_uploads=None, on_visual=None, visual_generation=None) -> None:
    if request_id and session_id and callable(sink):
        _REQUEST_TOOL_SINKS[request_id] = (session_id, sink, run_id, workspace)
        _REQUEST_VISUAL_SINKS.pop(request_id, None)
        if run_id and callable(on_visual) and isinstance(visual_generation, str) and visual_generation:
            # The router binds this only for the active, authenticated Work run.
            async def visual(call_id, raw_arguments, *, status):
                await on_visual(session_id, run_id, call_id, raw_arguments, status=status)
            _REQUEST_VISUAL_SINKS[request_id] = (visual, (session_id, run_id, visual_generation))
        if allowed_uploads:
            _REQUEST_UPLOADS[request_id]=tuple(allowed_uploads)


def unbind_request_session(request_id: str | None) -> None:
    if request_id:
        _REQUEST_TOOL_SINKS.pop(request_id, None)
        _REQUEST_UPLOADS.pop(request_id,None)
        _REQUEST_VISUAL_SINKS.pop(request_id, None)


async def emit_tool_event(
    request_id: str | None,
    call_id: str,
    tool_name: str,
    arguments,
    *,
    status: str,
    output_text: str = "",
) -> None:
    if not request_id:
        return
    entry = _REQUEST_TOOL_SINKS.get(request_id)
    if entry is None:
        return
    session_id, sink, _, _ = entry
    try:
        await sink(
            session_id,
            call_id,
            tool_name,
            arguments if isinstance(arguments, dict) else {},
            status=status,
            output_text=output_text,
        )
    except Exception as exc:
        logger.warning("FCC native media event failed: request_id={}, tool={}, status={}, error={}",
                       request_id, tool_name, status, type(exc).__name__)
