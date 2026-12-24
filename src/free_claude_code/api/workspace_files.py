"""Loopback-only workspace file browser and code editor endpoints."""

from __future__ import annotations

import asyncio
import base64
import mimetypes
import os
import re
import shlex
import shutil
import tempfile
import time
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from free_claude_code.core.json_types import JsonObject

from .admin_security import require_loopback_admin

router = APIRouter(dependencies=[Depends(require_loopback_admin)])

MAX_EDITOR_FILE_SIZE = 4 * 1024 * 1024  # 4 MiB
MAX_SEARCH_SCAN = 25_000
SEARCH_SKIP_DIRS = frozenset({
    ".git",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    ".gradle",
    "build",
    "target",
    ".idea",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".next",
    "dist",
})


class WorkspacePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")


class WriteFilePayload(WorkspacePayload):
    root: str = Field(min_length=1, max_length=4096)
    path: str = Field(min_length=1, max_length=4096)
    content: str = Field(default="")
    expected_modified_ms: int | None = None


class CreateEntryPayload(WorkspacePayload):
    root: str = Field(min_length=1, max_length=4096)
    path: str = Field(min_length=1, max_length=4096)
    is_dir: bool = False
    content: str = ""


class RenameEntryPayload(WorkspacePayload):
    root: str = Field(min_length=1, max_length=4096)
    path: str = Field(min_length=1, max_length=4096)
    new_path: str = Field(min_length=1, max_length=4096)


class DeleteEntryPayload(WorkspacePayload):
    root: str = Field(min_length=1, max_length=4096)
    path: str = Field(min_length=1, max_length=4096)


def _resolve_root(root: str) -> Path:
    raw = root.strip()
    if not raw or "\x00" in raw:
        raise HTTPException(status_code=400, detail="Caminho do projeto inválido.")
    try:
        resolved = Path(raw).expanduser().resolve(strict=True)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Pasta do projeto não encontrada.") from exc
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"Não foi possível acessar a pasta: {exc}") from exc
    if not resolved.is_dir():
        raise HTTPException(status_code=400, detail="O caminho do projeto não é uma pasta.")
    return resolved


def _clean_relative_path(rel_path: str) -> str:
    cleaned = rel_path.replace("\\", "/").strip()
    if "\x00" in cleaned:
        raise HTTPException(status_code=400, detail="Caminho inválido.")
    if cleaned.startswith("/"):
        raise HTTPException(status_code=400, detail="O caminho deve ser relativo ao projeto.")
    cleaned = cleaned.strip("/")
    if not cleaned:
        return ""
    parts = cleaned.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise HTTPException(status_code=400, detail="Caminho relativo fora da pasta do projeto.")
    return "/".join(parts)


def _ensure_within_root(root_path: Path, candidate: Path, *, allow_root: bool) -> Path:
    # Walk up until we find an existing ancestor so symlink escape cannot happen even on create.
    probe = candidate
    tail: list[str] = []
    while not probe.exists() and probe != probe.parent:
        tail.append(probe.name)
        probe = probe.parent
    try:
        resolved_base = probe.resolve(strict=False)
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"Caminho inválido: {exc}") from exc
    resolved = resolved_base.joinpath(*reversed(tail)) if tail else resolved_base
    if resolved == root_path:
        if not allow_root:
            raise HTTPException(status_code=400, detail="Operação não permitida na pasta raiz.")
        return resolved
    if root_path not in resolved.parents:
        raise HTTPException(status_code=400, detail="O caminho aponta para fora do projeto.")
    return resolved


def _resolve_target(root_path: Path, rel_path: str, *, allow_root: bool = False) -> tuple[Path, str]:
    cleaned = _clean_relative_path(rel_path)
    if not cleaned:
        if not allow_root:
            raise HTTPException(status_code=400, detail="Informe o caminho do arquivo ou pasta.")
        return root_path, ""
    target = _ensure_within_root(root_path, root_path / cleaned, allow_root=allow_root)
    rel = target.relative_to(root_path).as_posix()
    return target, rel


def _modified_ms(stat_result: os.stat_result) -> int:
    return int(stat_result.st_mtime * 1000)


def _is_binary_bytes(raw: bytes) -> bool:
    if not raw:
        return False
    sample = raw[:8192]
    if b"\x00" in sample:
        return True
    try:
        raw.decode("utf-8")
        return False
    except UnicodeDecodeError:
        return True


def _entry_payload(root_path: Path, entry_path: Path) -> JsonObject | None:
    try:
        st = entry_path.stat()
    except OSError:
        return None
    is_dir = entry_path.is_dir()
    name = entry_path.name
    rel = entry_path.relative_to(root_path).as_posix()
    ext = "" if is_dir else entry_path.suffix.lstrip(".").lower()
    return {
        "name": name,
        "path": rel,
        "is_dir": is_dir,
        "size": 0 if is_dir else st.st_size,
        "modified_ms": _modified_ms(st),
        "extension": ext,
        "is_hidden": name.startswith("."),
    }


@router.get("/admin/api/code/files/list")
async def list_workspace_files(
    root: str = Query(..., min_length=1, max_length=4096),
    path: str = Query(default="", max_length=4096),
    show_hidden: bool = Query(default=True),
) -> JsonObject:
    root_path = _resolve_root(root)
    target, rel = _resolve_target(root_path, path, allow_root=True)
    if not target.exists() or not target.is_dir():
        raise HTTPException(status_code=404, detail="Diretório não encontrado.")

    entries: list[JsonObject] = []
    try:
        children = list(target.iterdir())
    except OSError as exc:
        raise HTTPException(status_code=403, detail=f"Sem permissão para listar pasta: {exc}") from exc

    for child in children:
        if not show_hidden and child.name.startswith("."):
            continue
        item = _entry_payload(root_path, child)
        if item is not None:
            entries.append(item)

    entries.sort(key=lambda item: (not bool(item["is_dir"]), str(item["name"]).lower()))
    return {
        "root": str(root_path),
        "path": rel,
        "entries": entries,
    }


@router.get("/admin/api/code/files/search")
async def search_workspace_files(
    root: str = Query(..., min_length=1, max_length=4096),
    q: str = Query(..., min_length=1, max_length=256),
    limit: int = Query(default=80, ge=1, le=200),
    show_hidden: bool = Query(default=False),
) -> JsonObject:
    root_path = _resolve_root(root)
    needle = q.strip().lower()
    if not needle:
        return {"root": str(root_path), "query": "", "entries": []}

    matches: list[tuple[int, str, JsonObject]] = []
    scanned = 0
    for dirpath, dirnames, filenames in os.walk(root_path, topdown=True, followlinks=False):
        dirnames[:] = [
            d
            for d in dirnames
            if d not in SEARCH_SKIP_DIRS and (show_hidden or not d.startswith("."))
        ]
        current_dir = Path(dirpath)
        for filename in filenames:
            scanned += 1
            if scanned > MAX_SEARCH_SCAN:
                break
            if not show_hidden and filename.startswith("."):
                continue
            file_path = current_dir / filename
            rel = file_path.relative_to(root_path).as_posix()
            name_low = filename.lower()
            rel_low = rel.lower()
            if needle not in rel_low:
                continue
            if name_low == needle:
                rank = 0
            elif name_low.startswith(needle):
                rank = 1
            elif needle in name_low:
                rank = 2
            else:
                rank = 3
            payload = _entry_payload(root_path, file_path)
            if payload is not None:
                matches.append((rank, rel_low, payload))
        if scanned > MAX_SEARCH_SCAN:
            break

    matches.sort(key=lambda row: (row[0], len(row[1]), row[1]))
    return {
        "root": str(root_path),
        "query": q.strip(),
        "entries": [row[2] for row in matches[:limit]],
        "truncated": scanned > MAX_SEARCH_SCAN or len(matches) > limit,
    }


@router.get("/admin/api/code/files/read")
async def read_workspace_file(
    root: str = Query(..., min_length=1, max_length=4096),
    path: str = Query(..., min_length=1, max_length=4096),
) -> JsonObject:
    root_path = _resolve_root(root)
    target, rel = _resolve_target(root_path, path, allow_root=False)
    if not target.exists():
        raise HTTPException(status_code=404, detail="Arquivo não encontrado.")
    if target.is_dir():
        raise HTTPException(status_code=400, detail="O caminho informado é uma pasta.")

    try:
        st = target.stat()
    except OSError as exc:
        raise HTTPException(status_code=403, detail=f"Não foi possível inspecionar o arquivo: {exc}") from exc

    if st.st_size > MAX_EDITOR_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"Arquivo muito grande para o editor ({st.st_size // 1024} KB; limite de 4 MB).",
        )

    try:
        raw = target.read_bytes()
    except OSError as exc:
        raise HTTPException(status_code=403, detail=f"Não foi possível ler o arquivo: {exc}") from exc

    if _is_binary_bytes(raw):
        return {
            "root": str(root_path),
            "path": rel,
            "name": target.name,
            "content": "",
            "size": st.st_size,
            "modified_ms": _modified_ms(st),
            "line_count": 0,
            "is_binary": True,
            "readonly": True,
        }

    text = raw.decode("utf-8")
    line_count = 1 if not text else text.count("\n") + 1
    return {
        "root": str(root_path),
        "path": rel,
        "name": target.name,
        "content": text,
        "size": len(raw),
        "modified_ms": _modified_ms(st),
        "line_count": line_count,
        "is_binary": False,
        "readonly": not os.access(target, os.W_OK),
    }


@router.put("/admin/api/code/files/write")
async def write_workspace_file(payload: WriteFilePayload) -> JsonObject:
    root_path = _resolve_root(payload.root)
    target, rel = _resolve_target(root_path, payload.path, allow_root=False)
    if target.exists() and target.is_dir():
        raise HTTPException(status_code=400, detail="O caminho informado é uma pasta.")

    encoded = payload.content.encode("utf-8")
    if len(encoded) > MAX_EDITOR_FILE_SIZE:
        raise HTTPException(status_code=413, detail="Conteúdo excede o limite de 4 MB do editor.")

    existed = target.exists()
    if existed and payload.expected_modified_ms is not None:
        current_ms = _modified_ms(target.stat())
        if abs(current_ms - payload.expected_modified_ms) > 1:
            raise HTTPException(
                status_code=409,
                detail="O arquivo foi alterado externamente. Recarregue ou salve novamente para sobrescrever.",
            )

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        fd, tmp_name = tempfile.mkstemp(prefix=".fcc_edit_", dir=str(target.parent))
        tmp_path = Path(tmp_name)
        with os.fdopen(fd, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        if existed:
            try:
                shutil.copymode(target, tmp_path)
            except OSError:
                pass
        os.replace(tmp_path, target)
        tmp_path = None
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Falha ao salvar arquivo: {exc}") from exc
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    st = target.stat()
    line_count = 1 if not payload.content else payload.content.count("\n") + 1
    return {
        "root": str(root_path),
        "path": rel,
        "name": target.name,
        "size": st.st_size,
        "modified_ms": _modified_ms(st),
        "line_count": line_count,
    }


@router.post("/admin/api/code/files/create", status_code=201)
async def create_workspace_entry(payload: CreateEntryPayload) -> JsonObject:
    root_path = _resolve_root(payload.root)
    target, rel = _resolve_target(root_path, payload.path, allow_root=False)
    if target.exists():
        raise HTTPException(status_code=409, detail="Já existe um arquivo ou pasta com esse nome.")

    try:
        if payload.is_dir:
            target.mkdir(parents=True, exist_ok=False)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            encoded = payload.content.encode("utf-8")
            if len(encoded) > MAX_EDITOR_FILE_SIZE:
                raise HTTPException(status_code=413, detail="Conteúdo excede o limite de 4 MB.")
            target.write_bytes(encoded)
    except HTTPException:
        raise
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Não foi possível criar item: {exc}") from exc

    entry = _entry_payload(root_path, target)
    if entry is None:
        raise HTTPException(status_code=500, detail="Falha ao ler item recém-criado.")
    return {"root": str(root_path), "entry": entry}


@router.post("/admin/api/code/files/rename")
async def rename_workspace_entry(payload: RenameEntryPayload) -> JsonObject:
    root_path = _resolve_root(payload.root)
    source, _ = _resolve_target(root_path, payload.path, allow_root=False)
    dest, _ = _resolve_target(root_path, payload.new_path, allow_root=False)
    if not source.exists():
        raise HTTPException(status_code=404, detail="Arquivo ou pasta de origem não encontrado.")
    if dest.exists() and source != dest:
        raise HTTPException(status_code=409, detail="Já existe um item com o novo nome.")

    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        source.rename(dest)
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Não foi possível renomear: {exc}") from exc

    entry = _entry_payload(root_path, dest)
    if entry is None:
        raise HTTPException(status_code=500, detail="Falha ao inspecionar item renomeado.")
    return {"root": str(root_path), "entry": entry}


@router.post("/admin/api/code/files/delete")
async def delete_workspace_entry(payload: DeleteEntryPayload) -> JsonObject:
    root_path = _resolve_root(payload.root)
    target, rel = _resolve_target(root_path, payload.path, allow_root=False)
    if not target.exists() and not target.is_symlink():
        raise HTTPException(status_code=404, detail="Arquivo ou pasta não encontrado.")

    try:
        if target.is_dir() and not target.is_symlink():
            shutil.rmtree(target)
        else:
            target.unlink()
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Não foi possível excluir: {exc}") from exc

    return {"root": str(root_path), "deleted": rel}


class RunFilePayload(WorkspacePayload):
    root: str = Field(default="", max_length=4096)
    path: str = Field(default="", max_length=4096)
    filename: str = Field(default="", max_length=255)
    content: str | None = Field(default=None, max_length=MAX_EDITOR_FILE_SIZE)


def _decode_root_b64(encoded: str) -> str:
    padded = encoded + "=" * (-len(encoded) % 4)
    try:
        return base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8")
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Raiz de preview inválida.") from exc


ERUDA_SNIPPET = '<script src="https://cdn.jsdelivr.net/npm/eruda"></script><script>if(window.eruda){eruda.init();}</script>'

_HTML_ROOT_ATTR_RE = re.compile(
    r"""(?P<prefix>\b(?:href|src|poster)\s*=\s*)(?P<quote>["'])/(?!/)"""
    r"""(?P<path>[^"'#?]+)(?P<suffix>[?#][^"']*)?(?P=quote)""",
    re.IGNORECASE,
)
_CSS_ROOT_URL_RE = re.compile(
    r"""url\(\s*(?P<quote>["']?)/(?!/)"""
    r"""(?P<path>[^)"'#?]+)(?P<suffix>[?#][^)"']*)?(?P=quote)\s*\)""",
    re.IGNORECASE,
)


def _resolve_preview_asset(root_path: Path, target_dir: Path, raw_rel: str) -> str | None:
    clean_rel = raw_rel.strip().lstrip("/")
    if not clean_rel or clean_rel.startswith("admin/api/"):
        return None
    candidates = [
        root_path / clean_rel,
        target_dir / clean_rel,
    ]
    for sub in ("web", "public", "static", "dist", "assets"):
        candidates.append(root_path / sub / clean_rel)
    root_resolved = root_path.resolve()
    for cand in candidates:
        try:
            resolved = cand.resolve()
            resolved.relative_to(root_resolved)
        except Exception:
            continue
        if resolved.is_file():
            return resolved.relative_to(root_resolved).as_posix()
    return None


def _rewrite_preview_html(html: str, root_b64: str, root_path: Path, target_dir: Path) -> str:
    prefix_base = f"/admin/api/code/files/preview/{root_b64}/"

    def _repl_attr(m: re.Match[str]) -> str:
        resolved_rel = _resolve_preview_asset(root_path, target_dir, m.group("path"))
        if not resolved_rel:
            return m.group(0)
        suffix = m.group("suffix") or ""
        q = m.group("quote")
        return f"{m.group('prefix')}{q}{prefix_base}{resolved_rel}{suffix}{q}"

    def _repl_css_url(m: re.Match[str]) -> str:
        resolved_rel = _resolve_preview_asset(root_path, target_dir, m.group("path"))
        if not resolved_rel:
            return m.group(0)
        suffix = m.group("suffix") or ""
        q = m.group("quote") or ""
        return f"url({q}{prefix_base}{resolved_rel}{suffix}{q})"

    out = _HTML_ROOT_ATTR_RE.sub(_repl_attr, html)
    return _CSS_ROOT_URL_RE.sub(_repl_css_url, out)


@router.get("/admin/api/code/files/preview/{root_b64}/{rel_path:path}")
async def preview_workspace_file(root_b64: str, rel_path: str):
    root_path = _resolve_root(_decode_root_b64(root_b64))
    target, _ = _resolve_target(root_path, rel_path, allow_root=False)
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Arquivo não encontrado.")
    suffix = target.suffix.lower()
    if suffix in (".html", ".htm"):
        html = target.read_text(encoding="utf-8", errors="replace")
        html = _rewrite_preview_html(html, root_b64, root_path, target.parent)
        if "cdn.jsdelivr.net/npm/eruda" not in html:
            lower = html.lower()
            idx = lower.rfind("</body>")
            if idx >= 0:
                html = html[:idx] + ERUDA_SNIPPET + "\n" + html[idx:]
            else:
                idx = lower.rfind("</html>")
                if idx >= 0:
                    html = html[:idx] + ERUDA_SNIPPET + "\n" + html[idx:]
                else:
                    html = html + "\n" + ERUDA_SNIPPET
        return HTMLResponse(content=html)
    if suffix == ".css":
        css = target.read_text(encoding="utf-8", errors="replace")
        css = _CSS_ROOT_URL_RE.sub(
            lambda m: (
                f"url({m.group('quote') or ''}/admin/api/code/files/preview/{root_b64}/{resolved}{m.group('suffix') or ''}{m.group('quote') or ''})"
                if (resolved := _resolve_preview_asset(root_path, target.parent, m.group("path")))
                else m.group(0)
            ),
            css,
        )
        return Response(content=css, media_type="text/css; charset=utf-8")
    media_type, _ = mimetypes.guess_type(str(target))
    return FileResponse(str(target), media_type=media_type or "application/octet-stream")


def _build_run_command(file_path: Path) -> tuple[list[str], str]:
    ext = file_path.suffix.lower()
    str_path = str(file_path)
    if ext in (".py", ".pyw"):
        exe = shutil.which("python3") or shutil.which("python") or "python3"
        return [exe, str_path], f"python3 {file_path.name}"
    if ext in (".js", ".mjs", ".cjs"):
        exe = shutil.which("node") or "node"
        return [exe, str_path], f"node {file_path.name}"
    if ext in (".ts", ".mts", ".cts"):
        tsx = shutil.which("tsx")
        if tsx:
            return [tsx, str_path], f"tsx {file_path.name}"
        npx = shutil.which("npx") or "npx"
        return [npx, "--yes", "tsx", str_path], f"npx tsx {file_path.name}"
    if ext in (".sh", ".bash", ".zsh"):
        exe = shutil.which("bash") or "/data/data/com.termux/files/usr/bin/bash"
        return [exe, str_path], f"bash {file_path.name}"
    if ext == ".rb":
        return [shutil.which("ruby") or "ruby", str_path], f"ruby {file_path.name}"
    if ext == ".php":
        return [shutil.which("php") or "php", str_path], f"php {file_path.name}"
    if ext == ".lua":
        return [shutil.which("lua") or "lua", str_path], f"lua {file_path.name}"
    if ext == ".pl":
        return [shutil.which("perl") or "perl", str_path], f"perl {file_path.name}"
    if ext == ".go":
        return [shutil.which("go") or "go", "run", str_path], f"go run {file_path.name}"
    if ext == ".c":
        out_bin = os.path.join(tempfile.gettempdir(), f"fcc_run_{os.getpid()}")
        cmd = f"clang {shlex.quote(str_path)} -o {shlex.quote(out_bin)} && {shlex.quote(out_bin)}"
        return [shutil.which("bash") or "bash", "-c", cmd], f"clang {file_path.name} && run"
    if ext in (".cpp", ".cc", ".cxx"):
        out_bin = os.path.join(tempfile.gettempdir(), f"fcc_run_{os.getpid()}")
        cmd = f"clang++ {shlex.quote(str_path)} -o {shlex.quote(out_bin)} && {shlex.quote(out_bin)}"
        return [shutil.which("bash") or "bash", "-c", cmd], f"clang++ {file_path.name} && run"
    if ext == ".rs":
        out_bin = os.path.join(tempfile.gettempdir(), f"fcc_run_{os.getpid()}")
        cmd = f"rustc {shlex.quote(str_path)} -o {shlex.quote(out_bin)} && {shlex.quote(out_bin)}"
        return [shutil.which("bash") or "bash", "-c", cmd], f"rustc {file_path.name} && run"
    raise HTTPException(status_code=400, detail=f"Execução não suportada para arquivos {ext or 'sem extensão'}.")


@router.post("/admin/api/code/files/run")
async def run_workspace_file(payload: RunFilePayload) -> JsonObject:
    temp_file: Path | None = None
    try:
        if payload.root.strip() and payload.path.strip() and not payload.path.startswith(("uri:", "shared:")):
            root_path = _resolve_root(payload.root)
            target, _ = _resolve_target(root_path, payload.path, allow_root=False)
            if not target.exists() or not target.is_file():
                raise HTTPException(status_code=404, detail="Arquivo não encontrado.")
            cwd = str(target.parent)
        elif payload.content is not None and payload.filename.strip():
            suffix = Path(payload.filename.strip()).suffix
            fd, tmp_name = tempfile.mkstemp(prefix="fcc_exec_", suffix=suffix or ".txt")
            os.close(fd)
            temp_file = Path(tmp_name)
            temp_file.write_text(payload.content, encoding="utf-8")
            target = temp_file
            cwd = str(temp_file.parent)
        else:
            raise HTTPException(status_code=400, detail="Informe o arquivo ou o conteúdo para executar.")

        argv, display_cmd = _build_run_command(target)
        started = time.monotonic()
        timed_out = False
        try:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                cwd=cwd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=30.0)
                exit_code = proc.returncode if proc.returncode is not None else -1
            except asyncio.TimeoutError:
                timed_out = True
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                stdout_b, stderr_b = await proc.communicate()
                exit_code = -1
        except FileNotFoundError as exc:
            raise HTTPException(status_code=400, detail=f"Interpretador não encontrado no Termux: {argv[0]}") from exc

        duration_ms = int((time.monotonic() - started) * 1000)
        stdout = stdout_b.decode("utf-8", errors="replace")[:120_000]
        stderr = stderr_b.decode("utf-8", errors="replace")[:120_000]
        return {
            "command": display_cmd,
            "stdout": stdout,
            "stderr": stderr,
            "exit_code": exit_code,
            "duration_ms": duration_ms,
            "timed_out": timed_out,
        }
    finally:
        if temp_file is not None:
            try:
                temp_file.unlink()
            except OSError:
                pass
