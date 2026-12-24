"""Bounded, read-only supplemental documents for a catalog-selected skill.

The manifest is trusted input from the registry, never a client-supplied path.
Discovery inspects names and file metadata; decoding occurs only upon explicit read.
"""
import os
import stat
import unicodedata
from contextlib import ExitStack, contextmanager
from pathlib import Path

MAX_BYTES = 64 * 1024
MAX_ENTRIES = 4096
MAX_RESOURCES = 256
MAX_DEPTH = 8
_DIRS = {"references", "refs", "examples", "assets", "docs"}
_EXTS = {".md", ".markdown", ".txt", ".rst", ".adoc"}
_ROOT_DOCS = {"readme", "spec", "sources", "reference", "references", "examples",
              "guide", "usage", "workflow", "instructions", "changelog", "license"}


def _component(s):
    return (0 < len(s) <= 255 and not s.startswith(".") and
            not any(ch in "/\\:" or unicodedata.category(ch).startswith("C") for ch in s))


def _doc(parts):
    path = Path(parts[-1])
    return (path.suffix.lower() in _EXTS and
            (path.stem.lower() in _ROOT_DOCS if len(parts) == 1 else parts[0] in _DIRS))


def _parts(relative):
    if not isinstance(relative, str) or not 0 < len(relative) <= 1024:
        raise ValueError("Invalid relative document path.")
    parts = relative.split("/")
    if len(parts) > MAX_DEPTH or not all(_component(part) for part in parts) or not _doc(parts):
        raise ValueError("Not a permitted skill document path.")
    return parts


@contextmanager
def _dir(name, parent=None, *, traversal=False):
    # Fail closed if the platform lacks descriptor-relative POSIX operations.
    access = getattr(os, "O_PATH", os.O_RDONLY) if traversal else os.O_RDONLY
    fd = os.open(name, access | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
    try:
        yield fd
    finally:
        os.close(fd)


@contextmanager
def _root(manifest):
    if (not isinstance(manifest, Path) or manifest.anchor != "/" or
            manifest.name != "SKILL.md" or ".." in manifest.parts or len(manifest.parts) > 128):
        raise ValueError("Expected an absolute catalog manifest.")
    try:
        with ExitStack() as opened:
            # Android may allow path traversal through an ancestor while
            # denying a readable descriptor for it. Enumerate only the skill root.
            fd = opened.enter_context(_dir("/", traversal=True))
            for component in manifest.parent.parts[1:]:
                fd = opened.enter_context(_dir(component, fd, traversal=True))
            fd = opened.enter_context(_dir(".", fd))
            if not stat.S_ISREG(os.stat("SKILL.md", dir_fd=fd, follow_symlinks=False).st_mode):
                raise ValueError("Invalid registered skill manifest.")
            yield fd
    except (OSError, NotImplementedError, AttributeError) as exc:
        raise ValueError("Cannot access the registered skill document.") from exc


def _eligible(st):
    return stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and st.st_size <= MAX_BYTES


def resource_paths(manifest: Path) -> list[str]:
    """List eligible document names; never preload file contents or dereference links."""
    found = []
    visited = 0

    def scan(parent, prefix):
        nonlocal visited
        with os.scandir(parent) as entries:
            for entry in entries:
                visited += 1
                if visited > MAX_ENTRIES:
                    raise ValueError("Skill document inventory exceeds the entry limit.")
                if not _component(entry.name):
                    continue
                parts = (*prefix, entry.name)
                if len("/".join(parts)) > 1024:
                    continue
                try:
                    if _doc(parts) and _eligible(entry.stat(follow_symlinks=False)):
                        if len(found) >= MAX_RESOURCES:
                            raise ValueError("Skill document inventory exceeds the document limit.")
                        found.append("/".join(parts))
                    elif (len(parts) < MAX_DEPTH and (prefix or entry.name in _DIRS)
                          and entry.is_dir(follow_symlinks=False)):
                        with _dir(entry.name, parent) as child:
                            scan(child, parts)
                except (FileNotFoundError, PermissionError, NotADirectoryError):
                    continue

    with _root(manifest) as root:
        scan(root, ())
    return sorted(found)


def read_resource(manifest: Path, relative_path: str) -> str:
    """Read one explicitly requested UTF-8 document. Never follows links or executes it."""
    parts = _parts(relative_path)
    with _root(manifest) as root, ExitStack() as opened:
        fd = root
        for component in parts[:-1]:
            fd = opened.enter_context(_dir(component, fd))
        name = parts[-1]
        info = os.stat(name, dir_fd=fd, follow_symlinks=False)
        if not _eligible(info):
            raise ValueError("Not a regular size-limited skill document.")
        fileno = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
        with os.fdopen(fileno, "rb") as stream:
            opened_info = os.fstat(fileno)
            if not _eligible(opened_info) or not os.path.samestat(info, opened_info):
                raise ValueError("Skill document changed before reading.")
            raw = stream.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError("Skill document exceeds the size limit.")
        try:
            value = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("Skill document is not UTF-8 text.") from exc
        if any(unicodedata.category(ch) == "Cc" and ch not in "\t\r\n" for ch in value):
            raise ValueError("Skill document contains non-text bytes.")
        return value
