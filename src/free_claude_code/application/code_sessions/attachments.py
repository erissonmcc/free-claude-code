"""Temporary, session-scoped files supplied to coding turns."""

import asyncio
import uuid
from pathlib import Path

from free_claude_code.application.code_sessions.models import CodeValidationError

MAX_FILE_SIZE = 10 * 1024 * 1024
MAX_SESSION_SIZE = 50 * 1024 * 1024
MAX_VIDEO_FILE_SIZE = 128 * 1024 * 1024
MAX_SESSION_VIDEO_SIZE = 256 * 1024 * 1024
VIDEO_EXTENSIONS = {
    "video/mp4": ".mp4", "video/quicktime": ".mov", "video/webm": ".webm",
    "video/x-matroska": ".mkv", "video/matroska": ".mkv", "video/x-m4v": ".m4v",
    "video/x-msvideo": ".avi", "video/avi": ".avi", "video/3gpp": ".3gp",
}
VIDEO_SUFFIXES = frozenset(VIDEO_EXTENSIONS.values())
IMAGE_EXTENSIONS = {"image/jpeg": ".jpg", "image/png": ".png", "image/gif": ".gif", "image/webp": ".webp"}
ATTACHMENT_EXTENSIONS = (".bin", *IMAGE_EXTENSIONS.values(), *sorted(VIDEO_SUFFIXES))


def image_attachment_inputs(text: str, paths: tuple[Path, ...]) -> tuple[str, tuple[Path, ...]]:
    images = tuple(path for path in paths if path.suffix in IMAGE_EXTENSIONS.values())
    if not images:
        return text, ()
    # Only remove the exact suffix appended by FCC from resolved upload IDs.
    marker = "\n\nAttachments:\n"
    suffix = marker + "\n".join(str(path) for path in paths)
    if not text.endswith(suffix):
        return text, ()
    text = text.removesuffix(suffix)
    other_paths = [str(path) for path in paths if path not in images]
    return (text + marker + "\n".join(other_paths) if other_paths else text), images


class AttachmentSizeError(Exception):
    pass


class SessionAttachments:
    def __init__(self, root: Path | None = None) -> None:
        self.root = root or Path.home() / ".fcc" / "tmp" / "code-attachments"
        self._locks: dict[str, asyncio.Lock] = {}

    def _session_directory(self, session_id: str) -> Path:
        try:
            parsed = uuid.UUID(session_id)
            if str(parsed) != session_id or parsed.version != 4:
                raise ValueError
        except ValueError:
            raise CodeValidationError("Invalid session ID.") from None
        directory = self.root / session_id
        if directory.is_symlink():
            raise CodeValidationError("Invalid session attachment directory.")
        return directory

    async def save(self, session_id: str, upload) -> dict[str, str | int]:
        directory = self._session_directory(session_id)
        lock = self._locks.setdefault(session_id, asyncio.Lock())
        async with lock:
            directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            mime=(upload.content_type or "").split(";",1)[0].strip().lower()
            is_video=mime.startswith("video/")
            if is_video and mime not in VIDEO_EXTENSIONS:
                raise CodeValidationError("Unsupported video format. Use MP4, MOV, WebM, MKV, M4V, AVI or 3GP.")
            existing = tuple(path for path in directory.iterdir() if path.suffix in ATTACHMENT_EXTENSIONS and path.is_file())
            total = sum(path.stat().st_size for path in existing if (path.suffix in VIDEO_SUFFIXES)==is_video)
            file_limit=MAX_VIDEO_FILE_SIZE if is_video else MAX_FILE_SIZE
            session_limit=MAX_SESSION_VIDEO_SIZE if is_video else MAX_SESSION_SIZE
            if total >= session_limit:
                raise CodeValidationError(
                    "The session attachment limit has been reached."
                )
            attachment_id = str(uuid.uuid4())
            suffix = VIDEO_EXTENSIONS[mime] if is_video else IMAGE_EXTENSIONS.get(mime,".bin")
            target = directory / f"{attachment_id}{suffix}"
            size = 0
            try:
                with target.open("xb") as output:
                    while chunk := await upload.read(64 * 1024):
                        size += len(chunk)
                        if size > file_limit or total + size > session_limit:
                            raise AttachmentSizeError(
                                "The attachment exceeds its size limit."
                            )
                        output.write(chunk)
                if size == 0:
                    raise CodeValidationError("Empty attachments are not supported.")
            except BaseException:
                target.unlink(missing_ok=True)
                if not any(directory.iterdir()):
                    directory.rmdir()
                raise
            name = (upload.filename or "attachment").replace("\\", "/").split("/")[-1]
            name = "".join(char for char in name if char.isprintable()).strip() or "attachment"
            return {
                "attachment_id": attachment_id,
                "name": name,
                "size": size,
                "content_type": upload.content_type or "application/octet-stream",
            }

    async def resolve(
        self, session_id: str, attachment_ids: list[str]
    ) -> tuple[Path, ...]:
        if len(set(attachment_ids)) != len(attachment_ids):
            raise CodeValidationError("Choose distinct attachments per turn.")
        directory = self._session_directory(session_id).resolve()
        lock = self._locks.setdefault(session_id, asyncio.Lock())
        async with lock:
            paths = []
            for attachment_id in attachment_ids:
                try:
                    if str(uuid.UUID(attachment_id)) != attachment_id:
                        raise ValueError
                except ValueError:
                    raise CodeValidationError(
                        "An attachment is invalid or unavailable."
                    ) from None
                candidates = [directory / f"{attachment_id}{suffix}" for suffix in ATTACHMENT_EXTENSIONS]
                matches = [candidate.resolve() for candidate in candidates if candidate.is_file()]
                if len(matches) != 1 or not matches[0].is_relative_to(directory):
                    raise CodeValidationError(
                        "An attachment is invalid or unavailable."
                    )
                paths.append(matches[0])
            return tuple(paths)

    async def resolve_prompt_attachments(self, session_id: str, prompt: str) -> tuple[Path, ...]:
        _, marker, suffix = prompt.rpartition("\n\nAttachments:\n")
        directory = self._session_directory(session_id).resolve()
        candidates = [Path(line) for line in suffix.splitlines()]
        if not marker or not candidates or any(
            path.parent != directory or path.suffix not in ATTACHMENT_EXTENSIONS
            for path in candidates
        ):
            return ()
        return await self.resolve(session_id, [path.stem for path in candidates])

    async def delete_session(self, session_id: str) -> None:
        directory = self._session_directory(session_id)
        lock = self._locks.setdefault(session_id, asyncio.Lock())
        async with lock:
            if directory.is_dir():
                for path in directory.iterdir():
                    if path.is_file() and path.suffix in ATTACHMENT_EXTENSIONS:
                        path.unlink()
                directory.rmdir()
