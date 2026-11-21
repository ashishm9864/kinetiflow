"""Resumable chunked uploads for the phone app.

A 20-minute recording is about 2 GB. Sending it in one piece fails if the Wi-Fi drops or the phone
locks for a moment, and then everything has to be sent again. So the phone sends 8 MiB pieces
("chunks"), each with its SHA-256; the Mac checks every chunk and writes it at its place in a
temporary file in data/phone_app/uploads/<id>/.

If the connection drops, choosing the same file again resumes: the file is recognised by its name,
size and the SHA-256 of its first and last chunk, and only the missing chunks are sent. A missing
chunk is reported by number, never skipped. When all chunks are there, the whole file is hashed
and moved into a new run folder as the read-only original. A file that already finished is not
uploaded twice: the phone is told which run already holds it.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import threading
from pathlib import Path

CHUNK_BYTES = 8 * 1024 * 1024
FREE_SPACE_MARGIN = 512 * 1024 * 1024
HEX64 = re.compile(r"[0-9a-f]{64}")
KEY = re.compile(r"[0-9a-f]{32}")


def identity(name: str, size: int, first_sha256: str, last_sha256: str) -> str:
    return hashlib.sha256(f"{name}\n{size}\n{first_sha256}\n{last_sha256}".encode()).hexdigest()[:32]


class UploadStore:
    def __init__(self, state_dir: Path):
        self.root = Path(state_dir) / "uploads"
        self._lock = threading.Lock()
        self._locks: dict[str, threading.Lock] = {}

    def _upload_lock(self, key: str) -> threading.Lock:
        with self._lock:
            return self._locks.setdefault(key, threading.Lock())

    def _folder(self, key: str) -> Path:
        if not KEY.fullmatch(key or ""):
            raise ValueError("Unknown upload.")
        return self.root / key

    def meta(self, key: str) -> dict:
        path = self._folder(key) / "meta.json"
        if not path.is_file():
            raise ValueError("Unknown upload. Choose the video again.")
        return json.loads(path.read_text())

    def _write_meta(self, key: str, meta: dict) -> None:
        path = self._folder(key) / "meta.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(meta, indent=1) + "\n")
        os.replace(tmp, path)

    def begin(self, info: dict, max_bytes: int) -> dict:
        """Start an upload, or find the one already started (or finished) for the same file."""
        name = str(info.get("name") or "")[:200]
        size = info.get("size")
        first, last = str(info.get("first_sha256", "")).lower(), str(info.get("last_sha256", "")).lower()
        if isinstance(size, bool) or not isinstance(size, int) or not 0 < size <= max_bytes:
            raise ValueError(f"The video must contain data and be at most {max_bytes / 1024**3:g} GiB.")
        if not HEX64.fullmatch(first) or not HEX64.fullmatch(last):
            raise ValueError("The file fingerprint is missing.")
        key = identity(name, size, first, last)
        folder = self._folder(key)
        with self._upload_lock(key):
            if (folder / "meta.json").is_file():
                meta = self.meta(key)
            else:
                self.root.mkdir(parents=True, exist_ok=True)
                free = shutil.disk_usage(self.root).free
                if free < size + FREE_SPACE_MARGIN:
                    raise ValueError(f"The Mac has only {free / 1e9:.1f} GB free; this video needs "
                                     f"{(size + FREE_SPACE_MARGIN) / 1e9:.1f} GB.")
                folder.mkdir(parents=True, exist_ok=True)
                with (folder / "video.part").open("wb") as handle:
                    handle.truncate(size)            # reserves the size; chunks are written in place
                meta = {"upload_id": key, "name": name, "size": size, "chunk_bytes": CHUNK_BYTES,
                        "n_chunks": -(-size // CHUNK_BYTES), "first_sha256": first, "last_sha256": last,
                        "method": info.get("method"), "type": str(info.get("type") or "")[:100],
                        "last_modified": info.get("last_modified"), "received": [], "chunk_sha256": {},
                        "retried_chunks": 0, "run_id": None}
                self._write_meta(key, meta)
        return self.status(meta)

    @staticmethod
    def status(meta: dict) -> dict:
        return {"upload_id": meta["upload_id"], "chunk_bytes": meta["chunk_bytes"], "n_chunks": meta["n_chunks"],
                "received": meta["received"], "run_id": meta["run_id"], "size": meta["size"]}

    def chunk_length(self, meta: dict, index: int) -> int:
        if isinstance(index, bool) or not 0 <= index < meta["n_chunks"]:
            raise ValueError("Chunk number out of range.")
        return min(meta["chunk_bytes"], meta["size"] - index * meta["chunk_bytes"])

    def put_chunk(self, key: str, index: int, payload: bytes, sha256: str) -> dict:
        """Check one chunk against its SHA-256 and write it at its place. Sending a chunk again is fine."""
        meta = self.meta(key)
        if meta["run_id"]:
            return self.status(meta)
        if len(payload) != self.chunk_length(meta, index):
            raise ValueError(f"Chunk {index} has the wrong length.")
        if hashlib.sha256(payload).hexdigest() != str(sha256).lower():
            raise ValueError(f"Chunk {index} was damaged on the way; it will be sent again.")
        folder = self._folder(key)
        with (folder / "video.part").open("r+b") as handle:
            handle.seek(index * meta["chunk_bytes"])
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        with self._upload_lock(key):
            meta = self.meta(key)
            if index in meta["received"]:
                meta["retried_chunks"] += 1
            else:
                meta["received"] = sorted(meta["received"] + [index])
            meta["chunk_sha256"][str(index)] = str(sha256).lower()
            self._write_meta(key, meta)
        return self.status(meta)

    def missing(self, meta: dict) -> list[int]:
        have = set(meta["received"])
        return [i for i in range(meta["n_chunks"]) if i not in have]

    def finish(self, key: str, create_run) -> dict:
        """Hash the complete file and hand it to `create_run(part_path, sha256, meta) -> run_id`."""
        with self._upload_lock(key):
            meta = self.meta(key)
            if meta["run_id"]:
                return {"run_id": meta["run_id"], "already_finished": True}
            missing = self.missing(meta)
            if missing:
                shown = ", ".join(map(str, missing[:20])) + (" …" if len(missing) > 20 else "")
                raise MissingChunks(f"{len(missing)} chunk(s) have not arrived: {shown}.", missing)
            part = self._folder(key) / "video.part"
            digest = hashlib.sha256()
            with part.open("rb") as handle:
                for index in range(meta["n_chunks"]):
                    block = handle.read(meta["chunk_bytes"])
                    if hashlib.sha256(block).hexdigest() != meta["chunk_sha256"][str(index)]:
                        raise ValueError(f"Chunk {index} changed on the Mac's disk; send the video again.")
                    digest.update(block)
            sha = digest.hexdigest()
            run_id = create_run(part, sha, meta)
            meta["run_id"], meta["sha256"] = run_id, sha
            self._write_meta(key, meta)
        return {"run_id": run_id, "sha256": sha, "already_finished": False}


class MissingChunks(ValueError):
    def __init__(self, message: str, missing: list[int]):
        super().__init__(message)
        self.missing = missing
