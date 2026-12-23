"""The snapshot at the end of Claude Code's tools on disk, so the first session of a server doesn't read them again.

One file that only this user can open. Its first line says what it holds, then come the arrays' bytes, then a SHA-256
of everything before it. A file that is damaged, or written by another version or for another model, counts as none."""

import hashlib
import json
import math
import os
import shutil
import sys
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

import mlx.core as mx
import numpy as np

FILE = Path.home() / ".breakaway" / "tools.cache"
CAP = 1 << 30  # bytes the file may take: about 41,000 tokens of tools
FREE = 5 << 30  # disk space saving always leaves free
FLOOR = 2048  # save or load only what spares at least this many tokens of prefill
FIRST_LINE = 1 << 22  # bytes read at most to find what a file holds


def _shapes(arrays: Iterable[mx.array]) -> list:
    return [[str(a.dtype), list(a.shape)] for a in arrays]


class SavedTools:
    def __init__(self, path: Path, key: list):
        """key: what the arrays depend on besides the tokens, as JSON holds it."""
        self.path, self.key = Path(path), key
        self.first, self.ids = b"", ()  # the file's first line and the tokens its snapshot covers
        self.settled = False  # whether this server has saved its tools, or found them in the file
        try:
            with open(self.path, "rb") as f:
                first = f.readline(FIRST_LINE)
            held = json.loads(first)
            if held["key"] == key:
                self.first, self.ids = first, tuple(held["ids"])
        except (OSError, ValueError, KeyError, TypeError):
            pass

    def save(self, ids: tuple, arrays: Callable[[], Iterable[mx.array]]) -> None:
        """Replace the file with these arrays; arrays() gives them one at a time, so only one is copied at once."""
        first = json.dumps({"key": self.key, "ids": ids, "arrays": _shapes(arrays())}).encode() + b"\n"
        size = sum(a.nbytes for a in arrays())
        part = self.path.with_suffix(".part")
        digest = hashlib.sha256(first)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if size > CAP or shutil.disk_usage(self.path.parent).free < size + FREE:
                return
            part.unlink(missing_ok=True)
            with open(part, "xb", opener=lambda p, flags: os.open(p, flags, 0o600)) as f:
                f.write(first)
                for a in arrays():
                    piece = mx.contiguous(a).view(mx.uint8)
                    mx.eval(piece)
                    data = np.array(piece, copy=False)
                    digest.update(data)
                    f.write(data)
                f.write(digest.digest())
            os.replace(part, self.path)
            self.first, self.ids = first, tuple(ids)
        except OSError as e:  # the next server start tries again
            print(f"breakaway: the tools were not saved: {e}", file=sys.stderr, flush=True)
        finally:
            part.unlink(missing_ok=True)  # only there if something failed

    def forget(self) -> None:
        """The file is no use: the next save replaces it."""
        self.first, self.ids = b"", ()

    def load(self, like: Iterable[mx.array]) -> Iterator[mx.array]:
        """The arrays in the order they were saved, once the whole file is checked. ValueError if it is damaged, or its
        first arrays aren't shaped like these."""
        data = np.asarray(np.memmap(self.path, np.uint8, "r"))
        at, end = len(self.first), max(len(data) - hashlib.sha256().digest_size, 0)
        if data[:at].tobytes() != self.first or hashlib.sha256(data[:end]).digest() != data[end:].tobytes():
            raise ValueError(f"{self.path} is damaged")
        shapes, like = json.loads(self.first)["arrays"], _shapes(like)
        if shapes[: len(like)] != like:
            raise ValueError(f"{self.path} is for another cache layout")
        return self._arrays(data, at, shapes)

    @staticmethod
    def _arrays(data: np.ndarray, at: int, shapes: list) -> Iterator[mx.array]:
        for name, shape in shapes:
            dtype = getattr(mx, name.rpartition(".")[2])
            n = math.prod(shape) * dtype.size
            a = mx.array(data[at : at + n]).view(dtype).reshape(shape)
            mx.eval(a)
            yield a
            at += n
