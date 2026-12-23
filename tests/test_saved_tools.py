"""The end of the tools on disk (breakaway/saved_tools.py)."""

import mlx.core as mx
import pytest
from mlx.utils import tree_map

from breakaway import saved_tools
from breakaway.models.qwen4 import mtp
from breakaway.prefix_cache import PrefixCache
from breakaway.saved_tools import SavedTools

from .test_speculative import _random_like, _random_tiny


@pytest.mark.parametrize("with_head", [False, True])
def test_the_first_session_of_a_new_server_starts_at_the_end_of_the_tools(monkeypatch, tmp_path, with_head):
    """Its reply is the one read from the start. A file with one byte changed is not used."""
    monkeypatch.setattr(saved_tools, "FLOOR", 16)
    model, head = _random_tiny(), None
    if with_head:
        head = mtp.Qwen4MTP(model)
        head.update(tree_map(_random_like, head.parameters()))
    file = tmp_path / "tools.cache"
    pin = 42  # not a whole number of the indexer's blocks
    ids = [5 + i * 7 % 50 for i in range(90)]

    def reply(prompt, key="this version"):
        engine = PrefixCache(model, head, max_len=256, chunk=16, slots=1, tools=SavedTools(file, [key]))
        stream, hit = engine.start(prompt, 12, None, 0, pin=pin)
        out = list(stream)
        stream.close()
        engine.save_tools()
        mx.clear_cache()
        return out, hit

    want, hit = reply(ids)
    assert hit == 0 and file.stat().st_mode & 0o777 == 0o600 and [*tmp_path.iterdir()] == [file]
    assert reply(ids) == (want, pin)
    saved = bytearray(file.read_bytes())
    saved[len(saved) // 2] ^= 1
    file.write_bytes(saved)
    assert reply(ids) == (want, 0)
    assert reply(ids) == (want, pin)  # the bad file was replaced
    assert reply(ids, key="another version") == (want, 0)
