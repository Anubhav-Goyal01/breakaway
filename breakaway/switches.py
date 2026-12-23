"""What can be switched on or off, and whether it is on by default.

BREAKAWAY_OFF and BREAKAWAY_ON take names from NAMES, separated by commas. Both are read once, at import."""

import os

NAMES = {  # name: whether it is on by default
    "park": True,  # park idle conversations on disk (one slot only)
    "tools-on-disk": True,  # save the end-of-tools snapshot on disk
    "whole-chunk-scores": False,  # score a prompt chunk's blocks in one go where memory allows (48 GB and up)
    "mlx-delta": False,  # run a prompt chunk's linear attention on MLX's own kernel (M5 and later)
    "a8-prefill": False,  # read prompts with the experts' inputs in INT8 (M5); changes the output slightly
    "dense-a8": False,  # the same for the inputs of the linear attention and of the attention's q, k and v
    "join-reads": False,  # read experts that are neighbours in the model file together
}


def _names(variable: str) -> set[str]:
    names = {name for name in os.environ.get(variable, "").split(",") if name}
    if unknown := names - NAMES.keys():
        raise ValueError(f"{variable}: unknown {', '.join(sorted(unknown))}")
    return names


_ON = ({name for name, default in NAMES.items() if default} | _names("BREAKAWAY_ON")) - _names("BREAKAWAY_OFF")


def on(name: str) -> bool:
    if name not in NAMES:
        raise KeyError(name)
    return name in _ON
