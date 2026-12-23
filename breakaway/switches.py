"""Internal switches for changes that are not released yet: each is removed once its change is kept or dropped.

BREAKAWAY_OFF and BREAKAWAY_ON take names from NAMES, separated by commas. Both are read once, at import."""

import os

NAMES = {  # name: whether it is on by default
    "park": False,  # park idle conversations on disk
    "tools-on-disk": False,  # save the end-of-tools snapshot on disk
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
