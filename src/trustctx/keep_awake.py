"""Keep Windows from sleeping while a long experiment stage runs.

This uses the same request video players make (SetThreadExecutionState), so no
power settings are changed and nothing needs to be undone: Windows drops the
request when the stage ends, when Python exits, or if it crashes. The screen is
kept on as well, because on laptops with Modern Standby (S0 low power idle) the
system can enter standby once the screen turns off. Closing the lid can still put
the laptop to sleep. On other operating systems this does nothing.
"""
from __future__ import annotations

from contextlib import contextmanager
import sys

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
ES_DISPLAY_REQUIRED = 0x00000002


def _windows() -> bool:
    return sys.platform == "win32"


def _set_state(flags: int) -> int:
    import ctypes
    return ctypes.windll.kernel32.SetThreadExecutionState(flags)


@contextmanager
def keep_awake(display: bool = True, set_state=None):
    """Hold a no-sleep request for the duration of the block. Yields whether it is active."""
    if set_state is None:
        if not _windows():
            yield False
            return
        set_state = _set_state
    flags = ES_CONTINUOUS | ES_SYSTEM_REQUIRED | (ES_DISPLAY_REQUIRED if display else 0)
    try:
        active = bool(set_state(flags))
    except Exception:
        active = False
    try:
        yield active
    finally:
        if active:
            try:
                set_state(ES_CONTINUOUS)
            except Exception:
                pass
