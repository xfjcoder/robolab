"""Log reading without the teardown noise, but never hiding a real traceback."""
import re
from pathlib import Path

NOISE = re.compile(r"egl", re.I)


def clean(lines):
    """Drop lines that mention EGL, and 'Exception ignored ...' blocks (the indented traceback that follows and the
    exception line closing it). A traceback not announced by 'Exception ignored' is kept."""
    out, skip = [], False
    for line in lines:
        if line.startswith("Exception ignored"):
            skip = True
            continue
        if skip:
            if line[:1].isspace() or line.startswith("Traceback") or not line.strip():
                continue
            skip = False                              # the closing 'SomeError: ...' line
            continue
        if NOISE.search(line):
            continue
        out.append(line)
    return out


def tail(path, n=20, raw=False):
    p = Path(path)
    if not p.exists():
        return []
    with open(p, "rb") as f:                          # only the last ~2 MB of a big log
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - 2_000_000))
        text = f.read().decode("utf-8", "replace")
    lines = text.replace("\r", "\n").splitlines()
    return (lines if raw else clean(lines))[-n:]
