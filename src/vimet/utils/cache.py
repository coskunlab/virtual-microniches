"""Local disk cache for figure scripts: figure tweaks should not reload whole samples from the network drive.

memo(name, deps, fn): returns fn(), cached under a key built from `deps` (paths -> size + mtime, other values -> repr) and
the source of the modules that compute it. local(path): a copy of a network file on the local disk, refreshed when it
changes. Cache dir: %LOCALAPPDATA%/vimet_cache (outside the repo; safe to delete)."""
import hashlib
import inspect
import os
import pickle
import shutil
from pathlib import Path

DIR = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "vimet_cache"


def _sig(d):
    if isinstance(d, (str, Path)) and Path(d).exists():
        st = Path(d).stat(); return f"{d}|{st.st_size}|{st.st_mtime_ns}"
    if inspect.ismodule(d) or inspect.isfunction(d):
        return inspect.getsource(d)
    return repr(d)


def memo(name, deps, fn):
    key = hashlib.sha1("\n".join(_sig(d) for d in deps).encode()).hexdigest()[:16]
    p = DIR / f"{name}_{key}.pkl"
    if p.exists():
        return pickle.loads(p.read_bytes())
    out = fn()
    DIR.mkdir(parents=True, exist_ok=True); p.write_bytes(pickle.dumps(out))
    return out


def local(path):
    path = Path(path); st = path.stat()
    q = DIR / "files" / f"{hashlib.sha1(str(path).encode()).hexdigest()[:12]}_{st.st_size}_{st.st_mtime_ns}{path.suffix}"
    if not q.exists():
        q.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(path, q)
    return q
