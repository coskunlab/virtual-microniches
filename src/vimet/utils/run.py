"""Reproducible run folders.

    from vimet.utils.run import start_run
    run = start_run("crossmodal_2d", config=cfg, tag="lipids_to_proteins")
    run.save_csv(df, "metrics")          # -> <run>/tables/metrics.csv
    run.path("checkpoints/model.pt")     # any other file inside the run folder

Each run folder outputs/runs/<experiment>/<YYYYMMDD_HHMMSS>[_<tag>]/ contains:
    run_info.json   experiment, tag, start time, command line, git commit, dirty flag, python/packages
    config.yaml     the exact config used (if given)
    code/           copy of the calling script + the whole src/vimet package at run time
    git_diff.patch  uncommitted changes, if any
    tables/         result CSVs (inputs to figure scripts)
"""
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import yaml

from vimet.utils.config import ROOT, paths


def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    except Exception:
        return ""


def _versions():
    out = {"python": platform.python_version()}
    for name in ["numpy", "pandas", "scipy", "torch", "scikit-image", "scikit-learn", "matplotlib"]:
        try:
            from importlib.metadata import version
            out[name] = version(name)
        except Exception:
            pass
    return out


class Run:
    def __init__(self, root: Path):
        self.root = root

    def path(self, rel: str) -> Path:
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def save_csv(self, df, name: str, index: bool = False) -> Path:
        p = self.path(f"tables/{name}.csv")
        df.to_csv(p, index=index)
        return p

    def save_json(self, obj, name: str) -> Path:
        p = self.path(f"{name}.json")
        p.write_text(json.dumps(obj, indent=2, default=str))
        return p


def start_run(experiment: str, config: dict | None = None, tag: str = "") -> Run:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    root = paths()["outputs"] / "runs" / experiment / (f"{stamp}_{tag}" if tag else stamp)
    root.mkdir(parents=True, exist_ok=False)
    run = Run(root)

    script = Path(sys.argv[0]).resolve() if sys.argv and sys.argv[0] else None
    if script and script.is_file():
        shutil.copy2(script, run.path(f"code/{script.name}"))
    shutil.copytree(ROOT / "src" / "vimet", root / "code" / "vimet",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    diff = _git("diff", "HEAD")
    if diff:
        run.path("git_diff.patch").write_text(diff)
    if config is not None:
        run.path("config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    run.save_json(dict(experiment=experiment, tag=tag, started=stamp, command=sys.argv,
                       git_commit=_git("rev-parse", "HEAD").strip(), git_dirty=bool(diff),
                       versions=_versions()), "run_info")
    print(f"[run] {root}", flush=True)
    return run
