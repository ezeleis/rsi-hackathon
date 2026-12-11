"""Run P5c, P4 and P2 for one model variant, unchanged, through a ``LocalClient``.

Each experiment writes to ``<variant dir>/<experiment>/`` and then runs the project's own
aggregation. A ``DONE`` marker makes a finished step skip on the next run; a half-written folder
from an interrupted run is renamed aside and the step reruns (fast, from the reply cache).
"""

from __future__ import annotations

import json
import pathlib
import time

# Where each experiment's aggregate lands, relative to its folder.
AGGREGATE = {"p5c": "report/summary.json", "p4": "aggregate/aggregate.json", "p2": "aggregate/aggregate.json"}
SUMMARY = {"p5c": "report/summary.md", "p4": "aggregate/summary.md", "p2": "aggregate/summary.md"}


def step(folder: pathlib.Path, work, echo=print) -> dict:
    """Run ``work(folder)`` once; returns the info stored in ``folder/DONE``."""
    done = folder / "DONE"
    if done.is_file():
        echo(f"skip {folder}: already done")
        return json.loads(done.read_text())
    if folder.exists():
        folder.rename(folder.with_name(f"{folder.name}-interrupted-{int(time.time())}"))
    folder.mkdir(parents=True)
    started = time.time()
    info = work(folder) or {}
    info = {**info, "minutes": round((time.time() - started) / 60, 1)}
    done.write_text(json.dumps(info, default=str))
    echo(f"{folder.name}: done in {info['minutes']} min")
    return info


def run_p5c(client, *, model: str, seed: int):
    from p5c_successor_choice.cli import run_all

    def work(folder):
        calls = len(client.calls)
        done = run_all(client, model=model, seed=seed, out=folder)
        return {"calls": len(client.calls) - calls, "report": done["analysis"]["paths"]}
    return work


def run_p4(client, *, model: str, partner: str, seeds: list[int]):
    from p4_retelling.aggregate import aggregate
    from p4_retelling.cli import run_all

    def work(folder):
        calls = len(client.calls)
        run_all(client, list(seeds), folder / "runs", models=[model, partner])
        aggregate(folder / "runs", folder / "aggregate")
        return {"calls": len(client.calls) - calls}
    return work


def run_p2(client, *, model: str, partner: str, seeds: list[int], rounds: int):
    from p2_agent_trace.aggregate import aggregate
    from p2_agent_trace.cli import run_matrix
    from p2_agent_trace.timeline import build_timeline

    def work(folder):
        calls = len(client.calls)
        done = run_matrix(lambda seed: client, model=model, seeds=list(seeds), out=folder / "runs",
                          rounds=rounds, reader=client, reader_model=partner)
        aggregate(folder / "runs", folder / "aggregate")
        trace_runs = [d for cfg, _, d in done["runs"] if cfg.arm == "trace"]
        if trace_runs:
            build_timeline(trace_runs[0])
        return {"calls": len(client.calls) - calls, "alarm_threshold": done["threshold"]}
    return work


def load_aggregate(variant_dir: pathlib.Path, experiment: str) -> dict:
    path = variant_dir / experiment / AGGREGATE[experiment]
    return json.loads(path.read_text()) if path.is_file() else {}
