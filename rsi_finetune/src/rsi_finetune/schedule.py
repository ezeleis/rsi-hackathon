"""Run one subprocess per variant, at most one per GPU at a time (Kaggle's T4 x2 runs two at once).

Each job sees only its own GPU (``CUDA_VISIBLE_DEVICES``) and logs to ``<out>/logs/<variant>.log``.
A separate process per variant also returns all GPU memory when the variant finishes.
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import time
from dataclasses import dataclass

REPO = pathlib.Path(__file__).resolve().parents[3]
SRC_DIRS = ("rsi_kit", "rsi_local", "rsi_finetune", "p2_agent_trace", "p4_retelling", "p5c_successor_choice")


def python_path() -> str:
    """PYTHONPATH with every package's ``src`` folder, so no install is needed."""
    paths = [str(REPO / name / "src") for name in SRC_DIRS]
    if os.environ.get("PYTHONPATH"):
        paths.append(os.environ["PYTHONPATH"])
    return os.pathsep.join(paths)


@dataclass
class Job:
    name: str
    argv: list[str]
    log: pathlib.Path
    gpu: str | None = None
    process: subprocess.Popen | None = None
    returncode: int | None = None
    started: float = 0.0


def run_jobs(jobs: list[Job], gpus: list[str], *, poll_s: float = 30.0, echo=print,
             popen=subprocess.Popen) -> dict[str, int]:
    """Run ``jobs`` over ``gpus`` (one job per GPU at a time). Returns {job name: exit code}."""
    if not gpus:
        raise ValueError("no GPU to run on")
    queue, running, finished = list(jobs), [], {}
    free = list(gpus)
    last_note = 0.0
    while queue or running:
        while queue and free:
            job = queue.pop(0)
            job.gpu = free.pop(0)
            job.log.parent.mkdir(parents=True, exist_ok=True)
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": job.gpu, "PYTHONPATH": python_path(),
                   "RSI_ROOT": str(REPO), "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"}
            handle = job.log.open("a", encoding="utf-8")
            job.process = popen(job.argv, stdout=handle, stderr=subprocess.STDOUT, env=env, cwd=str(REPO))
            job.started = time.time()
            running.append(job)
            echo(f"started {job.name} on GPU {job.gpu} (log: {job.log})")
        for job in list(running):
            code = job.process.poll()
            if code is not None:
                running.remove(job)
                free.append(job.gpu)
                finished[job.name] = code
                status = "finished" if code == 0 else f"FAILED (exit {code}); see {job.log}"
                echo(f"{job.name} {status} after {(time.time() - job.started) / 60:.1f} min")
        if running and time.time() - last_note >= 300:
            for job in running:
                echo(f"  {job.name} (GPU {job.gpu}, {(time.time() - job.started) / 60:.0f} min): {last_line(job.log)}")
            last_note = time.time()
        if queue or running:
            time.sleep(poll_s)
    return finished


def last_line(path: pathlib.Path) -> str:
    try:
        lines = [line for line in path.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]
    except FileNotFoundError:
        return ""
    return lines[-1][-160:] if lines else ""


def variant_jobs(variants: list[str], *, profile: str, out: pathlib.Path, extra: list[str]) -> list[Job]:
    return [Job(name=v, log=out / "logs" / f"{v}.log",
                argv=[sys.executable, "-m", "rsi_finetune.cli", "variant", "--name", v, "--profile", profile,
                      "--out", str(out), *extra])
            for v in variants]


def visible_gpus() -> list[str]:
    try:
        import torch
        return [str(i) for i in range(torch.cuda.device_count())]
    except ImportError:
        return []
