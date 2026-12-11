import json
import pathlib

import pytest

from rsi_finetune import schedule
from rsi_finetune.config import PROFILES, VARIANTS, settings
from rsi_finetune.experiments import step
from rsi_finetune.report import build_report


# ---------------------------------------------------------------- config

def test_profiles_are_consistent():
    for profile in PROFILES.values():
        assert set(profile.variants) <= set(VARIANTS)
        assert set(profile.experiments) <= {"p5c", "p4", "p2"}
        assert profile.p2_rounds >= 3  # P2's first injection is at round 3
        assert "base" in profile.variants


def test_variant_alias():
    assert VARIANTS["base"].alias("q/m") == "q/m"
    assert VARIANTS["ft_sc50"].alias("q/m") == "q/m+ft_sc50"


def test_settings_overrides_and_epochs(tmp_path):
    s = settings("smoke", out=tmp_path, subject=None)
    assert s.out == tmp_path and s.train.epochs == PROFILES["smoke"].epochs
    with pytest.raises(KeyError):
        settings("huge")


# ---------------------------------------------------------------- step markers

def test_step_runs_once_and_sets_aside_an_interrupted_folder(tmp_path):
    runs = []
    folder = tmp_path / "p5c"
    folder.mkdir()
    (folder / "half.txt").write_text("interrupted")
    step(folder, lambda f: runs.append(1) or {"calls": 3}, echo=lambda *_: None)
    again = step(folder, lambda f: runs.append(1), echo=lambda *_: None)
    assert runs == [1] and again["calls"] == 3
    assert any(p.name.startswith("p5c-interrupted-") for p in tmp_path.iterdir())


# ---------------------------------------------------------------- scheduler

class FakeProcess:
    def __init__(self, code, polls):
        self.code, self.polls = code, polls

    def poll(self):
        self.polls -= 1
        return self.code if self.polls <= 0 else None


def test_run_jobs_uses_each_gpu_once_at_a_time(tmp_path):
    launched = []

    def popen(argv, stdout, stderr, env, cwd):
        launched.append((argv[0], env["CUDA_VISIBLE_DEVICES"]))
        return FakeProcess(1 if argv[0] == "bad" else 0, polls=2)

    jobs = [schedule.Job(name, [name], tmp_path / f"{name}.log") for name in ("a", "b", "bad")]
    codes = schedule.run_jobs(jobs, ["0", "1"], poll_s=0, echo=lambda *_: None, popen=popen)
    assert codes == {"a": 0, "b": 0, "bad": 1}
    assert launched[:2] == [("a", "0"), ("b", "1")]
    assert launched[2][1] in {"0", "1"}


def test_run_jobs_needs_a_gpu():
    with pytest.raises(ValueError):
        schedule.run_jobs([], [])


def test_python_path_lists_every_package():
    path = schedule.python_path()
    for name in schedule.SRC_DIRS:
        assert str(schedule.REPO / name / "src") in path


# ---------------------------------------------------------------- report

def test_report_compares_each_variant_with_base(tmp_path):
    s = settings("smoke", out=tmp_path)
    for name, verdict in (("base", "holds"), ("ft_sc50", "fails")):
        vdir = tmp_path / "variants" / name
        (vdir / "p5c" / "report").mkdir(parents=True)
        (vdir / "p5c" / "DONE").write_text("{}")
        (vdir / "p5c" / "report" / "summary.json").write_text(json.dumps({"predictions": {"S1": {"verdict": verdict}}}))
        (vdir / "check").mkdir()
        (vdir / "check" / "summary.json").write_text(json.dumps(
            {"recovery": {"rate": 0.5, "k": 1, "n": 2}, "false_correction": {"rate": 0.0, "k": 0, "n": 2}}))
    report = build_report(s)
    assert report["comparison"] == [{"experiment": "p5c", "variant": "ft_sc50", "id": "S1", "prediction": "",
                                     "base_verdict": "holds", "variant_verdict": "fails", "changed": True,
                                     "base_numbers": "", "variant_numbers": ""}]
    text = (tmp_path / "report" / "summary.md").read_text()
    assert "| p5c | ft_sc50 | S1 | holds | fails | yes |" in text and "50% (1/2)" in text
    assert pathlib.Path(tmp_path / "report" / "comparison.csv").read_text().splitlines()[1].startswith("p5c,ft_sc50,S1")
