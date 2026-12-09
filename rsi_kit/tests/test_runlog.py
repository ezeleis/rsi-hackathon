import json
import re

from rsi_kit import runlog
from rsi_kit.runlog import RunLog


def _create(runs_dir, root, **kw):
    args = dict(project="p2", condition="baseline", models={"agent": "m/a"}, seeds=[1, 2])
    args.update(kw)
    return RunLog.create(runs_dir, root=root, **args)


def test_create_writes_manifest_with_required_fields(tmp_path):
    log = _create(tmp_path / "runs", tmp_path, extra={"note": "x"})
    manifest = json.loads((log.dir / "manifest.json").read_text(encoding="utf-8"))
    assert log.dir == tmp_path / "runs" / log.run_id
    assert manifest["run_id"] == log.run_id
    assert manifest["project"] == "p2"
    assert manifest["condition"] == "baseline"
    assert manifest["models"] == {"agent": "m/a"}
    assert manifest["seeds"] == [1, 2]
    assert manifest["status"] == "running"
    assert manifest["key_recorded"] is False
    assert manifest["extra"] == {"note": "x"}
    assert "git_commit" in manifest and "git_dirty" in manifest
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d+)?(Z|\+00:00)", manifest["created_at"])


def test_default_run_id_is_utc_stamp_project_condition_sanitised(tmp_path):
    log = _create(tmp_path / "runs", tmp_path, project="proj 2", condition="a/b:c")
    assert re.fullmatch(r"\d{8}T\d{9}Z-proj_2-a_b_c", log.run_id)
    assert log.dir.name == log.run_id
    assert log.dir.parent == tmp_path / "runs"


def test_run_id_collision_adds_numeric_suffix(tmp_path):
    runs = tmp_path / "runs"
    first = _create(runs, tmp_path, run_id="fixed")
    second = _create(runs, tmp_path, run_id="fixed")
    third = _create(runs, tmp_path, run_id="fixed")
    assert [first.run_id, second.run_id, third.run_id] == ["fixed", "fixed-2", "fixed-3"]
    assert json.loads((third.dir / "manifest.json").read_text(encoding="utf-8"))["run_id"] == "fixed-3"
    assert (first.dir / "manifest.json").exists()


def test_git_fields_are_null_outside_a_repository(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    log = _create(tmp_path / "runs", tmp_path)
    manifest = json.loads((log.dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["git_commit"] is None
    assert manifest["git_dirty"] is None


def _git(cwd, *args):
    import subprocess

    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false", *args],
        cwd=str(cwd), check=True, capture_output=True,
    )


def test_git_commit_and_dirty_come_from_root_repository(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "a.txt").write_text("a", encoding="utf-8")
    _git(repo, "add", "a.txt")
    _git(repo, "commit", "-q", "-m", "init")
    clean = _create(tmp_path / "runs", repo, run_id="clean")
    (repo / "a.txt").write_text("changed", encoding="utf-8")
    dirty = _create(tmp_path / "runs", repo, run_id="dirty")
    m_clean = json.loads((clean.dir / "manifest.json").read_text(encoding="utf-8"))
    m_dirty = json.loads((dirty.dir / "manifest.json").read_text(encoding="utf-8"))
    import subprocess

    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(repo), capture_output=True, text=True).stdout.strip()
    assert re.fullmatch(r"[0-9a-f]{40}", head)
    assert m_clean["git_commit"] == head
    assert m_clean["git_dirty"] is False
    assert m_dirty["git_commit"] == m_clean["git_commit"]
    assert m_dirty["git_dirty"] is True


def test_root_defaults_to_rsi_root_env(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "a.txt").write_text("a", encoding="utf-8")
    _git(repo, "add", "a.txt")
    _git(repo, "commit", "-q", "-m", "init")
    monkeypatch.setenv("RSI_ROOT", str(repo))
    log = RunLog.create(tmp_path / "runs", project="p", condition="c", models={}, seeds=[])
    manifest = json.loads((log.dir / "manifest.json").read_text(encoding="utf-8"))
    assert re.fullmatch(r"[0-9a-f]{40}", manifest["git_commit"])
    assert manifest["git_dirty"] is False


def test_append_writes_one_json_line_per_record_to_zero_padded_round_file(tmp_path):
    log = _create(tmp_path / "runs", tmp_path)
    log.append(3, {"a": 1, "text": "h\u00e9llo\nworld"})
    log.append(3, {"a": 2})
    path = log.dir / "rounds" / "round-03.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in lines] == [{"a": 1, "text": "h\u00e9llo\nworld"}, {"a": 2}]
    assert sorted(p.name for p in (log.dir / "rounds").iterdir()) == ["round-03.jsonl"]


def test_read_rounds_round_trips_appended_records(tmp_path):
    log = _create(tmp_path / "runs", tmp_path)
    log.append(0, {"x": 0})
    log.append(12, {"x": 12})
    log.append(3, {"x": 3})
    log.append(3, {"x": 4, "nested": {"k": [1, 2]}})
    log.append(100, {"x": 100})
    rounds = runlog.read_rounds(log.dir)
    assert rounds == {0: [{"x": 0}], 3: [{"x": 3}, {"x": 4, "nested": {"k": [1, 2]}}], 12: [{"x": 12}], 100: [{"x": 100}]}
    assert list(rounds) == [0, 3, 12, 100]


def test_read_rounds_of_run_without_rounds_is_empty(tmp_path):
    log = _create(tmp_path / "runs", tmp_path)
    assert runlog.read_rounds(log.dir) == {}


def test_write_json_writes_named_file_in_run_dir_and_returns_path(tmp_path):
    log = _create(tmp_path / "runs", tmp_path)
    path = log.write_json("summary.json", {"score": 0.5, "items": [1, 2]})
    assert path == log.dir / "summary.json"
    assert json.loads(path.read_text(encoding="utf-8")) == {"score": 0.5, "items": [1, 2]}


def test_finish_sets_status_and_finished_at_keeping_other_fields(tmp_path):
    log = _create(tmp_path / "runs", tmp_path, extra={"n": 1})
    before = json.loads((log.dir / "manifest.json").read_text(encoding="utf-8"))
    assert "finished_at" not in before
    log.finish()
    after = json.loads((log.dir / "manifest.json").read_text(encoding="utf-8"))
    assert after["status"] == "complete"
    assert after["finished_at"] >= after["created_at"]
    assert {k: v for k, v in after.items() if k not in ("status", "finished_at")} == {
        k: v for k, v in before.items() if k != "status"
    }
    log.finish("failed")
    assert json.loads((log.dir / "manifest.json").read_text(encoding="utf-8"))["status"] == "failed"


def test_list_runs_returns_manifests_sorted_by_created_at(tmp_path):
    runs = tmp_path / "runs"
    ids = ["zzz", "mmm", "aaa"]
    for run_id in ids:
        _create(runs, tmp_path, run_id=run_id)
    stamps = {"zzz": "2026-01-01T00:00:00.000Z", "mmm": "2026-01-03T00:00:00.000Z", "aaa": "2026-01-02T00:00:00.000Z"}
    for run_id, stamp in stamps.items():
        path = runs / run_id / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["created_at"] = stamp
        path.write_text(json.dumps(manifest), encoding="utf-8")
    (runs / "not-a-run").mkdir()
    (runs / "stray.txt").write_text("x", encoding="utf-8")
    listed = runlog.list_runs(runs)
    assert [m["run_id"] for m in listed] == ["zzz", "aaa", "mmm"]
    assert listed[0]["project"] == "p2"


def test_list_runs_of_missing_directory_is_empty(tmp_path):
    assert runlog.list_runs(tmp_path / "nope") == []


def test_root_lookup_prefers_env_then_nearest_parent_with_spend_policy(tmp_path, monkeypatch):
    monkeypatch.setenv("RSI_ROOT", str(tmp_path))
    assert runlog._rsi_root() == tmp_path
    monkeypatch.delenv("RSI_ROOT")
    found = runlog._rsi_root()
    assert (found / "spend-policy.json").is_file()
    assert found in __import__("pathlib").Path(runlog.__file__).resolve().parents
