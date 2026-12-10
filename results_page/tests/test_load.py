import json

from results_page.load import DEFAULT_FILES, load_project, read_findings, spend_to_date


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_fake_flag_gives_fake_status_and_the_files_banner(tmp_path):
    path = _write(tmp_path / "aggregate.json", {"banner": "FAKE CLIENT DRY RUN — NOT A RESULT", "fake": True})
    loaded = load_project("p2", path)
    assert loaded.status == "fake"
    assert loaded.banner == "FAKE CLIENT DRY RUN — NOT A RESULT"
    assert loaded.data["fake"] is True


def test_p1_fake_is_read_per_model(tmp_path):
    path = _write(tmp_path / "summary.json", {"banner": None, "models": {"a/real": {"fake": False}, "fake/x": {"fake": True}}})
    loaded = load_project("p1", path)
    assert loaded.status == "fake"
    assert "NOT A RESULT" in loaded.banner  # a banner is supplied when the file has none


def test_banner_alone_marks_the_data_fake(tmp_path):
    path = _write(tmp_path / "a.json", {"banner": "FAKE MODEL DRY RUN — NOT A RESULT", "models": {}})
    assert load_project("p1", path).status == "fake"


def test_no_fake_flag_and_no_banner_is_real(tmp_path):
    path = _write(tmp_path / "a.json", {"banner": None, "fake": False, "n_runs": 3})
    loaded = load_project("p2", path)
    assert loaded.status == "real"
    assert loaded.banner is None
    assert loaded.note is None


def test_directory_argument_finds_the_default_file(tmp_path):
    for key, name in DEFAULT_FILES.items():
        folder = tmp_path / key
        _write(folder / name, {"fake": False})
        assert load_project(key, folder).status == "real"


def test_missing_path_gives_no_data_with_a_note(tmp_path):
    loaded = load_project("p4", tmp_path / "nowhere")
    assert loaded.status == "none"
    assert loaded.data is None
    assert "nowhere" in loaded.note


def test_directory_without_the_file_gives_no_data(tmp_path):
    loaded = load_project("p4", tmp_path)
    assert loaded.status == "none"
    assert "aggregate.json" in loaded.note


def test_malformed_json_gives_no_data_with_a_note(tmp_path):
    path = tmp_path / "summary.json"
    path.write_text('{"banner": "x", ', encoding="utf-8")
    loaded = load_project("p5c", path)
    assert loaded.status == "none"
    assert "could not be read" in loaded.note


def test_json_that_is_not_an_object_gives_no_data(tmp_path):
    path = _write(tmp_path / "summary.json", [1, 2, 3])
    loaded = load_project("p5c", path)
    assert loaded.status == "none"
    assert loaded.note


def test_none_path_gives_no_data():
    assert load_project("p1", None).status == "none"


def test_spend_is_zero_without_a_ledger(tmp_path):
    spend = spend_to_date(tmp_path / "cost-ledger.jsonl")
    assert spend == {"total": 0.0, "exists": False, "lines": 0, "bad_lines": 0}


def test_spend_sums_cost_usd_and_counts_unusable_lines(tmp_path):
    ledger = tmp_path / "cost-ledger.jsonl"
    ledger.write_text(
        "\n".join([
            json.dumps({"project": "p2", "cost_usd": 0.25}),
            json.dumps({"project": "p4", "cost_usd": 0.5}),
            json.dumps({"project": "p4", "cost_usd": None, "note": "cost unknown"}),
            json.dumps({"project": "p4", "cost_usd": "1"}),
            json.dumps({"project": "p4", "cost_usd": float("nan")}),
            json.dumps({"project": "p4", "cost_usd": True}),
            json.dumps([1]),
            '{"project": "p4", "cost_u',
            "",
        ]),
        encoding="utf-8",
    )
    spend = spend_to_date(ledger)
    assert spend["total"] == 0.75
    assert spend["exists"] is True
    assert spend["lines"] == 2
    assert spend["bad_lines"] == 6


def test_findings_are_read_when_the_file_exists(tmp_path):
    (tmp_path / "p2.md").write_text("The trace arm reverted more.", encoding="utf-8")
    assert read_findings(tmp_path, "p2") == "The trace arm reverted more."
    assert read_findings(tmp_path, "p4") is None
    assert read_findings(tmp_path / "absent", "p2") is None
    assert read_findings(None, "p2") is None
