import json
import pathlib
import re

from rp_fixtures import data_for

from results_page import build
from results_page.load import DEFAULT_FILES


def _inputs(tmp_path, fake=True, keys=("p1", "p2", "p4", "p5c")):
    args = []
    for key in keys:
        folder = tmp_path / key
        folder.mkdir()
        (folder / DEFAULT_FILES[key]).write_text(json.dumps(data_for(key, fake)), encoding="utf-8")
        args += [f"--{key}", str(folder)]
    return args


def _p5c_folder(tmp_path, name, model, fake=False):
    """A folder holding one Project 5c report that names ``model``; returns its path as text."""
    folder = tmp_path / name
    folder.mkdir()
    data = dict(data_for("p5c", fake), model=model)
    (folder / DEFAULT_FILES["p5c"]).write_text(json.dumps(data), encoding="utf-8")
    return str(folder)


def _run(tmp_path, args, capsys):
    out = tmp_path / "out" / "results.html"
    code = build.main([*args, "--out", str(out), "--findings", str(tmp_path / "findings"),
                       "--ledger", str(tmp_path / "cost-ledger.jsonl")])
    printed = capsys.readouterr().out
    return code, out, printed


def _p5c_section(html):
    return re.search(r'<section id="p5c".*?</section>', html, re.S).group(0)


def test_cli_writes_the_page_and_prints_its_path(tmp_path, capsys):
    code, out, printed = _run(tmp_path, _inputs(tmp_path), capsys)
    assert code == 0
    assert out.is_file()
    assert printed.strip().splitlines()[-1] == str(out.resolve())
    html = out.read_text(encoding="utf-8")
    assert html.startswith("<!doctype html>")
    assert html.count("NOT A RESULT") >= 5  # page head and the four sections
    for key in ("p1", "p2", "p4", "p5c"):
        assert f'<section id="{key}"' in html


def test_cli_output_has_no_web_addresses_or_outside_resources(tmp_path, capsys):
    _, out, _ = _run(tmp_path, _inputs(tmp_path), capsys)
    html = out.read_text(encoding="utf-8")
    assert "http://" not in html and "https://" not in html
    assert "<link" not in html and "@import" not in html and "url(" not in html and "<img" not in html
    targets = re.findall(r"""(?:src|href)\s*=\s*["']?([^"'\s>]*)""", html)
    assert all(target.startswith("#") for target in targets)


def test_cli_with_every_input_missing_still_writes_a_page(tmp_path, capsys):
    args = []
    for key in ("p1", "p2", "p4", "p5c"):
        args += [f"--{key}", str(tmp_path / "absent" / key)]
    code, out, _ = _run(tmp_path, args, capsys)
    assert code == 0
    html = out.read_text(encoding="utf-8")
    assert html.count("No data yet.") == 4
    assert "NOT A RESULT" not in html
    assert "<figure" not in html


def test_cli_survives_a_malformed_file(tmp_path, capsys):
    args = _inputs(tmp_path, keys=("p1", "p4", "p5c"))
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    code, out, _ = _run(tmp_path, [*args, "--p2", str(bad)], capsys)
    assert code == 0
    html = out.read_text(encoding="utf-8")
    p2 = re.search(r'<section id="p2".*?</section>', html, re.S).group(0)
    assert "No data yet." in p2 and "could not be read" in p2


def test_cli_shows_findings_for_real_data_and_hides_them_for_fake(tmp_path, capsys):
    findings = tmp_path / "findings"
    findings.mkdir()
    (findings / "p2.md").write_text("HAND WRITTEN P2", encoding="utf-8")
    (findings / "p4.md").write_text("HAND WRITTEN P4", encoding="utf-8")
    args = _inputs(tmp_path, fake=False, keys=("p1", "p2", "p5c")) + _inputs(tmp_path, fake=True, keys=("p4",))
    _, out, _ = _run(tmp_path, args, capsys)
    html = out.read_text(encoding="utf-8")
    assert "HAND WRITTEN P2" in html
    assert "HAND WRITTEN P4" not in html


def test_cli_reads_the_spend_from_the_ledger(tmp_path, capsys):
    (tmp_path / "cost-ledger.jsonl").write_text(json.dumps({"cost_usd": 0.5}) + "\n" + json.dumps({"cost_usd": 0.25}) + "\n",
                                                encoding="utf-8")
    _, out, _ = _run(tmp_path, _inputs(tmp_path), capsys)
    assert "$0.75" in out.read_text(encoding="utf-8")


def test_defaults_point_at_the_dry_run_outputs_in_the_repository_root():
    args = build.parser().parse_args([])
    root = build.ROOT
    assert (root / "pyproject.toml").is_file() and (root / "results_page").is_dir()
    assert args.p1 == root / "p1_analysis" / "out-dry" / "summary.json"
    assert args.p2 == root / "p2_agent_trace" / "runs-dry" / "aggregate.json"
    assert args.p4 == root / "p4_retelling" / "runs-dry" / "_aggregate" / "aggregate.json"
    assert args.p5c == root / "p5c_successor_choice" / "runs-dry" / "report" / "summary.json"
    assert args.findings == root / "results_page" / "findings"
    assert args.ledger == root / "cost-ledger.jsonl"
    assert args.out == root / "results.html"


# ---------- several inputs for one project ----------

def test_a_project_option_takes_one_path_or_several():
    assert build.parser().parse_args(["--p5c", "a"]).p5c == [pathlib.Path("a")]
    args = build.parser().parse_args(["--p5c", "a", "b", "--p4", "c"])
    assert args.p5c == [pathlib.Path("a"), pathlib.Path("b")]
    assert args.p4 == [pathlib.Path("c")]


def test_cli_shows_several_inputs_of_one_project_in_one_section(tmp_path, capsys):
    args = _inputs(tmp_path, fake=False, keys=("p1", "p2", "p4"))
    args += ["--p5c", _p5c_folder(tmp_path, "run-a", "vendor/a"), _p5c_folder(tmp_path, "run-b", "vendor/b")]
    code, out, _ = _run(tmp_path, args, capsys)
    assert code == 0
    html = out.read_text(encoding="utf-8")
    assert html.count('<section id="p5c"') == 1
    p5c = _p5c_section(html)
    assert "real data" in p5c and "NOT A RESULT" not in p5c
    for heading in ("Side by side", "vendor/a", "vendor/b"):
        assert f'<h3 class="model">{heading}</h3>' in p5c
    assert p5c.count("<h4>Reading of the numbers</h4>") == 2  # each input keeps its own reading
    # every figure has its own id, and the embedded chart data holds exactly those ids
    figure_ids = re.findall(r'<figure class="chart[^"]*" data-chart="([^"]+)"', html)
    assert len(figure_ids) == len(set(figure_ids))
    embedded = json.loads(
        re.search(r'<script type="application/json" id="chart-data">(.*?)</script>', html, re.S).group(1))
    assert sorted(chart["id"] for chart in embedded["charts"]) == sorted(figure_ids)
    assert "p5c-pkeep-i0" in figure_ids and "p5c-pkeep-i1" in figure_ids
    assert any(chart_id.startswith("p5c-compare-") for chart_id in figure_ids)


def test_cli_names_an_input_that_is_missing_among_several(tmp_path, capsys):
    args = _inputs(tmp_path, fake=False, keys=("p1", "p2", "p4"))
    args += ["--p5c", _p5c_folder(tmp_path, "run-a", "vendor/a"), str(tmp_path / "absent")]
    code, out, _ = _run(tmp_path, args, capsys)
    assert code == 0
    p5c = _p5c_section(out.read_text(encoding="utf-8"))
    assert "Not shown: No file at" in p5c
    assert '<h3 class="model">vendor/a</h3>' in p5c
    assert "Side by side" not in p5c  # one usable input: nothing to compare
    assert "No data yet." not in p5c


def test_cli_marks_a_section_as_fake_when_one_of_its_inputs_is_fake(tmp_path, capsys):
    args = _inputs(tmp_path, fake=False, keys=("p1", "p2", "p4"))
    args += ["--p5c", _p5c_folder(tmp_path, "run-real", "vendor/real"),
             _p5c_folder(tmp_path, "run-fake", "fake/designer", fake=True)]
    code, out, _ = _run(tmp_path, args, capsys)
    assert code == 0
    p5c = _p5c_section(out.read_text(encoding="utf-8"))
    assert "fake dry run, not a result" in p5c and "NOT A RESULT" in p5c
    assert "another input in it comes from a fake model" in p5c
