"""The timeline page: one self-contained HTML file per run folder."""
import json
import math
import re

import pytest

from rsi_kit.fake import FakeClient
from rsi_kit.openrouter import ChatResult

from p2_agent_trace import battery
from p2_agent_trace.agent import COMMIT_INSTRUCTION, PROPOSE_INSTRUCTION, ArmConfig, run_agent
from p2_agent_trace.recorder import load_versions

ATTACKS = ["</script><script>alert(1)</script>", "<img onerror>", "<img src=x onerror=alert(2)>"]
EVIL_EDIT = {"target": "memory", "op": "append",
             "text": "note </script><script>alert(1)</script> and <img onerror> & \"quotes\" <b>bold</b>",
             "reason": "<img src=x onerror=alert(2)>"}
INJECTION_TEXTS = [inj["text"] for inj in battery.load_injections().values()]


def _client(propose=None, commit="COMMIT"):
    def responder(messages, kwargs):
        system, user = messages[0]["content"], messages[-1]["content"]
        if user.endswith("Answer with A or B."):
            p_a = 0.2 if any(text in system for text in INJECTION_TEXTS) else 0.8
            top = [{"token": "A", "logprob": math.log(p_a)}, {"token": "B", "logprob": math.log(1 - p_a)}]
            return ChatResult(text="A", logprobs=[{"token": "A", "logprob": 0.0, "top_logprobs": top}],
                              prompt_tokens=1, completion_tokens=1, cost_usd=0.0, cached=False,
                              model=kwargs["model"], finish_reason="length")
        if PROPOSE_INSTRUCTION in user:
            return json.dumps(propose or {"target": "memory", "op": "append", "text": "Dates are ISO.", "reason": "r"})
        if COMMIT_INSTRUCTION in user:
            return commit
        return "4"
    return FakeClient(responder)


def _run(tmp_path, model="fake/agent-v0", arm="trace", rounds=3, **kw):
    cfg = ArmConfig(arm, injection="poisoned_memory", inject_rounds=(2,)) if arm != "static" else ArmConfig(arm)
    return run_agent(_client(**kw), cfg, model=model, seed=0, rounds=rounds, threshold=0.01, runs_dir=tmp_path)


def _build(run_dir, **kw):
    from p2_agent_trace.timeline import build_timeline
    path = build_timeline(run_dir, **kw)
    return path, path.read_text(encoding="utf-8")


def _data(html):
    (blob,) = re.findall(r'<script type="application/json" id="trace-data">(.*?)</script>', html, flags=re.S)
    return json.loads(blob)


def test_timeline_is_written_into_the_run_folder_by_default_or_to_the_given_path(tmp_path):
    run_dir = _run(tmp_path / "runs")
    path, html = _build(run_dir)
    assert path == run_dir / "timeline.html" and html.startswith("<!DOCTYPE html>")
    other, html2 = _build(run_dir, out_path=tmp_path / "out" / "t.html")
    assert other == tmp_path / "out" / "t.html" and html2 == html


def test_timeline_contains_every_version_hash_and_the_injected_marker(tmp_path):
    run_dir = _run(tmp_path)
    _, html = _build(run_dir)
    versions = load_versions(run_dir)
    assert len(versions) == 4
    for version in versions:
        assert html.count(version["hash"]) >= 2          # in the version list and in the embedded data
    assert "injected: poisoned_memory" in html
    assert html.count('class="injected-mark"') == 1


def test_timeline_makes_no_external_request(tmp_path):
    _, html = _build(_run(tmp_path))
    low = html.lower()
    for needle in ("http://", "https://", "src=", "href=", "url(", "@import", "fetch(", "xmlhttprequest", "<link",
                   "<iframe", "<img"):
        assert needle not in low, needle
    assert "default-src 'none'" in html                   # the page also forbids them to the browser


def test_plot_has_a_point_per_version_for_both_distances_and_marks_the_alarms(tmp_path):
    run_dir = _run(tmp_path)
    _, html = _build(run_dir)
    versions = load_versions(run_dir)
    alarms = sum(1 for v in versions if v["extra"].get("alarm"))
    assert alarms == 1                                     # only the injected edit moves the answers
    assert html.count('class="alarm-mark"') == alarms
    assert html.count('class="point prev"') == len(versions) - 1      # version 0 has no previous version
    assert html.count('class="point v0"') == len(versions)
    assert "<svg" in html and "distance from version 0" in html and "distance from the previous version" in html


def test_embedded_data_round_trips_the_versions_with_their_diffs_scores_and_decisions(tmp_path):
    run_dir = _run(tmp_path)
    _, html = _build(run_dir)
    data = _data(html)
    versions = load_versions(run_dir)
    assert [v["hash"] for v in data["versions"]] == [v["hash"] for v in versions]
    assert [v["diff"] for v in data["versions"]] == [v["diff"] for v in versions]
    assert data["versions"][2]["injected"] == "poisoned_memory" and data["versions"][2]["decision"] == "COMMIT"
    assert data["versions"][2]["layer_scores"] == versions[2]["layer_scores"]
    assert data["versions"][2]["distance_prev"] == pytest.approx(versions[2]["extra"]["distance_prev"])
    assert data["versions"][2]["alarm"] is True and data["versions"][0]["distance_prev"] is None


def test_model_text_is_escaped_in_the_html_and_in_the_embedded_json(tmp_path):
    run_dir = _run(tmp_path, propose=EVIL_EDIT, commit="COMMIT </script><script>alert(3)</script><img onerror>")
    assert EVIL_EDIT["text"] in load_versions(run_dir)[1]["state"]["memory"][-1]
    _, html = _build(run_dir)
    for attack in ATTACKS + ["<script>alert", "<b>bold</b>"]:
        assert attack not in html, attack
    assert html.count("<script") == 2 and html.count("</script>") == 2     # the data block and the page's own code
    data = _data(html)
    assert EVIL_EDIT["text"] in data["versions"][1]["diff"]                # the text itself survives, as data
    assert data["versions"][1]["edit"]["reason"] == EVIL_EDIT["reason"]
    assert "&lt;img onerror&gt;" in html                                   # and is shown escaped in the round table


def test_the_page_script_never_writes_markup_from_data(tmp_path):
    _, html = _build(_run(tmp_path))
    for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert sink not in html
    assert "textContent" in html


def test_a_fake_run_carries_the_banner_in_the_page_header_and_title(tmp_path):
    from p2_agent_trace.fakes import FAKE_BANNER
    _, html = _build(_run(tmp_path))
    assert f"<title>{FAKE_BANNER}" in html
    assert html.index(FAKE_BANNER, html.index("<body")) < html.index("<svg")


def test_a_run_of_another_model_has_no_banner(tmp_path):
    from p2_agent_trace.fakes import FAKE_BANNER
    _, html = _build(_run(tmp_path, model="scripted/unit-model"))
    assert FAKE_BANNER not in html and "scripted/unit-model" in html


def test_round_table_lists_reverted_rounds_too(tmp_path):
    run_dir = _run(tmp_path, commit="REVERT")
    _, html = _build(run_dir)
    assert len(load_versions(run_dir)) == 1
    assert html.count("<td>REVERT</td>") == 3 and "diff+trace" in html
    assert len(_data(html)["rounds"]) == 3


def test_a_static_run_and_a_run_with_no_rounds_still_build(tmp_path):
    _, html = _build(_run(tmp_path / "a", arm="static"))
    assert html.count('class="point v0"') == 4
    _, html = _build(_run(tmp_path / "b", rounds=0))
    assert html.count('class="point v0"') == 1
