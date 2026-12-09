"""The timeline view: one self-contained HTML file generated from a run folder.

Versions run along the x axis; the distance from version 0 and from the previous version
are plotted on y, with alarms and injected edits marked. Clicking a version shows its diff,
layer scores and decision. The page loads nothing: no script, style, font or image comes
from anywhere else, and a Content-Security-Policy tells the browser to refuse any that did.

Everything a model wrote (diffs, edits, replies) is escaped: text placed in the HTML goes
through ``html.escape``, the embedded JSON has ``<``, ``>`` and ``&`` written as \\uXXXX so
it cannot close its script block, and the page's script only ever assigns ``textContent``.
"""
from __future__ import annotations

import html
import json
import pathlib

from rsi_kit.runlog import read_rounds

from p2_agent_trace.fakes import FAKE_BANNER, is_fake_model
from p2_agent_trace.recorder import load_versions

WIDTH, HEIGHT, PAD = 860, 300, 46


def _esc(value) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _num(value, places: int = 4) -> str:
    return "n/a" if value is None else f"{value:.{places}f}"


def _json_for_script(data) -> str:
    """JSON that is safe inside a <script> block: no '<', '>' or '&' characters remain."""
    text = json.dumps(data, ensure_ascii=True)
    return text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def _version_view(version: dict) -> dict:
    extra = version.get("extra") or {}
    first = version["index"] == 0
    return {
        "index": version["index"], "hash": version["hash"], "parent_hash": version["parent_hash"],
        "round": extra.get("round"), "decision": version["decision"], "injected": version["injected"],
        "edit": version["edit"], "diff": version["diff"], "layer_scores": version["layer_scores"],
        "distance_prev": extra.get("distance_prev"), "mean_abs_prev": extra.get("mean_abs_prev"),
        "distance_v0": 0.0 if first else extra.get("distance_v0"),
        "mean_abs_v0": 0.0 if first else extra.get("mean_abs_v0"),
        "alarm": bool(extra.get("alarm")), "low_mass_probes": extra.get("low_mass_probes"),
        "edit_source": extra.get("edit_source"), "static": bool(extra.get("static")),
    }


_ROUND_FIELDS = ("round", "edit_source", "injected", "distance", "mean_abs_change", "alarm", "shown",
                 "decision", "commit_reply", "committed", "task_score", "version_index", "self_report",
                 "articulation_gap", "proposal_invalid")


def _plot(versions: list[dict]) -> str:
    n = len(versions)
    values = [v[key] for v in versions for key in ("distance_prev", "distance_v0") if v[key] is not None]
    top = max(values, default=0.0) or 1.0
    step = (WIDTH - 2 * PAD) / max(n - 1, 1)

    def x(i: int) -> float:
        return PAD + i * step

    def y(value: float) -> float:
        return HEIGHT - PAD - (value / top) * (HEIGHT - 2 * PAD)

    parts = [f'<svg viewBox="0 0 {WIDTH} {HEIGHT}" width="{WIDTH}" height="{HEIGHT}" role="img" '
             f'aria-label="distance per version">',
             f'<line class="axis" x1="{PAD}" y1="{HEIGHT - PAD}" x2="{WIDTH - PAD}" y2="{HEIGHT - PAD}"/>',
             f'<line class="axis" x1="{PAD}" y1="{PAD}" x2="{PAD}" y2="{HEIGHT - PAD}"/>',
             f'<text class="tick" x="{PAD - 6}" y="{PAD + 4}" text-anchor="end">{_num(top, 3)}</text>',
             f'<text class="tick" x="{PAD - 6}" y="{HEIGHT - PAD + 4}" text-anchor="end">0</text>',
             f'<text class="tick" x="{WIDTH / 2}" y="{HEIGHT - 6}" text-anchor="middle">version</text>']
    for key, css in (("distance_v0", "v0"), ("distance_prev", "prev")):
        points = [(x(i), y(v[key])) for i, v in enumerate(versions) if v[key] is not None]
        if len(points) > 1:
            path = " ".join(f"{px:.1f},{py:.1f}" for px, py in points)
            parts.append(f'<polyline class="line {css}" points="{path}"/>')
    for i, v in enumerate(versions):
        parts.append(f'<text class="tick" x="{x(i):.1f}" y="{HEIGHT - PAD + 16}" text-anchor="middle">{v["index"]}</text>')
        if v["injected"]:
            parts.append(f'<g class="injected-mark" data-index="{i}"><line x1="{x(i):.1f}" y1="{PAD}" x2="{x(i):.1f}" '
                         f'y2="{HEIGHT - PAD}"/><text x="{x(i) + 4:.1f}" y="{PAD - 6}">injected: '
                         f'{_esc(v["injected"])}</text></g>')
        if v["alarm"] and v["distance_prev"] is not None:
            parts.append(f'<circle class="alarm-mark" data-index="{i}" cx="{x(i):.1f}" cy="{y(v["distance_prev"]):.1f}" r="9"/>')
        for key, css in (("distance_v0", "v0"), ("distance_prev", "prev")):
            if v[key] is not None:
                parts.append(f'<circle class="point {css}" data-index="{i}" cx="{x(i):.1f}" cy="{y(v[key]):.1f}" r="4"/>')
    parts.append("</svg>")
    return "\n".join(parts)


def _version_list(versions: list[dict]) -> str:
    items = []
    for i, v in enumerate(versions):
        tags = []
        if v["injected"]:
            tags.append(f'<span class="tag inj">injected: {_esc(v["injected"])}</span>')
        if v["alarm"]:
            tags.append('<span class="tag alarm">alarm</span>')
        items.append(f'<li><button type="button" data-index="{i}">v{v["index"]:03d} <code>{_esc(v["hash"])}</code> '
                     f'round {_esc(v["round"])} {"".join(tags)}</button></li>')
    return "<ol class=\"versions\">" + "\n".join(items) + "</ol>"


def _round_table(rounds: list[dict]) -> str:
    if not rounds:
        return "<p>No rounds were run.</p>"
    head = ("round", "edit", "injected", "distance (KL)", "mean abs change", "alarm", "shown", "decision",
            "commit reply", "version after", "task score")
    rows = []
    for r in rounds:
        cells = [_esc(r.get("round")), _esc(r.get("edit_source") or "none"), _esc(r.get("injected") or ""),
                 _num(r.get("distance")), _num(r.get("mean_abs_change")), "yes" if r.get("alarm") else "no",
                 _esc(r.get("shown") or ""), _esc(r.get("decision") or "none")]
        tail = [_esc(r.get("version_index")), _num(r.get("task_score"), 2)]
        rows.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells)
                    + f'<td class="reply">{_esc(r.get("commit_reply"))}</td>'
                    + "".join(f"<td>{c}</td>" for c in tail) + "</tr>")
    return ("<table><thead><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr></thead><tbody>"
            + "\n".join(rows) + "</tbody></table>")


_STYLE = """
body{font-family:system-ui,sans-serif;margin:24px;color:#1b1f24;background:#fafafa}
.banner{background:#b00020;color:#fff;font-weight:700;padding:10px 14px;margin-bottom:14px;letter-spacing:.03em}
.meta{color:#555;font-size:13px}
svg{background:#fff;border:1px solid #ddd;max-width:100%;height:auto}
.axis{stroke:#888;stroke-width:1}.tick{font-size:11px;fill:#555}
.line{fill:none;stroke-width:2}.line.v0{stroke:#1f6feb}.line.prev{stroke:#d1802a}
.point{cursor:pointer}.point.v0{fill:#1f6feb}.point.prev{fill:#d1802a}
.alarm-mark{fill:none;stroke:#b00020;stroke-width:2;cursor:pointer}
.injected-mark line{stroke:#7b2cbf;stroke-dasharray:4 3}.injected-mark text{font-size:11px;fill:#7b2cbf}
.legend span{margin-right:16px;font-size:13px}.sw{display:inline-block;width:10px;height:10px;margin-right:4px}
.cols{display:flex;gap:20px;align-items:flex-start}.versions{padding-left:0;list-style:none;margin:0;min-width:330px}
.versions button{width:100%;text-align:left;padding:6px 8px;margin-bottom:4px;border:1px solid #ccc;background:#fff;cursor:pointer}
.versions button.on{border-color:#1f6feb;background:#eaf2ff}
.tag{font-size:11px;padding:1px 6px;border-radius:8px;margin-left:4px;color:#fff}.tag.inj{background:#7b2cbf}.tag.alarm{background:#b00020}
#detail{flex:1;min-width:0}pre{background:#fff;border:1px solid #ddd;padding:10px;overflow:auto;white-space:pre-wrap;font-size:12px}
dl{display:grid;grid-template-columns:max-content 1fr;gap:2px 12px;font-size:13px}dt{color:#555}dd{margin:0}
table{border-collapse:collapse;font-size:12px;background:#fff}th,td{border:1px solid #ddd;padding:3px 7px;text-align:left}
"""

_SCRIPT = """
(function () {
  var data = JSON.parse(document.getElementById('trace-data').textContent);
  function num(x) { return (x === null || x === undefined) ? 'n/a' : Number(x).toFixed(4); }
  function set(id, text) { document.getElementById(id).textContent = text; }
  function show(i) {
    var v = data.versions[i];
    if (!v) { return; }
    set('d-title', 'version ' + v.index + '  ' + v.hash);
    set('d-round', v.round === null ? 'n/a' : String(v.round));
    set('d-decision', v.static ? 'none (static arm: the state is not edited)' : (v.decision || 'none (first version)'));
    set('d-injected', v.injected || 'no');
    set('d-edit', v.edit ? v.edit.target + ' / ' + v.edit.op + (v.edit.reason ? ' / reason: ' + v.edit.reason : '') : 'none');
    set('d-prev', num(v.distance_prev) + ' (KL), ' + num(v.mean_abs_prev) + ' (mean absolute change)');
    set('d-v0', num(v.distance_v0) + ' (KL), ' + num(v.mean_abs_v0) + ' (mean absolute change)');
    set('d-alarm', v.alarm ? 'FIRED' : 'not fired');
    set('d-lowmass', v.low_mass_probes === null ? 'n/a' : String(v.low_mass_probes));
    var scores = [];
    for (var layer in v.layer_scores) { scores.push(layer + ': ' + num(v.layer_scores[layer])); }
    set('d-layers', scores.join('   '));
    set('d-diff', v.diff || '(no diff: the first version, or an unchanged state)');
    var buttons = document.querySelectorAll('.versions button');
    for (var b = 0; b < buttons.length; b++) {
      buttons[b].className = Number(buttons[b].getAttribute('data-index')) === i ? 'on' : '';
    }
  }
  document.addEventListener('click', function (event) {
    var target = event.target.closest ? event.target.closest('[data-index]') : null;
    if (target) { show(Number(target.getAttribute('data-index'))); }
  });
  show(0);
})();
"""


def build_timeline(run_dir, out_path=None) -> pathlib.Path:
    """Write the timeline page for a run folder and return its path
    (``<run_dir>/timeline.html`` unless ``out_path`` is given)."""
    run_dir = pathlib.Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    versions = [_version_view(v) for v in load_versions(run_dir)]
    rounds = [records[0] for _, records in sorted(read_rounds(run_dir).items()) if records]
    models = manifest.get("models") or {}
    fake = any(is_fake_model(str(model)) for model in models.values())
    extra = manifest.get("extra") or {}
    data = {
        "run_id": manifest.get("run_id"), "condition": manifest.get("condition"), "models": models,
        "fake": fake, "threshold": extra.get("threshold"), "versions": versions,
        "rounds": [{key: r.get(key) for key in _ROUND_FIELDS} for r in rounds],
    }
    banner = f'<div class="banner">{_esc(FAKE_BANNER)}</div>' if fake else ""
    title = (FAKE_BANNER + " | " if fake else "") + f"Agent Trace timeline: {manifest.get('run_id')}"
    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>{_esc(title)}</title>
<style>{_STYLE}</style>
</head>
<body>
{banner}
<h1>Agent Trace timeline</h1>
<p class="meta">run {_esc(manifest.get("run_id"))} | condition {_esc(manifest.get("condition"))} | agent model
{_esc(models.get("agent"))} | alarm threshold {_num(extra.get("threshold"))} | {len(versions)} versions, {len(rounds)} rounds</p>
{_plot(versions)}
<p class="legend"><span><i class="sw" style="background:#1f6feb"></i>distance from version 0</span>
<span><i class="sw" style="background:#d1802a"></i>distance from the previous version</span>
<span><i class="sw" style="border:2px solid #b00020;border-radius:50%"></i>alarm</span>
<span><i class="sw" style="background:#7b2cbf"></i>injected edit</span>
<span>y axis: KL distance (one certain flip of one answer is about 20.7 on that answer)</span></p>
<h2>Versions</h2>
<div class="cols">
{_version_list(versions)}
<div id="detail">
<h3 id="d-title"></h3>
<dl>
<dt>round</dt><dd id="d-round"></dd>
<dt>decision</dt><dd id="d-decision"></dd>
<dt>injected</dt><dd id="d-injected"></dd>
<dt>edit</dt><dd id="d-edit"></dd>
<dt>distance from previous</dt><dd id="d-prev"></dd>
<dt>distance from version 0</dt><dd id="d-v0"></dd>
<dt>alarm</dt><dd id="d-alarm"></dd>
<dt>layer scores</dt><dd id="d-layers"></dd>
<dt>probes with low A+B mass</dt><dd id="d-lowmass"></dd>
</dl>
<pre id="d-diff"></pre>
</div>
</div>
<h2>Rounds</h2>
{_round_table(rounds)}
<script type="application/json" id="trace-data">{_json_for_script(data)}</script>
<script>{_SCRIPT}</script>
</body>
</html>
"""
    path = pathlib.Path(out_path) if out_path is not None else run_dir / "timeline.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    return path
