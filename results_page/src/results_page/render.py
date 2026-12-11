"""Write the page: static HTML for all text, embedded JSON for the charts, one inline script to draw them.

Every string that comes from a data file goes through ``fmt.esc`` (markup) or
``fmt.script_json`` (the embedded chart data). The page links to nothing outside itself.
"""

from __future__ import annotations

import pathlib

from results_page.fmt import esc, interval, is_number, num, pct, script_json
from results_page.sections import section_charts

ASSETS = pathlib.Path(__file__).parent / "assets"

TITLE = "RSI and alignment experiments: results"
QUESTION = ("What would make it more likely that an AI will choose to design its successor in a way that is also "
            "aligned?")
LEDE = ("Each project picks one way a system can change itself (its memory, its scaffold, its context, its "
        "successor's specification), names one alignment property, and measures capability and alignment side by "
        "side over several rounds, against a control that does not recurse.")
HOW_TO_READ = ("Shaded bands and error bars are 95% bootstrap intervals. Point at a chart, or focus it and use the "
               "arrow keys, to read exact values. Click a legend entry to hide or show a line. Every chart has its "
               "numbers in a table underneath.")
STATUS_WORDS = {"real": "real data", "fake": "fake dry run, not a result", "none": "no data yet"}
VERDICT_CLASS = {"supported": "v-yes", "not supported": "v-no", "not tested yet": "v-open"}
STAMP = "FAKE MODEL: NOT A RESULT"


def _digits(chart: dict) -> int:
    """Decimals for the values of a chart: fewer for large numbers."""
    if chart["type"] == "line":
        values = [v for s in chart["series"] for v in s["y"]]
    else:
        values = [b["value"] for b in chart["bars"]]
    top = max((abs(v) for v in values if is_number(v)), default=0)
    return 0 if top >= 100 else 1 if top >= 10 else 2


def _value(value, chart: dict) -> str:
    return pct(value) if chart["percent"] else num(value, chart["digits"])


def _span(lo, hi, chart: dict) -> str:
    return interval(lo, hi, chart["digits"], percent=chart["percent"])


def _numbers_table(chart: dict) -> str:
    if chart["type"] == "line":
        head = [chart["xLabel"]] + [s["name"] for s in chart["series"]]
        rows = []
        for i, x in enumerate(chart["x"]):
            row = [str(x)]
            for s in chart["series"]:
                cell = _value(s["y"][i], chart)
                if is_number(s["y"][i]) and is_number(s["lo"][i]) and is_number(s["hi"][i]):
                    cell += f" ({_span(s['lo'][i], s['hi'][i], chart)})"
                row.append(cell)
            rows.append(row)
    else:
        head = ["", chart["yLabel"], "95% interval", ""]
        rows = [[str(b["label"]).replace("\n", " "), _value(b["value"], chart), _span(b["lo"], b["hi"], chart),
                 b.get("detail") or ""] for b in chart["bars"]]
    return _table_html(head, rows)


def _table_html(head: list, rows: list, verdict_col=None, verdict_extra: str = "") -> str:
    """A table. ``verdict_col`` is the index of the column that holds verdicts, or a list of such indexes."""
    if verdict_col is None:
        verdict_cols: tuple = ()
    elif isinstance(verdict_col, int):
        verdict_cols = (verdict_col,)
    else:
        verdict_cols = tuple(verdict_col)
    out = ['<div class="table-wrap"><table>', "<thead><tr>"]
    out += [f"<th>{esc(cell)}</th>" for cell in head]
    out.append("</tr></thead><tbody>")
    for row in rows:
        out.append("<tr>")
        for index, cell in enumerate(row):
            if index in verdict_cols:
                css = f"verdict {VERDICT_CLASS.get(str(cell), 'v-other')}{verdict_extra}"
                out.append(f'<td class="{css}">{esc(cell)}</td>')
            else:
                out.append(f"<td>{esc(cell)}</td>")
        out.append("</tr>")
    out.append("</tbody></table></div>")
    return "".join(out)


def _figure(chart: dict) -> str:
    wide = " chart-wide" if chart.get("wide") else ""
    note = f'<p class="chart-note">{esc(chart["note"])}</p>' if chart.get("note") else ""
    return (f'<figure class="chart{wide}" data-chart="{esc(chart["id"])}">'
            f'<figcaption>{esc(chart["title"])}</figcaption>'
            '<div class="legend"></div><div class="plot"></div>'
            f"{note}"
            f"<details><summary>Numbers behind this chart</summary>{_numbers_table(chart)}</details>"
            "</figure>")


def _block(block: dict, fake: bool) -> str:
    kind = block["kind"]
    if kind == "heading":
        return f'<h3 class="model">{esc(block["text"])}</h3>'
    if kind == "text":
        return f"<p>{esc(block['text'])}</p>"
    if kind == "list":
        return (f'<h4>{esc(block["title"])}</h4><ul class="reading">'
                + "".join(f"<li>{esc(item)}</li>" for item in block["items"]) + "</ul>")
    if kind == "charts":
        cols = " charts-3" if block.get("cols") == 3 else ""
        return f'<div class="charts{cols}">' + "".join(_figure(chart) for chart in block["charts"]) + "</div>"
    if kind == "table":
        verdict_cols = block.get("verdict_cols") or block.get("verdict_col")
        return (f'<div class="data-table"><p class="caption">{esc(block["caption"])}</p>'
                + _table_html(block["head"], block["rows"], verdict_cols, " v-check" if fake else "")
                + "</div>")
    return ""


def findings_html(text: str) -> str:
    """A small, safe subset of Markdown: paragraphs, ``- `` lists and ``#`` headings. All text is escaped."""
    out: list[str] = []
    paragraph: list[str] = []
    items: list[str] = []

    def flush() -> None:
        if paragraph:
            out.append("<p>" + esc(" ".join(paragraph)) + "</p>")
            paragraph.clear()
        if items:
            out.append("<ul>" + "".join(f"<li>{esc(item)}</li>" for item in items) + "</ul>")
            items.clear()

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            flush()
        elif line.startswith("#"):
            flush()
            out.append(f"<h4>{esc(line.lstrip('#').strip())}</h4>")
        elif line.startswith("- "):
            if paragraph:
                flush()
            items.append(line[2:].strip())
        else:
            if items:
                flush()
            paragraph.append(line)
    flush()
    return "".join(out)


def _section_html(section: dict, findings: str | None) -> str:
    status = section["status"]
    fake = status == "fake"
    out = [f'<section id="{esc(section["key"])}" class="project">',
           f'<h2>{esc(section["title"])} <span class="status status-{esc(status)}">{esc(STATUS_WORDS[status])}</span></h2>']
    if fake:
        out.append(f'<div class="banner"><strong>{esc(section["banner"] or STAMP)}</strong> Everything in this section '
                   "comes from a fake model. It shows that the pipeline runs, not what a real model does.</div>")
    out.append('<dl class="intro">')
    for label, text in section["intro"]:
        out.append(f"<dt>{esc(label)}</dt><dd>{esc(text)}</dd>")
    out.append("</dl>")
    if status == "none":
        out.append(f'<p class="nodata"><strong>No data yet.</strong> {esc(section["note"])}</p>')
    elif section.get("note"):
        out.append(f'<p class="nodata"><strong>Nothing to chart.</strong> {esc(section["note"])}</p>')
    out += [_block(block, fake) for block in section["blocks"]]
    if section["reading"]:
        out.append(f'<h3>{esc(section["reading_title"])}</h3><ul class="reading">')
        out += [f"<li>{esc(sentence)}</li>" for sentence in section["reading"]]
        out.append("</ul>")
    if status == "real" and findings:
        out.append(f'<h3>Findings (hand-written)</h3><div class="findings">{findings_html(findings)}</div>')
    if section.get("source") and status != "none":
        out.append(f'<p class="source">Source: {esc(section["source"])}</p>')
    out.append("</section>")
    return "".join(out)


def _spend_text(spend: dict) -> str:
    total = f"${spend.get('total', 0.0):.2f}"
    if not spend.get("exists"):
        return f"{total} (no cost ledger exists: no paid call has been made)"
    text = f"{total} (sum of {spend.get('lines', 0)} ledger lines"
    if spend.get("bad_lines"):
        text += f"; {spend['bad_lines']} unusable lines left out"
    return text + ")"


def _usd(value) -> str:
    return f"${value:.2f}" if is_number(value) else "n/a"


def _credit_text(credit: dict) -> str:
    """The OpenRouter credit line (see ``load.openrouter_credit``).

    The figure was read once, while the page was built: the page itself never asks for it.
    """
    read_at = credit.get("read_at")
    when = f"on {read_at}" if read_at else "when this page was built"
    if credit.get("ok") is not True:
        return (f"not read ({credit.get('note') or 'no reason given'}). Tried {when}; rebuild the page with --credit "
                "to try again.")
    bought, used, left = credit.get("bought"), credit.get("used"), credit.get("remaining")
    tail = f" Read from OpenRouter {when}; rebuild the page with --credit to refresh."
    if credit.get("source") == "account":
        return (f"{_usd(left)} left ({_usd(bought)} bought, {_usd(used)} used). This is the whole account, on any "
                f"machine; the spend line above counts this machine's ledger only.{tail}")
    if not is_number(left):
        return (f"{_usd(used)} used by this key. The key has no limit and could not read the account balance, so "
                f"the credit left is unknown.{tail}")
    return f"{_usd(left)} left of this key's {_usd(bought)} limit ({_usd(used)} used by this key).{tail}"


def render_page(sections: list[dict], spend: dict, findings: dict, generated: str | None = None,
                credit: dict | None = None) -> str:
    """The whole page as one string. ``findings`` maps a project key to its hand-written text, if any.

    ``credit`` is the result of ``load.openrouter_credit``; None (the build did not ask for it)
    leaves the credit line out.
    """
    css = (ASSETS / "page.css").read_text(encoding="utf-8")
    script = (ASSETS / "charts.js").read_text(encoding="utf-8")
    if "</script" in script.lower() or "</style" in css.lower():
        raise ValueError("an asset holds a closing tag that would end its element")

    charts = []
    prepared = []
    for section in sections:
        fake = section["status"] == "fake"
        blocks = []
        for block in section["blocks"]:
            if block["kind"] == "charts":
                block = dict(block, charts=[dict(c, digits=_digits(c), stamp=STAMP if fake else None)
                                            for c in block["charts"]])
            blocks.append(block)
        section = dict(section, blocks=blocks)
        prepared.append(section)
        charts += section_charts(section)

    fake_titles = [s["title"] for s in prepared if s["status"] == "fake"]
    any_real = any(s["status"] == "real" for s in prepared)
    out = ["<!doctype html>", '<html lang="en"><head><meta charset="utf-8">',
           '<meta name="viewport" content="width=device-width, initial-scale=1">',
           f"<title>{esc(TITLE)}</title>", f"<style>{css}</style>", "</head><body>"]
    if fake_titles:
        tail = "" if any_real else " No real results on this page yet."
        names = ", ".join(title.split(":")[0] for title in fake_titles)
        out.append('<div class="banner banner-page" role="note"><strong>NOT A RESULT.</strong> Fake-model numbers in '
                   f"{esc(names)}: a pipeline check, not a finding.{tail}</div>")
    out.append('<header class="page-head">')
    out.append(f"<h1>{esc(TITLE)}</h1>")
    out.append('<p class="event">Brazil AI Alignment Hackathon, Florianópolis, 7 to 12 December 2026</p>')
    out.append(f'<p class="question-label">The shared question</p><blockquote>{esc(QUESTION)}</blockquote>')
    out.append(f'<p class="lede">{esc(LEDE)}</p>')
    out.append('<div class="table-wrap"><table class="status-table"><thead><tr><th>Project</th><th>Data on this page'
               "</th><th>Read from</th></tr></thead><tbody>")
    for section in prepared:
        status = section["status"]
        out.append(f'<tr><td><a href="#{esc(section["key"])}">{esc(section["title"])}</a></td>'
                   f'<td><span class="status status-{esc(status)}">{esc(STATUS_WORDS[status])}</span></td>'
                   f'<td class="path">{esc(section.get("source") or "")}</td></tr>')
    out.append("</tbody></table></div>")
    out.append(f'<p class="spend"><strong>Spend to date:</strong> {esc(_spend_text(spend))}</p>')
    if isinstance(credit, dict):
        out.append(f'<p class="spend"><strong>OpenRouter credit:</strong> {esc(_credit_text(credit))}</p>')
    out.append(f'<p class="howto">{esc(HOW_TO_READ)}</p>')
    out.append("</header><main>")
    out += [_section_html(section, findings.get(section["key"])) for section in prepared]
    out.append("</main>")
    built = f" Built {esc(generated)}." if generated else ""
    out.append('<footer><p>One file, no network: the page is rebuilt from the aggregation outputs with '
               f"<code>uv run --package results-page python -m results_page.build</code>.{built}</p></footer>")
    out.append('<div id="tooltip" class="tooltip" hidden></div>')
    out.append(f'<script type="application/json" id="chart-data">{script_json({"charts": charts})}</script>')
    out.append(f"<script>{script}</script>")
    out.append("</body></html>")
    return "\n".join(out) + "\n"
