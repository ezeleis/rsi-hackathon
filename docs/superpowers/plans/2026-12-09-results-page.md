# Results one-pager implementation plan

**Goal:** one command reads each project's aggregation JSON and writes one self-contained `results.html` (inline CSS and JS, hand-written SVG charts, no network) that cannot be mistaken for a result while the data is fake.

**Architecture:** a stdlib-only Python package turns each aggregation file into a plain "section" dictionary (intro text, chart specifications, tables, generated sentences). A renderer writes static HTML for everything that is text, and embeds the chart specifications as JSON; a small script in the page draws the charts as SVG. Fake/real status is decided once, at load time, and every later step reads it from there.

**Tech stack:** Python 3.12, uv workspace member, pytest (root dev group). Browser side: plain JavaScript and SVG, no library.

**Spec:** `docs/superpowers/specs/2026-12-09-results-page-design.md`

## Global constraints

- Runtime uses the standard library only. No external fonts, scripts, styles or URLs in the output; it must open from `file://`.
- Inputs may be absent or damaged: the section then says "no data yet" with a visible note. Nothing raises.
- Fake data (top-level `fake` true, any `models.<id>.fake` true, or a non-empty `banner`) puts a NOT A RESULT banner on the page head and on that section, labels generated text as a pipeline check, and hides the hand-written findings file.
- Project 3 gets one short note, no charts.
- The page shows only what each aggregation already computes. A field whose meaning is not documented in the package or protocol is left out.
- Plain English; no emoji, gradients, icon cards or decorative statistics.
- Do not commit, do not edit `.gitignore`, `spend-policy.json` or anything under `p3_drums/`.

## Files

| Path | Responsibility |
|---|---|
| `pyproject.toml` (root) | add `results_page` to workspace members |
| `results_page/pyproject.toml` | package `results-page`, hatchling, src layout, no dependencies |
| `results_page/src/results_page/load.py` | `load_project(key, path) -> Loaded` (status `real` / `fake` / `none`, banner, data, note); `spend_to_date(ledger_path)`; `read_findings(dir, key)` |
| `results_page/src/results_page/fmt.py` | number formatting, `clean()` (NaN and infinity to `None`), HTML escape, `script_json()` |
| `results_page/src/results_page/sections.py` | `build_section(loaded) -> dict` with one builder per project (P1, P2, P4, P5c); README wording for the intro; chart specs; tables; generated sentences |
| `results_page/src/results_page/render.py` | `render_page(sections, spend, findings) -> str` |
| `results_page/src/results_page/assets/page.css`, `charts.js` | inline style and the SVG chart code (line chart with interval bands, bar chart with error bars, legend, tooltip) |
| `results_page/src/results_page/build.py` | CLI: `--p1 --p2 --p4 --p5c --findings --ledger --out` |
| `results_page/findings/README.md` | says where hand-written findings go (`p1.md`, `p2.md`, `p4.md`, `p5c.md`) |
| `results_page/tests/` | `test_load.py`, `test_fmt.py`, `test_sections.py`, `test_render.py`, `test_build.py`, `fixtures.py` |

Chart specification (the only contract between Python and the page script):

- line: `{id, type: "line", title, note, xLabel, yLabel, x: [...], series: [{name, y, lo, hi, n, dash}], yMin, yMax, percent}`; any `y`, `lo`, `hi` entry may be `null`.
- bar: `{id, type: "bar", title, note, yLabel, bars: [{label, value, lo, hi, detail, highlight}], yMin, yMax, percent}`.

Every chart also gets a static "show the numbers" table from the same specification, so the values are readable without the script.

## Tasks

### Task 1: package and loading

- [ ] Scaffold the member, add it to the workspace, one `uv sync --all-packages`.
- [ ] Tests (`test_load.py`): file present and fake (`fake: true`) gives status `fake` with the file's banner; P1 shape with `models.<id>.fake` true gives `fake`; no fake flag and no banner gives `real`; a directory argument finds the default file name inside it; missing path gives `none` with a note naming the path; malformed JSON gives `none` with a note; JSON that is not an object gives `none`.
- [ ] Tests for `spend_to_date`: no ledger gives 0.0; a ledger sums `cost_usd` and skips torn lines, nulls and non-numbers (count returned).
- [ ] Tests for `read_findings`: returns text when `<dir>/<key>.md` exists, else `None`.
- [ ] Implement `load.py`.

### Task 2: formatting and safe embedding

- [ ] Tests (`test_fmt.py`): `clean` turns NaN and infinities into `None` at any depth; `script_json` output contains no `</script>` and no `<` for data holding `</script><script>alert(1)</script>`, and decodes back to the same data; `num(None)` gives `n/a`; `pct(0.75)` gives `75%`.
- [ ] Implement `fmt.py`.

### Task 3: sections

- [ ] Fixtures: one small dictionary per project in the real shape, including nulls in series.
- [ ] Tests (`test_sections.py`), per project: the section has the README intro (what changes itself, question, arms); the expected charts exist with the right series and with `null` kept as `None` (never 0, never NaN); the main comparison carries `lo` and `hi`; P4 and P5c (and P2) give a predictions table with verdicts; sentences quote numbers from the data; for fake data every generated sentence block is labelled a pipeline check and the word "finding" appears only as "not a finding"; a section built from a dictionary with missing keys does not raise and carries a note; `none` gives a "no data yet" section with no charts.
- [ ] Implement `sections.py` (one builder per project, each wrapped so that an unexpected shape becomes a note).

### Task 4: rendering

- [ ] Tests (`test_render.py`): fake section gives the banner in the page head and in that section, and the findings text is absent; real section gives no banner and the findings text present; all-real page has no NOT A RESULT text; strings from the data (`<img onerror>` in a prediction statement, a model id, a banner) appear escaped; a `</script>` in the data leaves exactly the intended script blocks; the header shows the shared question, the spend, and one status line per project; Project 3 note present with no chart; no `http://` or `https://` in the output.
- [ ] Implement `render.py`, `page.css`, `charts.js`.

### Task 5: command line

- [ ] Tests (`test_build.py`): `main([...])` with temporary inputs writes the file, prints its path, returns 0; with every input missing it still writes a page with four "no data yet" sections; the written file has no `http://` or `https://`.
- [ ] Implement `build.py` with the dry-run paths as defaults, resolved from the repository root.

### Task 6: check on the dry-run data in a browser

- [ ] `uv run --package results-page python -m results_page.build`
- [ ] Open `results.html` from `file://`; no console errors; every chart drawn; tooltips show values; legend toggles; narrow width still readable.
- [ ] Look at a screenshot of each section, fix what is broken or ugly, rebuild, look again.
- [ ] `uv run --package results-page pytest results_page/tests -o addopts="" -q` and record the summary line.

## Review focus

- Real data arriving with a shape the dry run never produced (a censored exchange rate, an arm with no runs, one seed so intervals are `null`): section must degrade to "n/a", not crash and not draw a zero.
- A mixed P1 file (one real model, one fake): the whole section is treated as fake.
- Text from data files reaching the page unescaped.
- Very long arm names breaking the layout on a narrow screen.
- A findings file left in place after a rerun with fake data: must stay hidden.
