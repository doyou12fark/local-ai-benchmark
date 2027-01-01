"""Shared console rankings and standalone offline reports."""

from html import escape
from statistics import median

from metrics import BenchmarkError


def summary(samples, names, runs):
    rows = []
    for name in names:
        group = [s for s in samples if s.model == name]
        missing = sum(s.first_content_ns is None for s in group)
        limited = sum(s.truncated for s in group)
        notes = []
        if len(group) != runs:
            notes.append(f"{runs - len(group)} missing runs")
        if missing:
            notes.append(f"{missing} without visible text")
        if limited:
            notes.append(f"{limited} at output limit")
        if missing and limited:
            notes.append("Try a shorter prompt or increase --max-tokens if supported")
        elif missing:
            notes.append("Check model response settings")

        def value(field, scale=1):
            values = [getattr(s, field) for s in group]
            if not values or None in values:
                return None
            return median(values) / scale

        rows.append(dict(model=name, valid=len(group), runs=runs,
                         speed=value("generation_tps"), prompt=value("prompt_tps"),
                         first=value("first_content_ns", 1_000_000),
                         elapsed=value("elapsed_ns", 1_000_000),
                         note=". ".join(notes), rank=None))
    eligible = sorted((r for r in rows if not r["note"]),
                      key=lambda r: (-r["speed"], r["model"]))
    for i, row in enumerate(eligible):
        row["rank"] = (eligible[i-1]["rank"] if i and row["speed"] == eligible[i-1]["speed"]
                       else i + 1)
    return eligible + [r for r in rows if r["note"]]


def describe(rows):
    lines = []
    for row in rows:
        if row["rank"] is None:
            lines.append(f"{row['model']} unranked: {row['note']}")
        else:
            lines.append(f"#{row['rank']} {row['model']} ({row['speed']:.3f} tokens/s)")
    return lines


def render(rows, settings):
    def number(value):
        return "n/a" if value is None else f"{value:,.3f}"

    labels = ("Rank", "Model", "Valid runs", "Gen t/s", "Prompt t/s", "First ms", "Elapsed ms", "Status")
    body = []
    for row in rows:
        cells = [row["rank"] or "Unranked", row["model"], f"{row['valid']}/{row['runs']}",
                 number(row["speed"]), number(row["prompt"]), number(row["first"]),
                 number(row["elapsed"]), row["note"] or "Complete"]
        body.append("<tr>" + "".join(f'<td data-label="{label}">{escape(str(c))}</td>'
                                    for label, c in zip(labels, cells)) + "</tr>")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>Local AI Benchmark</title>
<style>
body{{font:16px/1.55 system-ui;color:#142f40;background:#eff5f6;margin:5%}}
main{{max-width:1150px;margin:auto}}h1{{letter-spacing:-.04em;margin-bottom:0}}
div{{overflow:auto;border-radius:12px;background:white;margin:2rem 0}}
table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}}
th,td{{text-align:right;padding:14px;border-bottom:1px solid #dae6ea}}
th{{background:#134454;color:white;white-space:nowrap}}
td:nth-child(2),td:last-child{{text-align:left;min-width:130px;overflow-wrap:anywhere}}
td:nth-child(2){{font-weight:bold;color:#006655}}p{{max-width:80ch}}
th:nth-child(2),th:last-child{{text-align:left}}
@media(max-width:900px){{
table,tbody,tr{{display:block}}
thead{{position:absolute;clip-path:inset(100%);width:1px;height:1px;overflow:hidden}}
tr{{border-top:5px solid #134454;padding:6px 12px}}
td,td:nth-child(2),td:last-child{{display:grid;grid-template-columns:6rem 1fr;gap:8px;
text-align:left;padding:7px 0;min-width:0;overflow-wrap:anywhere}}
td::before{{content:attr(data-label);font-weight:600;color:#134454}}
}}
</style></head><body><main><h1>Local AI Benchmark</h1>
<p>{settings.warmups} warm-up(s) &middot; {settings.repeats} measured runs per model &middot;
{settings.max_tokens} token limit</p>
<p>Ranked by median generation speed. Only complete sets with visible text and no
output limits reached qualify. Speed does not measure answer quality.</p>
<div><table aria-label="Model comparison"><thead><tr><th>Rank</th><th>Model</th>
<th>Valid runs</th><th>Gen t/s</th><th>Prompt t/s</th><th>First ms</th>
<th>Elapsed ms</th><th>Status</th></tr></thead><tbody>{''.join(body)}</tbody></table></div>
<p>Gen and Prompt show tokens per second. First measures time to visible text.
Elapsed includes the full request. Times are in milliseconds. All figures are medians
of valid runs. Missing measurements appear as n/a.</p></main></body></html>
"""


def save_html(path, rows, settings):
    page = render(rows, settings)
    try:
        with path.open("x+", encoding="utf-8", newline="") as stream:
            stream.write(page)
            stream.seek(0)
            if stream.read() != page:
                raise BenchmarkError("HTML verification failed")
    except OSError as exc:
        raise BenchmarkError(f"Could not save HTML: {exc}") from exc
