"""Server-rendered page for the knowledge-gap report. All logged text is escaped."""
from html import escape

STYLE = """
:root { --ink:#1c2b2a; --muted:#5b6b69; --line:#d8dfdd; --bg:#f3f6f5; --panel:#fff; --accent:#0f6b5c; }
@media (prefers-color-scheme: dark) { :root { --ink:#e6eeec; --muted:#9db0ad; --line:#2f3d3b; --bg:#121a19; --panel:#1a2423; --accent:#5cc4b0; } }
* { box-sizing:border-box; }
body { margin:0; font:16px/1.5 "Segoe UI", system-ui, sans-serif; color:var(--ink); background:var(--bg); }
main { max-width:1100px; margin:0 auto; padding:1.25rem 1rem 2rem; }
h1 { font-size:1.25rem; margin:0; } h2 { font-size:1.05rem; margin:1.75rem 0 .5rem; }
p { margin:.25rem 0; } .muted { color:var(--muted); font-size:.875rem; } a { color:var(--accent); }
nav { margin:.75rem 0; display:flex; gap:1rem; flex-wrap:wrap; } nav [aria-current] { color:var(--ink); font-weight:600; text-decoration:none; }
.wrap { overflow-x:auto; background:var(--panel); border:1px solid var(--line); border-radius:12px; }
table { border-collapse:collapse; width:100%; min-width:720px; table-layout:fixed; }
th, td { text-align:left; vertical-align:top; padding:.65rem .85rem; border-bottom:1px solid var(--line); overflow-wrap:anywhere; }
tr:last-child td { border-bottom:0; } th { font-size:.8rem; color:var(--muted); font-weight:600; }
.n { width:7.5rem; font-variant-numeric:tabular-nums; } .d { width:7.5rem; }
"""
TEAMS = [("IT", "IT policies to review"), ("HR", "HR policies to review"), ("To triage", "To triage")]
NOTES = {"To triage": "Nothing in the knowledge base is close to these. They may be new policies to write, or off-topic."}


def _row(g: dict) -> str:
    also = f'<p class="muted">Also asked as: {escape("; ".join(g["other_wordings"]))}</p>' if g["other_wordings"] else ""
    near = f'<p class="muted">Closest entry: {escape(g["nearest_entry"])}</p>' if g["nearest_entry"] else ""
    return (f'<tr><td class="n">{g["conversations"]}<p class="muted">asked {g["times_asked"]}×</p></td>'
            f'<td>{escape(g["question"])}{also}</td><td>{escape(g["reason"])}{near}</td>'
            f'<td class="d">{g["last_asked"]}</td></tr>')


def render(report: dict) -> str:
    links = "".join(f'<a href="?days={d}"{" aria-current=page" if d == report["days"] else ""}>Last {d} days</a>'
                    for d in (7, 30, 90))
    sections = ""
    for team, title in TEAMS:
        rows = "".join(_row(g) for g in report["gaps"] if g["team"] == team)
        if rows:
            note = f'<p class="muted">{NOTES[team]}</p>' if team in NOTES else ""
            sections += (f'<h2>{title}</h2>{note}<div class="wrap"><table><thead><tr><th class="n">Conversations</th>'
                         f'<th>Question</th><th>Why it was not answered</th><th class="d">Last asked</th></tr></thead>'
                         f'<tbody>{rows}</tbody></table></div>')
    sections = sections or "<h2>No gaps</h2><p>Every question asked in this period was covered, or none were asked.</p>"
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1"><title>Knowledge-gap report</title>'
            f'<link rel="icon" href="data:,"><style>{STYLE}</style></head><body><main><h1>Knowledge-gap report</h1>'
            f'<p>{report["topics"]} topics from {report["unanswered"]} unanswered questions, most-asked first.</p>'
            f'<nav aria-label="Period">{links}</nav>{sections}'
            f'<p class="muted" style="margin-top:1.5rem">Similar questions are grouped automatically, so check the wordings. '
            f'Emails and long numbers are removed.</p></main></body></html>')
