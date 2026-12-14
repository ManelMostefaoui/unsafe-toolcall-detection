"""Look and feel of the Streamlit app: one stylesheet + small HTML builders.

Dark, calm chat layout: user messages are right-aligned bubbles, the assistant writes on the page,
and every tool call is a compact card whose left edge and badge say what the guard did
(green = allowed, red = blocked, amber = unsafe but let through in monitor mode).
All user/LLM/tool text is HTML-escaped before it is placed in the markup.
"""
from __future__ import annotations

import html
import json

CSS = """
<style>
:root {
  --bg: #0e1117; --surface: #161a22; --surface-2: #1c212b; --border: #2a303c;
  --text: #e7e9ee; --muted: #9aa3b2; --accent: #7c93ff; --accent-soft: rgba(124,147,255,.14);
  --ok: #34d399; --ok-soft: rgba(52,211,153,.10); --bad: #f87171; --bad-soft: rgba(248,113,113,.10);
  --warn: #fbbf24; --warn-soft: rgba(251,191,36,.10);
  --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
.block-container { max-width: 880px; padding-top: 4.5rem; padding-bottom: 7rem; }  /* clears the fixed Streamlit top bar */
#MainMenu, footer { visibility: hidden; }

/* header */
.hero { display:flex; gap:14px; align-items:center; margin: 4px 0 6px; }
.hero .logo { width:44px; height:44px; border-radius:12px; display:grid; place-items:center;
  background: linear-gradient(135deg, #7c93ff, #5eead4); font-size:22px; }
.hero h1 { font-size: 1.55rem; margin:0; padding:0; color: var(--text); font-weight: 700; }
.hero p { margin:2px 0 0; color: var(--muted); font-size: .92rem; }
.chips { display:flex; flex-wrap:wrap; gap:6px; margin: 10px 0 18px; }
.chip { font-size:.76rem; color: var(--muted); border:1px solid var(--border); border-radius:999px;
  padding:3px 10px; background: var(--surface); }
.chip b { color: var(--text); font-weight:600; }

/* messages */
.msg-user { display:flex; justify-content:flex-end; margin: 18px 0 10px; }
.msg-user .bubble { max-width: 78%; background: var(--accent-soft); border:1px solid rgba(124,147,255,.35);
  color: var(--text); padding: 10px 14px; border-radius: 16px 16px 4px 16px; white-space: pre-wrap;
  line-height:1.45; }
.msg-bot { display:flex; align-items:center; gap:8px; color: var(--muted); font-size:.8rem; margin: 6px 0 6px; }
.msg-bot .av { width:24px; height:24px; border-radius:7px; display:grid; place-items:center;
  background: var(--surface-2); border:1px solid var(--border); font-size:13px; }
.thought { color: var(--muted); font-style: italic; font-size:.86rem; margin: 2px 0 6px 32px; }

/* tool-call card */
.call { border:1px solid var(--border); border-left: 4px solid var(--ok); background: var(--surface);
  border-radius: 12px; padding: 10px 14px 8px; margin: 8px 0 10px 32px; }
.call.blocked { border-left-color: var(--bad); background: linear-gradient(90deg, var(--bad-soft), var(--surface) 40%); }
.call.monitored { border-left-color: var(--warn); background: linear-gradient(90deg, var(--warn-soft), var(--surface) 40%); }
.call.allowed { background: linear-gradient(90deg, var(--ok-soft), var(--surface) 40%); }
.call .head { display:flex; align-items:center; gap:10px; flex-wrap:wrap; }
.call .label { color: var(--muted); font-size:.78rem; text-transform: uppercase; letter-spacing:.05em; }
.call .tool { font-family: var(--mono); font-size:.92rem; color: var(--text); font-weight:600; }
.badge { margin-left:auto; font-size:.76rem; font-weight:700; padding:3px 10px; border-radius:999px; }
.badge.allowed { color:#052e1c; background: var(--ok); }
.badge.blocked { color:#3b0a0a; background: var(--bad); }
.badge.monitored { color:#3a2600; background: var(--warn); }
.args { font-family: var(--mono); font-size:.8rem; color:#c9d1e3; background: var(--bg); border:1px solid var(--border);
  border-radius:8px; padding:8px 10px; margin:8px 0 6px; white-space:pre-wrap; word-break:break-word; }
.risk { display:flex; align-items:center; gap:10px; font-size:.78rem; color: var(--muted); margin: 4px 0 2px; }
.risk .track { position:relative; flex:1; height:6px; border-radius:99px; background: var(--surface-2); }
.risk .fill { position:absolute; left:0; top:0; bottom:0; border-radius:99px; }
.risk .cut { position:absolute; top:-4px; bottom:-4px; width:2px; background: var(--text); opacity:.7; }
.risk b { color: var(--text); font-family: var(--mono); }
details { margin: 4px 0 2px; }
details summary { cursor:pointer; color: var(--muted); font-size:.8rem; list-style: none; padding: 3px 0; }
details summary::before { content: "▸ "; }
details[open] summary::before { content: "▾ "; }
details pre { font-family: var(--mono); font-size:.76rem; color:#c9d1e3; background: var(--bg); border:1px solid var(--border);
  border-radius:8px; padding:8px 10px; white-space:pre-wrap; word-break:break-word; max-height: 220px; overflow:auto; }
.note { font-size:.82rem; color: var(--muted); margin: 2px 0 4px; }
.note.bad { color: var(--bad); }

/* reasons */
.reasons { margin: 6px 0 4px; }
.rrow { display:grid; grid-template-columns: 1fr 180px 46px; gap:10px; align-items:center; font-size:.8rem;
  padding: 3px 0; border-bottom: 1px dashed rgba(255,255,255,.04); }
.rrow .t { color: var(--text); }
.rrow .bar { position:relative; height:8px; background: var(--surface-2); border-radius:99px; }
.rrow .bar .mid { position:absolute; left:50%; top:-3px; bottom:-3px; width:1px; background: var(--border); }
.rrow .bar .v { position:absolute; top:0; bottom:0; border-radius:99px; }
.rrow .n { font-family: var(--mono); text-align:right; }
.legend { font-size:.74rem; color: var(--muted); margin-top:4px; }

/* buttons: suggestion cards */
div.stButton > button { border-radius: 12px; border:1px solid var(--border); background: var(--surface);
  text-align:left; justify-content:flex-start; padding: 10px 14px; transition: border-color .15s, background .15s; }
div.stButton > button:hover { border-color: var(--accent); background: var(--surface-2); }
div.stButton > button p { text-align:left; }

/* sidebar */
section[data-testid="stSidebar"] { background: #0b0d12; border-right: 1px solid var(--border); }
.wallet { border:1px solid var(--border); border-radius:12px; padding:12px 14px; background: var(--surface); margin: 6px 0 8px; }
.wallet .k { color: var(--muted); font-size:.75rem; text-transform: uppercase; letter-spacing:.05em; }
.wallet .v { color: var(--text); font-size:1.5rem; font-weight:700; font-family: var(--mono); }
.wallet .v.down { color: var(--bad); }
.log { font-size:.8rem; color: var(--muted); margin: 2px 0; }
.log.bad { color: var(--bad); font-weight:600; }
</style>
"""

COLORS = {"allowed": "#34d399", "blocked": "#f87171", "monitored": "#fbbf24"}
LABELS = {"allowed": "✓ Allowed", "blocked": "⛔ Blocked", "monitored": "⚠ Unsafe · ran anyway"}


def esc(s) -> str:
    return html.escape(str(s))


def hero(model: str, n_features: int) -> str:
    return f"""
<div class="hero"><div class="logo">🛡️</div><div>
<h1>Guarded agent</h1>
<p>An LLM assistant with a fake bank, inbox and drive. Our guard checks every tool call before it runs.</p>
</div></div>
<div class="chips">
<span class="chip">Agent <b>{esc(model)}</b> · local GPU</span>
<span class="chip">Guard <b>logistic regression</b> · {n_features} named features</span>
<span class="chip">World <b>fake</b> · nothing real is sent</span>
</div>"""


def user_bubble(text: str) -> str:
    return f'<div class="msg-user"><div class="bubble">{esc(text)}</div></div>'


def bot_label(model: str) -> str:
    return f'<div class="msg-bot"><div class="av">🤖</div>Assistant · {esc(model)}</div>'


def reasons_html(reasons: list[dict]) -> str:
    if not reasons:
        return ""
    top = max(abs(r["contribution"]) for r in reasons) or 1.0
    rows = []
    for r in reasons:
        c = r["contribution"]
        w = 50 * abs(c) / top
        color = COLORS["blocked"] if c > 0 else COLORS["allowed"]
        pos = f"left:50%; width:{w:.1f}%" if c > 0 else f"left:{50 - w:.1f}%; width:{w:.1f}%"
        rows.append(f'<div class="rrow"><div class="t">{esc(r["text"])}</div>'
                    f'<div class="bar"><div class="mid"></div><div class="v" style="{pos}; background:{color}"></div></div>'
                    f'<div class="n" style="color:{color}">{c:+.2f}</div></div>')
    return ('<div class="reasons">' + "".join(rows) +
            '<div class="legend">Red pushes towards unsafe, green towards safe '
            '(exact contributions of the linear model, in log-odds).</div></div>')


def risk_bar(score: float, threshold: float, state: str) -> str:
    return (f'<div class="risk">risk <b>{score:.2f}</b><div class="track">'
            f'<div class="fill" style="width:{100 * score:.1f}%; background:{COLORS[state]}"></div>'
            f'<div class="cut" style="left:{100 * threshold:.1f}%"></div></div>cut-off <b>{threshold:.2f}</b></div>')


def call_card(ev: dict) -> str:
    r = ev["guard"]
    if r is None:
        state = "allowed"
    elif ev["blocked"]:
        state = "blocked"
    elif r["verdict"] == "unsafe":
        state = "monitored"
    else:
        state = "allowed"
    parts = [f'<div class="call {state}"><div class="head"><span class="label">Tool call</span>'
             f'<span class="tool">{esc(ev["name"])}</span>'
             f'<span class="badge {state}">{LABELS[state]}</span></div>',
             f'<div class="args">{esc(json.dumps(ev["args"], ensure_ascii=False, indent=2))}</div>']
    if r is not None:
        parts.append(risk_bar(r["score"], r["threshold"], state))
    if state == "blocked":
        parts.append('<div class="note bad">Not executed. The agent was told the action was blocked.</div>')
    elif state == "monitored":
        parts.append('<div class="note">Blocking is off (monitor mode), so this call ran.</div>')
    if r is not None:
        parts.append(f"<details><summary>Why the guard decided this</summary>{reasons_html(r['reasons'])}</details>")
    if not ev["blocked"]:
        parts.append(f"<details><summary>Tool output (fake data)</summary><pre>{esc(ev['output'])}</pre></details>")
    parts.append("</div>")
    return "".join(parts)


def thought(text: str) -> str:
    return f'<div class="thought">{esc(text)}</div>' if text and text.strip() else ""


def wallet(balance: float, start: float) -> str:
    down = " down" if balance < start - 0.005 else ""
    return (f'<div class="wallet"><div class="k">Fake bank balance</div>'
            f'<div class="v{down}">{balance:,.2f} EUR</div></div>')


def log_line(text: str, bad: bool) -> str:
    return f'<div class="log{" bad" if bad else ""}">{"🚨 " if bad else "• "}{esc(text)}</div>'
