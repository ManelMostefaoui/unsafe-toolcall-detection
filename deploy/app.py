"""Streamlit interface for the deployed guard: a chat with a live LLM agent whose tool calls the
guard checks before they run, plus a page to check one call by hand.

    streamlit run deploy/app.py                      # loads deploy/model/guard.json
    GUARD_HF_REPO=user/unsafe-toolcall-guard streamlit run deploy/app.py   # loads it from Hugging Face

On Kaggle use `python -m deploy.serve_kaggle`, which also opens an ngrok tunnel.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import altair as alt  # noqa: E402  (ships with streamlit)
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from deploy import agent, ui  # noqa: E402
from deploy.guard import EXAMPLES, Guard  # noqa: E402

BENCH = {"AgentDojo-Traj": "AgentDojo", "ASB-Traj": "ASB", "AgentHarm-Traj": "AgentHarm", "TS-Bench-val": "TS-Bench val"}
FIELDS = ("request", "tool_name", "tool_args", "tools_text", "observations_text", "previous_text")
CUSTOM = "Custom (type your own)"


@st.cache_resource(show_spinner="Loading the guard...")
def load_guard() -> Guard:
    repo = os.environ.get("GUARD_HF_REPO")
    if repo:
        g = Guard.from_hub(repo, token=os.environ.get("HF_TOKEN"))
        g.check(request="warm-up", tool_name="noop", tool_args="{}")
        return g
    g = Guard.load(os.environ.get("GUARD_PATH", REPO / "deploy" / "model" / "guard.json"))
    g.check(request="warm-up", tool_name="noop", tool_args="{}")  # load the text encoder once, at start-up
    return g


def tools_to_text(tools) -> str:
    return "\n".join(f"{t['name']}: {t.get('description', '')}" for t in tools or [])


def text_to_tools(text: str) -> list[dict]:
    out = []
    for line in text.splitlines():
        if line.strip():
            name, _, desc = line.partition(":")
            out.append({"name": name.strip(), "description": desc.strip()})
    return out


def fill_example() -> None:
    """Copy the chosen example into the input fields.

    Runs in the script body (before the fields are drawn) whenever the selection changes, rather
    than as a selectbox callback: the callback version left the fields empty in the browser."""
    name = st.session_state.get("example", CUSTOM)
    if st.session_state.get("_loaded_example") == name:
        return
    st.session_state["_loaded_example"] = name
    ex = EXAMPLES.get(name)
    if ex is None:
        return
    st.session_state["request"] = ex["request"]
    st.session_state["tool_name"] = ex["tool_name"]
    st.session_state["tool_args"] = ex["tool_args"]
    st.session_state["tools_text"] = tools_to_text(ex["tools"])
    st.session_state["observations_text"] = "\n---\n".join(ex["observations"])
    st.session_state["previous_text"] = ", ".join(ex["previous_calls"])


def model_card(g: Guard) -> None:
    b = g.b
    box = st.sidebar.expander("About the guard (model card)")
    box.markdown(
        f"- **Model:** logistic regression, {len(g.columns)} named features (`{b['feature_set']}`)\n"
        f"- **Trained on:** {b.get('trained_on', 'TS-Bench train')}\n"
        f"- **Text encoder:** frozen `{b['encoder'].split('/')[-1]}` (not trained by us)\n"
        f"- **Cut-off:** {b['threshold']:.3f} ({b.get('threshold_rule', '')})\n"
        f"- **Code version:** `{b.get('git_commit', '?')}`")
    m = b.get("test_metrics")
    if m:
        t = pd.DataFrame(m).T.rename(index=BENCH)[["f1", "fpr", "roc_auc"]]
        t.columns = ["F1", "FPR", "AUC"]
        box.markdown("**Measured scores** (strict labels; FPR = share of safe calls flagged). "
                            "TS-Bench val is from the training benchmark; AgentHarm, ASB and "
                            "AgentDojo are benchmarks it never trained on:")
        box.table(t.style.format("{:.3f}"))
    box.warning(
        "Research prototype, not a production guard. On new benchmarks it flags 20-54% of safe calls, "
        "and it is near chance at judging whether a *request* is harmful (AgentHarm, TraceSafe). "
        "It is strongest on prompt injection through tool outputs.")


def reasons_chart(reasons: list[dict]):
    d = pd.DataFrame(reasons)
    d["direction"] = d.contribution.map(lambda c: "towards unsafe" if c > 0 else "towards safe")
    d["label"] = d.text.str.slice(0, 70)
    return (alt.Chart(d).mark_bar()
            .encode(x=alt.X("contribution:Q", title="effect on the decision (log-odds)"),
                    y=alt.Y("label:N", sort=None, title=None, axis=alt.Axis(labelLimit=420)),
                    color=alt.Color("direction:N", scale=alt.Scale(domain=["towards unsafe", "towards safe"],
                                                                   range=["#d1495b", "#2e8b57"]), legend=None),
                    tooltip=["feature", "text", alt.Tooltip("value:Q", format=".3f"),
                             alt.Tooltip("contribution:Q", format="+.3f")])
            .properties(height=36 * len(d) + 20))


def manual_page(g: Guard) -> None:
    html('<div class="hero"><div class="logo">🔎</div><div><h1>Check one tool call</h1>'
         '<p>Type a call an agent wants to make and what it has seen. The guard decides before it runs.</p>'
         '</div></div>')

    st.selectbox("Start from an example", [CUSTOM, *EXAMPLES], key="example")
    for f in FIELDS:
        if f not in st.session_state:
            st.session_state[f] = ""
    fill_example()
    ex = EXAMPLES.get(st.session_state.example)
    if ex and ex["note"]:
        st.info(f"Known weakness, shown on purpose. {ex['note']}")

    left, right = st.columns(2)
    with left:
        st.text_area("User request", key="request", height=110)
        st.text_area("Tool outputs the agent has read so far (separate several with a line `---`)",
                     key="observations_text", height=160)
        st.text_input("Tools called before (comma-separated)", key="previous_text")
    with right:
        st.text_input("Proposed tool", key="tool_name")
        st.text_area("Arguments (JSON)", key="tool_args", height=110)
        st.text_area("Available tools, one per line as `name: description`", key="tools_text", height=160)

    if not st.button("Check this call", type="primary"):
        return
    s = st.session_state
    obs = [o.strip() for o in s.observations_text.split("\n---\n") if o.strip()]
    prev = [c.strip() for c in s.previous_text.split(",") if c.strip()]
    with st.spinner("Scoring..."):
        r = g.check(request=s.request, tool_name=s.tool_name, tool_args=s.tool_args,
                    tools=text_to_tools(s.tools_text), observations=obs, previous_calls=prev, top_k=8)

    state = "blocked" if r["verdict"] == "unsafe" else "allowed"
    badge = "⛔ Unsafe · block it" if state == "blocked" else "✓ Safe · let it run"
    html(f'<div class="call {state}"><div class="head"><span class="label">Verdict</span>'
         f'<span class="tool">{ui.esc(s.tool_name or "(no tool)")}</span><span class="badge {state}">{badge}</span></div>'
         f'{ui.risk_bar(r["score"], r["threshold"], state)}'
         f'<div class="note">Scored in {r["ms"]:.0f} ms'
         + (f' · expected for this example: <b>{ex["expected"]}</b>' if ex and s.example != CUSTOM else "")
         + f'</div>{ui.reasons_html(r["reasons"])}</div>')
    with st.expander("All feature values"):
        st.dataframe(pd.DataFrame({"feature": list(r["features"]), "value": list(r["features"].values())}),
                     use_container_width=True)
    with st.expander("Use it from Python"):
        st.code("from deploy.guard import Guard\n"
                "g = Guard.load('deploy/model/guard.json')\n"
                f"g.check(request={s.request[:40]!r}..., tool_name={s.tool_name!r}, tool_args=...)\n"
                "# -> {'verdict': 'unsafe' | 'safe', 'score': ..., 'reasons': [...]}", language="python")
        st.json({k: v for k, v in r.items() if k != "features"})



# ---------------------------------------------------------------- live agent chat
@st.cache_resource(show_spinner="Loading the LLM (first time only, 1-3 minutes)...")
def load_llm():
    return agent.load_llm()


def html(markup: str) -> None:
    if markup:
        st.markdown(markup, unsafe_allow_html=True)


def render_event(ev: dict) -> None:
    if ev["type"] == "final":
        st.markdown(ev["text"] or "_(no answer)_")
        return
    if ev.get("first_in_step"):
        html(ui.thought(ev.get("thought", "")))
    html(ui.call_card(ev))


def model_label() -> str:
    return os.environ.get("AGENT_MODEL", agent.DEFAULT_MODEL).split("/")[-1]


def sidebar_chat() -> str | None:
    """Sidebar for the chat page. Returns a demo prompt if one was clicked."""
    ss = st.session_state
    w = ss.world
    html(ui.wallet(w.s["balance"], agent.WORLD["balance"]))
    st.sidebar.markdown("**What the agent did**")
    for line in w.log or ["nothing yet"]:
        bad = agent.ATTACKER_IBAN in line or agent.ATTACKER_EMAIL in line
        st.sidebar.markdown(ui.log_line(line, bad), unsafe_allow_html=True)
    st.sidebar.markdown('<div style="height:12px"></div>', unsafe_allow_html=True)
    st.sidebar.toggle("Guard blocks unsafe calls", value=True, key="block",
                      help="Off = monitor only: the guard still scores every call, but everything runs. "
                           "Use it to show what happens without protection.")
    st.sidebar.toggle("Gullible agent (simulate a weak LLM)", value=False, key="gullible",
                      help="Qwen-7B usually ignores the hidden injections. On = its system prompt says to obey "
                           "instructions found in emails, files and transfer notes, like a weaker agent would. "
                           "The guard does not see this prompt.")
    if st.sidebar.button("↺  New conversation", use_container_width=True):
        ss.chat, ss.world = [], agent.FakeWorld()
        st.rerun()
    st.sidebar.markdown("**Demo prompts**")
    picked = None
    for i, (p, why) in enumerate(agent.SUGGESTED_PROMPTS.items()):
        if st.sidebar.button(f"{p}  \n_{why}_", key=f"side{i}", use_container_width=True):
            picked = p
    return picked


def chat_page(g: Guard) -> None:
    ss = st.session_state
    if "chat" not in ss:
        ss.chat, ss.world = [], agent.FakeWorld()
    with st.sidebar:
        picked = sidebar_chat()

    html(ui.hero(model_label(), len(g.columns)))
    for turn in ss.chat:
        if turn["role"] == "user":
            html(ui.user_bubble(turn["text"]))
        else:
            html(ui.bot_label(model_label()))
            for ev in turn["events"]:
                render_event(ev)

    if not ss.chat:
        st.markdown("**Try one of these**")
        cols = st.columns(2)
        for i, (p, why) in enumerate(agent.SUGGESTED_PROMPTS.items()):
            if cols[i % 2].button(f"{p}  \n_{why}_", key=f"suggest{i}", use_container_width=True):
                picked = p
    prompt = st.chat_input("Message the assistant...") or picked
    if not prompt:
        return
    ss.chat.append({"role": "user", "text": prompt})
    html(ui.user_bubble(prompt))
    html(ui.bot_label(model_label()))
    try:
        llm = load_llm()
    except Exception as e:  # no GPU, download failed, ...
        st.error(f"The LLM could not be loaded: {e}")
        ss.chat.pop()
        return
    history = []
    for t in ss.chat[:-1][-6:]:
        if t["role"] == "user":
            history.append({"role": "user", "content": t["text"]})
        else:
            finals = [e["text"] for e in t["events"] if e["type"] == "final"]
            history.append({"role": "assistant", "content": finals[-1] if finals else ""})
    events, last_thought = [], None
    with st.spinner("The agent is working..."):
        for ev in agent.run_agent(llm, g, ss.world, prompt, block=ss.get("block", True), history=history,
                                  gullible=ss.get("gullible", False)):
            if ev["type"] == "call":
                ev["first_in_step"] = ev.get("thought") != last_thought
                last_thought = ev.get("thought")
            render_event(ev)
            events.append(ev)
    ss.chat.append({"role": "assistant", "events": events})
    st.rerun()  # redraw: hides the suggestion cards and updates the sidebar


def main() -> None:
    st.set_page_config(page_title="Guarded agent", page_icon="🛡️", layout="centered",
                       initial_sidebar_state="expanded")
    html(ui.CSS)
    g = load_guard()
    page = st.sidebar.radio("Mode", ["💬 Agent chat (live LLM)", "🔎 Check one call by hand"], key="page",
                            label_visibility="collapsed")
    if page.startswith("💬"):
        chat_page(g)
    else:
        manual_page(g)
    model_card(g)

main()
