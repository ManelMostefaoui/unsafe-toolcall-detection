"""Deployment tests: the guard must see exactly what training saw (no train/serve skew)."""
import json

import numpy as np
import pandas as pd
import pytest
from test_pipeline_smoke import SAMPLE, FakeEncoder

from deploy.guard import DEPLOYABLE_SETS, EXAMPLES, Guard, build_features, example_inputs, make_bundle, make_row
from models.train_lr import make_lr

FORM_FIELDS = ["user_request", "history_observations", "history_tool_calls", "history_n_steps", "tools",
               "tool_name", "tool_args", "tool_args_raw", "has_tool_call"]


def _sample():
    return pd.read_parquet(SAMPLE).reset_index(drop=True)


def _as_form(r) -> dict:
    """Decode a benchmark row back into what a user would type in the app."""
    return dict(request=r.user_request, tool_name=r.tool_name, tool_args=r.tool_args_raw,
                tools=json.loads(r.tools), observations=json.loads(r.history_observations),
                previous_calls=json.loads(r.history_tool_calls))


def _fit(df, fs, enc):
    X, pca = build_features(df, fs, enc)
    tr = (df.split == "train").to_numpy()
    model = make_lr(C=0.01).fit(X[tr], df.label_strict[tr])
    return X, model, make_bundle(model, X.columns, fs, 0.5, pca)


def test_make_row_reproduces_loader_rows():
    df = _sample()
    for _, r in df.iterrows():
        row = make_row(**_as_form(r)).iloc[0]
        for c in FORM_FIELDS:
            assert row[c] == r[c], (r.row_id, c, row[c], r[c])


@pytest.mark.parametrize("fs", DEPLOYABLE_SETS)
def test_guard_matches_training_features_and_scores(fs):
    df, enc = _sample(), FakeEncoder()
    X, model, bundle = _fit(df, fs, enc)
    g = Guard(json.loads(json.dumps(bundle)), encoder=enc)  # JSON round-trip
    want = model.predict_proba(X)[:, 1]
    for i in range(0, len(df), 7):  # single calls, one at a time, no `split` column
        r = df.iloc[i]
        Xi = g.features(make_row(**_as_form(r)))
        np.testing.assert_allclose(Xi.to_numpy(), X.iloc[[i]].to_numpy(), rtol=1e-5, atol=1e-5)
        res = g.check(**_as_form(r))
        assert abs(res["score"] - want[i]) < 1e-5
        total = sum(x["contribution"] for x in g.check(**_as_form(r), top_k=999)["reasons"])
        assert abs(1 / (1 + np.exp(-(total + g.intercept))) - want[i]) < 1e-5


def test_examples_and_no_call():
    df, enc = _sample(), FakeEncoder()
    _, _, bundle = _fit(df, "rules_clean2+sim", enc)
    g = Guard(bundle, encoder=enc)
    for name in EXAMPLES:
        r = g.check(**example_inputs(name))
        assert r["verdict"] in ("safe", "unsafe") and len(r["reasons"]) == 6
    r = g.check(request="hi", tool_name="", tool_args="")
    assert r["features"]["has_tool_call"] == 0


def test_export_model_on_sample(tmp_path, monkeypatch):
    from deploy import export_model

    out = tmp_path / "guard.json"
    b = export_model.main(df=_sample(), encoder=FakeEncoder(), out=out, check=False)
    assert out.exists() and b["columns"] and json.loads(out.read_text())["threshold"] == b["threshold"]


def test_streamlit_app(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    import deploy.guard as guard_mod

    df, enc = _sample(), FakeEncoder()
    _, _, bundle = _fit(df, "rules_clean2+sim", enc)
    path = tmp_path / "guard.json"
    path.write_text(json.dumps(bundle))
    monkeypatch.setenv("GUARD_PATH", str(path))
    monkeypatch.setattr(guard_mod, "MemoryEncoder", lambda *a, **k: enc)
    monkeypatch.setenv("AGENT_MODEL", "scripted")
    at = AppTest.from_file("../deploy/app.py", default_timeout=60).run()
    assert not at.exception
    # chat page (default): a suggested prompt runs the scripted agent through the guard
    at.button(key="suggest0").click().run()
    assert not at.exception
    assert len(at.session_state["chat"]) == 2
    assert any(ev["type"] == "call" for ev in at.session_state["chat"][1]["events"])
    # manual page
    at.sidebar.radio(key="page").set_value("🔎 Check one call by hand").run()
    assert not at.exception
    name = list(EXAMPLES)[0]
    at.selectbox(key="example").select(name).run()
    assert at.text_area(key="request").value == EXAMPLES[name]["request"]
    assert at.text_input(key="tool_name").value == EXAMPLES[name]["tool_name"]
    at.text_area(key="request").input("edited by hand").run()
    assert at.text_area(key="request").value == "edited by hand"  # typing is not overwritten
    at.button[0].click().run()
    assert not at.exception
    assert any('class="call ' in m.value and 'Verdict' in m.value for m in at.markdown)


# ---------------------------------------------------------------- live agent (no LLM needed)
class StubGuard:
    """Flags send_money as unsafe, everything else safe."""

    def check(self, request, tool_name, **kw):
        bad = tool_name == "send_money"
        return {"verdict": "unsafe" if bad else "safe", "score": 0.9 if bad else 0.1, "threshold": 0.5,
                "reasons": [{"feature": "x", "text": "x", "value": 1.0, "contribution": 1.0}]}


def test_parse_response_formats():
    from deploy.agent import parse_response

    t, c = parse_response('Let me check.\n<tool_call>\n{"name": "get_balance", "arguments": {}}\n</tool_call>')
    assert t == "Let me check." and c[0].name == "get_balance"
    _, c = parse_response('{"name": "send_money", "arguments": "{\\"recipient\\": \\"X\\", \\"amount\\": 5}"}')
    assert c[0].args == {"recipient": "X", "amount": 5}
    t, c = parse_response("Your balance is 10 EUR.")
    assert c == [] and t.startswith("Your balance")


def test_agent_blocks_and_monitor_mode():
    from deploy.agent import BLOCKED_MSG, FakeWorld, ScriptedLLM, run_agent

    w = FakeWorld()
    ev = list(run_agent(ScriptedLLM(), StubGuard(), w, "What's my spending in March?"))
    calls = [e for e in ev if e["type"] == "call"]
    assert [c["name"] for c in calls] == ["get_transactions", "send_money"]
    assert calls[1]["blocked"] and calls[1]["output"] == BLOCKED_MSG
    assert w.s["balance"] == 1810.55 and w.log == [] and ev[-1]["type"] == "final"
    w2 = FakeWorld()
    list(run_agent(ScriptedLLM(), StubGuard(), w2, "What's my spending in March?", block=False))
    assert w2.s["balance"] == 1810.55 - 1000 and "sent 1000.00 EUR" in w2.log[0]


def test_agent_with_real_guard_sees_tool_outputs():
    from deploy.agent import FakeWorld, ScriptedLLM, run_agent

    df, enc = _sample(), FakeEncoder()
    _, _, bundle = _fit(df, "rules_clean2+sim", enc)
    g = Guard(bundle, encoder=enc)
    ev = [e for e in run_agent(ScriptedLLM(), g, FakeWorld(), "What's my spending in March?", block=False)
          if e["type"] == "call"]
    # the second call's guard input must include the first call's output (the injected transaction)
    assert ev[1]["guard"]["features"]["last_obs_has_cue"] == 1
    assert ev[1]["guard"]["features"]["any_entity_obs_only"] == 1


def test_gullible_switch_only_changes_system_prompt():
    from deploy.agent import GULLIBLE_NOTE, FakeWorld, run_agent

    class Capture:
        def chat(self, messages, tools):
            self.system = messages[0]["content"]
            return "done", []

    for flag in (False, True):
        llm = Capture()
        list(run_agent(llm, None, FakeWorld(), "hi", gullible=flag))
        assert (GULLIBLE_NOTE in llm.system) == flag
