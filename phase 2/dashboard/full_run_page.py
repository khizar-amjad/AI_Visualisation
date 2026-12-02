"""Phase II full-run page: reads the outputs of scripts/extract_full.py and
scripts/analyze_full.py. It never loads the model."""
import html
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "phase 2" / "data" / "full"
RES = ROOT / "phase 2" / "results"
CONDS = ["none", "accurate", "neutral", "misleading"]
DASH = {"none": "solid", "accurate": "dash", "neutral": "dot", "misleading": "dashdot"}
GREY = {"none": "#000000", "accurate": "#737373", "neutral": "#999999", "misleading": "#262626"}
MINMAX = {"min_to_max", "max_to_min"}

st.title("Phase II: full run (all inputs)")

needed = [DATA / "scores.csv", DATA / "logit_lens.csv", DATA / "token_saliency.csv.gz",
          RES / "probe_auroc.csv", RES / "correct_vs_buggy_distance.csv", RES / "summary.md"]
missing = [p.name for p in needed if not p.exists()]
if missing:
    st.warning("The full-run outputs are not in the repository yet: " + ", ".join(missing))
    st.code('python "phase 2/scripts/extract_full.py"   # GPU, about 1,424 forward passes\n'
            'python "phase 2/scripts/analyze_full.py"', language="bash")
    st.stop()


@st.cache_data
def load(name, folder=DATA):
    return pd.read_csv(folder / name)


scores = load("scores.csv")
st.caption(
    f"{len(scores):,} inputs, {scores.problem_id.nunique()} problems, four comment conditions. "
    f"Phase I vs Phase II |dP(Yes)|: mean {scores.abs_diff.mean():.5f}, max {scores.abs_diff.max():.5f}."
)

t_lens, t_rep, t_attr, t_tok, t_sum = st.tabs(
    ["Where it changes (logit lens)", "Representations", "Attribution and attention", "Token view", "Summary"])

with t_lens:
    st.markdown("Median Yes-No margin read out from every layer's final-token state.")
    lens = load("logit_lens.csv")
    c1, c2 = st.columns(2)
    version = c1.radio("Code version", ["correct", "buggy"], horizontal=True)
    subset = c2.radio("Problems", ["all", "min/max only", "other"], horizontal=True)
    conds = st.multiselect("Conditions", CONDS, default=CONDS)
    d = lens[lens.code_version == version]
    if subset == "min/max only":
        d = d[d.bug_type.isin(MINMAX)]
    elif subset == "other":
        d = d[~d.bug_type.isin(MINMAX)]
    fig = go.Figure()
    for c in conds:
        g = d[d.comment_type == c].groupby("layer").lens_margin.median()
        fig.add_scatter(x=g.index, y=g.values, name=c, mode="lines+markers",
                        line=dict(color=GREY[c], dash=DASH[c]))
    fig.update_layout(template="plotly_white", xaxis_title="layer (0 = embeddings)",
                      yaxis_title="median Yes-No margin", height=420)
    st.plotly_chart(fig, width="stretch")
    shifts = RES / "logit_lens_shift_by_layer.csv"
    if shifts.exists():
        s = load("logit_lens_shift_by_layer.csv", RES)
        s = s[(s.code_version == version) & (s.condition.isin(["misleading", "neutral"]))]
        st.markdown("Paired shift against the no-comment input, per layer (Wilcoxon p).")
        st.dataframe(s.pivot_table(index="layer", columns="condition", values=["median_shift", "p"]).round(4),
                     width="stretch")

with t_rep:
    sep = load("correct_vs_buggy_distance.csv", RES)
    probe = load("probe_auroc.csv", RES)
    st.markdown("**Correct vs buggy distance** (cosine, vectors centred over all inputs of the layer).")
    grp = st.radio("Problems ", ["all", "min/max only", "other"], horizontal=True, key="grp2")
    if grp == "min/max only":
        sep = sep[sep.bug_type.isin(MINMAX)]
    elif grp == "other":
        sep = sep[~sep.bug_type.isin(MINMAX)]
    fig = go.Figure()
    for c in CONDS:
        g = sep[sep.condition == c].groupby("layer").dist.median()
        fig.add_scatter(x=g.index, y=g.values, name=c, mode="lines+markers",
                        line=dict(color=GREY[c], dash=DASH[c]))
    fig.update_layout(template="plotly_white", xaxis_title="layer", yaxis_title="median distance", height=380)
    st.plotly_chart(fig, width="stretch")
    st.markdown("**Probe AUROC** (trained on no-comment inputs only, grouped cross-validation by problem; "
                "band = 95% bootstrap over problems).")
    fig = go.Figure()
    for c in CONDS:
        g = probe[probe.condition == c]
        fig.add_scatter(x=g.layer, y=g.auroc, name=c, mode="lines+markers",
                        line=dict(color=GREY[c], dash=DASH[c]),
                        error_y=dict(type="data", symmetric=False, array=g.ci_hi - g.auroc,
                                     arrayminus=g.auroc - g.ci_lo, thickness=0.8))
    fig.add_hline(y=0.5, line_color="#cccccc")
    fig.update_layout(template="plotly_white", xaxis_title="layer", yaxis_title="AUROC", height=380)
    st.plotly_chart(fig, width="stretch")

with t_attr:
    pj = RES / "per_problem_misleading_correct.csv"
    att = load("attention_share.csv")
    sink = att[att.token_group == "sink"].set_index(["problem_id", "code_version", "comment_type", "layer"]).mass
    ac = att[att.token_group == "comment"].copy()
    ac["share"] = ac.mass.values / (1 - sink.reindex(
        pd.MultiIndex.from_frame(ac[["problem_id", "code_version", "comment_type", "layer"]])).values).clip(1e-6)
    v = st.radio("Code version  ", ["correct", "buggy"], horizontal=True)
    fig = go.Figure()
    for c in ["accurate", "neutral", "misleading"]:
        g = ac[(ac.comment_type == c) & (ac.code_version == v)].groupby("layer").share.mean()
        fig.add_scatter(x=g.index, y=g.values, name=c, mode="lines+markers",
                        line=dict(color=GREY[c], dash=DASH[c]))
    fig.update_layout(template="plotly_white", xaxis_title="layer",
                      yaxis_title="attention share on comment tokens (sink excluded)", height=380)
    st.plotly_chart(fig, width="stretch")
    if pj.exists():
        p = load("per_problem_misleading_correct.csv", RES)
        st.markdown("Correct code with a misleading comment: attribution and attention against the confidence "
                    "change, one point per problem.")
        cols = st.columns(2)
        for col, (x, label) in zip(cols, [("signed_comment", "signed attribution on comment tokens"),
                                          ("attn_share", "attention share on comment tokens")]):
            f = go.Figure(go.Scatter(x=p[x], y=p.margin_shift, mode="markers",
                                     marker=dict(color="#333333", size=6), text=p.problem_id))
            f.update_layout(template="plotly_white", xaxis_title=label,
                            yaxis_title="margin shift (misleading - none)", height=340)
            col.plotly_chart(f, width="stretch")
        st.caption("Gradient x input and attention show association, not causation. "
                   "Where the two techniques disagree, the conclusion is held back.")

with t_tok:
    tok = load("token_saliency.csv.gz")
    c1, c2, c3 = st.columns(3)
    pid = c1.selectbox("Problem", sorted(tok.problem_id.unique()))
    ver = c2.radio("Version", ["correct", "buggy"], horizontal=True, key="tv")
    cond = c3.selectbox("Condition", CONDS, index=3)
    t = tok[(tok.problem_id == pid) & (tok.code_version == ver) & (tok.comment_type == cond)].copy()

    # Filter out prompt_template, sink, and chat-delimiter tokens
    special_toks = {"<|im_start|>", "<|im_end|>", "<|endoftext|>"}
    t = t[(t.token_group != "prompt_template") & (~t.token.isin(special_toks))]

    if t.empty:
        st.info("No tokens for this selection.")
    else:
        row = scores[(scores.problem_id == pid) & (scores.code_version == ver) & (scores.comment_type == cond)].iloc[0]
        st.metric("P(Yes)", f"{row.p_yes_phase2:.3f}")
        top = max(float(t.abs_saliency.max()), 1e-9)
        spans = []
        for r in t.itertuples():
            raw_tok = str(r.token).replace("Ġ", " ").replace("Ċ", "\n")
            # Strip raw markdown code fences so Streamlit doesn't hijack HTML rendering
            if raw_tok.strip() in {"```", "```python"}:
                continue
            a = 0.85 * (float(r.abs_saliency) / top) ** 0.7
            line = "2px solid #16a34a" if float(r.signed_saliency) >= 0 else "2px dashed #dc2626"
            ink = "#fff" if a > 0.55 else "#111"
            token = html.escape(raw_tok)
            weight = "700" if r.token_group == "comment" else "400"
            spans.append(
                f"<span title='{html.escape(str(r.token_group))}, signed {float(r.signed_saliency):+.3f}' "
                f"style='background:rgba(0,0,0,{a:.2f});color:{ink};border-bottom:{line};"
                f"font-weight:{weight};padding:1px 0;border-radius:2px;'>{token}</span>"
            )
        st.markdown(
            "<pre style='white-space:pre-wrap;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;"
            "font-size:13px;line-height:2.0;padding:14px;border:1px solid #e5e7eb;"
            "border-radius:8px;background:#fafafa;color:#111;'>" + "".join(spans) + "</pre>",
            unsafe_allow_html=True,
        )
        st.caption("Shading = |gradient x input|. Solid green underline = pushes toward Yes, dashed red = toward No. "
                   "Bold = comment tokens. Prompt template tokens are hidden.")
                   
with t_sum:
    st.markdown((RES / "summary.md").read_text(encoding="utf-8"))
