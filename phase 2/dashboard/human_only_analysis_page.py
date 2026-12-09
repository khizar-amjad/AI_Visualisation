from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy.linalg import eigh
from scipy.stats import spearmanr

PHASE2 = Path(__file__).resolve().parents[1]
RESULTS = PHASE2 / "complementary-analysis" / "results"
DATA = PHASE2 / "data" / "full"
INPUTS = PHASE2.parent / "dashboard" / "human-only" / "inputs_with_neutral.csv"
LAYERS = (4, 8, 12, 16, 20, 24, 28)
SIZES = (3, 5, 10, 15, 20)
VERSIONS = ("correct", "buggy")
CONDITIONS = ("none", "accurate", "neutral", "misleading")
COMMENTED = CONDITIONS[1:]
CONDITION_SYMBOLS = dict(zip(CONDITIONS, ("circle", "square", "triangle-up", "diamond")))
LABEL_SYMBOLS = {"correct": "circle", "buggy": "diamond"}
CHART_STYLES = {
    "light": {
        "background": "#ffffff", "text": "#182230", "grid": "#e6eaf0", "axes": "#8995a4",
        "links": "#536378", "outline": "#17212f", "halo": "#ffffff",
        "conditions": {"none": "#606c7a", "accurate": "#145eac", "neutral": "#a74700", "misleading": "#1c7046"},
        "labels": {"correct": "#693da1", "buggy": "#b12853"},
    },
    "dark": {
        "background": "#111722", "text": "#f0f3f8", "grid": "#2a3444", "axes": "#7f8da0",
        "links": "#b1bdcf", "outline": "#f8fafc", "halo": "#111722",
        "conditions": {"none": "#b3bcc9", "accurate": "#83bdff", "neutral": "#ffb46f", "misleading": "#73d9a1"},
        "labels": {"correct": "#c7a7ff", "buggy": "#ff8fb0"},
    },
}
IDENTITY = ["problem_id", "code_version"]
INPUT_KEY = [*IDENTITY, "comment_type"]
FINAL_LAYER = LAYERS[-1]
STATISTICAL_K = 5


def read_table(path, keys, values, *, converters=None):
    frame = pd.read_csv(path, converters=converters)
    columns = [*keys, *values]
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {', '.join(sorted(missing))}.")
    if frame.empty or frame[columns].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError(f"{path.name} has empty data, missing values, or duplicate keys {keys}.")
    return frame


def require_coverage(frame, levels, source):
    expected = pd.MultiIndex.from_product(levels.values(), names=list(levels))
    actual = pd.MultiIndex.from_frame(frame[list(levels)].drop_duplicates())
    if len(actual) != len(expected) or not expected.isin(actual).all():
        raise ValueError(f"{source} has incomplete or unexpected combinations of {', '.join(levels)}.")


@st.cache_data(show_spinner=False)
def load_results(problem_ids):
    cka = pd.read_csv(RESULTS / "cka_results.csv")
    needed = ["layer", "code_version", "condition", "cka"]
    if not set(needed).issubset(cka.columns):
        raise ValueError(f"cka_results.csv must contain {', '.join(needed)}.")
    # The export intentionally has undefined CKA at layer 0.
    cka = cka.loc[cka.layer.ne(0), needed]
    require_coverage(cka, dict(layer=LAYERS, code_version=VERSIONS, condition=COMMENTED), "cka_results.csv")
    if cka.duplicated(needed[:-1]).any() or not cka.cka.between(0, 1).all():
        raise ValueError("cka_results.csv must have one finite CKA value per informative layer, class and condition.")

    specs = {
        "cka_statistical_results": (["code_version", "condition"], ["cka", "ci_low", "ci_high"]),
        "knn_results": (["layer", "condition", *IDENTITY], ["purity"]),
        "knn_robustness": (["layer", "condition", "k", *IDENTITY], ["purity"]),
        "knn_statistical_results": (["condition"], ["mean_shift_pp", "ci_low_pp", "ci_high_pp"]),
        "knn_subgroup_summary": (["layer", "group", "code_version"], ["misleading_shift_pp"]),
        "knn_subgroup_statistics": (["code_version"], ["difference_pp", "ci_low_pp", "ci_high_pp"]),
        "knn_behavior_comparison": (IDENTITY, ["misleading_shift_pp", "margin_shift"]),
    }
    tables = {"cka_results": cka}
    for name, (keys, values) in specs.items():
        # Parse decimal exports to the original binary floats for reproducible margin ranks.
        converters = dict.fromkeys(values, float) if name == "knn_behavior_comparison" else None
        frame = read_table(RESULTS / f"{name}.csv", keys, values, converters=converters)
        if not np.isfinite(frame[values].to_numpy(dtype=float)).all():
            raise ValueError(f"{name}.csv has non-finite result values.")
        tables[name] = frame

    for name in ("knn_results", "knn_robustness"):
        frame = tables[name]
        levels = dict(layer=LAYERS, condition=CONDITIONS, problem_id=problem_ids, code_version=VERSIONS)
        if name == "knn_robustness":
            levels["k"] = SIZES
        require_coverage(frame, levels, f"{name}.csv")
        if not frame.purity.between(0, 1).all():
            raise ValueError(f"{name}.csv contains purity outside [0, 1].")
    require_coverage(tables["cka_statistical_results"], dict(code_version=VERSIONS, condition=COMMENTED),
                     "cka_statistical_results.csv")
    require_coverage(tables["knn_statistical_results"], dict(condition=COMMENTED), "knn_statistical_results.csv")
    require_coverage(tables["knn_subgroup_summary"],
                     dict(layer=LAYERS, group=("Min/Max", "Other mutations"), code_version=VERSIONS),
                     "knn_subgroup_summary.csv")
    require_coverage(tables["knn_subgroup_statistics"], dict(code_version=VERSIONS), "knn_subgroup_statistics.csv")
    require_coverage(tables["knn_behavior_comparison"], dict(problem_id=problem_ids, code_version=VERSIONS),
                     "knn_behavior_comparison.csv")
    for name, estimate, low, high in (
        ("cka_statistical_results", "cka", "ci_low", "ci_high"),
        ("knn_statistical_results", "mean_shift_pp", "ci_low_pp", "ci_high_pp"),
        ("knn_subgroup_statistics", "difference_pp", "ci_low_pp", "ci_high_pp"),
    ):
        frame = tables[name]
        if not ((frame[low] <= frame[estimate]) & (frame[estimate] <= frame[high])).all():
            raise ValueError(f"{name}.csv has confidence bounds that do not bracket the estimate.")
    return tables


@st.cache_resource(show_spinner="Loading saved representations…")
def load_representations():
    index = read_table(DATA / "hidden_index.csv", [*INPUT_KEY, "layer"], ["bug_type"])
    vectors = np.load(DATA / "hidden_vectors.npy", mmap_mode="r", allow_pickle=False)
    scores = read_table(DATA / "scores.csv", INPUT_KEY, ["bug_type", "p_yes_phase2", "margin"])
    if vectors.shape != (len(index), 1536) or not np.isfinite(vectors).all():
        raise ValueError("hidden_vectors.npy must contain one finite 1,536-dimensional vector per hidden_index.csv row.")
    problem_ids = tuple(sorted(index.problem_id.unique()))
    if len(problem_ids) != 178:
        raise ValueError("hidden_index.csv must cover the 178 saved programming problems.")
    levels = dict(problem_id=problem_ids, code_version=VERSIONS, comment_type=CONDITIONS)
    require_coverage(index, {**levels, "layer": (0, *LAYERS)}, "hidden_index.csv")
    require_coverage(scores, levels, "scores.csv")
    if not scores.p_yes_phase2.between(0, 1).all() or not np.isfinite(scores.margin).all():
        raise ValueError("scores.csv has an invalid Phase II P(Yes) or Yes–No margin.")

    # Keep the exported CSV order and explicitly retain each original vector offset.
    metadata = index.assign(vector_row=np.arange(len(index))).merge(
        scores[[*INPUT_KEY, "bug_type", "p_yes_phase2", "margin"]],
        on=[*INPUT_KEY, "bug_type"], how="left", sort=False, validate="many_to_one",
    )
    if (metadata.vector_row.to_numpy() != np.arange(len(index))).any() or metadata.margin.isna().any():
        raise ValueError("hidden_index.csv and scores.csv disagree on input identity, mutation type, or vector order.")
    return metadata, vectors, problem_ids


@st.cache_data(show_spinner="Fitting shared PCA and ranking high-dimensional neighbors…", max_entries=len(LAYERS))
def analyze_layer(layer):
    metadata, vectors, _ = load_representations()
    points = metadata.loc[metadata.layer.eq(layer)].reset_index(drop=True)
    # Match the notebook's float32 load followed by float64 arithmetic.
    raw = vectors[points.vector_row.to_numpy()].astype(np.float32).astype(np.float64)
    pooled = raw - raw.mean(axis=0)
    gram = pooled @ pooled.T
    eigenvalues, eigenvectors = eigh(gram, subset_by_index=[len(gram) - 2, len(gram) - 1])
    coordinates = eigenvectors[:, ::-1] * np.sqrt(eigenvalues[::-1].clip(min=0))
    points[["PC1", "PC2"]] = coordinates
    explained = eigenvalues[::-1] / np.trace(gram)

    rankings = {}
    for condition in CONDITIONS:
        condition_rows = np.flatnonzero(points.comment_type.to_numpy() == condition)
        centered = raw[condition_rows] - raw[condition_rows].mean(axis=0)
        norms = np.linalg.norm(centered, axis=1, keepdims=True)
        unit = np.divide(centered, norms, out=np.zeros_like(centered), where=norms > 0)
        similarity = unit @ unit.T
        problems = points.loc[condition_rows, "problem_id"].to_numpy()
        similarity[problems[:, None] == problems[None, :]] = -np.inf
        nearest = np.argsort(-similarity, axis=1)[:, :max(SIZES)]
        rankings[condition] = (condition_rows, condition_rows[nearest], np.take_along_axis(similarity, nearest, axis=1))
    return points, explained, rankings


def selected_neighborhood(points, ranking, problem, version, k):
    condition_rows, nearest_rows, similarities = ranking
    candidates = points.loc[condition_rows]
    query_position = np.flatnonzero(candidates.problem_id.eq(problem) & candidates.code_version.eq(version)).item()
    query = candidates.iloc[query_position]
    neighbors = points.loc[nearest_rows[query_position, :k]].copy()
    neighbors["Cosine similarity"] = similarities[query_position, :k]
    return query, neighbors, neighbors.code_version.eq(version).mean()


def chart_style():
    return CHART_STYLES.get(st.context.theme.type, CHART_STYLES["light"])


def chart(fig, title, *, height=325, legend=True, panels=False):
    style = chart_style()
    fig.update_layout(
        template="none", height=height, showlegend=legend,
        title=dict(text=title, x=0, xref="paper", font=dict(size=17)),
        font=dict(family="Arial, sans-serif", size=13, color=style["text"]),
        paper_bgcolor=style["background"], plot_bgcolor=style["background"],
        hoverlabel=dict(bgcolor=style["background"], bordercolor=style["axes"], font_color=style["text"]),
        margin=dict(l=57, r=34, t=62 if panels else 48, b=82 if legend else 52),
        legend=dict(orientation="h", yref="container", y=0.01, yanchor="bottom", x=0, font_size=13),
        modebar=dict(orientation="v"),
    )
    fig.update_xaxes(gridcolor=style["grid"], linecolor=style["axes"], showline=True, zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor=style["grid"], linecolor=style["axes"], showline=True, zeroline=False, automargin=True)
    st.plotly_chart(fig, width="stretch", theme=None)


def interval(estimate, low, high):
    return dict(type="data", symmetric=False, array=high - estimate, arrayminus=estimate - low, width=5, thickness=2)


def layer_axes(fig):
    fig.update_xaxes(title_text="Transformer layer", tickvals=LAYERS)


def cka_section(layerwise, final):
    st.header("Global representation structure")
    colors = chart_style()["conditions"]
    fig = make_subplots(rows=1, cols=2, shared_xaxes="all", shared_yaxes=True, horizontal_spacing=0.09,
                        subplot_titles=[f"{v.title()} code" for v in VERSIONS])
    for col, version in enumerate(VERSIONS, 1):
        for condition in COMMENTED:
            data = layerwise.query("code_version == @version and condition == @condition").sort_values("layer")
            fig.add_scatter(x=data.layer, y=data.cka, mode="lines+markers", name=condition.title(),
                            line=dict(color=colors[condition], width=2.5),
                            marker=dict(symbol=CONDITION_SYMBOLS[condition], size=8),
                            legendgroup=condition, showlegend=col == 1, row=1, col=col)
    fig.add_hline(y=1, line_color=colors["none"], line_dash="dot")
    layer_axes(fig)
    fig.update_yaxes(range=[0, 1.03])
    fig.update_yaxes(title_text="Linear CKA vs. no comment", row=1, col=1)
    chart(fig, "Similarity to the no-comment baseline by layer", panels=True)
    st.caption("The gray line marks baseline self-similarity. Layer 0 is excluded because its representations have zero variance.")

    fig = go.Figure()
    for condition in COMMENTED:
        data = final.loc[final.condition.eq(condition)].set_index("code_version").loc[list(VERSIONS)]
        fig.add_scatter(x=[v.title() for v in VERSIONS], y=data.cka, mode="markers",
                        marker=dict(color=colors[condition], size=11, symbol=CONDITION_SYMBOLS[condition]),
                        name=condition.title(),
                        error_y=interval(data.cka, data.ci_low, data.ci_high),
                        customdata=data[["ci_low", "ci_high"]],
                        hovertemplate="%{x} code<br>CKA: %{y:.3f}<br>95% CI [%{customdata[0]:.3f}, %{customdata[1]:.3f}]"
                                      "<extra>%{fullData.name}</extra>")
    fig.add_hline(y=1, line_color=colors["none"], line_dash="dot")
    fig.update_layout(scattermode="group")
    fig.update_yaxes(title_text="Linear CKA vs. no comment", range=[0, 1.04])
    chart(fig, "Layer 28 similarity with 95% bootstrap intervals")
    st.caption("At layer 28, neutral comments produce the greatest global disruption in both classes. Misleading comments "
               "substantially alter correct-code geometry, while buggy-code geometry remains comparatively stable. "
               "Accurate comments retain high similarity in both classes.")


def purity_lines(data, x, order, title):
    colors = chart_style()["conditions"]
    fig = go.Figure()
    for condition in CONDITIONS:
        subset = data.loc[data.condition.eq(condition)].sort_values(x)
        fig.add_scatter(x=subset[x], y=100 * subset.purity, mode="lines+markers", name=condition.title(),
                        line=dict(color=colors[condition], width=2.5),
                        marker=dict(size=8, symbol=CONDITION_SYMBOLS[condition]),
                        hovertemplate="%{y:.2f}%<extra>%{fullData.name}</extra>")
    fig.add_hline(y=50, line_color=colors["none"], line_dash="dot",
                  annotation_text="50% chance reference", annotation_position="bottom right")
    fig.update_xaxes(title_text="Transformer layer" if x == "layer" else "Neighbors (K)", tickvals=order)
    fig.update_yaxes(title_text="Mean neighborhood purity (%)")
    chart(fig, title)


def forest(data, categories, estimate, title, axis_title, colors, symbols):
    fig = go.Figure()
    for category in colors:
        row = data.loc[data[categories].eq(category)]
        fig.add_scatter(x=row[estimate], y=[category.title()], mode="markers", name=category.title(),
                        marker=dict(color=colors[category], size=12, symbol=symbols[category]),
                        error_x=interval(row[estimate], row.ci_low_pp, row.ci_high_pp),
                        customdata=row[["ci_low_pp", "ci_high_pp"]],
                        hovertemplate="%{y}<br>%{x:+.2f} pp<br>95% CI [%{customdata[0]:+.2f}, %{customdata[1]:+.2f}]<extra></extra>")
    fig.add_vline(x=0, line_color=chart_style()["conditions"]["none"], line_dash="dot")
    fig.update_yaxes(categoryorder="array", categoryarray=[c.title() for c in reversed(colors)])
    fig.update_xaxes(title_text=axis_title, zeroline=False)
    chart(fig, title, height=243, legend=False)


def knn_section(tables):
    st.header("Local correctness separation")
    k = st.selectbox("Neighbors in aggregate view (K)", SIZES, index=SIZES.index(STATISTICAL_K),
                     help="Applies to the layer-wise chart and heatmap. The effect estimates use the notebook’s fixed K=5.")
    rows = tables["knn_results"] if k == STATISTICAL_K else tables["knn_robustness"].query("k == @k")
    means = rows.groupby(["layer", "condition"], as_index=False).purity.mean()
    purity_lines(means, "layer", LAYERS, f"Neighborhood purity by layer (K={k})")
    with st.expander("Neighborhood purity heatmap"):
        across_k = tables["knn_robustness"].groupby(["layer", "condition", "k"]).purity.mean()
        fixed_k = tables["knn_results"].groupby(["layer", "condition"]).purity.mean()
        deviation = max((across_k * 100 - 50).abs().max(), (fixed_k * 100 - 50).abs().max())
        radius = max(15, int(np.ceil(deviation)))
        heat = 100 * means.pivot(index="condition", columns="layer", values="purity").loc[list(CONDITIONS)]
        fig = go.Figure(go.Heatmap(
            x=list(heat.columns), y=[c.title() for c in heat.index], z=heat.to_numpy(),
            zmin=50 - radius, zmax=50 + radius, zmid=50, xgap=2, ygap=2,
            colorscale=["#dc9e93", "#edc2b9", "#f7f5ef", "#afcde5", "#6ba7d2"],
            colorbar=dict(title="Purity (%)", thickness=13, tickvals=[50 - radius, 40, 50, 60, 50 + radius]),
            texttemplate="%{z:.1f}%", textfont=dict(color="#152131", size=13),
            hovertemplate="%{y}, layer %{x}<br>%{z:.2f}%<extra></extra>",
        ))
        layer_axes(fig)
        fig.update_xaxes(showgrid=False)
        fig.update_yaxes(autorange="reversed", showgrid=False)
        chart(fig, f"Neighborhood purity across layers and conditions (K={k})", height=267, legend=False)
        st.caption(f"The fixed {50 - radius}–{50 + radius}% scale is centered on the 50% chance reference and applies to all K values.")
    colors = chart_style()["conditions"]
    forest(tables["knn_statistical_results"], "condition", "mean_shift_pp",
           "Layer 28 purity shifts with 95% confidence intervals (K=5)",
           "Mean purity change vs. no comment (percentage points)", {c: colors[c] for c in COMMENTED}, CONDITION_SYMBOLS)
    shifts = tables["knn_statistical_results"].set_index("condition").mean_shift_pp
    st.caption(f"At layer 28 with K=5, accurate comments increase mean purity by {shifts['accurate']:.2f} percentage points "
               f"and misleading comments decrease it by {abs(shifts['misleading']):.2f}. The tests detect no purity effect "
               "for neutral comments. The paired estimates pool both correctness classes. Confidence intervals and tests "
               "are approximate because neighborhoods share observations.")


POINT_HOVER = (
    "Problem %{customdata[0]}<br>Mutation: %{customdata[1]}<br>Label: %{customdata[2]}"
    "<br>Phase II P(Yes): %{customdata[3]:.1%}<br>Yes–No margin: %{customdata[4]:+.3f}"
)


def explorer_projection(points, selections, explained, layer, k):
    style = chart_style()
    colors = style["labels"]
    fig = make_subplots(rows=1, cols=2, shared_xaxes="all", shared_yaxes=True, horizontal_spacing=0.08,
                        subplot_titles=[title for title, _, _, _ in selections])
    for col, (_, query, neighbors, _) in enumerate(selections, 1):
        condition = query.comment_type
        background = points.loc[points.comment_type.eq(condition)].drop(index=[query.name, *neighbors.index])
        for version in VERSIONS:
            data = background.loc[background.code_version.eq(version)]
            fig.add_scatter(
                x=data.PC1, y=data.PC2, mode="markers", name=version.title(),
                marker=dict(color=colors[version], size=5, opacity=0.33, symbol=LABEL_SYMBOLS[version]),
                customdata=data[["problem_id", "bug_type", "code_version", "p_yes_phase2", "margin"]],
                hovertemplate=POINT_HOVER + "<extra></extra>",
                legendgroup=version, showlegend=col == 1, row=1, col=col,
            )
        neighbor_count = len(neighbors)
        fig.add_scatter(
            x=np.column_stack([np.full(neighbor_count, query.PC1), neighbors.PC1, np.full(neighbor_count, np.nan)]).ravel(),
            y=np.column_stack([np.full(neighbor_count, query.PC2), neighbors.PC2, np.full(neighbor_count, np.nan)]).ravel(),
            mode="lines", line=dict(color=style["links"], width=1.6), opacity=0.7,
            hoverinfo="skip", showlegend=False, row=1, col=col,
        )
        fig.add_scatter(
            x=neighbors.PC1, y=neighbors.PC2, mode="markers", name="Nearest neighbors",
            marker=dict(size=12, color=neighbors.code_version.map(colors),
                        symbol=neighbors.code_version.map(LABEL_SYMBOLS),
                        line=dict(color=style["halo"], width=1.1)),
            customdata=neighbors[["problem_id", "bug_type", "code_version", "p_yes_phase2", "margin", "Cosine similarity"]],
            hovertemplate=POINT_HOVER + "<br>Cosine similarity: %{customdata[5]:.4f}<extra>Neighbor</extra>",
            legendgroup="neighbors", showlegend=col == 1, row=1, col=col,
        )
        fig.add_scatter(
            x=[query.PC1], y=[query.PC2], mode="markers", name="Selected implementation",
            marker=dict(symbol="star", size=24, color=style["background"],
                        line=dict(color=style["outline"], width=2.6)),
            customdata=[query[["problem_id", "bug_type", "code_version", "p_yes_phase2", "margin"]].tolist()],
            hovertemplate=POINT_HOVER + "<extra>Selected</extra>",
            legendgroup="selected", showlegend=col == 1, row=1, col=col,
        )
    for axis, variance in zip(("PC1", "PC2"), explained):
        low, high = points[axis].agg(["min", "max"])
        padding = 0.06 * (high - low)
        axis_title = f"{axis} ({variance:.1%} of pooled variance)"
        axis_range = [low - padding, high + padding]
        if axis == "PC1":
            fig.update_xaxes(title_text=axis_title, range=axis_range)
        else:
            fig.update_yaxes(range=axis_range)
            fig.update_yaxes(title_text=axis_title, row=1, col=1)
    chart(fig, f"Layer {layer} shared PCA · {k} neighbors", height=435, panels=True)


@st.cache_data(show_spinner=False)
def load_code_inputs(path):
    return read_table(path, INPUT_KEY, ["specification", "code"]).set_index(INPUT_KEY)


def code_inspection(selections):
    with st.expander("Inspect code and specifications"):
        if not INPUTS.is_file():
            st.info("Code inspection needs the saved Phase I dashboard/human-only/inputs_with_neutral.csv export.")
            return
        try:
            inputs = load_code_inputs(INPUTS)
        except (OSError, ValueError) as error:
            st.warning(f"Could not load the saved Phase I code inputs. {error}")
            return
        titles = [title for title, _, _, _ in selections]
        first, second = st.columns(2)
        side = first.selectbox("Compared input", titles, key="inspection_side")
        _, query, neighbors, _ = selections[titles.index(side)]
        candidates = pd.concat([query.to_frame().T, neighbors], ignore_index=True)
        options = [f"{'Selected' if i == 0 else f'Neighbor {i}'} · Problem {row.problem_id} · {row.code_version.title()}"
                   for i, row in enumerate(candidates.itertuples())]
        choice = second.selectbox("Implementation to inspect", options, key="inspection_implementation")
        row = candidates.iloc[options.index(choice)]
        key = tuple(row[INPUT_KEY])
        if key not in inputs.index:
            st.info("No matching Phase I input was found for this problem, implementation and comment condition.")
            return
        saved = inputs.loc[key]
        st.markdown("**Specification**")
        st.text(saved.specification)
        st.markdown("**Code as supplied to Phase II**")
        st.code(saved.code, language="python")


def explorer(problem_ids):
    st.header("Nearest-neighbor explorer")
    st.write("Compare the same implementation with and without comments, then inspect which examples share its neighborhood.")
    controls = st.columns([1.05, 1.55, 0.95, 1.1, 1.1])
    layer = controls[0].selectbox("Transformer layer", LAYERS, index=len(LAYERS) - 1)
    condition = controls[1].selectbox("Comment condition", CONDITIONS, index=3, format_func=str.title)
    problem = controls[2].selectbox("Problem ID", problem_ids)
    version = controls[3].selectbox("Implementation", VERSIONS, format_func=str.title)
    k = controls[4].selectbox("Neighbors in explorer (K)", SIZES, index=1)

    points, explained, rankings = analyze_layer(layer)
    selections = [
        ("Baseline · No comment", *selected_neighborhood(points, rankings["none"], problem, version, k)),
        (f"Selected · {condition.title()}", *selected_neighborhood(points, rankings[condition], problem, version, k)),
    ]
    _, before, before_neighbors, before_purity = selections[0]
    _, after, after_neighbors, after_purity = selections[1]
    before_ids = set(before_neighbors[IDENTITY].itertuples(index=False, name=None))
    after_ids = set(after_neighbors[IDENTITY].itertuples(index=False, name=None))
    retained = before_ids & after_ids
    overlap = len(retained)
    jaccard = overlap / len(before_ids | after_ids)
    left, middle, right = st.columns(3)
    left.metric("Neighborhood purity", f"{before_purity:.0%} → {after_purity:.0%}",
                f"{100 * (after_purity - before_purity):+.1f} pp", delta_color="off")
    middle.metric("Yes–No margin change (logits)", f"{after.margin - before.margin:+.3f}")
    middle.caption(f"{before.margin:+.3f} → {after.margin:+.3f}")
    right.metric("Shared neighbors", f"{overlap} / {k}")
    right.caption(f"Jaccard overlap {jaccard:.2f}")
    st.caption("Overlap matches neighbors by problem ID and implementation label. The margin comes from the saved final model output.")

    explorer_projection(points, selections, explained, layer, k)
    st.caption("Outlined star = selected implementation. Large connected marks = actual neighbors. "
               "Small faded marks = other implementations. Circles = correct code. Diamonds = buggy code.")
    st.caption(
        "PCA uses one pooled mean and one fit across all four conditions for this layer. Both panels share coordinate ranges. "
        "The projection is descriptive and can distort distances. Lines and purity use cosine neighbors in the original "
        "1,536 dimensions after centering within each condition and excluding both implementations of the selected problem."
    )
    columns = st.columns(2)
    for column, (title, _, neighbors, _), changed in zip(columns, selections, ("Lost", "Gained")):
        column.markdown(f"**{title}**")
        table = neighbors[["problem_id", "bug_type", "code_version", "Cosine similarity"]].rename(
            columns={"problem_id": "Problem", "bug_type": "Mutation", "code_version": "Label"}
        )
        table.insert(0, "Change", ["Retained" if key in retained else changed
                                  for key in neighbors[IDENTITY].itertuples(index=False, name=None)])
        table.insert(0, "Rank", np.arange(1, k + 1))
        column.dataframe(table, hide_index=True, width="stretch",
                         column_config={"Cosine similarity": st.column_config.NumberColumn(format="%.4f")})
    code_inspection(selections)


def comparison(cka, knn):
    st.header("Comparing the two explanations")
    colors = chart_style()["conditions"]
    cka = cka.loc[cka.code_version.eq("correct")].set_index("condition")
    knn = knn.set_index("condition")
    fig = go.Figure()
    for condition in COMMENTED:
        c, n = cka.loc[[condition]], knn.loc[[condition]]
        fig.add_scatter(
            x=1 - c.cka, y=n.mean_shift_pp, mode="markers+text", name=condition.title(),
            marker=dict(size=12, color=colors[condition], symbol=CONDITION_SYMBOLS[condition]),
            text=[condition.title()], textposition="top center", textfont=dict(color=colors[condition]),
            error_x=interval(1 - c.cka, 1 - c.ci_high, 1 - c.ci_low),
            error_y=interval(n.mean_shift_pp, n.ci_low_pp, n.ci_high_pp),
            hovertemplate="%{text}<br>1 − CKA: %{x:.3f}<br>Purity change: %{y:+.2f} pp<extra></extra>",
        )
    fig.add_hline(y=0, line_color=colors["none"], line_dash="dot")
    fig.update_xaxes(title_text="Representational change in correct code (1 − CKA)", range=[0, 0.61])
    fig.update_yaxes(title_text="Purity change across both classes (percentage points)", range=[-9, 7])
    chart(fig, "Layer 28 global change and local purity shifts (K=5, 95% intervals)", legend=False)
    st.caption("Neutral comments strongly disrupt global geometry, and their local purity interval spans zero. "
               "Each point compares CKA for correct code with KNN purity pooled across both classes. "
               "The three condition-level points support a descriptive comparison. Correlation and causality remain untested here.")


def supplementary(tables):
    st.header("Further investigations")
    style = chart_style()
    baseline = style["conditions"]["none"]
    with st.expander("KNN robustness across neighborhood sizes"):
        data = tables["knn_robustness"].query("layer == @FINAL_LAYER")
        means = data.groupby(["k", "condition"], as_index=False).purity.mean()
        purity_lines(means, "k", SIZES, "Layer 28 neighborhood purity across K")
    with st.expander("Min/Max subgroup analysis"):
        data = tables["knn_subgroup_summary"]
        fig = make_subplots(rows=1, cols=2, shared_xaxes="all", shared_yaxes=True, horizontal_spacing=0.09,
                            subplot_titles=[f"{v.title()} code" for v in VERSIONS])
        for col, version in enumerate(VERSIONS, 1):
            for group, color, symbol in (("Min/Max", style["labels"]["correct"], "square"),
                                         ("Other mutations", baseline, "circle")):
                rows = data.query("code_version == @version and group == @group").sort_values("layer")
                fig.add_scatter(x=rows.layer, y=rows.misleading_shift_pp, mode="lines+markers", name=group,
                                line=dict(color=color, width=2.5), marker=dict(symbol=symbol, size=8),
                                legendgroup=group, showlegend=col == 1, row=1, col=col)
        fig.add_hline(y=0, line_color=baseline, line_dash="dot")
        layer_axes(fig)
        fig.update_yaxes(title_text="Mean purity shift (pp)", row=1, col=1)
        chart(fig, "Misleading vs. no comment by mutation subgroup (K=5)", panels=True)
        st.caption("The Min/Max subgroup contains 20 problems and the other-mutations subgroup contains 158.")
    with st.expander("Subgroup uncertainty estimates"):
        forest(tables["knn_subgroup_statistics"], "code_version", "difference_pp",
               "Layer 28 subgroup differences (K=5, 95% bootstrap intervals)",
               "Min/Max minus other mutations (percentage points)", style["labels"], LABEL_SYMBOLS)
        st.caption("Both confidence intervals include zero. The observed subgroup differences remain uncertain.")
    with st.expander("Neighborhood purity shifts and Yes–No margin shifts"):
        behavior_section(tables["knn_behavior_comparison"], style)


def behavior_section(data, style):
    baseline = style["conditions"]["none"]
    step = 100 // STATISTICAL_K  # Each neighbor changes purity by exactly 20 percentage points at K=5.
    panels = []
    for version in VERSIONS:
        rows = data.loc[data.code_version.eq(version)]
        shifts = np.rint(rows.misleading_shift_pp / step).astype(int) * step
        result = spearmanr(shifts, rows.margin_shift)
        panels.append((version, rows, shifts, result))
    fig = make_subplots(
        rows=1, cols=2, shared_xaxes="all", shared_yaxes=True, horizontal_spacing=0.10,
        subplot_titles=[f"{v.title()} code · Spearman ρ = {r.statistic:+.4f}" for v, _, _, r in panels],
    )
    for col, (version, rows, shifts, _) in enumerate(panels, 1):
        fig.add_scatter(x=shifts, y=rows.margin_shift, mode="markers",
                        marker=dict(color=style["labels"][version], symbol=LABEL_SYMBOLS[version], size=7, opacity=0.67),
                        customdata=rows.problem_id,
                        hovertemplate="Problem %{customdata}<br>Purity shift: %{x:+.0f} pp"
                                      "<br>Margin shift: %{y:+.3f}<extra></extra>", row=1, col=col)
    fig.add_hline(y=0, line_color=baseline, line_dash="dot")
    fig.add_vline(x=0, line_color=baseline, line_dash="dot")
    fig.update_xaxes(title_text="Purity change (pp)", dtick=step)
    fig.update_yaxes(title_text="Yes–No logit margin change", row=1, col=1)
    chart(fig, "Layer 28 changes under misleading comments (K=5)", legend=False, panels=True)
    results = " and ".join(f"{version.title()} code ρ = {result.statistic:+.4f} (p = {result.pvalue:.6g})"
                           for version, _, _, result in panels)
    st.caption(f"The corrected rank correlations are weak and exploratory, with 178 pairs per class. "
               f"{results}. The p-values are nominal because neighborhoods share observations.")
    st.caption("The notebook’s floating-point subtraction split equal purity shifts by tiny amounts. The dashboard’s "
               "previous CSV parser also changed some of those ranks and two buggy-code margin ranks. Reading the same "
               "rows with round-trip precision reproduces the notebook’s uncorrected ρ values (+0.2091 and −0.1632). "
               "This chart and its statistics restore exact 20-point purity steps and preserve the exported margin values.")


def render():
    st.set_page_config(page_title="Human only Analysis:CKA & KNN", layout="wide")
    st.title("Human only Analysis:CKA & KNN")
    st.write("Do comments change Qwen’s global representation structure and how locally it separates correct from buggy code?")
    try:
        _, _, problem_ids = load_representations()
        tables = load_results(problem_ids)
    except (OSError, ValueError, TypeError) as error:
        st.error(f"Could not load the Phase II research exports. {error}")
        st.info("Check the original exports in phase 2/data/full and phase 2/human-only-analysis/results, then reload the page.")
        return

    for column, (label, value) in zip(st.columns(5), (
        ("Programming problems", len(problem_ids)), ("Model inputs", len(problem_ids) * len(VERSIONS) * len(CONDITIONS)),
        ("Comment conditions", len(CONDITIONS)), ("Final-token dimensions", 1536), ("Informative layers", len(LAYERS)),
    )):
        column.metric(label, f"{value:,}")
    st.markdown(
        "**Centered kernel alignment (CKA)** compares the geometry of the same inputs across comment conditions. "
        "A value near 1 indicates similar global structure. **K-nearest neighbors (KNN)** measures local label consistency "
        "as the fraction of cosine neighbors with the same correctness label as the query."
    )
    st.caption("CKA evaluates representation similarity. KNN evaluates neighborhood label consistency. "
               "Qwen’s classification accuracy is a separate outcome.")
    cka_section(tables["cka_results"], tables["cka_statistical_results"])
    knn_section(tables)
    explorer(problem_ids)
    comparison(tables["cka_statistical_results"], tables["knn_statistical_results"])
    supplementary(tables)
    st.header("Limitations and attribution")
    st.markdown(
        "- Neutral inputs include truncation, which limits their use as a semantic control.\n"
        "- Phase I and Phase II score discrepancies remain unresolved. The explorer uses the saved Phase II scores.\n"
        "- The human analysis reuses the project’s extracted representations. It provides no independent inference reproduction.\n"
    )


if __name__ == "__main__":
    render()
