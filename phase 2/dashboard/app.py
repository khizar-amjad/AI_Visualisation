from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

pio.templates.default = "plotly_white"

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
PHASE1_DASHBOARD = REPOSITORY_ROOT / "dashboard"
PHASE1_PAGES = PHASE1_DASHBOARD / "pages"


def render_phase1_overview():
    st.set_page_config(
        page_title="Does AI Trust Code or Comments?",
        layout="wide",
    )

    @st.cache_data
    def load_phase1_data():
        results = pd.read_csv(PHASE1_DASHBOARD / "controlled_results.csv")
        shifts = pd.read_csv(PHASE1_DASHBOARD / "confidence_shifts.csv")
        return results, shifts

    results, shifts = load_phase1_data()

    st.title("Does AI Trust Code or Comments?")
    st.caption(
        "Investigating Qwen2.5-Coder-1.5B-Instruct "
        "using the MBPP Python benchmark"
    )
    
    st.header("Research Question")
    st.write(
        "Does misleading code documentation affect AI judgments "
        "about Python program correctness?"
    )
    
    st.header("Methodology")
    st.markdown(
        "- **Baseline:** 257 MBPP Python problems.\n"
        "- **Controlled experiment:** 178 problems, each with a correct "
        "reference implementation and a mutated implementation detected "
        "by the supplied MBPP tests.\n"
        "- **Comment conditions:** no comment, accurate localized comment, "
        "misleading localized comment.\n"
        "- **Measure:** normalized P(Yes) for the model's correctness judgment."
    )
    
    st.header("Dataset Summary")
    
    a, b, c, d = st.columns(4)
    a.metric("Evaluations", f"{len(results):,}")
    b.metric("Problems", results["problem_id"].nunique())
    c.metric("Mutation types", results["bug_type"].nunique())
    d.metric("Code versions", results["code_version"].nunique())
    
    st.header("Key Findings")
    
    mean_shift = shifts.groupby("code_version")["misleading_shift"].mean()
    
    e, f = st.columns(2)
    e.metric(
        "Mean misleading shift, correct code",
        f"{mean_shift['correct'] * 100:+.2f} pp"
    )
    f.metric(
        "Mean misleading shift, buggy code",
        f"{mean_shift['buggy'] * 100:+.2f} pp"
    )
    
    st.markdown(
        "- Qwen strongly favors Yes predictions.\n"
        "- Misleading comments reduce confidence on correct code.\n"
        "- Min/Max operations show particularly large decreases, "
        "and the effect persists under a second wording.\n"
        "- Two buggy implementations flip from No to Yes when misleading "
        "comments are introduced (Problems 62 and 89)."
    )
    
    st.info(
        "Open **Interactive Analysis** in the sidebar to explore "
        "confidence shifts, heatmaps, and prediction flips."
    )


def render_phase2_analysis():
    st.set_page_config(
        page_title="Phase II | What Did Qwen Learn?",
        page_icon="🧠",
        layout="wide",
    )
    BASE = Path(__file__).resolve().parents[1]
    DATA = BASE / "data"
    KEYS = ["problem_id", "code_version", "comment_type"]
    CONDITIONS = ["none", "accurate", "misleading"]
    VERSIONS = ["correct", "buggy"]
    REGIONS = ["specification", "code", "comment", "question", "prompt_template"]
    VERSION_COLORS = {"correct": "#2563eb", "buggy": "#dc4b4b"}
    CONDITION_COLORS = {
        "none": "#64748b",
        "accurate": "#159a83",
        "misleading": "#d58a18",
    }
    REGION_COLORS = {
        "specification": "#536d9b",
        "code": "#4c9f70",
        "comment": "#e68a2e",
        "question": "#8f6bb3",
        "prompt_template": "#9aa5b1",
    }
    
    
    @st.cache_data(show_spinner=False)
    def load_data():
        hidden = pd.read_csv(DATA / "phase2_hidden_states.csv")
        vectors = np.load(DATA / "phase2_hidden_vectors.npy", allow_pickle=False)
        saliency = pd.read_csv(DATA / "phase2_token_saliency.csv")
        scores = pd.read_csv(DATA / "phase2_pilot_score_check.csv")
    
        for frame in (hidden, saliency, scores):
            frame["problem_id"] = pd.to_numeric(frame["problem_id"], errors="raise").astype(int)
        hidden["layer"] = pd.to_numeric(hidden["layer"], errors="raise").astype(int)
        hidden["hidden_vector_id"] = pd.to_numeric(
            hidden["hidden_vector_id"], errors="raise"
        ).astype(int)
        for column in ("p_yes_phase1", "p_yes_phase2", "absolute_score_difference"):
            scores[column] = pd.to_numeric(scores[column], errors="raise")
        saliency["gradient_x_input_saliency"] = pd.to_numeric(
            saliency["gradient_x_input_saliency"], errors="raise"
        )
    
        if vectors.ndim != 2 or vectors.shape[0] != len(hidden):
            raise ValueError(
                f"Hidden-vector shape {vectors.shape} does not match "
                f"{len(hidden)} metadata rows."
            )
        if not np.isfinite(vectors).all():
            raise ValueError("Hidden-vector file contains non-finite values.")
        if hidden["hidden_vector_id"].duplicated().any():
            raise ValueError("Hidden-state metadata contains duplicate vector IDs.")
        if set(hidden["hidden_vector_id"]) != set(range(len(hidden))):
            raise ValueError("Hidden-vector IDs do not cover the vector file.")
        if hidden.duplicated(KEYS + ["layer"]).any():
            raise ValueError("Hidden-state metadata contains duplicate sample/layer rows.")
        if scores.duplicated(KEYS).any() or saliency.empty:
            raise ValueError("Score rows are duplicated or saliency data is empty.")
    
        score_keys = set(map(tuple, scores[KEYS].itertuples(index=False, name=None)))
        hidden_keys = set(
            map(tuple, hidden[KEYS].drop_duplicates().itertuples(index=False, name=None))
        )
        saliency_keys = set(
            map(tuple, saliency[KEYS].drop_duplicates().itertuples(index=False, name=None))
        )
        if score_keys != hidden_keys or score_keys != saliency_keys:
            raise ValueError("Score, hidden-state, and saliency sample keys do not match.")
    
        return hidden, vectors, saliency, scores
    
    
    try:
        hidden, vectors, saliency, scores = load_data()
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Could not load or validate Phase II data from `{DATA}`: {exc}")
        st.stop()
    
    sample_meta = hidden[KEYS + ["bug_type"]].drop_duplicates()
    problems = sorted(sample_meta["problem_id"].unique())
    layers = sorted(hidden["layer"].unique())
    
    vector_by_key = {
        (int(row.problem_id), row.code_version, row.comment_type, int(row.layer)):
            vectors[int(row.hidden_vector_id)]
        for row in hidden.itertuples(index=False)
    }
    
    
    def cosine_distance(first, second):
        denominator = np.linalg.norm(first) * np.linalg.norm(second)
        if denominator == 0:
            return np.nan
        return float(1 - np.dot(first, second) / denominator)
    
    
    def selected_samples(problem_ids, versions, conditions):
        return sample_meta[
            sample_meta["problem_id"].isin(problem_ids)
            & sample_meta["code_version"].isin(versions)
            & sample_meta["comment_type"].isin(conditions)
        ].copy()
    
    
    st.title("Phase II: What Did Qwen Learn?")
    st.caption(
        "Qwen2.5-Coder-1.5B-Instruct | MBPP Python correctness judgments | "
        "Hidden representations and token-gradient attribution"
    )
    
    st.warning(
        "This dashboard currently contains the pilot for Problems 62 and 89 only "
        "(12 inputs). The views are exploratory case studies, not evidence about all "
        "178 problems. Gradient x input is an unsigned attribution heuristic, not "
        "attention or causal proof."
    )
    
    st.sidebar.header("Analysis filters")
    selected_problem_ids = st.sidebar.multiselect(
        "Problems",
        problems,
        default=problems,
        format_func=lambda value: f"Problem {value}",
    )
    selected_versions = st.sidebar.multiselect(
        "Code versions",
        VERSIONS,
        default=VERSIONS,
    )
    selected_conditions = st.sidebar.multiselect(
        "Comment conditions",
        CONDITIONS,
        default=CONDITIONS,
    )
    
    if not selected_problem_ids or not selected_versions or not selected_conditions:
        st.info("Select at least one problem, code version, and comment condition.")
        st.stop()
    
    filtered_scores = scores[
        scores["problem_id"].isin(selected_problem_ids)
        & scores["code_version"].isin(selected_versions)
        & scores["comment_type"].isin(selected_conditions)
    ].copy()
    filtered_hidden = hidden[
        hidden["problem_id"].isin(selected_problem_ids)
        & hidden["code_version"].isin(selected_versions)
        & hidden["comment_type"].isin(selected_conditions)
    ].copy()
    filtered_saliency = saliency[
        saliency["problem_id"].isin(selected_problem_ids)
        & saliency["code_version"].isin(selected_versions)
        & saliency["comment_type"].isin(selected_conditions)
    ].copy()
    
    metric_columns = st.columns(4)
    metric_columns[0].metric("Pilot inputs", f"{len(filtered_scores):,}")
    metric_columns[1].metric("Problems", str(len(selected_problem_ids)))
    metric_columns[2].metric("Hidden-state layers", str(len(layers)))
    metric_columns[3].metric("Vector width", f"{vectors.shape[1]:,}")
    
    with st.expander("Method and limitations"):
        st.markdown(
            "- Hidden vectors are the final prompt-token states, saved for every layer.\n"
            "- Hidden-state index 0 is the embedding output; indices 1–28 are "
            "transformer-block outputs. Representation distances use cosine distance. "
            "PCA is descriptive and fitted within one selected problem/layer.\n"
            "- Token attribution is absolute gradient x input. It has no sign and is "
            "not equivalent to attention.\n"
            "- There are only two problems in these files; do not generalize cluster, "
            "PCA, or attribution patterns to the full benchmark.\n"
            "- Training checkpoints and counterfactual rescoring are not included."
        )
    
    st.header("1. Phase I / Phase II confidence check")
    st.caption(
        "The Phase II forward pass used for internal analysis should reproduce "
        "Phase I normalized P(Yes) closely. Each point is one problem/version/"
        "comment combination; points near the dashed diagonal agree across runs, "
        "while larger offsets indicate a score mismatch that should be investigated "
        "before interpreting internal representations."
    )
    score_plot = filtered_scores.assign(
        sample=(
            "P" + filtered_scores["problem_id"].astype(str)
            + " | " + filtered_scores["code_version"]
            + " | " + filtered_scores["comment_type"]
        )
    )
    score_fig = px.scatter(
        score_plot,
        x="p_yes_phase1",
        y="p_yes_phase2",
        color="code_version",
        symbol="comment_type",
        hover_name="sample",
        hover_data={
            "bug_type": True,
            "absolute_score_difference": ":.5f",
        },
        category_orders={
            "code_version": VERSIONS,
            "comment_type": CONDITIONS,
        },
        color_discrete_map=VERSION_COLORS,
        labels={
            "p_yes_phase1": "Phase I P(Yes)",
            "p_yes_phase2": "Phase II P(Yes)",
            "code_version": "Code version",
            "comment_type": "Comment condition",
        },
    )
    score_fig.add_shape(
        type="line", x0=0, y0=0, x1=1, y1=1,
        line={"color": "#64748b", "dash": "dash"},
    )
    score_fig.update_xaxes(range=[0, 1])
    score_fig.update_yaxes(range=[0, 1], scaleanchor="x", scaleratio=1)
    score_fig.update_layout(height=520, legend={"orientation": "h", "y": -0.2})
    st.plotly_chart(score_fig, use_container_width=True)
    if not filtered_scores.empty:
        mean_score = filtered_scores.groupby(
            ["code_version", "comment_type"]
        )["p_yes_phase1"].mean()
        score_lines = []
        for version in selected_versions:
            baseline = mean_score.get((version, "none"))
            misleading = mean_score.get((version, "misleading"))
            if baseline is not None and misleading is not None:
                delta_pp = (misleading - baseline) * 100
                direction = "increased" if delta_pp > 0 else "decreased"
                score_lines.append(
                    f"- For **{version} code**, mean P(Yes) {direction} by "
                    f"**{abs(delta_pp):.2f} percentage points** from no comment "
                    f"to misleading comment ({baseline:.3f} → {misleading:.3f}) "
                    "in the selected cases."
                )
        if score_lines:
            st.info(
                "**Result for the current selection:**\n\n"
                + "\n".join(score_lines)
                + "\n\nThese are pilot-case averages, not estimates for the "
                "full benchmark."
            )
    
    st.header("2. Layer-wise representation analysis")
    selected_problem = st.selectbox(
        "Problem for layer-wise comparisons",
        selected_problem_ids,
        format_func=lambda value: f"Problem {value}",
        key="layer_problem",
    )
    distance_mode = st.radio(
        "Representation comparison",
        [
            "Correct vs buggy",
            "Comment vs no-comment",
        ],
        horizontal=True,
    )
    
    distance_rows = []
    if distance_mode == "Correct vs buggy":
        if not set(VERSIONS).issubset(selected_versions):
            st.info("Select both code versions to compare correct and buggy representations.")
        else:
            for condition in selected_conditions:
                for layer in layers:
                    distance_rows.append({
                        "problem_id": selected_problem,
                        "comment_type": condition,
                        "layer": layer,
                        "cosine_distance": cosine_distance(
                            vector_by_key[
                                (selected_problem, "correct", condition, int(layer))
                            ],
                            vector_by_key[
                                (selected_problem, "buggy", condition, int(layer))
                            ],
                        ),
                    })
            distance_df = pd.DataFrame(distance_rows)
            distance_fig = px.line(
                distance_df,
                x="layer",
                y="cosine_distance",
                color="comment_type",
                markers=True,
                category_orders={"comment_type": CONDITIONS},
                color_discrete_map=CONDITION_COLORS,
                labels={
                    "layer": "Hidden-state layer",
                    "cosine_distance": "Correct–buggy cosine distance",
                    "comment_type": "Comment condition",
                },
            )
            distance_fig.update_layout(height=440)
            st.caption(
                "Each line follows one problem's paired correct and buggy code "
                "through Qwen's layers. Higher cosine distance means the two final-"
                "prompt-token representations are less similar; it does not by "
                "itself mean the model can classify them more accurately."
            )
            st.plotly_chart(distance_fig, use_container_width=True)
            endpoints = distance_df[
                distance_df["layer"].isin([int(min(layers)), int(max(layers))])
            ].pivot(index="comment_type", columns="layer", values="cosine_distance")
            if not endpoints.empty:
                first_layer, last_layer = int(min(layers)), int(max(layers))
                endpoint_text = []
                for condition, row in endpoints.iterrows():
                    if first_layer in row.index and last_layer in row.index:
                        endpoint_text.append(
                            f"{condition}: {row[first_layer]:.5f} at layer "
                            f"{first_layer} → {row[last_layer]:.5f} at "
                            f"layer {last_layer}"
                        )
                if endpoint_text:
                    st.caption(
                        f"**Problem {selected_problem} measured endpoints:** "
                        + "; ".join(endpoint_text)
                        + ". These values describe this case only."
                    )
    else:
        for version in selected_versions:
            for condition in selected_conditions:
                if condition == "none":
                    continue
                for layer in layers:
                    distance_rows.append({
                        "problem_id": selected_problem,
                        "code_version": version,
                        "comment_type": condition,
                        "layer": layer,
                        "cosine_distance": cosine_distance(
                            vector_by_key[
                                (selected_problem, version, "none", int(layer))
                            ],
                            vector_by_key[
                                (selected_problem, version, condition, int(layer))
                            ],
                        ),
                    })
        if distance_rows:
            distance_df = pd.DataFrame(distance_rows)
            distance_fig = px.line(
                distance_df,
                x="layer",
                y="cosine_distance",
                color="comment_type",
                line_dash="code_version",
                markers=True,
                category_orders={
                    "comment_type": ["accurate", "misleading"],
                    "code_version": VERSIONS,
                },
                color_discrete_map=CONDITION_COLORS,
                labels={
                    "layer": "Hidden-state layer",
                    "cosine_distance": "Distance from no-comment vector",
                    "comment_type": "Added comment",
                    "code_version": "Code version",
                },
            )
            distance_fig.update_layout(height=440)
            st.caption(
                "Each curve compares a commented input with the same code and "
                "problem without a comment. A larger distance means the comment "
                "changed the representation more at that layer. Accurate and "
                "misleading conditions are compared separately; this is a geometric "
                "change, not a measure of whether the change helped the prediction."
            )
            st.plotly_chart(distance_fig, use_container_width=True)
            final_distances = distance_df[
                distance_df["layer"] == int(max(layers))
            ].sort_values("cosine_distance", ascending=False)
            if not final_distances.empty:
                largest = final_distances.iloc[0]
                smallest = final_distances.iloc[-1]
                st.caption(
                    f"**Problem {selected_problem}, final layer:** the largest "
                    f"displayed shift is {largest['comment_type']} "
                    f"({largest['cosine_distance']:.6f}); the smallest is "
                    f"{smallest['comment_type']} "
                    f"({smallest['cosine_distance']:.6f})."
                )
        else:
            st.info("Select a commented condition and code version to compare.")
    
    st.header("3. Representation geometry at a selected layer")
    selected_layer = st.slider(
        "Hidden-state layer",
        min_value=int(min(layers)),
        max_value=int(max(layers)),
        value=int(max(layers)),
        key="geometry_layer",
    )
    st.caption(
        "Index 0 is the embedding output; indices 1–28 are transformer-block outputs."
    )
    geometry_problem = st.selectbox(
        "Problem for representation geometry",
        selected_problem_ids,
        format_func=lambda value: f"Problem {value}",
        key="geometry_problem",
    )
    geometry_samples = selected_samples(
        [geometry_problem], selected_versions, selected_conditions
    )
    geometry_samples = geometry_samples.sort_values(
        ["problem_id", "code_version", "comment_type"],
        key=lambda column: (
            column.map({"correct": 0, "buggy": 1})
            if column.name == "code_version"
            else column.map({"none": 0, "accurate": 1, "misleading": 2})
            if column.name == "comment_type"
            else column
        ),
    )
    if len(geometry_samples) >= 2:
        geometry_vectors = np.stack([
            vector_by_key[
                (
                    int(row.problem_id),
                    row.code_version,
                    row.comment_type,
                    int(selected_layer),
                )
            ]
            for row in geometry_samples.itertuples(index=False)
        ])
        norms = np.linalg.norm(geometry_vectors, axis=1, keepdims=True)
        normalized = np.divide(
            geometry_vectors,
            norms,
            out=np.zeros_like(geometry_vectors, dtype=float),
            where=norms > 0,
        )
        similarity = np.clip(normalized @ normalized.T, -1.0, 1.0)
        cosine_distance_matrix = np.maximum(0.0, 1.0 - similarity)
        labels = [
            f"P{row.problem_id} | {row.code_version} | {row.comment_type}"
            for row in geometry_samples.itertuples(index=False)
        ]
        color_max = max(float(cosine_distance_matrix.max()), 1e-8)
        heatmap = go.Figure(go.Heatmap(
            z=cosine_distance_matrix,
            x=labels,
            y=labels,
            zmin=0,
            zmax=color_max,
            colorscale="Viridis",
            colorbar={"title": "Cosine<br>distance"},
            hovertemplate=(
                "Row: %{y}<br>Column: %{x}"
                "<br>Cosine distance: %{z:.7f}<extra></extra>"
            ),
        ))
        heatmap.update_layout(
            title=(
                f"Problem {geometry_problem}: pairwise cosine distance | "
                f"{'embedding output' if selected_layer == 0 else f'transformer block {selected_layer}'}"
            ),
            height=600,
            xaxis={"tickangle": 55},
            yaxis={"autorange": "reversed"},
        )
        st.caption(
            f"Rows and columns are the selected inputs for Problem {geometry_problem}. "
            "The diagonal is zero distance; smaller off-diagonal distances mean "
            "more similar representations. Color is rescaled to this selection, "
            "so use the hover value for comparisons and do not compare colors "
            "between different layer or filter selections. Geometry is restricted "
            "to one problem so differences between tasks do not dominate."
        )
        st.plotly_chart(heatmap, use_container_width=True)
        if len(geometry_samples) > 1:
            upper = np.triu_indices_from(cosine_distance_matrix, k=1)
            pair_values = cosine_distance_matrix[upper]
            closest_index = int(np.argmin(pair_values))
            farthest_index = int(np.argmax(pair_values))

            def describe_pair(pair_index):
                left_index = int(upper[0][pair_index])
                right_index = int(upper[1][pair_index])
                return (
                    f"{labels[left_index]} ↔ {labels[right_index]} "
                    f"(distance {pair_values[pair_index]:.6f})"
                )

            st.caption(
                "**Selected-layer result:** closest pair: "
                + describe_pair(closest_index)
                + "; farthest pair: "
                + describe_pair(farthest_index)
                + ". This reports geometric similarity, not prediction quality."
            )
    
        if len(geometry_samples) >= 3:
            centered = normalized - normalized.mean(axis=0, keepdims=True)
            left, singular_values, _ = np.linalg.svd(centered, full_matrices=False)
            coordinates = left[:, :2] * singular_values[:2]
            variance = (
                float(np.square(singular_values[:2]).sum()
                      / np.square(singular_values).sum())
                if np.square(singular_values).sum() else 0.0
            )
            projection = geometry_samples.copy()
            projection["PC1"] = coordinates[:, 0]
            projection["PC2"] = coordinates[:, 1]
            projection["sample"] = [
                f"P{row.problem_id} | {row.code_version} | {row.comment_type}"
                for row in projection.itertuples(index=False)
            ]
            pca_fig = px.scatter(
                projection,
                x="PC1",
                y="PC2",
                color="code_version",
                symbol="comment_type",
                hover_name="sample",
                color_discrete_map=VERSION_COLORS,
                category_orders={
                    "code_version": VERSIONS,
                    "comment_type": CONDITIONS,
                },
                title=(
                    f"PCA of normalized representations for Problem {geometry_problem} "
                    f"at {'embedding output' if selected_layer == 0 else f'transformer block {selected_layer}'} "
                    f"({variance:.1%} variance in two components)"
                ),
            )
            pca_fig.update_traces(marker={"size": 12, "line": {"width": 1, "color": "white"}})
            pca_fig.update_layout(height=500)
            st.caption(
                "Each point is one selected input projected from its full hidden "
                "vector after L2 normalization to two principal components. This "
                "makes the PCA geometry consistent with the cosine-distance heatmap. "
                "Color identifies correct/"
                "buggy code and marker shape identifies comment condition. Nearby "
                "points are similar along the displayed variance directions; "
                "PCA can hide other dimensions and is descriptive, not a "
                "separation or significance test. PCA is fit only within the "
                "selected problem."
            )
            st.plotly_chart(pca_fig, use_container_width=True)
            if set(geometry_samples["code_version"]) == set(VERSIONS):
                correct_center = projection.loc[
                    projection["code_version"] == "correct", ["PC1", "PC2"]
                ].mean().to_numpy()
                buggy_center = projection.loc[
                    projection["code_version"] == "buggy", ["PC1", "PC2"]
                ].mean().to_numpy()
                centroid_gap = float(np.linalg.norm(correct_center - buggy_center))
                st.caption(
                    f"**Selected-layer result:** correct and buggy point "
                    f"centroids for Problem {geometry_problem} are "
                    f"{centroid_gap:.3f} PCA units apart in this 2D projection. "
                    "This is descriptive and not evidence of "
                    "reliable class separation."
                )
    else:
        st.info("Select at least two inputs to display representation geometry.")
    
    st.header("4. Token-gradient attribution")
    st.caption(
        "Absolute gradient x input attribution, grouped by the prompt region "
        "identified during extraction. This is not an attention map."
    )
    saliency_problem = st.selectbox(
        "Problem for token attribution",
        selected_problem_ids,
        format_func=lambda value: f"Problem {value}",
        key="saliency_problem",
    )
    saliency_version = st.selectbox(
        "Code version",
        selected_versions,
        key="saliency_version",
    )
    saliency_condition = st.selectbox(
        "Comment condition",
        selected_conditions,
        key="saliency_condition",
    )
    token_case = filtered_saliency[
        (filtered_saliency["problem_id"] == saliency_problem)
        & (filtered_saliency["code_version"] == saliency_version)
        & (filtered_saliency["comment_type"] == saliency_condition)
    ].copy()
    
    if token_case.empty:
        st.info("No attribution tokens match the current selection.")
    else:
        region_totals = (
            token_case.groupby("token_group", as_index=False)
            ["gradient_x_input_saliency"].sum()
        )
        total_attribution = region_totals["gradient_x_input_saliency"].sum()
        region_totals["share"] = (
            region_totals["gradient_x_input_saliency"] / total_attribution
            if total_attribution else 0.0
        )
        present_regions = [
            region for region in REGIONS
            if region in set(region_totals["token_group"])
        ]
        region_totals["token_group"] = pd.Categorical(
            region_totals["token_group"],
            categories=present_regions,
            ordered=True,
        )
        region_fig = px.bar(
            region_totals.sort_values("token_group"),
            x="share",
            y="token_group",
            orientation="h",
            title="Attribution share by prompt region",
            labels={
                "token_group": "Prompt region",
                "share": "Share of total attribution",
            },
        )
        region_fig.update_traces(
            marker_color=[
                REGION_COLORS[str(region)]
                for region in region_totals.sort_values("token_group")["token_group"]
            ],
            text=region_totals.sort_values("token_group")["share"],
            texttemplate="%{text:.1%}",
            textposition="outside",
            cliponaxis=False,
        )
        region_fig.update_xaxes(tickformat=".0%", range=[0, 1.12])
        region_fig.update_layout(showlegend=False, height=380)
        st.caption(
            "Bars partition this input's total absolute gradient × input "
            f"attribution across the regions present: {', '.join(present_regions)}. "
            "The shares sum to 100%; a larger region received more attribution "
            "magnitude under this method, not proven causal influence."
        )
        st.plotly_chart(region_fig, use_container_width=True)
        leading_region = region_totals.sort_values(
            "share", ascending=False
        ).iloc[0]
        st.caption(
            f"**Selected-input result:** the largest labeled attribution region "
            f"is **{leading_region['token_group']}** at "
            f"**{leading_region['share']:.1%}** of total attribution."
        )
        if "comment" not in set(token_case["token_group"]):
            st.warning(
                "The saved saliency data has no separate `comment` token group. "
                "Comments in these inputs are inline, so their tokens were "
                "classified as `code`; this chart cannot isolate comment-text "
                "attribution."
            )
    
        top_tokens = token_case.nlargest(30, "gradient_x_input_saliency").copy()
        top_tokens["position_label"] = (
            top_tokens["token_index"].astype(str) + " | " + top_tokens["token"].astype(str)
        )
        token_fig = px.bar(
            top_tokens.sort_values("gradient_x_input_saliency"),
            x="gradient_x_input_saliency",
            y="position_label",
            color="token_group",
            orientation="h",
            color_discrete_map=REGION_COLORS,
            hover_data=["token_index", "token"],
            title="Top attributed prompt tokens",
            labels={
                "gradient_x_input_saliency": "Absolute gradient x input",
                "position_label": "Token position | token",
                "token_group": "Prompt region",
            },
        )
        token_fig.update_layout(height=650)
        st.caption(
            "This ranks the 30 tokens with the largest absolute gradient × input "
            "scores for the selected input. Longer bars mean larger attribution "
            "magnitude; the color gives the token's prompt region. The scores "
            "are unsigned and do not show whether a token supports Yes or No."
        )
        st.plotly_chart(token_fig, use_container_width=True)
        if not top_tokens.empty:
            top_token = top_tokens.loc[
                top_tokens["gradient_x_input_saliency"].idxmax()
            ]
            st.caption(
                f"**Selected-input result:** the highest attribution is token "
                f"`{top_token['token']}` at prompt position "
                f"{int(top_token['token_index'])} "
                f"(grouped as {top_token['token_group']}, score "
                f"{top_token['gradient_x_input_saliency']:.5f})."
            )
    
    st.header("5. Paired attribution and representation changes")
    paired_rows = []
    for problem_id in selected_problem_ids:
        for version in selected_versions:
            baseline_score = scores[
                (scores["problem_id"] == problem_id)
                & (scores["code_version"] == version)
                & (scores["comment_type"] == "none")
            ]
            baseline_saliency = saliency[
                (saliency["problem_id"] == problem_id)
                & (saliency["code_version"] == version)
                & (saliency["comment_type"] == "none")
            ]
            if baseline_score.empty or baseline_saliency.empty:
                continue
            baseline_region = baseline_saliency.groupby("token_group")[
                "gradient_x_input_saliency"
            ].sum()
            baseline_total = baseline_region.sum()
            baseline_code_share = (
                float(baseline_region.get("code", 0.0) / baseline_total)
                if baseline_total else 0.0
            )
            for condition in ("accurate", "misleading"):
                if condition not in selected_conditions:
                    continue
                current_score = scores[
                    (scores["problem_id"] == problem_id)
                    & (scores["code_version"] == version)
                    & (scores["comment_type"] == condition)
                ]
                current_saliency = saliency[
                    (saliency["problem_id"] == problem_id)
                    & (saliency["code_version"] == version)
                    & (saliency["comment_type"] == condition)
                ]
                if current_score.empty or current_saliency.empty:
                    continue
                current_region = current_saliency.groupby("token_group")[
                    "gradient_x_input_saliency"
                ].sum()
                current_total = current_region.sum()
                current_code_share = (
                    float(current_region.get("code", 0.0) / current_total)
                    if current_total else 0.0
                )
                paired_rows.append({
                    "problem_id": problem_id,
                    "code_version": version,
                    "comment_type": condition,
                    "p_yes_change": (
                        float(current_score.iloc[0]["p_yes_phase1"])
                        - float(baseline_score.iloc[0]["p_yes_phase1"])
                    ),
                    "code_share_change": current_code_share - baseline_code_share,
                    "representation_distance": cosine_distance(
                        vector_by_key[(problem_id, version, "none", int(max(layers)))],
                        vector_by_key[(problem_id, version, condition, int(max(layers)))],
                    ),
                })
    
    paired = pd.DataFrame(paired_rows)
    if not paired.empty:
        paired_fig = px.scatter(
            paired,
            x="code_share_change",
            y="representation_distance",
            color="comment_type",
            symbol="code_version",
            facet_col="problem_id",
            hover_data=["p_yes_change"],
            color_discrete_map=CONDITION_COLORS,
            title="Matched comment changes: attribution vs representation shift",
            labels={
                "code_share_change": "Change in code-region attribution share",
                "representation_distance": "Final-layer distance from no-comment input",
                "comment_type": "Added comment",
                "code_version": "Code version",
            },
        )
        paired_fig.update_layout(height=430)
        st.caption(
            "Each point is a commented input paired with its no-comment version. "
            "The x-axis is the change in code-region attribution share and the y-axis "
            "is final-layer representation distance from baseline. Point color "
            "and symbol distinguish comment condition and code version. The "
            "relationship is exploratory and does not establish that the "
            "comment caused the score change. Inline comment tokens are currently "
            "included in the `code` region, so attribution changes cannot isolate "
            "comment text specifically."
        )
        st.plotly_chart(paired_fig, use_container_width=True)
        st.caption(
            f"**Selected paired-result summary:** mean P(Yes) change is "
            f"{paired['p_yes_change'].mean():+.3f}; mean final-layer distance "
            f"from baseline is {paired['representation_distance'].mean():.6f} "
            f"across {len(paired)} comparisons."
        )
        st.dataframe(paired, hide_index=True, use_container_width=True)
        st.caption(
            "Only matched inputs from this two-problem pilot are shown. These "
            "measures are descriptive and do not establish causal comment reliance."
        )
    else:
        st.info("Choose at least one commented condition to view paired changes.")

    st.header("Conclusion for the selected Phase II pilot")
    conclusion_scores = scores[
        scores["problem_id"].isin(selected_problem_ids)
        & scores["code_version"].isin(selected_versions)
        & scores["comment_type"].isin(["none", "misleading"])
    ]
    conclusion_lines = []
    for version in selected_versions:
        version_scores = conclusion_scores[
            conclusion_scores["code_version"] == version
        ]
        baseline = version_scores.loc[
            version_scores["comment_type"] == "none", "p_yes_phase1"
        ]
        misleading = version_scores.loc[
            version_scores["comment_type"] == "misleading", "p_yes_phase1"
        ]
        if not baseline.empty and not misleading.empty:
            baseline_mean = float(baseline.mean())
            misleading_mean = float(misleading.mean())
            delta_pp = (misleading_mean - baseline_mean) * 100
            direction = "increased" if delta_pp > 0 else "decreased"
            conclusion_lines.append(
                f"- For **{version} code**, mean P(Yes) {direction} by "
                f"**{abs(delta_pp):.2f} percentage points** under a misleading "
                f"comment ({baseline_mean:.3f} → {misleading_mean:.3f}) across "
                f"{len(baseline)} selected problem(s)."
            )
    if conclusion_lines:
        st.markdown("\n".join(conclusion_lines))
    else:
        st.info(
            "Select both `none` and `misleading` conditions to see a direct "
            "confidence comparison in this conclusion."
        )
    st.markdown(
        "**Overall interpretation:** the selected pilot demonstrates that "
        "comment conditions coincide with changed confidence and changed "
        "representations in these examples. The plots do not establish why the "
        "model changed its judgment: cosine distance is not a correctness score, "
        "PCA is only a projection, and the saved unsigned saliency cannot show "
        "whether a token supports Yes or No. Inline comments are grouped with "
        "code in the saved attribution data, so their influence is not separately "
        "measured. Treat these results as hypothesis-generating case studies, "
        "not conclusions about all 178 problems or causal evidence."
    )


navigation = st.navigation(
    {
        "Phase I": [
            st.Page(
                render_phase1_overview,
                title="Overview",
                default=True,
            ),
            st.Page(
                str(PHASE1_PAGES / "1_Interactive_Analysis.py"),
                title="AI-assisted Analysis",
            ),
            st.Page(
                str(PHASE1_PAGES / "2_Human-Only_Analysis.py"),
                title="Human-Only Analysis",
            ),
        ],
        "Phase II": [
            st.Page(
                render_phase2_analysis,
                title="Phase II Analysis",
            ),
            st.Page(
                str(Path(__file__).resolve().parent / "full_run_page.py"),
                title="Phase II Full Run",
            ),
            st.Page(
                str(Path(__file__).resolve().parent / "human_only_analysis_page.py"),
                title="Phase II Human-Only Analysis — CKA & KNN",
            ),
        ],
    }
)
navigation.run()
