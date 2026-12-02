# Phase II AI Interaction Record

## Required log format

Add one entry after every important AI-assisted decision.

| Field | Example |
|---|---|
| Prompt | Exact or near-exact prompt |
| AI suggestion | What it proposed |
| Decision | Accepted / modified / rejected |
| Effect | How it changed the analysis or code |
| Verification | Independent check performed |
| Failure or limitation | Incorrect, missing, or misleading behavior |

## Interaction log

### Entry 1 - Initial Phase II scope

- **Prompt:** Define an explicit Phase II plan for investigating why misleading comments affect Qwen2.5-Coder-1.5B-Instruct confidence.
- **AI suggestion:** Use token attribution and layer-wise hidden-state analysis.
- **Decision:** Accepted as the initial pair of techniques.
- **Effect:** Set up the shared Phase II research question and priority groups.
- **Verification:** Confirmed against the assignment requirements and existing Phase I findings.
- **Failure or limitation:** The suggestion must still be checked against feasible code, dependencies, and model access.

### Entry 2 - Phase II notebook implementation

- **Prompt:** Edit the existing Phase I notebook to extract hidden states and input-gradient saliency for Problems 62 and 89 under all comment conditions and code versions.
- **AI suggestion:** Append self-contained pilot cells that reuse the existing model, chat template, and answer IDs.
- **Decision:** Accepted, with verification and cleanup.
- **Effect:** Added one hidden-state pilot and one token-saliency pilot to the notebook.
- **Verification:** Confirmed the notebook JSON remains valid and now contains 146 cells.
- **Failure or limitation:** The initial shell append command was blocked by quoting; no notebook edit was made by that attempt.

### Entry 3 - Undefined dataset variable

- **Prompt:** Fix the `NameError: name 'dataset' is not defined` traceback.
- **AI suggestion:** Replace the undefined `dataset[0]` references with the notebook's loaded `mbpp[0]` variable.
- **Decision:** Accepted.
- **Effect:** Updated the three early demo cells that accessed `dataset[0]`.
- **Verification:** Confirmed the notebook JSON remains valid and contains no remaining `dataset[` references.
- **Failure or limitation:** Run Cell 1 first to create `mbpp`; this fix does not remove that execution prerequisite.

### Entry 4 - Reuse Phase I data

- **Prompt:** Remove unnecessary Phase II code and reuse existing Phase I datasets.
- **AI suggestion:** Read the existing controlled input and result CSVs, validate their paired sample keys, and perform hidden-state extraction and input-gradient saliency in one forward pass per pilot row.
- **Decision:** Accepted.
- **Effect:** Replaced the two Phase II pilot cells; they no longer depend on `improved_df` or regenerate Phase I data.
- **Verification:** Confirmed the notebook JSON is valid, the old `improved_df` dependency is gone, and the pilot selects 12 rows for Problems 62 and 89. The model analysis itself still needs to be run in the notebook environment.
- **Failure or limitation:** The notebook needs the existing `dashboard/` CSV files available at runtime, plus the Phase I model/tokenizer cells run beforehand.

### Entry 5 - MBPP schema mismatch

- **Prompt:** Fix the `KeyError` for `canonical_solution`.
- **AI suggestion:** Update the introductory MBPP demo cells to use the dataset's actual `code`, `prompt`, and `test_list` fields; keep the controlled buggy pairs sourced from the existing Phase I CSV.
- **Decision:** Accepted.
- **Effect:** Removed invalid `canonical_solution`, `buggy_solution`, and `docstring` assumptions from the demo and updated its dependent prompt cell.
- **Verification:** Confirmed the notebook JSON parses and those obsolete field references are absent from the affected cells.
- **Failure or limitation:** The corrected cells still need execution in the notebook kernel to verify the installed MBPP dataset version.

### Entry 6 - Trim notebook to Phase II workflow

- **Prompt:** Remove all code from the notebook that is not needed for Phase II and reuse existing data.
- **AI suggestion:** Keep only Phase I CSV loading/validation, Qwen loading, and the Phase II hidden-state and gradient-saliency pilot.
- **Decision:** Accepted.
- **Effect:** Replaced the notebook with four cells (one introduction and three code cells); removed MBPP exploration, Phase I data generation/inference, dashboard setup, and saved outputs.
- **Verification:** Notebook JSON parses, all three code cells compile as Python, and the existing Phase I CSVs contain the 12 requested pilot rows.
- **Failure or limitation:** The full model extraction has not been run here; it requires the notebook environment's model dependencies and model download.

### Entry 7 - Phase II visualizations

- **Prompt:** Build all Phase II visualizations in a separate notebook using the files in `phase 2/data`.
- **AI suggestion:** Create a data-only notebook with confidence-score checks, layer-wise representation distances, PCA projections, and token attribution views.
- **Decision:** Accepted.
- **Effect:** Added `AI_VIS_Phase2_Visualizations.ipynb`; it loads the four supplied data files and does not reload the model or recompute Phase I/II inference.
- **Verification:** Confirmed the source data has 12 samples, 29 hidden layers, 1,536 dimensions, score comparisons, and token saliency. All six visualization code cells compile as Python.
- **Failure or limitation:** Plots require execution in a Jupyter environment with NumPy, pandas, Plotly, and IPython installed. They describe two selected problems only and cannot support full-dataset conclusions.

### Entry 8 - Plotly rendering without nbformat

- **Prompt:** Fix the visualization notebook error stating that inline Plotly rendering requires `nbformat>=4.2.0`.
- **AI suggestion:** Detect whether a compatible nbformat is installed; use Plotly's HTML representation in the notebook when it is missing.
- **Decision:** Accepted.
- **Effect:** Replaced direct figure display calls with a helper that uses standard Plotly rendering when available and HTML/CDN rendering otherwise.
- **Verification:** Confirmed all six visualization code cells compile and all six plots use the helper.
- **Failure or limitation:** The HTML fallback loads Plotly.js from its CDN, so it requires network access when nbformat is missing.

### Entry 9 - Pandas merge warning

- **Prompt:** Fix pandas FutureWarnings caused by the merge indicator used in the visualization notebook.
- **AI suggestion:** Replace `merge(indicator=True)` with direct comparison of unique sample-key sets.
- **Decision:** Accepted.
- **Effect:** Preserved the exact input-alignment check without invoking pandas' warning-producing indicator implementation.
- **Verification:** All visualization notebook code cells compile; `indicator=True` is absent and direct key equality is present.
- **Failure or limitation:** Re-run the setup cell to verify in the user's pandas environment.

### Entry 10 - Remaining renderer call and label warning

- **Prompt:** Fix a remaining `nbformat` error on `score_condition.show()` and the pandas FutureWarning on the sample label column.
- **AI suggestion:** Use the shared HTML-compatible display helper for that figure and assign the new column through `DataFrame.assign`.
- **Decision:** Accepted.
- **Effect:** Updated the score-condition plot rendering and label-column construction.
- **Verification:** All six code cells compile; no figure display call remains outside the helper.
- **Failure or limitation:** Re-run the visualization notebook from a fresh kernel to confirm in the reported Python 3.14 environment.

### Entry 11 - Advanced Phase II XAI visualizations

- **Prompt:** Assess whether the current figures are useful for explainable AI and add more complex XAI visualizations.
- **AI suggestion:** Add paired token-region attribution shifts, an interactive token-position attribution view, pairwise cosine-similarity heatmaps, and layer-to-layer linear CKA using saved model outputs.
- **Decision:** Accepted.
- **Effect:** Added four analysis sections to the separate visualization notebook; did not rerun inference or fabricate new data.
- **Verification:** All ten notebook code cells compile. The new views use the supplied hidden states and gradient×input token scores.
- **Failure or limitation:** The available attribution is unsigned absolute gradient×input and covers only Problems 62/89. It cannot establish causal influence or generalize to all 178 cases; Integrated Gradients or SHAP would require new model analysis.

### Entry 12 - Pairwise representation heatmap appears uniform

- **Prompt:** The pairwise representation similarity plot appears empty because all values look like 1.
- **AI suggestion:** Display cosine distance (`1 - cosine similarity`) instead of cosine similarity, use a per-layer color scale, and show higher-precision values and ranges.
- **Decision:** Accepted.
- **Effect:** Updated the heatmap to show per-layer cosine distances with per-panel color domains and a numeric range table.
- **Verification:** Inspected the saved vectors using the metadata vector IDs: layer 0 similarities are exactly 1; layer 14 similarities are approximately 0.9971–1.0000; final-layer similarities are approximately 0.9790–1.0000. All ten notebook code cells compile.
- **Failure or limitation:** Per-layer color normalization helps reveal subtle differences but makes color intensity incomparable across layers; the displayed numeric ranges are needed for interpretation.

### Entry 13 - Additional explainability techniques

- **Prompt:** Add any applicable techniques from projection, UMAP, clustering, heatmaps, similarity, correlation, Jaccard, neuron activations, layer-wise comparison, saliency, Clever Hans, eigenvalue clustering, and explanation agreement.
- **AI suggestion:** Add optional UMAP, deterministic k-means, hidden-dimension activation heatmaps, paired correlation analysis, Jaccard overlap of salient code tokens, and cross-method triangulation. Treat Clever Hans analysis as a non-causal screen; omit training trajectories without checkpoints.
- **Decision:** Accepted with scope caveats.
- **Effect:** Added the techniques supported by the existing pilot files to the separate visualization notebook.
- **Verification:** All 17 notebook code cells compile. The new views use only the saved vectors, metadata, saliency, and score-check files.
- **Failure or limitation:** UMAP is optional and requires `umap-learn`. Clustering/correlation/Jaccard are exploratory with only 12 inputs. No training checkpoints or counterfactual model scores exist, so training trajectories and a causal Clever Hans test cannot be produced from these files. Eigenvalue clustering is not included because 12 observations are insufficient for a meaningful stable cluster analysis.

### Entry 14 - Follow-up visualization techniques

- **Prompt:** Add any more requested explainability techniques that are supported by the saved data.
- **AI suggestion:** Add UMAP projection, k-means grouping, hidden-dimension activation heatmaps, correlation analysis, top-token Jaccard similarity, attribution-based Clever Hans screening, and cross-method explanation comparison.
- **Decision:** Accepted with explicit caveats.
- **Effect:** Added the visualizations to `AI_VIS_Phase2_Visualizations.ipynb`; UMAP is optional, and k-means falls back to the existing PCA projection when UMAP is unavailable.
- **Verification:** All 17 code cells compile. No new model outputs or synthetic measurements were added.
- **Failure or limitation:** Only 12 inputs are available. Correlation and clustering are unstable exploratory summaries; token-set Jaccard ignores token positions; hidden dimensions are not interpretable concepts. The Clever Hans plot is a screening view, not a causal test. Training trajectories remain impossible without checkpoints.

### Entry 15 - Triangulation plot missing bug type and pandas warning

- **Prompt:** Fix the cross-method triangulation error for missing `bug_type` and the pandas chained-assignment warning.
- **AI suggestion:** Build the small triangulation table from key-indexed dictionaries rather than chained filters/merges; retain bug type from the sample metadata and guard correlation for constant inputs.
- **Decision:** Accepted.
- **Effect:** Replaced the merge-based block with explicit row construction and validation of the expected eight comment comparisons.
- **Verification:** All 17 visualization code cells compile; the plot's `bug_type` hover field is populated by the new rows.
- **Failure or limitation:** Execute the notebook from a fresh kernel to validate the results in the user's pandas/Plotly environment.

### Entry 16 - Removing visualization notebook bloat

- **Prompt:** Remove unnecessary visualization code so the program runs better.
- **AI suggestion:** Keep the core score check, layer-wise representation comparisons, PCA, pairwise cosine distance, token-region/token-level saliency, and paired attribution/representation comparison. Remove optional clustering, UMAP, neuron screening, Jaccard, correlation, and redundant exploratory views.
- **Decision:** Accepted.
- **Effect:** Rebuilt the visualization notebook as 15 cells with seven concise analysis/setup cells; it still reads only saved Phase II files and does not run inference.
- **Verification:** All seven Python code cells compile; notebook size reduced to about 24 KB of source.
- **Failure or limitation:** Runtime rendering needs the user's Plotly/Jupyter environment; this environment lacks NumPy, so numerical plots could not be executed here.

### Entry 17 - Phase II Streamlit dashboard

- **Prompt:** Add Phase II to the dashboard, following the Phase I `app.py` pattern.
- **AI suggestion:** Add a dedicated Streamlit app within `phase 2/dashboard/` that loads the saved data and visualizes score reproduction, layer-wise representations, PCA/similarity, token saliency, and paired changes.
- **Decision:** Accepted.
- **Effect:** Added the standalone Phase II dashboard and run instructions; it leaves Phase I application code unchanged and does not reload the model.
- **Verification:** Python compilation passes; the four required Phase II files and expected CSV schemas are present.
- **Failure or limitation:** Streamlit could not be run in this environment because its Python environment lacks the numerical/dashboard dependencies. The available data remains limited to Problems 62 and 89.

### Entry 18 - Unified dashboard entry point

- **Prompt:** Combine the Phase I and Phase II dashboards through `phase 2/dashboard/app.py`, without changing the Phase I `app.py`.
- **AI suggestion:** Use Streamlit's page navigation from the Phase II entry point; retain Phase I overview content and route the existing AI-assisted and Human-Only page scripts, while rendering Phase II from the same app.
- **Decision:** Accepted.
- **Effect:** `phase 2/dashboard/app.py` now owns the unified navigation and Phase II analysis; it displays four entries grouped under Phase I and Phase II.
- **Verification:** Python compilation passes; the Phase I overview CSVs and both original Phase I page scripts are referenced by absolute paths. The original `dashboard/app.py` was not edited.
- **Failure or limitation:** A live Streamlit launch was not run in this environment because required Python data/dashboard dependencies are unavailable.

### Entry 19 - Explanations for Phase II graphs

- **Prompt:** Add explanations to all Phase II graphs without altering Phase I.
- **AI suggestion:** Add chart-specific interpretation text to the Phase II Streamlit app and inline Markdown explanations before each Jupyter plot.
- **Decision:** Accepted.
- **Effect:** Added plain-language descriptions of marks, axes, patterns, interpretation limits, and attribution caveats to all Phase II charts.
- **Verification:** Confirmed eight dashboard chart calls have nearby explanatory text; all eight notebook chart calls have inline explanations; notebook cells and Phase II app compile.
- **Failure or limitation:** I cannot inspect the user's live-rendered charts; the explanations describe what each encoding means and how to interpret the available pilot data.

### Entry 20 - Phase II result interpretation and conclusion

- **Prompt:** Explain the Phase II dashboard graphs, interpret their results, and write a conclusion without altering Phase I.
- **AI suggestion:** Add selection-aware result summaries and a conclusion that distinguishes pilot observations from causal or full-dataset claims.
- **Decision:** Accepted; corrected the paired attribution axis to use the available code-region attribution rather than a nonexistent comment-only group.
- **Effect:** Added the paired mean confidence and representation-distance summary, clarified that inline comments are grouped as code, and added a conclusion that dynamically compares no-comment and misleading-comment confidence for selected code versions.
- **Verification:** `phase 2/dashboard/app.py` passes `py -m py_compile`.
- **Failure or limitation:** The available pilot covers Problems 62 and 89 only; saved unsigned saliency does not isolate inline comments or establish causal influence. Git status could not be checked because `git` is unavailable in this shell.

### Entry 21 - Correcting Phase II visualization graphs

- **Prompt:** Fix bugs across all graphs in the visualization notebook using its code and saved outputs.
- **AI suggestion:** Correct the paired chart to use code-region attribution, align chart explanations with their actual figures, guard cosine distances against floating-point range errors, and remove chained-assignment patterns.
- **Decision:** Accepted.
- **Effect:** Fixed the attribution axis that was zero for every sample, moved misplaced graph explanations, clarified the missing comment-token category and PCA/heatmap limitations, and changed dataframe assignments to `.loc`.
- **Verification:** All seven notebook code cells parse; all eight graph calls remain, outputs are cleared for a fresh run, and the saved CSV confirms eight nonzero paired code-region changes (range +0.00148 to +0.18518).
- **Failure or limitation:** Full chart execution is not available in this environment because NumPy is not installed; rerun the notebook to render and verify figures.

### Entry 22 - Trimming visualization notebook code

- **Prompt:** Remove unnecessary code from the Phase II visualization notebook again.
- **AI suggestion:** Remove unused score lookup/label helpers, redundant PCA ordering columns, and duplicate explanatory output while preserving graph calculations and validation.
- **Decision:** Accepted.
- **Effect:** Simplified the notebook’s setup, score hover labels, and PCA ordering; removed repeated print disclaimers and retained all eight figure displays.
- **Verification:** All seven notebook code cells parse, saved outputs are cleared, and the notebook is about 25.5 KB.
- **Failure or limitation:** Numerical execution and chart rendering still require the user's Jupyter environment because NumPy is unavailable here.

### Entry 23 - Fixing attribution-region bar spacing

- **Prompt:** Fix the dashboard attribution-share chart where bars appeared separated by blank category slots.
- **AI suggestion:** Avoid a separate Plotly trace per region when region is also the category; render observed regions as one horizontal bar trace.
- **Decision:** Accepted.
- **Effect:** Reworked the chart to show one horizontal bar per observed prompt region, with region-specific colors and percentage labels.
- **Verification:** Phase II dashboard passes Python syntax compilation; saved data contains four observed regions per input.
- **Failure or limitation:** Live Streamlit rendering was not available in this environment.

### Entry 24 - Rechecking selected-layer representation geometry

- **Prompt:** Recheck whether the dashboard representation geometry at a selected layer is correct.
- **AI suggestion:** Align the PCA with the cosine-distance view by normalizing vectors, and avoid pooling different benchmark problems into a single geometry/PCA comparison.
- **Decision:** Accepted.
- **Effect:** Added a problem selector for geometry, normalized vectors before PCA, computed the geometry only within the selected problem, clarified the centroid interpretation, and labeled hidden-state index 0 as embedding output (indices 1–28 are transformer-block outputs).
- **Verification:** Dashboard passes Python syntax compilation; CSV metadata confirms 29 hidden-state indices (0–28) and six inputs per problem.
- **Failure or limitation:** Numerical PCA rendering could not be run here because NumPy is unavailable; confirm chart appearance in Streamlit.

### Entry 25 - Streamlit slider compatibility

- **Prompt:** Fix the dashboard error that `st.slider()` does not accept `format_func`.
- **AI suggestion:** Remove the unsupported argument and show the embedding-output/transformer-block index explanation in a caption.
- **Decision:** Accepted.
- **Effect:** Restored compatibility with the user's installed Streamlit version without changing the layer values or selection behavior.
- **Verification:** `phase 2/dashboard/app.py` passes `py -m py_compile`.
- **Failure or limitation:** The dashboard was not launched in this environment.

### Entry 26 - Review of the Phase II pilot against the assignment

- **Prompt:** Check whether Phase II is acceptable, what can be added and improved, and write a presentation script.
- **AI suggestion:** Gap list: the pilot covers 12 inputs (Problems 62 and 89) only; the saved attribution has no `comment` token group; `phase2_findings.md` and the failure-pattern and best-practice sections are unfilled; hidden-state cosine distances are of order 0.001-0.009; no human-only Phase II material is in the repository.
- **Decision:** Accepted; the full run, comment-token labelling, logit lens, probe and attention were adopted as additions.
- **Effect:** Defined the scripts `scripts/extract_full.py` and `scripts/analyze_full.py` and the reporting structure.
- **Verification:** Pilot numbers quoted in the review (score reproduction, correct-vs-buggy distance at layer 28, attribution shares) were recomputed from `phase 2/data/` and the Phase I CSVs.
- **Failure or limitation:** The first review described the neutral-comment result as evidence against the Phase I headline. The Human-Only page already states that the neutral comments are truncated fragments and not a clean control; the review was corrected (Entry 30).

### Entry 27 - Root cause of the missing comment token group

- **Prompt:** Why does the saved attribution contain no `comment` group?
- **AI suggestion:** The notebook labels a token as `comment` only when `line.lstrip().startswith("#")`. All comments in the inputs are inline (`return min(xs)  # Selects ...`), so no span was ever created. Use Python's `tokenize` module to find comment spans.
- **Decision:** Accepted; the notebook cell was patched and the same logic used in `extract_full.py`.
- **Effect:** Comment tokens can be isolated, which the central question requires.
- **Verification:** On all 1,424 inputs the tokenize-based detector finds exactly one comment span in every commented input and none in the no-comment inputs (0 mismatches). The old check matched 0 of the 1,068 commented inputs.
- **Failure or limitation:** The pilot files in `phase 2/data/` were produced by the old code and still have no comment group; only a re-run changes this.

### Entry 28 - Full extraction script

- **Prompt:** Add the missing analyses and implement them.
- **AI suggestion:** One forward pass per input over all 1,424 inputs (178 problems x 2 versions x none/accurate/neutral/misleading) saving the Yes-No logit margin, a logit lens at every layer, signed and absolute gradient x input per token and prompt region, last-token attention per layer and region (sink excluded), and float16 final-token hidden states at layers 0, 4, 8, 12, 16, 20, 24, 28.
- **Decision:** Accepted.
- **Effect:** `scripts/extract_full.py`. Attribution target changed from -log P(Yes) to the margin, which is signed and has no (1 - p) scaling.
- **Verification:** Syntax check and a unit check of the region and comment-span logic on all 1,424 real inputs. The script also compares Phase I and Phase II P(Yes) per input and detects whether the last hidden state is already normalised before applying the logit lens.
- **Failure or limitation:** Not executed. The AI environment had no PyTorch, GPU or model download. The script has to be run on a GPU machine (Colab T4 is enough) before any result is reported. Eager attention is required for attention weights.

### Entry 29 - Analysis script

- **Prompt:** Add the analysis and figures for the full run.
- **AI suggestion:** Logit-lens curves and first significant layer; centred cosine distance between correct and buggy code per layer; a linear probe trained on no-comment inputs only and tested on every condition with grouped cross-validation by problem; comment attribution and attention shares; Spearman agreement between the two techniques; every analysis includes the neutral condition.
- **Decision:** Accepted.
- **Effect:** `scripts/analyze_full.py` writes tables to `phase 2/results/` and grayscale figures to `phase 2/figures/`.
- **Verification:** Run end to end on synthetic data with planted effects (not committed). It recovered the planted drop of probe AUROC under misleading comments, and all tables and figures were written.
- **Failure or limitation:** The synthetic run only checks the code path. No claim about the model can be drawn from it. Results for the real model are pending the extraction run.

### Entry 30 - Correcting the neutral-control claim

- **Prompt:** Did we make a mistake, and continue.
- **AI suggestion:** The neutral condition is length-matched to the other comments but truncated mid-word and not clean. Statements that a meaningless comment has the same effect were reworded as a warning. A clean neutral condition (one complete sentence) is recommended before Phase II claims are made.
- **Decision:** Accepted; the review document and presentation script were edited.
- **Effect:** Claims about misleading versus neutral comments are limited to what the data supports.
- **Verification:** Truncation pattern counted in `inputs_with_neutral.csv` (356 neutral inputs; 78.7% do not end with the full sentence).
- **Failure or limitation:** The clean neutral inputs do not exist yet and need 356 new inputs.

## Failure patterns

Observed in this log:

- **Code reported as working without being run.** Entries 4, 6, 7, 16-18 and 20-25 end with "not run in this environment". Errors reached the user as tracebacks (Entries 3, 5, 8-10, 15, 25).
- **Silent assumptions about data.** Wrong column names (Entries 3, 5) and an undefined variable; in Entry 27 a comment detector that matched none of the inputs, so a whole token group was empty without any error.
- **Uninformative views.** A similarity heatmap with all values near 1 (Entry 12) and unsigned attribution that cannot show direction (Entry 11).
- **Interpretation written before looking.** Chart explanations were added without the rendered charts (Entry 19).
- **Scope creep and rework.** Many views were added (Entries 13-14) and later removed (Entry 16).
- **Overreading a control.** The neutral-comment result was first presented as stronger evidence than the data allow (Entry 30).

## Emerging best practices

Each point is tied to an entry above.

- Check that every intended category appears in the output (for example, count tokens per group) before interpreting any plot (Entry 27).
- Keep a score-reproduction check between phases (Phase I vs Phase II P(Yes)) as the first verification step (Entries 4, 28).
- State the hypothesis and the technique that can falsify it before generating a view; drop views that cannot (Entries 13-16).
- Write chart interpretation only after looking at the rendered chart, and mark unrun code as unrun (Entries 19, 28).
- Read the existing limitation notes of the other pair before using their control (Entry 30).
- Keep two techniques on the same question and report where they disagree (Entries 1, 29).
