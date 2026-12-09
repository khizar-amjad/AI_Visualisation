# Phase II - AI-Aided Analysis

## Research question

Why do misleading comments reduce confidence for some correct programs and
increase confidence for some buggy programs?

## Current implementation

The Phase II pilot reuses the controlled Phase I inputs and scores. It extracts
the final prompt-token hidden state at each model output layer and unsigned
gradient-times-input token attribution for Problems 62 and 89, across correct
and buggy implementations and the no-comment, accurate-comment, and
misleading-comment conditions.

The unified Streamlit dashboard is `dashboard/app.py`. It includes the Phase I
views and a Phase II section with score reproduction, layer-wise cosine
distances, selected-layer pairwise geometry and PCA, token-region/token-level
attribution, and paired attribution/representation comparisons. The
representation geometry is scoped to one selected problem; its PCA uses
normalized vectors, consistent with the cosine-distance heatmap. Hidden-state
index 0 is the embedding output; indices 1-28 are transformer-block outputs.

The standalone `AI_VIS_Phase2_Visualizations.ipynb` reads the saved files in
`data/` and does not reload the model. The analysis/extraction workflow is in
`AI_VIS_Phase2_Analysis.ipynb`.

## Data and interpretation limits

- The current saved pilot contains 12 inputs from Problems 62 and 89, not all
  178 controlled problems.
- The saved attribution data has no separate `comment` token group because
  comments in these inputs are inline and grouped with code. Attribution cannot
  isolate comment text.
- Gradient-times-input values are unsigned heuristics, not attention, signed
  evidence, or causal explanations.
- Cosine distances and PCA describe representation geometry; they do not
  measure correctness or establish reliable class separation.
- Results are exploratory case studies and should not be generalized to the
  full benchmark or interpreted causally.

## Running the dashboard

From the repository root, with the dashboard dependencies installed:

```powershell
python -m streamlit run "phase 2/dashboard/app.py"
```

