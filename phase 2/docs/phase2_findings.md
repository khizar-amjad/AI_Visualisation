# Phase II Findings

## Research question

Why do misleading comments reduce confidence for correct code and sometimes increase confidence for buggy code?

## Status

| Part | State |
|---|---|
| Pilot (12 inputs, Problems 62 and 89) | Done, results below |
| Full run (1,424 inputs, four comment conditions) | Scripts ready (`scripts/extract_full.py`, `scripts/analyze_full.py`); not yet run |
| Human-only pair | Not included in this repository |

After the full run, `phase 2/results/summary.md` contains every number and `phase 2/figures/` the figures. Copy them into the sections below.

## Pilot observations (Problems 62 and 89, not generalisable)

- Problem 62, correct code: P(Yes) falls from 0.948 (no comment) to 0.775 (misleading). Buggy code rises from 0.392 to 0.508.
- Problem 89, buggy code: P(Yes) rises from 0.465 to 0.520.
- Correct-vs-buggy cosine distance of the final-token state at layer 28 shrinks under misleading comments: Problem 62 from 0.0198 (none) to 0.0032; Problem 89 from 0.0058 to 0.0025. The distances are very small and uncentred.
- Problem 62, correct code: gradient x input share on the `code` group (which contains the inline comment) is 6.4% without a comment, 8.8% with the accurate comment and 24.9% with the misleading comment. The token " maximum" in the misleading comment has the highest value of the input (0.745). The shift does not appear for the buggy version (22.8% in all conditions).

## Methods in the full run

- Logit lens: Yes-No margin read out from every layer.
- Centred cosine distance and a linear probe trained on no-comment inputs, tested on every condition (grouped 5-fold by problem).
- Signed gradient x input toward the Yes-No margin, and last-token attention, both per prompt region with a separate `comment` region (sink token excluded for attention).
- Agreement between techniques: Spearman correlation per problem.

## Findings

To be completed from `phase 2/results/summary.md` after the full run.

## Technique comparison

To be completed: where the logit lens, probe, attribution and attention agree or disagree.

## Limitations

- The neutral comments are length-matched but truncated fragments (78.7% do not end with the full sentence); the neutral condition is not a clean control. A clean neutral condition should be added.
- Gradient x input and attention are not causal explanations.
- Mutations are test-detected, not formally incorrect; one model, one benchmark; repeated evaluations share problems.
- Pilot saliency files were produced with a comment detector that matched no inline comment.
