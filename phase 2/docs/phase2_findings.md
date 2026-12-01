# Phase II Findings

## Research question

Why do misleading comments reduce confidence for correct code and sometimes
increase confidence in buggy code?

## Hypothesis

Misleading comments may redirect Qwen's attention toward localized comment
tokens and weaken the representation signal separating correct code from buggy
code. We will test this hypothesis with at least two independent techniques.

## Priority groups

| Group | Reason |
|---|---|
| All 178 problems | Establish the overall Phase II pattern |
| `min_to_max` and `max_to_min` | Largest Phase I confidence changes |
| Problem 62 | Buggy prediction flip |
| Problem 89 | Buggy prediction flip |

## Findings

To be completed after extracting real model states and attributions.

## Technique comparison

To be completed: describe where and whether both techniques support or conflict
with the hypothesis.

## Limitations

To be completed: include truncation, tokenization, model precision, paired
sampling, and any differences from the original Phase I input format.
