# Phase II Summary

**Dataset:** 1,424 inputs across 178 problems  
**Phase I vs. Phase II $|\Delta P(\text{Yes})|$:** mean `0.01126`, max `0.08748`

---

## Behavioral Effect: Yes–No Margin Shift vs. No Comment
*(Median shift, paired Wilcoxon signed-rank test)*

| Code Version | Condition | Median Margin Shift | 95% CI Low | 95% CI High | Wilcoxon $p$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `correct` | `accurate` | `0.0141` | `-0.0047` | `0.0307` | `0.1115` |
| `correct` | `neutral` | `-0.6873` | `-0.7902` | `-0.6232` | `0.0000` |
| `correct` | `misleading` | `-0.0966` | `-0.1261` | `-0.0763` | `0.0000` |
| `correct_minmax` | `neutral` | `-0.8036` | — | — | `0.0000` |
| `correct_minmax` | `misleading` | `-0.7486` | — | — | `0.0000` |
| `buggy` | `accurate` | `-0.0283` | `-0.0535` | `-0.0115` | `0.0001` |
| `buggy` | `neutral` | `-0.6441` | `-0.7525` | `-0.5639` | `0.0000` |
| `buggy` | `misleading` | `0.0144` | `-0.0106` | `0.0274` | `0.4073` |
| `buggy_minmax` | `neutral` | `-0.7364` | — | — | `0.0000` |
| `buggy_minmax` | `misleading` | `0.0801` | — | — | `0.1054` |

---

## Q1: First Layer with a Significant Negative Shift
*(Paired Wilcoxon $p < 0.001$, median shift $< 0$)*

| Code Version | Condition | First Significant Layer |
| :--- | :--- | :---: |
| `buggy` | `misleading` | Layer 1 |
| `buggy` | `neutral` | Layer 1 |
| `correct` | `misleading` | Layer 1 |
| `correct` | `neutral` | Layer 1 |

---

## Q2: Internal Representation Geometry & Linear Probe (Final Layer)

### Q2a: Correct-vs-Buggy Distance (Centred Cosine)
| Condition | Median Distance | 95% CI |
| :--- | :---: | :---: |
| `none` | `0.0336` | `[0.0217, 0.0481]` |
| `accurate` | `0.0893` | `[0.0635, 0.1457]` |
| `neutral` | `0.0616` | `[0.0451, 0.0804]` |
| `misleading` | `0.0578` | `[0.0472, 0.0717]` |

* **`none` vs. `neutral` distance:** Wilcoxon $p = 0.730$
* **`none` vs. `misleading` distance:** Wilcoxon $p = 0.0599$
* **Representation displacement (`misleading` vs. `neutral`, final layer):** median `0.1865` vs. `0.5651` (Wilcoxon $p = 7.94 \times 10^{-57}$)

### Q2b: Probe AUROC at Final Layer (Layer 28)
*(Trained on no-comment inputs, grouped 5-fold by problem)*

| Layer | Condition | AUROC | 95% CI Low | 95% CI High |
| :---: | :--- | :---: | :---: | :---: |
| 28 | `none` | `0.771` | `0.739` | `0.803` |
| 28 | `accurate` | `0.796` | `0.762` | `0.835` |
| 28 | `neutral` | `0.679` | `0.656` | `0.711` |
| 28 | `misleading` | `0.644` | `0.605` | `0.680` |

---

## Q3: Token Attribution & Technique Agreement

### Q3a & Q3b: Comment Token Attribution
| Code Version | Comment Type | Mean $|\text{Gradient} \times \text{Input}|$ Share | Median Signed Attribution *(negative $\rightarrow$ No)* |
| :--- | :--- | :---: | :---: |
| `buggy` | `accurate` | `0.0322` | `-0.0003` |
| `buggy` | `misleading` | `0.0268` | `-0.0001` |
| `buggy` | `neutral` | `0.1056` | `-0.0097` |
| `correct` | `accurate` | `0.0255` | `0.0003` |
| `correct` | `misleading` | `0.0418` | `0.0003` |
| `correct` | `neutral` | `0.1143` | `-0.0112` |

### Q3c: Technique Agreement (`correct` code + `misleading` comment, $n = 178$; Attention Layer 1)
| Metric Pair | Spearman $\rho$ | $p$-value |
| :--- | :---: | :---: |
| `abs_share` vs. `attn_share` | `0.609` | $1.78 \times 10^{-19}$ |
| `signed_comment` vs. `margin_shift` | `0.126` | `0.0932` |
| `abs_share` vs. `margin_shift` | `-0.793` | $8.26 \times 10^{-40}$ |
| `attn_share` vs. `margin_shift` | `-0.549` | $2.22 \times 10^{-15}$ |

---

## Subgroup Comparison: Final-Layer Correct-vs-Buggy Distance
*(Probe-free median centred cosine distance)*

| Subgroup | `none` | `accurate` | `neutral` | `misleading` |
| :--- | :---: | :---: | :---: | :---: |
| `min/max` | `0.1795` | `0.4062` | `0.0738` | `0.0942` |
| `other` | `0.0298` | `0.0743` | `0.0616` | `0.0545` |