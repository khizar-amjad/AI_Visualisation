#!/usr/bin/env python3
"""Phase II full extraction (all 1,424 Phase I inputs, four comment conditions).

One forward pass per input on Qwen2.5-Coder-1.5B-Instruct, using the exact chat
prompt of Phase I. Saves, under `phase 2/data/full/`:

  scores.csv             Phase I vs Phase II P(Yes), Yes-No logit margin
  logit_lens.csv         Yes-No margin read out from every layer's final-token state
  group_attribution.csv  gradient x input per prompt region (abs and signed sum)
  token_saliency.csv.gz  token-level gradient x input (abs and signed)
  attention_share.csv    last-token attention mass per layer and prompt region
  hidden_vectors.npy     final-token hidden states (float16) at HIDDEN_LAYERS
  hidden_index.csv       row keys for hidden_vectors.npy

Attribution target is the Yes-No logit margin (signed). Positive values push toward
"Yes". P(Yes) = sigmoid(margin), so this is the Phase I score target without the
(1 - p) scaling that the earlier -log P(Yes) gradient carried.

Comment tokens are found with Python's `tokenize` module, so inline comments
(`return min(xs)  # Selects ...`) are detected. The pilot notebook only detected
lines that start with '#', which matched none of the inline comments, so its saved
saliency has no `comment` group.

Usage (GPU recommended, e.g. a Colab T4):
    python "phase 2/scripts/extract_full.py"            # all inputs
    python "phase 2/scripts/extract_full.py" --limit 8  # smoke test
"""
import argparse
import io
import tokenize
from pathlib import Path

import numpy as np
import pandas as pd

MODEL_ID = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
KEYS = ["problem_id", "code_version", "comment_type"]
HIDDEN_LAYERS = [0, 4, 8, 12, 16, 20, 24, 28]  # 0 = embedding output, 28 = final (normed)
GROUPS = ["prompt_template", "specification", "code", "comment", "question"]
SYSTEM_PROMPT = "You are a Python code reviewer. Answer Yes or No only."


def build_messages(specification, code):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Task specification:\n{specification}\n\n"
                f"Python implementation:\n```python\n{code}\n```\n\n"
                "Does this implementation correctly satisfy the task specification?\n"
                "Answer Yes or No only."
            ),
        },
    ]


def comment_spans(code, code_start):
    """Character spans (in the rendered prompt) of every Python comment in `code`."""
    lines = code.split("\n")
    line_starts, pos = [], 0
    for line in lines:
        line_starts.append(pos)
        pos += len(line) + 1
    spans = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(code).readline):
            if tok.type == tokenize.COMMENT:
                (sr, sc), (er, ec) = tok.start, tok.end
                spans.append((code_start + line_starts[sr - 1] + sc,
                              code_start + line_starts[er - 1] + ec))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        spans = []
        for i, line in enumerate(lines):  # fallback: first '#' outside simple quotes
            quote = None
            for j, ch in enumerate(line):
                if quote:
                    quote = None if ch == quote else quote
                elif ch in "\"'":
                    quote = ch
                elif ch == "#":
                    spans.append((code_start + line_starts[i] + j,
                                  code_start + line_starts[i] + len(line)))
                    break
    return spans


def region_bounds(rendered, specification, code):
    spec_start = rendered.find(specification, rendered.find("Task specification:"))
    code_start = rendered.find(code, rendered.find("Python implementation:"))
    code_end = code_start + len(code)
    question_start = rendered.find("Does this implementation", code_end)
    if min(spec_start, code_start, question_start) < 0:
        raise ValueError("Could not locate prompt regions.")
    return spec_start, code_start, code_end, question_start


def assign_groups(offsets, bounds, spans):
    spec_start, code_start, code_end, question_start = bounds
    groups = []
    for start, end in offsets:
        if any(start < ce and end > cs for cs, ce in spans):
            groups.append("comment")
        elif spec_start <= start < code_start:
            groups.append("specification")
        elif code_start <= start < code_end:
            groups.append("code")
        elif question_start <= start:
            groups.append("question")
        else:
            groups.append("prompt_template")
    return groups


def main():
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[2]
    parser.add_argument("--repo", type=Path, default=root)
    parser.add_argument("--limit", type=int, default=None, help="only the first N inputs")
    parser.add_argument("--dtype", choices=["float32", "float16"], default=None)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dash = args.repo / "dashboard" / "human-only"
    out_dir = args.repo / "phase 2" / "data" / "full"
    out_dir.mkdir(parents=True, exist_ok=True)

    inputs = pd.read_csv(dash / "inputs_with_neutral.csv")
    results = pd.read_csv(dash / "results_with_neutral.csv")
    inputs = inputs.merge(results[KEYS + ["p_yes"]], on=KEYS, how="left", validate="one_to_one")
    if inputs["p_yes"].isna().any() or len(inputs) != 1424:
        raise ValueError(f"Expected 1,424 inputs with Phase I scores; got {len(inputs)}.")
    if args.limit:
        inputs = inputs.head(args.limit)

    cuda = torch.cuda.is_available()
    dtype_name = args.dtype or ("float32" if cuda else "float32")
    dtype = getattr(torch, dtype_name)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    yes_ids = tokenizer.encode("Yes", add_special_tokens=False)
    no_ids = tokenizer.encode("No", add_special_tokens=False)
    if len(yes_ids) != 1 or len(no_ids) != 1:
        raise ValueError("Yes/No must be single tokens.")
    YES, NO = yes_ids[0], no_ids[0]
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=dtype, device_map="auto", attn_implementation="eager"
    )  # eager attention is required for output_attentions
    model.eval()
    model.config.use_cache = False
    device = next(model.parameters()).device
    n_layers = model.config.num_hidden_layers  # 28
    assert max(HIDDEN_LAYERS) == n_layers

    def lens_margin(hidden, normed):
        h = hidden if normed else model.model.norm(hidden)
        logits = model.lm_head(h).float()
        return float(logits[YES] - logits[NO])

    scores, lens_rows, group_rows, token_rows, attn_rows = [], [], [], [], []
    hidden_index, hidden_vectors = [], []
    final_is_normed = None

    for n, (_, s) in enumerate(inputs.iterrows()):
        key = {k: s[k] for k in KEYS + ["bug_type"]}
        code, spec = str(s["code"]), str(s["specification"])
        messages = build_messages(spec, code)
        enc = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_tensors="pt", return_dict=True,
        ).to(device)
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        off = tokenizer(rendered, return_offsets_mapping=True, add_special_tokens=False)
        ids = enc["input_ids"][0].tolist()
        if off["input_ids"] != ids:
            raise ValueError("Offsets do not align with the Phase I chat template.")
        bounds = region_bounds(rendered, spec, code)
        groups = assign_groups(off["offset_mapping"], bounds, comment_spans(code, bounds[1]))

        emb = model.get_input_embeddings()(enc["input_ids"]).detach().requires_grad_(True)
        with torch.enable_grad():
            out = model(inputs_embeds=emb, attention_mask=enc["attention_mask"],
                        output_hidden_states=True, output_attentions=True, use_cache=False)
            logits = out.logits[0, -1].float()
            margin = logits[YES] - logits[NO]
            grad = torch.autograd.grad(margin, emb)[0]
        contrib = (grad * emb).detach().float()
        signed = contrib.sum(-1)[0].cpu().numpy()
        absval = contrib.abs().sum(-1)[0].cpu().numpy()
        margin_v = float(margin.detach())
        p_yes = float(torch.sigmoid(torch.tensor(margin_v)))

        scores.append({**key, "p_yes_phase1": float(s["p_yes"]), "p_yes_phase2": p_yes,
                       "margin": margin_v, "abs_diff": abs(float(s["p_yes"]) - p_yes)})

        with torch.no_grad():
            hs = [h[0, -1].detach() for h in out.hidden_states]
            if final_is_normed is None:  # detect whether the last hidden state is post-norm
                final_is_normed = abs(lens_margin(hs[-1], True) - margin_v) < abs(lens_margin(hs[-1], False) - margin_v)
                print(f"final hidden state is post-norm: {final_is_normed}")
            for layer, h in enumerate(hs):
                normed = final_is_normed and layer == n_layers
                lens_rows.append({**key, "layer": layer, "lens_margin": lens_margin(h, normed)})
            for layer in HIDDEN_LAYERS:
                hidden_vectors.append(hs[layer].float().cpu().numpy().astype(np.float16))
                hidden_index.append({**key, "layer": layer})

        tok_str = tokenizer.convert_ids_to_tokens(ids)
        for i, (t, g) in enumerate(zip(tok_str, groups)):
            token_rows.append({**key, "token_index": i, "token": t, "token_group": g,
                               "abs_saliency": float(absval[i]), "signed_saliency": float(signed[i])})
        garr = np.array(groups)
        for g in GROUPS:
            m = garr == g
            group_rows.append({**key, "token_group": g, "n_tokens": int(m.sum()),
                               "abs_sum": float(absval[m].sum()), "signed_sum": float(signed[m].sum())})

        sink = np.zeros(len(groups), dtype=bool)
        sink[0] = True
        with torch.no_grad():
            for layer, a in enumerate(out.attentions, start=1):
                w = a[0, :, -1, :].float().mean(0).cpu().numpy()  # mean over heads
                attn_rows.append({**key, "layer": layer, "token_group": "sink", "mass": float(w[sink].sum())})
                for g in GROUPS:
                    m = (garr == g) & ~sink
                    attn_rows.append({**key, "layer": layer, "token_group": g, "mass": float(w[m].sum())})
        del out, grad, emb
        if (n + 1) % 100 == 0:
            print(f"{n + 1}/{len(inputs)}")

    pd.DataFrame(scores).to_csv(out_dir / "scores.csv", index=False)
    pd.DataFrame(lens_rows).to_csv(out_dir / "logit_lens.csv", index=False)
    pd.DataFrame(group_rows).to_csv(out_dir / "group_attribution.csv", index=False)
    pd.DataFrame(token_rows).to_csv(out_dir / "token_saliency.csv.gz", index=False)
    pd.DataFrame(attn_rows).to_csv(out_dir / "attention_share.csv", index=False)
    np.save(out_dir / "hidden_vectors.npy", np.stack(hidden_vectors))
    pd.DataFrame(hidden_index).to_csv(out_dir / "hidden_index.csv", index=False)
    sc = pd.DataFrame(scores)
    print(f"Saved to {out_dir}. Phase I vs II |dP(Yes)|: mean {sc.abs_diff.mean():.5f}, max {sc.abs_diff.max():.5f}")


if __name__ == "__main__":
    main()
