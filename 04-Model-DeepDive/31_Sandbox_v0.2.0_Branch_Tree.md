# 31 — Sandbox v0.2.0: a tree of specialist branches, trained by outcome

> [!note] Status
> **Built and tested on CPU (2026-12-22), not trained** (T67). Requested by the author after reviewing v0.1.0: "branches for different topics, with sub-branches, many of them, and choose the one that gives the best next token". The same outcome training (`--wta`) is also available for the sandbox v0.1.0 ([30](30_L2_v6_Roles_Spec.md)), so both can be tested.

## Why (the problem with v0.1.0)

v0.1.0's judge learned only from the next-token loss of the *mixture*, so nothing told it which candidate is actually right, and the reviewers' roles were names, not learned specialties. The first finished v0.1.0 run (`v010_end_s17`) is consistent with extra capacity fitted to the fine-tuning domain: switching the sandbox off made MedQuAD worse (3.666 → 3.831) but the unseen MedLFQA benchmark better (6.937 → 6.861).

## In plain words

Instead of four reviewers with fixed jobs, the sandbox now has **20 small specialists**, arranged in **4 groups of 5**. For every word:

1. Every specialist proposes a corrected version of the word's state. They all read the same thing (the word and the earlier text); what makes them different is what each one learns.
2. A **router** decides in two steps: first "keep the original, or which group?", then "which specialist inside that group?". The final weights are the product of the two choices.
3. During training we can **check** which version is actually best: for the router's top group, each specialist's version (and the original) is used to predict the next word, and the one that predicts it best is the **winner**.
4. The winner gets the main training signal (the others a small share, so none is starved), and the router is trained to **pick the winner**. Groups and specialists therefore become experts for the cases where they win — the topics are *learned*, not named in advance.
5. When answering new questions there is no right answer to check, so the router's prediction decides.

If no specialist beats the original, the router learns to keep the original. Three numbers are logged during training: how often the original wins (`h=`), how often the router already picks the winner (`acc=`), and how much better the winner is than the original (`gain=`). If the winner is often much better but the router cannot find it, the router is the bottleneck; if even the winner is not better, the specialists have nothing to add.

## Technically

At the end placement (`addon_layer = -1`), for token $t$ with stream state $h$ and $x = \text{RMSNorm}(h)$:

- **Branches.** $z = [x;\ \text{Attn}(W_Q x)]$ (one shared causal read of the text memory, as in v0.1.0). Branch $(g,\ell)$, $g = 1..G$, $\ell = 1..L$: $\Delta_{g\ell} = F_{g\ell}(z)$, each $F$ = `Linear(2d → 1.25d) → SiLU → Linear(→ d)`, last layer zero-initialised (no-op at step 0).
- **Router.** $\log p_1 = \text{log\_softmax}(W_1[x;\bar x])$ over $\{h, 1..G\}$; $\log p_2(\cdot\mid g) = \text{log\_softmax}(W_2[x;\bar x])_g$ over the $L$ branches of $g$; $p(h) = p_1(h)$, $p(g,\ell) = p_1(g)\,p_2(\ell\mid g)$. Both routers start at zero (uniform: $p(h) = 1/(G+1)$).
- **Output** (unchanged form): $h' = h + \text{rms}(h)\sum_{g,\ell} p(g,\ell)\,\Delta_{g\ell}$ (soft selection).
- **Outcome-trained selection (WTA, `sandbox_wta`).** Shortlist $g^* = \arg\max_g p_1(g)$ (detached). Candidates $c_0 = h$, $c_\ell = h + \text{rms}(h)\Delta_{g^*\ell}$; per answer token $\text{CE}_k = \text{CE}(\text{head}(c_k), y)$; winner $w = \arg\min_k \text{CE}_k$.
  $\mathcal L_{branch} = \sum_{k \ge 1} \big(\mathbb 1[k = w] + \beta\,\mathbb 1[k \ne w]\big)\text{CE}_k$ ($\beta$ = `sandbox_wta_share`, 0.1); $\mathcal L_{router} = -\log p(w)$ $= -\log p_1(g^*) - \log p_2(w \mid g^*)$ for a branch winner, $-\log p_1(h)$ otherwise. Total: $\mathcal L = \mathcal L_{CE} + \lambda_{wta}(\mathcal L_{branch} + \mathcal L_{router}) + \lambda_{bal}\mathcal L_{bal}$.
  Cost: $1 + L = 6$ output-head passes over the answer tokens per step (training only). Only possible at the end placement (`validate`).
- **Load balancing (`sandbox_balance`).** Switch-style $G \sum_g f_g P_g$ over the groups ($f_g$ = share of tokens whose top group is $g$, $P_g$ = mean group probability renormalised without $h$); 1 when balanced.
- **For v0.1.0** (`--wta`): the five candidates (h, R1–R4) are all scored; $\mathcal L_{router} = -\log \text{softmax}(s)_w$ trains the existing gate.
- **Diagnostics:** `wta_win_h`, `wta_router_acc`, `wta_gain` (CE of $h$ minus CE of the winner, ≥ 0), `balance`; `cand_cos` now compares the proposed *changes* (it compared the whole candidates, which share $h$ and always read 0.98–1.0).

## Size (measured with `addon_params()` on SmolLM2-135M)

| Part | Parameters |
|---|---|
| 4 groups × 5 branches | 4 × 6,227,280 = 24,909,120 |
| router (both levels) | 28,825 |
| text read (query, key, norm) | 664,128 |
| insertion-site norms | 1,728 |
| **sandbox v0.2.0** | **25,603,801** (v0.1.0: 23,686,785) |
| whole model | 160,118,809 |

## Configuration and commands

`configs/ekdant_v0.2.0.json` = `ekdant_v0.1.0.json` + `sandbox_version "0.2.0"`, `sandbox_wta 1.0`, `sandbox_balance 0.01` (both arms; `--variant` decides). Flags: `--wta W`, `--balance W`. Runs: `run.md` A3u. `gen_eval candidates` supports only v0.1.0.

## Honest limits

- Still one pass per word: no extra thinking steps and no knowledge from outside. What it adds is specialised correction plus a selection trained on what is actually right.
- 20 branches share the same training data; a branch that rarely wins learns little.
- Router quality bounds the gain at test time; the logged router accuracy shows it.

## Connections
- v0.1.0: [30_L2_v6_Roles_Spec.md](30_L2_v6_Roles_Spec.md)
- Runbook: [../run.md](../run.md) A3u
