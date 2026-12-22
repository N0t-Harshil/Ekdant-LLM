# run.md — Ekdant operations runbook

How to **install, train, resume, test and benchmark** Ekdant, from a clean
machine to a number you can quote. All commands run from `09-Code/` unless
stated otherwise.

There are two experiments in the code:

| | **v2 — current** (Part A) | v1 — from-scratch pilot (Part B) |
|---|---|---|
| backbone | pretrained **SmolLM2-135M** | 43.53M model trained from scratch |
| arms | `baseline`, `sandbox` (+19.59M L2) | `baseline`, `sandbox` |
| data | PubMedQA → MedQuAD (write the answer) | MedMCQA → MedQA (pick A–D) |
| main number | reference-answer perplexity on the MedQuAD benchmark half | letter accuracy on `medqa_bench` |
| start with | `python -m ekdant.train --task gen …` | `python -m ekdant.train …` (`--task mcq` is the default) |

v1 is kept so its results can be reproduced: every v1 result sat at the
majority-letter rate (T27), which is why v2 exists — see
[30_Design_v2](07-Management/30_Design_v2_Pretrained_Backbone.md).

---

# Part A — v2: pretrained backbone, generative medical QA

## A1. Quick start

```bash
git clone https://github.com/N0t-Harshil/Ekdant-LLM.git
cd Ekdant-LLM/09-Code
pip install -e .[dev]               # trailing dot matters; installs transformers too
python -m pytest                    # all tests must pass (CPU, no downloads)
# alternative, dependencies only: pip install -r requirements.txt
```

**Requirements** (`09-Code/requirements.txt`, identical to `pyproject.toml`):

| package | pin | why |
|---|---|---|
| `torch` | `>=2.2` | the pod runs **2.2.2+cu121** (CUDA 12.2 driver); newer works too |
| `transformers` | `>=4.45,<5` | **5.x needs PyTorch ≥ 2.6** and silently disables its models on 2.2.2 (T30); 4.57.6 is what the pin installs |
| `datasets` | `>=2.19,<5` | 5.x needs pyarrow ≥ 24 → numpy ≥ 2, which breaks numpy-1.x conda images |
| `pyarrow` | `>=12,<21` | same reason |
| `tokenizers` | `>=0.19` | v1 BPE tokenizer and SmolLM2's |
| `pytest` | `>=8` | tests (`[dev]` extra) |

The same list is in `09-Code/requirements.txt` and `pyproject.toml`
(`tests/test_requirements.py` fails if they drift apart). Tested combinations,
all tests green plus a real-SmolLM2 smoke run: **PyTorch 2.2.2 + transformers
4.57.6** (datasets 4.0.0, pyarrow 20.0.0, tokenizers 0.22.2, numpy 1.26.4 — a
mirror of the pod) and PyTorch 2.9.0 on the development machine.

The first real run downloads SmolLM2-135M (~270 MB), PubMedQA `pqa_artificial`
(~233 MB) and MedQuAD (~9 MB) into the Hugging Face cache; later runs read the
cache offline.

**Config files:** `configs/v2_baseline.json` and `configs/v2_sandbox.json`,
identical except `"addon"` (`none` / `sandbox`; a test enforces this). Each run
loads `configs/v2_<variant>.json` automatically; `--config` overrides it, and a
config whose `addon` does not match `--variant` is refused.

**Hugging Face token (optional).** SmolLM2-135M, PubMedQA and MedQuAD are
public, so no token is needed; one only avoids anonymous download rate limits.
Both configs point to a token **file**, never the token itself:

```bash
echo "hf_xxxxxxxxxxxxxxxx" > configs/hf_token.txt   # from 09-Code/; git-ignored
```

The run reads the first line, exports it as `HF_TOKEN` and logs only where it
came from (`hugging face token: file`). An `HF_TOKEN` environment variable
takes priority. The token is never written to the log, `last.pt` or
`results.json` (tested), and `.gitignore` keeps `hf_token.txt` out of git —
never put a token in a `.json` config, because the config is saved into every
checkpoint and results file and would be pushed to GitHub.

## A2. What one run does

```
zero-shot      score the untrained arm on every evaluation set (the floor)
phase 1        PubMedQA: question + abstract → write the conclusion
               (209,269 rows; 2,000 held out, scored every 25 % of the epoch)
phase 2        MedQuAD fine-tune half: question → write the answer
               (10 % of its questions held back to pick the best checkpoint)
final          better of best.pt / last.pt on that 10 % → score the MedQuAD
               benchmark half ONCE + the PubMedQA held-out rows again
```

MedQuAD is split by **unique question** (16,407 rows, 14,345 questions): every
row sharing a question lands in the same half, so no benchmark answer leaks
into training. The split, the hold-out, the data order and the starting
weights are identical for both arms; L2 starts as a no-op (its gate is 0),
so at step 0 both arms give the backbone's exact output.

| arm (`--variant`) | added on top of SmolLM2 | added params |
|---|---|---|
| `baseline` | nothing | 0 |
| `sandbox` | L2: 4 trajectories, 4 debate rounds (4× MLP), 8 anchored descent steps, gated residual | 19.59M |

The comparison is architecture-matched, not parameter-matched: the sandbox arm
has 19.59M more parameters and does more work per token. Say so next to every
number.

## A3u. Sandbox v0.2.0 (branch tree) and outcome-trained selection (T67) — built, not yet trained

**What (2026-12-22, note [31](04-Model-DeepDive/31_Sandbox_v0.2.0_Branch_Tree.md)):**
v0.2.0 replaces the four named reviewers by 4 groups x 5 specialist branches
and a two-level router; per answer token the candidate whose own output
predicts the next token best wins, the winner is trained most and the router
learns to pick it (`--wta`). The same outcome training can be switched on for
v0.1.0. Both need the end placement. 25,603,801 add-on parameters.

**Why:** v0.1.0's judge only learned from the mixture's loss, and the first
finished run (`v010_end_s17`, A3t) looks like extra capacity fitted to
MedQuAD (sandbox off: MedQuAD 3.666 -> 3.831, MedLFQA 6.937 -> 6.861).

**Runs (Colab T4, same settings as A3t, one seed):** the baseline (missing so
far), v0.1.0 + outcome training, v0.2.0. Compare all against the baseline;
`v010_end_s17` (v0.1.0 without outcome training) is the reference for what
outcome training adds.

```bash
T4="--task gen --stage1 reasoning --medlfqa --batch-size 2 --grad-accum 16 --epochs 1 --ft-epochs 3 --min-free-gb 10 --log-every 20 --gen-batch 8"
python -m ekdant.train $T4 --config configs/ekdant_v0.1.0.json --variant baseline --out $RUNS/v010_base_s17
python -m ekdant.train $T4 --config configs/ekdant_v0.1.0.json --variant sandbox --addon-layer -1 --l2-warmup 200 --wta 1.0 --out $RUNS/v011_wta_s17
python -m ekdant.train $T4 --config configs/ekdant_v0.2.0.json --variant sandbox --addon-layer -1 --l2-warmup 200 --out $RUNS/v020_end_s17
python -m ekdant.gen_eval compare $RUNS/v010_base_s17 $RUNS/v010_end_s17 $RUNS/v011_wta_s17 $RUNS/v020_end_s17
```

Watch in the log: `h=` (how often the original wins), `acc=` (router picks
the winner), `gain=` (winner better than the original, in nats), `balance=`
(1 = groups used evenly). Outcome scoring adds 5-6 output-head passes over the
answer tokens per step, so these runs are slower than A3t's.

## A3t. Ekdant v0.1.0: the sandbox v0.1.0 and the text-generation protocol (T64) — built, not yet trained

**What changed (2026-11-18, spec [30](04-Model-DeepDive/30_L2_v6_Roles_Spec.md), plan [30a](04-Model-DeepDive/30a_L2_v6_Roles_Plan.md)):**
the sandbox v0.1.0 keeps the model's own state as candidate 0 and builds four
role proposals (R1 explore, R2 consistency, R3 uncertainty, R4 best-supported),
lets them read each other once, and a learned gate weighs the five per token.
It runs at one insertion point chosen by `--addon-layer` (after decoder layer
k, or -1 = after the final norm). Measured size: 23,686,785 add-on parameters
(v0.0.5: 19,594,944). The multiple-choice benchmarks are no longer used for
v0.1.0: stage 1 is medical reasoning text (`--stage1 reasoning`,
medical-o1-reasoning-SFT, question -> reasoning -> final answer; rows longer
than 768 answer tokens are dropped, not cut: `max_answer` is 768 in this
config, which keeps 94.4 % of the 19,704 rows; 512 kept 41.4 %), stage 2 is MedQuAD as before,
and the benchmark is **MedLFQA** (`--medlfqa`): reference-answer perplexity,
ROUGE-L / F1 and the factuality of 1,000 generated answers (comprehensiveness,
hallucination; judged by `pritamdeka/PubMedBERT-MNLI-MedNLI`). MedLFQA's
questions are removed from all training data. Both arms use the one config
`configs/ekdant_v0.1.0.json`; only `--variant` (and `--addon-layer`) differ.

**Phase 3 — sanity run (one seed, end placement and layer 20, SmolLM2 frozen
for the first 200 steps).** The v0.1.0 stage 1 is small (about 16,700
training rows, about 520 optimiser steps at batch 32), so a 2,000-step warm-up
would freeze SmolLM2 for the whole of stage 1; 200 steps is about 40 %. It must train without non-finite steps, every
role must get a gradient (`gr=` in the log, five non-zero numbers), the gate
must not pick one candidate everywhere (`sel=` = how often each of h / R1 /
R2 / R3 / R4 wins; `H=` = gate entropy, ln 5 = 1.609 is "undecided"), and the
candidates must not be identical (`cand_cos` in `results.json` history).
The warm-up gives the sandbox arms fewer full-model steps than the baseline,
so Phase 3 is a health check, **not** the comparison; the comparison is
Phase 4.

```bash
cd ~/work/Ekdant-LLM && git pull && cd 09-Code
python -m pytest -q > pytest.log 2>&1; echo "pytest exit $?"; tail -1 pytest.log
FLAGS="--task gen --batch-size 8 --grad-accum 4 --epochs 1 --ft-epochs 3 --min-free-gb 30 --stage1 reasoning --medlfqa --config configs/ekdant_v0.1.0.json"
CUDA_VISIBLE_DEVICES=1 nohup python -m ekdant.train $FLAGS --variant baseline --out runs/v010_base_s17 > v010_base_s17.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 nohup python -m ekdant.train $FLAGS --variant sandbox --addon-layer -1 --l2-warmup 200 --out runs/v010_end_s17 > v010_end_s17.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 nohup python -m ekdant.train $FLAGS --variant sandbox --addon-layer 20 --l2-warmup 200 --out runs/v010_l20_s17 > v010_l20_s17.log 2>&1 &
```

Then compare and run the candidate ablation (which candidate carries the
change; `candidates.json` in the run):

```bash
python -m ekdant.gen_eval compare runs/v010_base_s17 runs/v010_end_s17 runs/v010_l20_s17
python -m ekdant.gen_eval candidates runs/v010_end_s17 --gpu 0
python -m ekdant.gen_eval candidates runs/v010_l20_s17 --gpu 0
```

**Phase 4 — placement study (only after Phase 3 is healthy).** One sandbox
per run, the same config, seed, data and flags; only `--addon-layer`
changes: after layers 5, 10, 15, 20, 25 and the end (-1). One seed first,
then three seeds (17, 23, 31) for the best two depths. No warm-up here: the
whole model trains from step 0, exactly like the baseline arm (fairness,
RULES §0.4; the sandbox starts as a no-op, so step 0 equals SmolLM2).

```bash
for L in 5 10 15 20 25 end; do
  D=$L; [ "$L" = end ] && D=-1
  CUDA_VISIBLE_DEVICES=<free gpu> nohup python -m ekdant.train $FLAGS --variant sandbox --addon-layer $D --out runs/v010_p${L}_s17 > v010_p${L}_s17.log 2>&1 &
done
python -m ekdant.gen_eval compare runs/v010_base_s17 runs/v010_p5_s17 runs/v010_p10_s17 runs/v010_p15_s17 runs/v010_p20_s17 runs/v010_p25_s17 runs/v010_pend_s17
```

**Phase 5 — role objectives, one at a time (only after Phase 4).** At the
best depth (the candidate loss only at the end), each objective alone
against the same run without it, same seed:

```bash
BEST="--variant sandbox --addon-layer -1"
CUDA_VISIBLE_DEVICES=1 nohup python -m ekdant.train $FLAGS $BEST --r3-loss 0.1 --out runs/v010_r3_s17 > v010_r3_s17.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 nohup python -m ekdant.train $FLAGS $BEST --cand-loss 0.1 --out runs/v010_cand_s17 > v010_cand_s17.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 nohup python -m ekdant.train $FLAGS $BEST --explore 0.05 --explore-steps 200 --out runs/v010_explore_s17 > v010_explore_s17.log 2>&1 &
```

The log shows each term (`r3=`, `cand=`, `entropy=`). Weights 0.1 / 0.1 /
0.05 are first settings, not tuned; the candidate loss adds about four
output-layer passes over the answer tokens per step.

**On Google Colab with a T4 (2026-11-26, no pod access).** The T4 has 16 GB
and no native bf16, so it trains in float32 (T66) and needs a smaller batch:
`--batch-size 2 --grad-accum 16` (same effective batch 32; **every arm of a
comparison must use the same setting**) and `--min-free-gb 10`. Keep `--out`
on Google Drive; after a disconnect, rerun with `--resume`. A TPU (v5e) is not
supported: the code is CUDA-only. Measure memory and speed first with a short
run (`--limit 200`) before the full runs.

A depth counts as better only if its MedLFQA perplexity CI against
`v010_base` excludes 0 **and** comprehensiveness or hallucination improves
with a CI that excludes 0; perplexity alone is not reasoning (RULES §1).

## A3s. Pair loss on the flipped pairs (T63) — done, results in A7n

**Step 0 — finish A3r.** The MCQ benchmark is missing for four A3r runs
(`mcq_evbase_s23/_s31`, `mcq_ev5_s31` were empty, `mcq_ev5_s23.log` was not
there), so `gain_ev.md` failed (`runs/evbase_s23/mcq.json` not found).
`reason_ev.md` is complete. First check nothing is still running
(`ps aux | grep ekdant | grep -v grep`), then:

```bash
cd ~/work/Ekdant-LLM && git pull && cd 09-Code
for r in evbase_s17 evbase_s23 evbase_s31 ev5_s17 ev5_s23 ev5_s31; do [ -f runs/$r/mcq.json ] || echo "missing $r"; done
CUDA_VISIBLE_DEVICES=2 nohup bash -c "
[ -f runs/evbase_s23/mcq.json ] || python -m ekdant.gen_eval mcq runs/evbase_s23 > mcq_evbase_s23.log 2>&1;
[ -f runs/evbase_s31/mcq.json ] || python -m ekdant.gen_eval mcq runs/evbase_s31 > mcq_evbase_s31.log 2>&1" > /dev/null 2>&1 &
CUDA_VISIBLE_DEVICES=3 nohup bash -c "
[ -f runs/ev5_s23/mcq.json ] || python -m ekdant.gen_eval mcq runs/ev5_s23 > mcq_ev5_s23.log 2>&1;
[ -f runs/ev5_s31/mcq.json ] || python -m ekdant.gen_eval mcq runs/ev5_s31 > mcq_ev5_s31.log 2>&1" > /dev/null 2>&1 &
```

When both are done, run the two `gain` lines of A3r again (`gain_ev.md`,
`gain_ev_vs_old.md`). `evbase_s17.log` was overwritten by a second launch
("last.pt exists"); its run is fine, the training numbers are in
`runs/evbase_s17/results.json`.

**Why the pair loss (A7m):** with `--evidence` both arms follow flipped
evidence on 79-80 % of the test-3 questions, but L2 adds nothing (ev5 -
evbase: test 3 +1.22, CI includes 0; test 2 -1.07\*). Plain cross-entropy
trains each row of a pair alone. PairCFR (Qiu et al., ACL 2024) shows that
counterfactual pairs help more when a loss looks at both rows together.

**What `--pair-loss W` changes (stage 1 only, needs `--evidence`):** the
two rows of every flipped pair go into the same batch (`pair_order`), and
the loss adds `W * softplus(m_no_row - m_yes_row)`, where `m = logit(yes) -
logit(no)` at the first answer token. It is near 0 when the answer flips
with the evidence and log 2 = 0.69 when both versions get the same answer.
It uses the logits the forward already computed: **no extra forward pass,
same cost**. W = 1.0 (same scale as the token loss). Both arms get it.

**The comparison:** `pair5` against `pairbase` (does L2 help, same data
and loss) and `pairbase` against `evbase` (does the pair loss help).
Test 3 is trained-like for these runs (the same kind of flip, other
questions); **test 2 ("uses the abstract") is the unseen check**.

```bash
cd ~/work/Ekdant-LLM/09-Code
python -m pytest -q > pytest.log 2>&1; echo "pytest exit $?"; tail -1 pytest.log    # exit 0, 346 passed
FLAGS="--task gen --batch-size 8 --grad-accum 4 --epochs 1 --ft-epochs 3 --min-free-gb 30 --evidence --pair-loss 1.0"
V5="--variant sandbox --config configs/v5_final.json"
BASE="--variant baseline --config configs/v2_baseline.json"

CUDA_VISIBLE_DEVICES=0 nohup bash -c "
python -m ekdant.train $FLAGS $BASE --out runs/pairbase_s17 > pairbase_s17.log 2>&1;
python -m ekdant.gen_eval mcq runs/pairbase_s17 > mcq_pairbase_s17.log 2>&1;
python -m ekdant.train $FLAGS --seed 31 $V5 --out runs/pair5_s31 > pair5_s31.log 2>&1;
python -m ekdant.gen_eval mcq runs/pair5_s31 > mcq_pair5_s31.log 2>&1" > /dev/null 2>&1 &
CUDA_VISIBLE_DEVICES=1 nohup bash -c "
python -m ekdant.train $FLAGS $V5 --out runs/pair5_s17 > pair5_s17.log 2>&1;
python -m ekdant.gen_eval mcq runs/pair5_s17 > mcq_pair5_s17.log 2>&1;
python -m ekdant.train $FLAGS --seed 31 $BASE --out runs/pairbase_s31 > pairbase_s31.log 2>&1;
python -m ekdant.gen_eval mcq runs/pairbase_s31 > mcq_pairbase_s31.log 2>&1" > /dev/null 2>&1 &
CUDA_VISIBLE_DEVICES=2 nohup bash -c "
python -m ekdant.train $FLAGS --seed 23 $BASE --out runs/pairbase_s23 > pairbase_s23.log 2>&1;
python -m ekdant.gen_eval mcq runs/pairbase_s23 > mcq_pairbase_s23.log 2>&1" > /dev/null 2>&1 &
CUDA_VISIBLE_DEVICES=3 nohup bash -c "
python -m ekdant.train $FLAGS --seed 23 $V5 --out runs/pair5_s23 > pair5_s23.log 2>&1;
python -m ekdant.gen_eval mcq runs/pair5_s23 > mcq_pair5_s23.log 2>&1" > /dev/null 2>&1 &
```

Run each command **once** (a second launch stops with "last.pt exists" and
overwrites the log). Check after a few minutes: each log shows `evidence
data (T61): ...` and the step lines show `pair=...` (falling below 0.69).
`grep -l Traceback pair*.log mcq_pair*.log` must print nothing.

**When `ps aux | grep ekdant | grep -v grep` prints nothing:**

```bash
EB="runs/evbase_s17 runs/evbase_s23 runs/evbase_s31"
E5="runs/ev5_s17 runs/ev5_s23 runs/ev5_s31"
PB="runs/pairbase_s17 runs/pairbase_s23 runs/pairbase_s31"
P5="runs/pair5_s17 runs/pair5_s23 runs/pair5_s31"
CUDA_VISIBLE_DEVICES=1 nohup bash -c "
python -m ekdant.gen_eval reason --baseline $PB --model pair5 $P5 --markdown reason_pair.md > reason_pair.log 2>&1;
python -m ekdant.gen_eval reason --baseline $EB --model ev5 $E5 --model pairbase $PB --model pair5 $P5 --markdown reason_pair_vs_ev.md > reason_pair_vs_ev.log 2>&1;
python -m ekdant.gen_eval gain --baseline $PB --model pair5 $P5 --markdown gain_pair.md > gain_pair.log 2>&1;
python -m ekdant.gen_eval gain --baseline $EB --model ev5 $E5 --model pairbase $PB --model pair5 $P5 --markdown gain_pair_vs_ev.md > gain_pair_vs_ev.log 2>&1" > /dev/null 2>&1 &
```

Bring back the four `.md` files and every `pair*.log` / `mcq_pair*.log`.
`reason_pair.md` answers the L2 question (pair5 against pairbase).

## A3r. Train the decision from the evidence (T61) — done, results in A7m

**Why (step 1, checked on the data, 2026-11-09):** the PubMedQA training set
`pqa_artificial` has 211,269 rows: **196,144 yes (92.8 %), 15,125 no, no
maybe**. And the training target was only the conclusion text: the model
never learned to write "yes" or "no" after `Answer:`, which is exactly the
word the PubMedQA benchmark scores. So the PubMedQA answer was a side
effect of conclusion writing, and L2 learned a preference (A7l), not a
decision from the evidence.

**What `--evidence` changes (stage 1 only; MedQuAD and every benchmark stay
the same):**

| Rows | Prompt | Target | Count (seed 17) |
|---|---|---|---|
| balanced | question + abstract | `yes. <conclusion>` / `no. <conclusion>` | 29,934 (every "no" row + as many "yes") |
| flipped pairs | question + the conclusion only | `yes` / `no` | 2 × 45,774: the conclusion as written → its label, and flipped by one negation → the other label |

The pairs make "always yes" or "always no" score exactly 50 %: only a model
that reads the evidence can get both right. The flip is `flip_conclusion`
from the reasoning tests (T59), applied to the **training** conclusions;
the 1,000 PubMedQA benchmark questions are dropped from training (none of
them is in `pqa_artificial`, checked). Stage 1 is about a fifth of the old
text (121,482 rows, mostly short), so it is faster.

**The comparison:** both arms get the same new data. `evbase` = SmolLM2
with `--evidence`, no L2; `ev5` = v5 with `--evidence`. Three seeds each.
**L2 helps the model reason from evidence only if `ev5` beats `evbase` with
a starred gain on test 2 ("uses the abstract") and test 3 ("follows the
evidence").** If both arms improve equally, the data helped and L2 did not.
Note: test 3 is no longer unseen for these runs (the same kind of flip is
trained, on other questions); test 2 is unchanged.

```bash
cd ~/work/Ekdant-LLM && git pull && cd 09-Code
python -m pytest -q > pytest.log 2>&1; echo "pytest exit $?"; tail -1 pytest.log    # exit 0, 338 passed
FLAGS="--task gen --batch-size 8 --grad-accum 4 --epochs 1 --ft-epochs 3 --min-free-gb 30 --evidence"
V5="--variant sandbox --config configs/v5_final.json"
BASE="--variant baseline --config configs/v2_baseline.json"

CUDA_VISIBLE_DEVICES=0 nohup bash -c "
python -m ekdant.train $FLAGS $BASE --out runs/evbase_s17 > evbase_s17.log 2>&1;
python -m ekdant.gen_eval mcq runs/evbase_s17 > mcq_evbase_s17.log 2>&1;
python -m ekdant.train $FLAGS --seed 31 $V5 --out runs/ev5_s31 > ev5_s31.log 2>&1;
python -m ekdant.gen_eval mcq runs/ev5_s31 > mcq_ev5_s31.log 2>&1" > /dev/null 2>&1 &
CUDA_VISIBLE_DEVICES=1 nohup bash -c "
python -m ekdant.train $FLAGS $V5 --out runs/ev5_s17 > ev5_s17.log 2>&1;
python -m ekdant.gen_eval mcq runs/ev5_s17 > mcq_ev5_s17.log 2>&1;
python -m ekdant.train $FLAGS --seed 31 $BASE --out runs/evbase_s31 > evbase_s31.log 2>&1;
python -m ekdant.gen_eval mcq runs/evbase_s31 > mcq_evbase_s31.log 2>&1" > /dev/null 2>&1 &
CUDA_VISIBLE_DEVICES=2 nohup bash -c "
python -m ekdant.train $FLAGS --seed 23 $BASE --out runs/evbase_s23 > evbase_s23.log 2>&1;
python -m ekdant.gen_eval mcq runs/evbase_s23 > mcq_evbase_s23.log 2>&1" > /dev/null 2>&1 &
CUDA_VISIBLE_DEVICES=3 nohup bash -c "
python -m ekdant.train $FLAGS --seed 23 $V5 --out runs/ev5_s23 > ev5_s23.log 2>&1;
python -m ekdant.gen_eval mcq runs/ev5_s23 > mcq_ev5_s23.log 2>&1" > /dev/null 2>&1 &
```

Check after a few minutes: each log shows `evidence data (T61): balanced=...
flip_pairs=... rows=... excluded=0` and `rows pubmedqa=...` near 121,000.
`grep -l Traceback ev*.log mcq_ev*.log` must print nothing.

**When `ps aux | grep ekdant | grep -v grep` prints nothing:**

```bash
EB="runs/evbase_s17 runs/evbase_s23 runs/evbase_s31"
E5="runs/ev5_s17 runs/ev5_s23 runs/ev5_s31"
B0="runs/v22_baseline runs/v22s23_baseline runs/v5_baseline_s31"
V5R="runs/v22_end runs/v22s23_end runs/v5_s31"
CUDA_VISIBLE_DEVICES=1 nohup bash -c "
python -m ekdant.gen_eval gain --baseline $EB --model ev5 $E5 --markdown gain_ev.md > gain_ev.log 2>&1;
python -m ekdant.gen_eval gain --baseline $B0 --model v5 $V5R --model evbase $EB --model ev5 $E5 --markdown gain_ev_vs_old.md > gain_ev_vs_old.log 2>&1;
python -m ekdant.gen_eval reason --baseline $EB --model ev5 $E5 --markdown reason_ev.md > reason_ev.log 2>&1;
python -m ekdant.gen_eval reason --baseline $B0 --model v5 $V5R --model evbase $EB --model ev5 $E5 --markdown reason_ev_vs_old.md > reason_ev_vs_old.log 2>&1" > /dev/null 2>&1 &
```

Bring back `gain_ev.md`, `gain_ev_vs_old.md`, `reason_ev.md`,
`reason_ev_vs_old.md` and every `ev*.log` / `mcq_ev*.log`. `reason_ev.md` is
the answer: ev5 against evbase. `*_vs_old.md` show what the new data did to
each arm against the old baseline.

## A3q. Train L2 first, then the whole model or LoRA (T44 warm-up, T60) — done, results in A7l

**The idea (author, 2026-11-08):** so far L2 and SmolLM2 learned together
from step 0, so L2 started random and the layers after it had to cope with
it while they changed too. Here **L2 learns alone first** (`--l2-warmup
2000`: SmolLM2 frozen for the first 2,000 of the 6,540 PubMedQA steps). The
layers after L2 cannot change, so L2 has to learn to give them what they
already accept. Then stage 2:

| Run | Where L2 sits | Stage 2 (after step 2,000) | Compare against |
|---|---|---|---|
| `midwarm` | after layer 20 (`configs/v2_sandbox.json`, the v22_mid recipe) | whole model | v22_mid (no warm-up: PubMedQA +0.9, average +0.5\*) |
| `v5warm` | end (v5) | whole model | v5 (PubMedQA +2.07\*) |
| `midlora` | after layer 20 | L2 + LoRA r=16 (SmolLM2's own weights never change) | `midwarm` |
| `v5lora` | end (v5) | L2 + LoRA r=16 | `v5warm` |
| `lora_baseline` | no L2 (`configs/v2_baseline.json`) | LoRA r=16 from step 0 (no L2, so nothing to warm up) | the fair baseline for `midlora` / `v5lora` (author's request, 2026-11-08) |

LoRA (T60): rank-16 adapters on every attention and MLP projection, scale
alpha 32, at `--lr 2e-4` (adapters need a larger LR than full
fine-tuning's 5e-5; it applies only to the adapters). While L2 warms up the
adapters wait too. Every run is scored on both benchmarks by `mcq`:
multiple choice (MedMCQA, MedQA, PubMedQA) and written answers against the
original (MedQuAD ROUGE-L / F1 and perplexity, MedMCQA explanations,
PubMedQA conclusions).

```bash
cd ~/work/Ekdant-LLM && git pull && cd 09-Code
python -m pytest -q                          # 338 passed
FLAGS="--task gen --batch-size 8 --grad-accum 4 --epochs 1 --ft-epochs 3 --min-free-gb 30"
V5="--variant sandbox --config configs/v5_final.json"
MID="--variant sandbox --config configs/v2_sandbox.json"
W="--l2-warmup 2000"
LORA="--lora-r 16 --lora-alpha 32 --lr 2e-4"
CUDA_VISIBLE_DEVICES=2 nohup bash -c "
python -m ekdant.train $FLAGS $MID $W --out runs/midwarm_s17 > midwarm_s17.log 2>&1;
python -m ekdant.gen_eval mcq runs/midwarm_s17 > mcq_midwarm_s17.log 2>&1;
python -m ekdant.train $FLAGS --seed 23 $MID $W --out runs/midwarm_s23 > midwarm_s23.log 2>&1;
python -m ekdant.gen_eval mcq runs/midwarm_s23 > mcq_midwarm_s23.log 2>&1;
python -m ekdant.train $FLAGS $MID $W $LORA --out runs/midlora_s17 > midlora_s17.log 2>&1;
python -m ekdant.gen_eval mcq runs/midlora_s17 > mcq_midlora_s17.log 2>&1;
python -m ekdant.train $FLAGS --seed 23 $MID $W $LORA --out runs/midlora_s23 > midlora_s23.log 2>&1;
python -m ekdant.gen_eval mcq runs/midlora_s23 > mcq_midlora_s23.log 2>&1" > /dev/null 2>&1 &
CUDA_VISIBLE_DEVICES=3 nohup bash -c "
python -m ekdant.train $FLAGS --seed 31 $MID $W --out runs/midwarm_s31 > midwarm_s31.log 2>&1;
python -m ekdant.gen_eval mcq runs/midwarm_s31 > mcq_midwarm_s31.log 2>&1;
python -m ekdant.train $FLAGS $V5 $W --out runs/v5warm_s17 > v5warm_s17.log 2>&1;
python -m ekdant.gen_eval mcq runs/v5warm_s17 > mcq_v5warm_s17.log 2>&1;
python -m ekdant.train $FLAGS --seed 31 $MID $W $LORA --out runs/midlora_s31 > midlora_s31.log 2>&1;
python -m ekdant.gen_eval mcq runs/midlora_s31 > mcq_midlora_s31.log 2>&1;
python -m ekdant.train $FLAGS $V5 $W $LORA --out runs/v5lora_s17 > v5lora_s17.log 2>&1;
python -m ekdant.gen_eval mcq runs/v5lora_s17 > mcq_v5lora_s17.log 2>&1" > /dev/null 2>&1 &
CUDA_VISIBLE_DEVICES=0 nohup bash -c "
python -m ekdant.train $FLAGS --seed 23 $V5 $W --out runs/v5warm_s23 > v5warm_s23.log 2>&1;
python -m ekdant.gen_eval mcq runs/v5warm_s23 > mcq_v5warm_s23.log 2>&1;
python -m ekdant.train $FLAGS --seed 31 $V5 $W --out runs/v5warm_s31 > v5warm_s31.log 2>&1;
python -m ekdant.gen_eval mcq runs/v5warm_s31 > mcq_v5warm_s31.log 2>&1;
python -m ekdant.train $FLAGS --seed 23 $V5 $W $LORA --out runs/v5lora_s23 > v5lora_s23.log 2>&1;
python -m ekdant.gen_eval mcq runs/v5lora_s23 > mcq_v5lora_s23.log 2>&1;
python -m ekdant.train $FLAGS --seed 31 $V5 $W $LORA --out runs/v5lora_s31 > v5lora_s31.log 2>&1;
python -m ekdant.gen_eval mcq runs/v5lora_s31 > mcq_v5lora_s31.log 2>&1" > /dev/null 2>&1 &
```

The LoRA baseline, on GPU 1 beside the A3p reasoning job (both are small):

```bash
CUDA_VISIBLE_DEVICES=1 nohup bash -c "
python -m ekdant.train $FLAGS --variant baseline --config configs/v2_baseline.json $LORA --out runs/lora_baseline_s17 > lora_baseline_s17.log 2>&1;
python -m ekdant.gen_eval mcq runs/lora_baseline_s17 > mcq_lora_baseline_s17.log 2>&1;
python -m ekdant.train $FLAGS --seed 23 --variant baseline --config configs/v2_baseline.json $LORA --out runs/lora_baseline_s23 > lora_baseline_s23.log 2>&1;
python -m ekdant.gen_eval mcq runs/lora_baseline_s23 > mcq_lora_baseline_s23.log 2>&1;
python -m ekdant.train $FLAGS --seed 31 --variant baseline --config configs/v2_baseline.json $LORA --out runs/lora_baseline_s31 > lora_baseline_s31.log 2>&1;
python -m ekdant.gen_eval mcq runs/lora_baseline_s31 > mcq_lora_baseline_s31.log 2>&1" > /dev/null 2>&1 &
```

Note: the baseline's adapters learn for the whole PubMedQA stage, while in
`midlora` / `v5lora` they wait for the 2,000 warm-up steps (L2 learns
alone then); the baseline has no L2 to warm up.

Each log shows `L2 warm-up - SmolLM2 frozen`
at step 0 and `L2 warm-up done` at step 2,000; the LoRA logs show
`lora_r=16` and `trainable=` far below `total=` on the params line. **First
sign to watch:** during the 2,000 frozen steps the loss can only fall if L2
itself helps; if it stays flat, L2 cannot add anything to a fixed SmolLM2.

**When `ps aux | grep ekdant | grep -v grep` prints nothing:**

```bash
python -m ekdant.gen_eval gain --baseline runs/v22_baseline runs/v22s23_baseline runs/v5_baseline_s31 \
    --model v5 runs/v22_end runs/v22s23_end runs/v5_s31 \
    --model v5warm runs/v5warm_s17 runs/v5warm_s23 runs/v5warm_s31 \
    --model v5lora runs/v5lora_s17 runs/v5lora_s23 runs/v5lora_s31 \
    --model midwarm runs/midwarm_s17 runs/midwarm_s23 runs/midwarm_s31 \
    --model midlora runs/midlora_s17 runs/midlora_s23 runs/midlora_s31 --markdown gain_warm.md
python -m ekdant.gen_eval gain --baseline runs/v22_end runs/v22s23_end runs/v5_s31 \
    --model v5warm runs/v5warm_s17 runs/v5warm_s23 runs/v5warm_s31 \
    --model v5lora runs/v5lora_s17 runs/v5lora_s23 runs/v5lora_s31 \
    --model midwarm runs/midwarm_s17 runs/midwarm_s23 runs/midwarm_s31 \
    --model midlora runs/midlora_s17 runs/midlora_s23 runs/midlora_s31 --markdown gain_warm_vs_v5.md
python -m ekdant.gen_eval reason --baseline runs/v22_baseline runs/v22s23_baseline runs/v5_baseline_s31 \
    --model v5 runs/v22_end runs/v22s23_end runs/v5_s31 \
    --model v5warm runs/v5warm_s17 runs/v5warm_s23 runs/v5warm_s31 \
    --model v5lora runs/v5lora_s17 runs/v5lora_s23 runs/v5lora_s31 \
    --model midwarm runs/midwarm_s17 runs/midwarm_s23 runs/midwarm_s31 \
    --model midlora runs/midlora_s17 runs/midlora_s23 runs/midlora_s31 --markdown reason_warm.md
python -m ekdant.gen_eval gain --baseline runs/lora_baseline_s17 runs/lora_baseline_s23 runs/lora_baseline_s31     --model v5lora runs/v5lora_s17 runs/v5lora_s23 runs/v5lora_s31     --model midlora runs/midlora_s17 runs/midlora_s23 runs/midlora_s31 --markdown gain_lora.md
python -m ekdant.gen_eval reason --baseline runs/lora_baseline_s17 runs/lora_baseline_s23 runs/lora_baseline_s31     --model v5lora runs/v5lora_s17 runs/v5lora_s23 runs/v5lora_s31     --model midlora runs/midlora_s17 runs/midlora_s23 runs/midlora_s31 --markdown reason_lora.md
```

Bring back `gain_warm.md`, `gain_warm_vs_v5.md`, `reason_warm.md`,
`gain_lora.md`, `reason_lora.md`, and every `midwarm*`, `midlora*`,
`v5warm*`, `v5lora*`, `lora_baseline*` log. Note: the baseline
is fully fine-tuned; a LoRA run that loses to it may lose because of LoRA,
not L2. So the LoRA runs are also compared with `lora_baseline` (same LoRA,
no L2: `gain_lora.md`), and with their full fine-tuning twins.

## A3p. Does L2 reason better? Three PubMedQA tests (T59) — done, results in A7l

Every result so far is % right and perplexity; none of it shows reasoning
(A7k: the explanations name the right answer no more often, MedQA does not
change). These three tests ask it directly, on the runs that already exist
(no training):

| Test | What it asks | Reasoning would show as |
|---|---|---|
| 1. Where the gain comes from | % right per true answer (yes / no / maybe) and how often each answer is chosen | gains on every answer, not only "chooses maybe / no more often" |
| 2. Without the abstract | the same 1,000 questions without the abstract; "uses the abstract" = % right with it minus without it | a starred gain in "uses the abstract" |
| 3. Flipped evidence | the authors' one-sentence conclusion is the only evidence, once as written and once with one negation added or removed ("does not improve" ↔ "does improve"; 164 yes/no questions); the right answer flips | a starred gain in "follows the evidence (right on both)" |

L2 reasons better from evidence only if tests 2 **and** 3 show a starred
gain. If not, the PubMedQA gain is not evidence of reasoning, and the thesis
says so.

```bash
cd ~/work/Ekdant-LLM && git pull && cd 09-Code
python -m pytest -q                          # 338 passed
CUDA_VISIBLE_DEVICES=1 nohup python -m ekdant.gen_eval reason \
    --baseline runs/v22_baseline runs/v22s23_baseline runs/v5_baseline_s31 \
    --model v5 runs/v22_end runs/v22s23_end runs/v5_s31 \
    --model v5drop runs/v5drop_s17 runs/v5drop_s23 runs/v5drop_s31 \
    --model v5out runs/v5out_s17 runs/v5out_s23 runs/v5out_s31 \
    --markdown reason_v5.md --flip-file reason_flips.md > reason_v5.log 2>&1 &
```

Each run is scored once (`reason.json` in its folder; ~2,300 questions x 3
answers, a few minutes per run, 12 runs). Bring back `reason_v5.md`,
`reason_flips.md` (every flipped conclusion, to check by hand) and
`reason_v5.log`.

## A3o. v5, the final model (= the v22 recipe): reproduce it, a third seed, L2 dropout (T57) and the output-scale fix (T58) — **done, results in A7k**

**Why:** v4 was not better than v22 (A7j), so we go back. **v5 =
`configs/v5_final.json`, an exact copy of v22's config**
(`v2_sandbox_final.json`; a test checks they are identical; none of the
v3/v4 additions is on). It is trained with the same flags as v22.

Three questions:

| # | runs | question |
|---|---|---|
| 1 | `v5_s17` | **does v22 reproduce?** Same config, same seed 17, today's code. GPU training is not bit-exact, so the numbers will differ a little; it reproduces if `gain_v5_repeat.md` shows no starred difference from `v22_end` |
| 2 | `v5_baseline_s31`, `v5_s31` | **a third seed**: the final number for the thesis is v5 vs the baseline on seeds 17, 23 and 31 (17 and 23 are the existing `v22_end` / `v22s23_end`, same config) |
| 3 | `v5drop_s17`, `v5drop_s23`, `v5drop_s31` | **L2 dropout, the new idea:** with `--l2-drop 0.3` L2 is switched off for 30 % of the training steps (chosen at random, fixed by the seed). Today the model hands part of its own job to L2 (v22: PubMedQA −6 points with L2 off, below its own baseline), so L2 replaces part of the model instead of adding to it. With dropout SmolLM2 must stay good alone, and L2 is only kept for what it adds on top. At test time L2 is always on |

**1. Start (each command once):**

```bash
cd ~/work/Ekdant-LLM && git pull && cd 09-Code
python -m pytest -q                          # 338 passed
ps aux | grep "ekdant" | grep -v grep        # must print nothing
nvidia-smi                                   # GPUs 1, 2, 3 >= 30 GB free (not GPU 0)
FLAGS="--task gen --batch-size 8 --grad-accum 4 --epochs 1 --ft-epochs 3 --min-free-gb 30"
V5="--variant sandbox --config configs/v5_final.json"
CUDA_VISIBLE_DEVICES=1 nohup bash -c "
python -m ekdant.train $FLAGS $V5 --out runs/v5_s17 > v5_s17.log 2>&1;
python -m ekdant.gen_eval mcq runs/v5_s17 > mcq_v5_s17.log 2>&1;
python -m ekdant.train $FLAGS --seed 31 --variant baseline --config configs/v2_baseline.json --out runs/v5_baseline_s31 > v5_baseline_s31.log 2>&1;
python -m ekdant.gen_eval mcq runs/v5_baseline_s31 > mcq_v5_baseline_s31.log 2>&1" > /dev/null 2>&1 &
CUDA_VISIBLE_DEVICES=2 nohup bash -c "
python -m ekdant.train $FLAGS $V5 --l2-drop 0.3 --out runs/v5drop_s17 > v5drop_s17.log 2>&1;
python -m ekdant.gen_eval mcq runs/v5drop_s17 > mcq_v5drop_s17.log 2>&1;
python -m ekdant.train $FLAGS --seed 31 $V5 --out runs/v5_s31 > v5_s31.log 2>&1;
python -m ekdant.gen_eval mcq runs/v5_s31 > mcq_v5_s31.log 2>&1" > /dev/null 2>&1 &
CUDA_VISIBLE_DEVICES=3 nohup bash -c "
python -m ekdant.train $FLAGS --seed 23 $V5 --l2-drop 0.3 --out runs/v5drop_s23 > v5drop_s23.log 2>&1;
python -m ekdant.gen_eval mcq runs/v5drop_s23 > mcq_v5drop_s23.log 2>&1;
python -m ekdant.train $FLAGS --seed 31 $V5 --l2-drop 0.3 --out runs/v5drop_s31 > v5drop_s31.log 2>&1;
python -m ekdant.gen_eval mcq runs/v5drop_s31 > mcq_v5drop_s31.log 2>&1" > /dev/null 2>&1 &
```

Each GPU runs two trainings and their benchmarks, one after another. Watch
with `tail v5_s17.log` etc.; in the `v5drop` logs `l2_dropped_steps` is in
`results.json` at the end (about 30 % of the steps).

**1b. The output-scale fix (T58) — start when a GPU is free** (after
one of the chains above, or at once on a fourth GPU with >= 30 GB free):

**What was wrong:** at the end L2's result `y` replaces the model's state
`h` through `h + g*(y - h)`. SmolLM2's final state has rms ~2.1 (its final
norm weights are ~1.8), but L2's output norm starts at 1, so `y` is about
half the model's size (0.48, measured on SmolLM2). Then `y - h` points
almost straight at `-h` (cosine 0.90): opening the gate mostly **shrinks
the model's own state** (flatter next-word scores) instead of adding what L2
computed. This is a likely reason why v22's gate stayed at ~0.02 for the
whole run (`|g|` 0.016–0.028 in `v22_end.log`). `configs/v5_out.json` = v5 +
`"sandbox_out_from_backbone": true`: L2's output norm starts as a copy of
SmolLM2's own final norm, so `y` has the model's size (0.89) and the
cosine drops to 0.75 (0.71 = unrelated vectors of equal size). Step 0 is
still exactly SmolLM2 (checked). v3/v4 had a related fix (`sandbox_aligned`),
but together with other changes, so its effect was never measured alone.

```bash
OUT="--variant sandbox --config configs/v5_out.json"
CUDA_VISIBLE_DEVICES=1 nohup bash -c "
python -m ekdant.train $FLAGS $OUT --out runs/v5out_s17 > v5out_s17.log 2>&1;
python -m ekdant.gen_eval mcq runs/v5out_s17 > mcq_v5out_s17.log 2>&1;
python -m ekdant.train $FLAGS --seed 23 $OUT --out runs/v5out_s23 > v5out_s23.log 2>&1;
python -m ekdant.gen_eval mcq runs/v5out_s23 > mcq_v5out_s23.log 2>&1;
python -m ekdant.train $FLAGS --seed 31 $OUT --out runs/v5out_s31 > v5out_s31.log 2>&1;
python -m ekdant.gen_eval mcq runs/v5out_s31 > mcq_v5out_s31.log 2>&1" > /dev/null 2>&1 &
```

(set `FLAGS` as in step 1 if this is a new terminal; change the GPU number
to the free one). Watch `|g|=` in `v5out_s17.log`: if the fix works, the
gate opens further than v22's ~0.02.

Also useful, 1 second: how far v22's own output norm moved from 1 during
training:

```bash
python -c "import torch; s=torch.load('runs/v22_end/best.pt',map_location='cpu',weights_only=False)['model']; w=s['addon.out_norm.weight']; g=s['addon.gate']; print('out_norm mean %.3f  gate mean|.| %.4f max %.3f' % (w.mean(), g.abs().mean(), g.abs().max()))"
```

**2. When `ps aux | grep ekdant | grep -v grep` prints nothing:**

```bash
python -m ekdant.gen_eval gain --baseline runs/v22_end --model v5_repeat runs/v5_s17 --markdown gain_v5_repeat.md
python -m ekdant.gen_eval gain --baseline runs/v22_baseline runs/v22s23_baseline runs/v5_baseline_s31 \
    --model v5 runs/v22_end runs/v22s23_end runs/v5_s31 \
    --model v5drop runs/v5drop_s17 runs/v5drop_s23 runs/v5drop_s31 \
    --model v5out runs/v5out_s17 runs/v5out_s23 runs/v5out_s31 --markdown gain_v5.md
python -m ekdant.gen_eval gain --baseline runs/v22_end runs/v22s23_end runs/v5_s31 \
    --model v5out runs/v5out_s17 runs/v5out_s23 runs/v5out_s31 --markdown gain_v5out_vs_v5.md
python -m ekdant.gen_eval gain --baseline runs/v22_end runs/v22s23_end runs/v5_s31 \
    --model v5drop runs/v5drop_s17 runs/v5drop_s23 runs/v5drop_s31 --markdown gain_v5drop_vs_v5.md
python -m ekdant.gen_eval mcq --compare --baseline v22_baseline --markdown leaderboard_v5_s17.md runs/v22_baseline runs/v22_end runs/v5_s17 runs/v5drop_s17 runs/v5out_s17 > /dev/null
python -m ekdant.gen_eval mcq --compare --baseline v22s23_baseline --markdown leaderboard_v5_s23.md runs/v22s23_baseline runs/v22s23_end runs/v5drop_s23 runs/v5out_s23 > /dev/null
python -m ekdant.gen_eval mcq --compare --baseline v5_baseline_s31 --markdown leaderboard_v5_s31.md runs/v5_baseline_s31 runs/v5_s31 runs/v5drop_s31 runs/v5out_s31 > /dev/null
```

Bring back the four `gain_*.md`, the three `leaderboard_v5_*.md`, every
`v5*.log` and `mcq_v5*.log`, and the output of the one-line `out_norm` check.

**Decision:** (1) v22 reproduces if `gain_v5_repeat.md` has no starred row
on PubMedQA or the average. (2) The thesis result is v5 in `gain_v5.md`
(three seeds). (3) L2 dropout / the output-scale fix is better if
`gain_v5drop_vs_v5.md` / `gain_v5out_vs_v5.md` shows a starred gain on
PubMedQA, the average or the explanation benchmark; if not, v5 stays the
final model.

## A3n. L2 v4: L2 inside the model, sized to it, reading more - and a second benchmark where the model writes the explanation (T56) — done, results in A7j

**Why:** every L2 so far gave the same result (A7i). Three limits of the L2
design, and what v4 changes:

| limit | v4 (`configs/v4_sandbox_mix.json`) |
|---|---|
| L2 sat at the very end: its output only nudged the next-word scores, no layer could build on it | the same L2 runs **twice: after layer 15 of 30** (15 later layers use its result) **and at the end** (one set of weights) |
| inside the network L2's output was sized to its normalised input (rms ~1) against a stream of rms ~100, so it could hardly change anything (v2.2: gate 0.005) | `sandbox_stream_scale`: its output is sized to the stream, so a gate of 0.05 changes 5 % of what the later layers read |
| L2 read only the states the model already had at its own depth | `sandbox_read_layers` [8, 22]: L2's memory of every word also holds what the model knew about it at layers 8 and 22 (each read with the model's own norm there), information the last layers have compressed away; learned weights that start at 0 |

v4 = v3d (v22's free views, A3m) + these three. Step 0 = the backbone on
SmolLM2 (checked); cached generation is exact; L2 21.9M params (shared).
Each training step runs L2 twice, so a run takes longer than v3b's 1.8 h.

**The second benchmark (T56): can the model explain?** The model writes
the answer itself:

| set | the model gets | it must write | never trained on |
|---|---|---|---|
| MedMCQA explanation | the question and its four options | the right option and the expert's explanation | yes |
| PubMedQA conclusion | question + abstract | the authors' conclusion | yes (pqa_labeled) |

Measured: the reference text's perplexity (L2 on and off, paired CI vs the
baseline), ROUGE-L and F1 of its own greedy answer (200 per set), and for
MedMCQA the % of its explanations that **name the right answer**. Part of
every `mcq` run now (`--no-explain` skips it); `--explain-only` adds it to
models already scored. It appears in the leaderboard ("Can the model
explain?") and in the `gain` report.

**1. Start (each command once):**

```bash
cd ~/work/Ekdant-LLM && git pull && cd 09-Code
python -m pytest -q                          # 338 passed
ps aux | grep "ekdant" | grep -v grep        # must print nothing
nvidia-smi                                   # GPUs 2 and 3 >= 40 GB free, GPU 1 >= 10 GB (not GPU 0)
FLAGS="--task gen --batch-size 8 --grad-accum 4 --epochs 1 --ft-epochs 3 --min-free-gb 40"
CUDA_VISIBLE_DEVICES=2 nohup bash -c "
python -m ekdant.train $FLAGS --variant sandbox --config configs/v4_sandbox_mix.json --out runs/v4_mix > v4_mix.log 2>&1;
python -m ekdant.gen_eval mcq runs/v4_mix > mcq_v4_s17.log 2>&1" > /dev/null 2>&1 &
CUDA_VISIBLE_DEVICES=3 nohup bash -c "
python -m ekdant.train $FLAGS --seed 23 --variant sandbox --config configs/v4_sandbox_mix.json --out runs/v4_s23_mix > v4_s23_mix.log 2>&1;
python -m ekdant.gen_eval mcq runs/v4_s23_mix > mcq_v4_s23.log 2>&1" > /dev/null 2>&1 &
CUDA_VISIBLE_DEVICES=1 nohup python -m ekdant.gen_eval mcq --explain-only runs/v22_baseline runs/v22_end \
    runs/v3b_end runs/v3c_end runs/v22s23_baseline runs/v22s23_end runs/v3b_s23_end runs/v3c_s23_end \
    > mcq_explain_old.log 2>&1 &
```

The third command gives the finished models the explanation benchmark
(their other numbers are kept).

**2. When `ps aux | grep ekdant | grep -v grep` prints nothing:**

```bash
python -m ekdant.gen_eval gain --baseline runs/v22_baseline runs/v22s23_baseline \
    --model v22 runs/v22_end runs/v22s23_end \
    --model v3b runs/v3b_end runs/v3b_s23_end \
    --model v4 runs/v4_mix runs/v4_s23_mix --markdown gain_v4.md
python -m ekdant.gen_eval gain --baseline runs/v22_end runs/v22s23_end \
    --model v4 runs/v4_mix runs/v4_s23_mix --markdown gain_v4_vs_v22.md
python -m ekdant.gen_eval mcq --compare --baseline v22_baseline --markdown leaderboard_v4_s17.md runs/v22_baseline runs/v22_end runs/v3b_end runs/v4_mix > /dev/null
python -m ekdant.gen_eval mcq --compare --baseline v22s23_baseline --markdown leaderboard_v4_s23.md runs/v22s23_baseline runs/v22s23_end runs/v3b_s23_end runs/v4_s23_mix > /dev/null
```

Bring back `gain_v4.md`, `gain_v4_vs_v22.md`, both leaderboards,
`mcq_explain_old.log`, `mcq_v4_s17.log`, `mcq_v4_s23.log`, `v4_mix.log`,
`v4_s23_mix.log`.

**Decision:** v4 is better than v22 if `gain_v4_vs_v22.md` shows a starred
gain (the 95 % CI above 0) on PubMedQA, the average or the explanation
benchmark; if not, we go back to v22 / v3b. A3m (v3d alone) is optional: it
only tells whether the free views alone matter.

## A3m. L2 v3d: v3 with v22's free views, and the gain report (T55) — optional, not run (v4 was not better; A3o first)

**Why (from A7i):** v22, v3b and v3c answer equally well; v3's extra parts
gave no gain. The clearest difference to v22 is how far L2's trajectories
stay apart: v22 0.22–0.46 (spread ratio), v3 0.05 (= the floor), so v3's
five trajectories act almost as one and the debate has nothing to argue
about; v22's L2 is also robust to more thinking (descent x32: −2.4\* / −1.8,
v3b −9.0\* / −5.6\*). v3 starts every trajectory at the model's own state and
pulls them back to it.

| change | what it does |
|---|---|
| `sandbox_free_views` (v3d) | the trajectories start as 5 independent views of the state (v22's orthogonal projections) and the descent pulls them to a learned anchor (v22), not back to the model's state; everything else of v3b stays: text read, verifier, confidence, per-token gate, output at the model's scale |
| `gen_eval gain` | **how much better than the baseline, all seeds together:** gain in points with a 95 % CI over seeds and questions, relative gain (+x % more right answers), share of the baseline's wrong answers fixed, gain per seed; also for MedQuAD perplexity |

Config `configs/v3d_sandbox_end.json` = v3b + `sandbox_free_views` (one
debate pass: v3c's second pass gave nothing). Step 0 = the backbone on
SmolLM2 (checked); L2 21.9M params.

**1. The gain report on the finished models (seconds, no GPU):**

```bash
cd ~/work/Ekdant-LLM && git pull && cd 09-Code
python -m pytest -q                          # 338 passed
python -m ekdant.gen_eval gain --baseline runs/v22_baseline runs/v22s23_baseline \
    --model v22 runs/v22_end runs/v22s23_end \
    --model v3b runs/v3b_end runs/v3b_s23_end \
    --model v3c runs/v3c_end runs/v3c_s23_end --markdown gain_v3c.md
```

**2. v3d on both seeds (about 2 h, start each command once):**

```bash
ps aux | grep "ekdant" | grep -v grep        # must print nothing
nvidia-smi                                   # 2 GPUs with >= 40 GB free (not GPU 0)
FLAGS="--task gen --batch-size 8 --grad-accum 4 --epochs 1 --ft-epochs 3 --min-free-gb 40"
CUDA_VISIBLE_DEVICES=2 nohup bash -c "
python -m ekdant.train $FLAGS --variant sandbox --config configs/v3d_sandbox_end.json --out runs/v3d_end > v3d_end.log 2>&1;
python -m ekdant.gen_eval mcq runs/v3d_end > mcq_v3d_s17.log 2>&1" > /dev/null 2>&1 &
CUDA_VISIBLE_DEVICES=3 nohup bash -c "
python -m ekdant.train $FLAGS --seed 23 --variant sandbox --config configs/v3d_sandbox_end.json --out runs/v3d_s23_end > v3d_s23_end.log 2>&1;
python -m ekdant.gen_eval mcq runs/v3d_s23_end > mcq_v3d_s23.log 2>&1" > /dev/null 2>&1 &
```

**3. When `ps aux | grep ekdant | grep -v grep` prints nothing:**

```bash
python -m ekdant.gen_eval gain --baseline runs/v22_baseline runs/v22s23_baseline \
    --model v22 runs/v22_end runs/v22s23_end \
    --model v3b runs/v3b_end runs/v3b_s23_end \
    --model v3d runs/v3d_end runs/v3d_s23_end --markdown gain_v3d.md
python -m ekdant.gen_eval gain --baseline runs/v22_end runs/v22s23_end \
    --model v3d runs/v3d_end runs/v3d_s23_end --markdown gain_v3d_vs_v22.md
python -m ekdant.gen_eval mcq --compare --baseline v22_baseline --markdown leaderboard_v3d_s17.md runs/v22_baseline runs/v22_end runs/v3b_end runs/v3d_end > /dev/null
python -m ekdant.gen_eval mcq --compare --baseline v22s23_baseline --markdown leaderboard_v3d_s23.md runs/v22s23_baseline runs/v22s23_end runs/v3b_s23_end runs/v3d_s23_end > /dev/null
```

The second `gain` compares v3d with v22 directly (v22 as the baseline).
Bring back `gain_v3c.md`, `gain_v3d.md`, `gain_v3d_vs_v22.md`, both
leaderboards, `mcq_v3d_s17.log`, `mcq_v3d_s23.log`, `v3d_end.log`,
`v3d_s23_end.log`.

**Decision:** v3d improves v3 if its pooled gain over the baseline is above
v3b's with the CI of v3d vs v22 above 0, and its spread ratio stays above
the floor (0.05). Nothing is promised: the earlier L2 versions all landed
within half a point of each other.

## A3l. L2 v3c: L2 learns to think twice, and the confidence test (T54) — done, results in A7i

**Why (from A7h):** v3b makes the model depend on L2 more than ever and its
confidence is real (AUROC 0.81 on two seeds), but it answers no better than
v22, and thinking longer hurts (a second debate pass −6.5\*): L2 was only
ever trained with one pass. Two changes:

| change | what it does |
|---|---|
| `sandbox_train_passes: 2` (`configs/v3c_sandbox_end.json` = v3b + this) | each training step runs L2's debate **1 or 2 times** (drawn at random), so the second pass learns to **improve** the first instead of breaking it; the model then answers thinking twice. The thinking test tries 0, 1 and 3 passes. |
| the confidence test (every model, no retraining) | does L2's confidence know more than the model's **own probability**? Per next word (MedQuAD) and per question (PubMedQA, MedMCQA, MedQA): AUROC of each, and % right on the half of the questions each is surest about vs the other half. A big gap = the model can answer when sure and say "not sure" otherwise. New leaderboard table "Does the model know when it is right?" |

Step 0 = the backbone exactly on SmolLM2 (checked); 346 tests. A training step
runs up to twice L2's debate, so a v3c run takes longer than v3b (1.8 h) and
uses more GPU memory.

**Start each command ONCE.** The v3b seed-23 benchmark was wrong because the
A3k chain was started a second time while the first was still training: the
second copy found `last.pt`, stopped, wiped `v3b_s23_end.log` and scored the
half-trained model. Check first that nothing is running:

```bash
cd ~/work/Ekdant-LLM && git pull && cd 09-Code
python -m pytest -q                          # 338 passed
ps aux | grep "ekdant" | grep -v grep        # must print nothing
nvidia-smi                                   # pick 3 GPUs (not GPU 0): 2 with >= 40 GB free, 1 with >= 10 GB
FLAGS="--task gen --batch-size 8 --grad-accum 4 --epochs 1 --ft-epochs 3 --min-free-gb 40"

# 1) v3c, both seeds at the same time on two GPUs (~2-2.5 h each), each followed by its benchmark
CUDA_VISIBLE_DEVICES=2 nohup bash -c "
python -m ekdant.train $FLAGS --variant sandbox --config configs/v3c_sandbox_end.json --out runs/v3c_end > v3c_end.log 2>&1;
python -m ekdant.gen_eval mcq runs/v3c_end > mcq_v3c_s17.log 2>&1" > /dev/null 2>&1 &
CUDA_VISIBLE_DEVICES=3 nohup bash -c "
python -m ekdant.train $FLAGS --seed 23 --variant sandbox --config configs/v3c_sandbox_end.json --out runs/v3c_s23_end > v3c_s23_end.log 2>&1;
python -m ekdant.gen_eval mcq runs/v3c_s23_end > mcq_v3c_s23.log 2>&1" > /dev/null 2>&1 &

# 2) the confidence test for the models we have (and the correct v3b seed-23 score), on a third GPU
CUDA_VISIBLE_DEVICES=1 nohup python -m ekdant.gen_eval mcq runs/v22_baseline runs/v22_end runs/v3b_end \
    runs/v22s23_baseline runs/v22s23_end runs/v3b_s23_end > mcq_rescore.log 2>&1 &

tail -f v3c_end.log
```

When all three are done (`ps aux | grep ekdant | grep -v grep` prints nothing),
the two leaderboards (seconds, no GPU):

```bash
python -m ekdant.gen_eval mcq --compare --baseline v22_baseline --markdown leaderboard_v3c_s17.md \
    runs/v22_baseline runs/v22_end runs/v3b_end runs/v3c_end > /dev/null
python -m ekdant.gen_eval mcq --compare --baseline v22s23_baseline --markdown leaderboard_v3c_s23.md \
    runs/v22s23_baseline runs/v22s23_end runs/v3b_s23_end runs/v3c_s23_end > /dev/null
```

Watch in `v3c_end.log`: `tgate=` and `vote=` as for v3b; the
`[test confidence]` lines now also print the model's own top-word AUROC.
Bring back both leaderboards, `mcq_rescore.log`, `mcq_v3c_s17.log`,
`mcq_v3c_s23.log` and both training logs. **What decides it:** v3c beats
v22 if its PubMedQA is above v22_end's on both seeds; thinking twice is
learned if `debate x1` (thinking once) now costs accuracy instead of the
second pass costing it; the confidence means something if L2's AUROC and
sure/unsure gap beat the model's own probability.

## A3k. L2 v3b: the fixes from the v3 run (T53) — done, results in A7h

`configs/v3b_sandbox_end.json` = `v3_sandbox_end.json` plus two switches
(the v3 config is kept unchanged, so `v3_end` stays reproducible):

| switch | fixes |
|---|---|
| `sandbox_diverse_read: true` | each of the 5 trajectories reads the text with its **own query offset** — they ask the text different questions, so the debate does not collapse into agreement (A7g point 2) |
| `token_gate_min: 0.5` | the per-token gate factor stays in (0.5, 2), 1 at the start — it can shift L2's weight between tokens but **cannot switch L2 off** (A7g point 1; it fell to 0.03) |

For every run (not only v3b): the brake re-learns L2's normal gradient size
when a stage starts, so new data is no false burst (point 3); and every v3
run now reports **confidence AUROC** — does L2's confidence tell the model's
right next tokens from its wrong ones (0.5 = no idea, 1 = perfect) — in the
log (`[test confidence]`), in `results.json` and in the model-facts table
(point 4).

Checked on the real SmolLM2: step 0 = the backbone exactly; L2 21.94M
parameters. Two seeds, so the result can be compared with both baselines:

```bash
cd ~/work/Ekdant-LLM && git pull && cd 09-Code
python -m pytest -q                          # all tests must pass
nvidia-smi                                   # one GPU with >= 40 GB free (not GPU 0)
export CUDA_VISIBLE_DEVICES=2                # <- the GPU you picked
FLAGS="--task gen --batch-size 8 --grad-accum 4 --epochs 1 --ft-epochs 3 --min-free-gb 40"

nohup bash -c "
python -m ekdant.train $FLAGS --variant sandbox --config configs/v3b_sandbox_end.json --out runs/v3b_end > v3b_end.log 2>&1;
python -m ekdant.train $FLAGS --seed 23 --variant sandbox --config configs/v3b_sandbox_end.json --out runs/v3b_s23_end > v3b_s23_end.log 2>&1;
python -m ekdant.gen_eval mcq runs/v3b_end runs/v3b_s23_end > mcq_v3b.log 2>&1;
python -m ekdant.gen_eval mcq --compare --baseline v22_baseline --markdown leaderboard_v3b_s17.md runs/v22_baseline runs/v22_end runs/v3_end runs/v3b_end > /dev/null 2>&1;
python -m ekdant.gen_eval mcq --compare --baseline v22s23_baseline --markdown leaderboard_v3b_s23.md runs/v22s23_baseline runs/v22s23_end runs/v3b_s23_end > /dev/null 2>&1
" > v3b_all.log 2>&1 &

tail -f v3b_end.log
```

About 4 h (2 × ~1.9 h plus the benchmark). Watch `tgate=` (should no longer
fall towards 0 in PubMedQA; it cannot go below 0.5) and `vote=` (should stay
lower than v3's 0.83). Bring back the two leaderboards, `mcq_v3b.log` and
both training logs. The second compare also gives the seed-23 CI for
`v22s23_end`.

## A3j. L2 v3: L2 thinks in the model's meaning, reads the text, votes and knows how sure it is (T50, T51) — done, results in A7g

**Gaps found in L2 (2026-11-02).**

1. **L2 saw one token at a time** (T50). The debate mixes the trajectories
   at the same position only; L2 never read the question or the abstract.
2. **L2 thought in a different meaning than the model** (T51). Each
   trajectory started as a *random projection* of the model's state, and the
   descent pulled them towards a *random rotation* of it; L2's output was
   then normalised to size 1 while the model's state has its own size. So L2
   and the model really worked in different spaces, and the gate had to
   fight that.
3. **No confidence, and nothing taught it to mean "I am right"** (T50, T51).
   The trajectories were averaged; their agreement was thrown away.
4. **One gate for every token** (T50): L2 could not count more where it helps.
5. **4 trajectories**: an even number allows a 2-2 split.

**The v3 L2** (`configs/v3_sandbox_end.json` = `v2_sandbox_final.json` plus
the switches below; all off = the old L2, every old run loads unchanged):

| switch | what it does |
|---|---|
| `sandbox_aligned` | every trajectory **starts at the model's own state** plus a small, different nudge (same meaning, a different angle); the descent **pulls back towards the model's own state**; L2's output has **the model's size** at that token — L2 and the model no longer fight |
| `sandbox_context` | L2 **reads the text with the model**: in each debate round every trajectory looks at the earlier tokens *through the model's own states* (values = the model's states unchanged; one key projection per forward, shared by every trajectory and round) — cheap, same meaning, and cached with the model's KV cache, so generation stays fast |
| `n_sandbox: 5` | an **odd number** of trajectories: a vote always has a majority (even numbers are refused with confidence on) |
| `sandbox_confidence` | a **verifier** scores every trajectory at every token by (1) its own quality, (2) how well it **fits what was read / generated so far** (the history of the model's states), (3) **the vote** — how many others agree with it; the answer trusts the winners. A **confidence head** learns to predict *"is the model's next token right?"* (trained with its inputs detached, `lambda_conf` 0.1, so it never changes what the language model learns); a **per-token gate** uses L2's output and that confidence |

At step 0 the v3 model gives exactly the backbone's output (checked on the
real SmolLM2). At the start the 5 trajectories agree ~88 % (spread ratio
0.061, just above the 0.05 floor) — close to the model's meaning, but a real
debate. Size: L2 21.9M parameters (v2 19.6M; first v3 draft 24.9M). Train
time and GPU memory on the A100 not measured yet: L2 reads the text in each
of its 4 rounds, so it needs more memory than v2 (22.8 GB) — the command asks
for 40 GB free.

The training `loss=` in the log includes the confidence loss (0.1 x ~0.69 at
the start), so it reads a little higher than the baseline's; the benchmark
perplexity is computed from the predictions alone and is not affected.

Same v22 recipe, seed 17, so it compares directly with the existing
`v22_baseline` and `v22_end`:

```bash
cd ~/work/Ekdant-LLM && git pull && cd 09-Code
python -m pytest -q                          # all tests must pass
nvidia-smi                                   # one GPU with >= 40 GB free (not GPU 0, not the seed-23 GPU)
export CUDA_VISIBLE_DEVICES=2                # <- the GPU you picked
FLAGS="--task gen --batch-size 8 --grad-accum 4 --epochs 1 --ft-epochs 3 --min-free-gb 40"

nohup bash -c "
python -m ekdant.train $FLAGS --variant sandbox --config configs/v3_sandbox_end.json --out runs/v3_end > v3_end.log 2>&1;
python -m ekdant.gen_eval mcq runs/v3_end > mcq_v3.log 2>&1;
python -m ekdant.gen_eval mcq --compare --baseline v22_baseline --markdown leaderboard_v3.md runs/zero_shot_smollm2 runs/v22_baseline runs/v22_end runs/v3_end > /dev/null 2>&1
" > v3_all.log 2>&1 &

tail -f v3_end.log
```

Every log line shows `conf=` (the learned confidence: starts at 0.500 and
should move once it learns which tokens are right), `vote=` (how much the
trajectories agree) and `tgate=` (the per-token gate factor, starts at 1.000);
`results.json` keeps them under `addon`. If it runs out of memory, re-run
with `--batch-size 4 --grad-accum 8` (still 32 sequences) and say so next to
the result. Bring back `leaderboard_v3.md`,
`mcq_v3.log` and `v3_end.log`.

## A3i. Second seed of the best model: v22 recipe, seed 23 — done, results in A7g

The first full benchmark (2026-11-02, A3h) made `v22_end` the best model:
PubMedQA 60.4 % vs 58.9 % for `v22_baseline` (+1.5 points, within noise on
1,000 questions), MedQuAD perplexity −0.2 % (real), −6.3 points with L2 off
(real). A second seed shows whether the gain repeats. Same v22 recipe
(1 PubMedQA + 3 MedQuAD epochs, free gate; all other flags are the defaults
the v22 runs used), only `--seed 23`, which also gives a different data split
— so both the baseline and the L2 model are trained again.

```bash
cd ~/work/Ekdant-LLM && git pull && cd 09-Code
python -m pytest -q                          # all tests must pass
nvidia-smi                                   # one GPU with >= 30 GB free (not GPU 0)
export CUDA_VISIBLE_DEVICES=3                # <- the GPU you picked
FLAGS="--task gen --batch-size 8 --grad-accum 4 --epochs 1 --ft-epochs 3 --seed 23 --min-free-gb 30"

nohup bash -c "
python -m ekdant.train $FLAGS --variant baseline --config configs/v2_baseline.json      --out runs/v22s23_baseline > v22s23_baseline.log 2>&1;
python -m ekdant.train $FLAGS --variant sandbox  --config configs/v2_sandbox_final.json --out runs/v22s23_end      > v22s23_end.log      2>&1;
python -m ekdant.gen_eval mcq --all > mcq_all3.log 2>&1;
python -m ekdant.gen_eval mcq --compare --baseline v22s23_baseline --markdown leaderboard_v22_seed23.md runs/zero_shot_smollm2 runs/v22s23_baseline runs/v22s23_end > /dev/null 2>&1
" > v22s23_all.log 2>&1 &

tail -f v22s23_baseline.log                  # then v22s23_end.log, mcq_all3.log
```

Time (from the v22 runs): baseline ~1 h 20 min, end ~1 h 30 min, benchmark
of the two new models roughly an hour (the other models are kept) — about
4 hours. Bring back `leaderboard_v22_seed23.md`, `leaderboard.md` and
`mcq_all3.log`. The multiple-choice questions are the same for every seed, so
% right compares directly across seeds; perplexity is paired only within a
seed (another split).

## A3h. All finished models, every number for the paper — one command (T46–T48)

Three tests, one model after another on one GPU, for **every finished run**
in `runs/` plus plain SmolLM2 (no fine-tuning). Nothing is trained;
`results.json` is never changed: each run gets its own `mcq.json`.

1. **% right (multiple choice).** The free-text benchmark (perplexity,
   ROUGE/F1) has no "% correct", so every model answers the same
   multiple-choice questions:

   | Test | Questions | Options | Chance |
   |---|---|---|---|
   | MedMCQA validation (Indian medical entrance exams) | 4,183 | 4 | 25 % |
   | MedQA-USMLE test (US licensing exam) | 1,273 | 4 | 25 % |
   | PubMedQA pqa_labeled (expert labels, with the abstract) | 1,000 | yes / no / maybe | 33 % |

   The question is asked in the training format (`Question: ...` /
   `Answer:`); the model's answer is the option it finds most likely (mean
   log-probability per token). A second "letter" score lists the options as
   A-D (never trained on: expect ~chance).
2. **L2 off.** Every L2 model answers again with L2 switched off: does the
   model's *answering* depend on L2?
3. **Thinking time (PubMedQA).** The same trained L2 model answers with
   L2's debate run 0 or 2 times (trained: 1) and with 0, 4, 16 or 32
   anchored-descent steps (trained: 8; same step size). If L2 reasons step
   by step, less thinking should cost accuracy and more may help; if
   nothing moves, L2 acts like an ordinary extra layer.
4. **MedQuAD perplexity again, inside the same run (T48):** the benchmark
   split is rebuilt exactly as training built it (the number matches
   `results.json`), then scored with L2 on, off, and at every thinking
   setting; L2's inner state is recorded too (how far its 4 trajectories
   stay apart, their distance to the anchor). So the v25 runs, trained
   before the L2-off test existed, get their L2-off numbers here.

SmolLM2 has 135M parameters: expect MedMCQA and MedQA close to chance for
every model (exam questions need knowledge a model this small mostly
lacks). PubMedQA, where the abstract holds the answer, is the reasoning test.

```bash
cd ~/work/Ekdant-LLM && git pull && cd 09-Code
export CUDA_VISIBLE_DEVICES=3                  # one GPU with >= 10 GB free (not GPU 0)
nohup python -m ekdant.gen_eval mcq --all > mcq_all.log 2>&1 &
tail -f mcq_all.log                            # "=== ALL DONE" at the end, then the tables
```

- It finds the finished runs itself (`last.pt` + a final test in
  `results.json`), skips unfinished and `*broken*` folders, logs
  `FAILED <run>` for a checkpoint that cannot be loaded and goes on.
- Stopped or crashed? Start the same command again: models already scored
  with the current version are kept; a model scored by an older version
  (before the perplexity / thinking numbers), with an unreadable `mcq.json`
  or with a test missing is scored again automatically (`--rescore` redoes
  every model). The log says which, per model.
- **Forced runs (T49):** the forced gate floor is set by the trainer and is
  not stored in the weights; the benchmark now rebuilds it from `last.pt`
  exactly as training's final test did (the log prints `gate floor 0.500
  (as in training)`). The first full pod run (2026-11-02) scored
  `v26_end_forced` and `v26_mix_forced` without it — their numbers in that
  `leaderboard.md` are invalid. A restart re-scores only those two (free runs
  have floor 0 and are kept).
- At the end it prints and saves **`leaderboard.md`** with five tables:
  1. **Leaderboard** — rank, L2 placement, % right per test, average,
     points vs the baseline, MedQuAD perplexity (% change), ROUGE-L, F1;
  2. **Does the model depend on L2?** — perplexity and % right with L2 on
     vs off, NLL rise with its CI;
  3. **Thinking time: % right** (PubMedQA);
  4. **Thinking time: MedQuAD perplexity**;
  5. **Model facts** — parameters, L2 parameters, training time, final gate,
     brake events, rollbacks, L2 spread ratio and anchor energy. `*` = real difference (paired 95 % CI excludes 0). The baseline is
  the last run by name with `baseline` in it (`v25_baseline`);
  `--baseline <name>` to choose another.
- Run time has not been measured on the pod; the mix models are the
  slowest (L2 at 9 sites, scored with L2 on, off and 6 thinking settings).
- **For the paper**, compare models trained with the same recipe (the v25 /
  v26 set: 3 PubMedQA + 5 MedQuAD epochs, seed 17); older runs used other
  epoch counts. The tables for just that set, without re-scoring:

```bash
python -m ekdant.gen_eval mcq --compare --markdown leaderboard_v25_v26.md runs/zero_shot_smollm2 runs/v25_baseline runs/v25_end runs/v25_mix runs/v26_end_forced runs/v26_mix_forced
```

## A3e. Forced L2: L2 must be used (T42) — **run this next**

In every run so far L2 was **optional**: each gate starts at 0 and the model
opened it only as far as it found L2 useful (v25: end gate 0.076, mix 0.120).
These two runs **force** L2 to be used: `--gate-floor 0.5 --gate-force`.

- After 200 steps (L2 learns first) a minimum gate rises smoothly from 0 to
  **0.5** over 2,000 steps and is then held. The model can open the gate
  further (up to 1.0) but **never below 0.5** — L2 is always at least as
  important as the stream it joins.
- At the end: the final state is at least half L2's output.
- Inside the network (mix): L2's output is scaled to the size of the
  residual stream, so 0.5 means L2 adds half as much as the stream holds
  (without this, L2's output would be ~100× smaller than the stream at
  layer 20 and forcing would mean nothing).
- L2's output scale is frozen, so the model cannot hide L2 by shrinking it.
- **Fast, then controlled (T43):** the minimum starts rising after 100 steps
  and reaches 0.5 in **500 steps** (4× faster than before). Every 100 steps the
  trainer keeps a copy of the last good state in memory. **If L2 bursts, it
  goes back to that copy** (weights and optimiser), then re-opens **half as
  fast** and holds the minimum **0.05 lower** (never below 0.4 = 0.8 × 0.5);
  the brake also halves L2's learning rate. Each burst slows and lowers it a
  bit more, so the gate settles at the highest opening L2 can handle.

The comparison then has **five models**, all seed 17, 3 PubMedQA + 5 MedQuAD epochs:

| # | run | L2 | status |
|---|---|---|---|
| 1 | `v25_baseline` | none | done (A7e) |
| 2 | `v25_end` | at the end, optional (free gate) | done (A7e) |
| 3 | `v25_mix` | layers 10, 15, 20–30 + end, optional | done (A7e) |
| 4 | `v26_end_forced` | at the end, **forced** (gate ≥ 0.5) | run now |
| 5 | `v26_mix_forced` | layers 10, 15, 20–30 + end, **forced** | run now |

Same flags as A3d (3 PubMedQA + 5 MedQuAD epochs, seed 17), so both runs
compare directly with `runs/v25_baseline`, `v25_end` and `v25_mix`.

```bash
cd ~/work/Ekdant-LLM && git pull && cd 09-Code
python -m pytest -q                          # all tests must pass
nvidia-smi                                   # two GPUs with >= 30 GB free (not GPU 0)
FLAGS="--task gen --batch-size 8 --grad-accum 4 --epochs 3 --ft-epochs 5 --min-free-gb 30"
FORCE="--gate-floor 0.5 --gate-force --gate-floor-start 100 --gate-floor-steps 500 --gate-rollback"
CUDA_VISIBLE_DEVICES=1 nohup python -m ekdant.train $FLAGS $FORCE --variant sandbox --config configs/v2_sandbox_final.json --out runs/v26_end_forced > v26_end_forced.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 nohup python -m ekdant.train $FLAGS $FORCE --variant sandbox --config configs/v2_sandbox_mix.json   --out runs/v26_mix_forced > v26_mix_forced.log 2>&1 &

# afterwards:
python -m ekdant.gen_eval compare runs/v25_baseline runs/v25_end runs/v25_mix runs/v26_end_forced runs/v26_mix_forced
```

Time (from the v25 logs): end ~4 h, mix ~17 h (the snapshots add well under
1 %; they need ~2 GB of CPU RAM). Watch `|g|=` reach ≥ 0.50 after ~600 steps
and stay there; a `rollback:` line in the log means a burst was undone (the
log shows the new target and ramp length). If you already started the A3e
runs without `--gate-rollback`, stop them and start again with these flags
in a new `--out` folder. Expect the loss to rise when
the floor comes up — that is the experiment: can the model learn to make good
use of L2 when it cannot ignore it? Copy both `results.json` files and logs back.

**Fix T45 (2026-11-01) — the first `v26_mix_forced` broke.** At step 2,610 it
hit bursts on step after step, and each rollback (code `e22563c`) doubled the
ramp length *measured from the start*, so the floor at the snapshot fell
towards 0, the forced gates were released, and the model broke (loss 34,
hundreds of `rollback:` lines). Fixed: a rollback now lowers the floor by at
most 0.05 (never below 0.4), at most `--max-rollbacks 3` rollbacks go to the
same snapshot (then the brake takes over until the next healthy snapshot), and
the brake's running average follows a lasting rise in L2's gradient. If a log
shows a run of `rollback:` lines, stop that run and start it again:

```bash
cd ~/work/Ekdant-LLM && git pull && cd 09-Code
grep -c "rollback:" v26_end_forced.log      # 0 or 1: keep it running (same numbers as the fixed code)
pkill -f "runs/v26_mix_forced"              # stop the broken mix run
mv runs/v26_mix_forced runs/v26_mix_forced_broken_T45 && mv v26_mix_forced.log v26_mix_forced_broken_T45.log
CUDA_VISIBLE_DEVICES=2 nohup python -m ekdant.train $FLAGS $FORCE --variant sandbox --config configs/v2_sandbox_mix.json   --out runs/v26_mix_forced > v26_mix_forced.log 2>&1 &
```

## A3f. Does the model depend on L2? The L2-off test (T44)

A forced gate proves L2 is *in the path*, not that the model *needs* it: L2
could learn to pass its input through almost unchanged, or the later layers
could learn to cancel it. The honest measure: take the trained model, switch
every L2 site off, and score the benchmark again. The rise in per-token NLL
(with a paired-bootstrap 95 % CI) is how much the model depends on L2.

Every new run does this automatically at the end (`[test L2 off]` in the log,
`results.json` `test.l2_off`). For runs that finished with older code — the
v25 runs and the two A3e forced runs — add it afterwards with `--eval-only`
(a few minutes per run; it re-scores the test set, the numbers do not change):

```bash
cd ~/work/Ekdant-LLM && git pull && cd 09-Code
export CUDA_VISIBLE_DEVICES=3
for r in v25_end v25_mix v26_end_forced v26_mix_forced; do
  cp runs/$r/results.json runs/$r/results_before_l2off.json
  python -m ekdant.train --task gen --variant sandbox --out runs/$r --eval-only --min-free-gb 30 > ${r}_l2off.log 2>&1
done
python -m ekdant.gen_eval compare runs/v25_baseline runs/v25_end runs/v25_mix runs/v26_end_forced runs/v26_mix_forced
```

Run this only for a run that has **finished** (never while it trains). The
compare output gets an `L2 off ppl` column and one line per L2 run:
`L2 off -> per-token NLL +x [lo, hi]` — positive and the CI above 0 = the
model depends on L2.

## A3g. Next: L2 warm-up before joint training (T44)

Why the model turns L2 down: at step 0 SmolLM2 is pretrained and L2 is
random, so L2 can only hurt at first (the v25 gates first closed). With
`--l2-warmup 2000`, SmolLM2 is **frozen** for the first 2,000 steps of
PubMedQA: only L2 learns, already forced open (the floor reaches 0.5 by step
600). L2 joins the competition already useful; then everything trains
together as before.

```bash
FLAGS="--task gen --batch-size 8 --grad-accum 4 --epochs 3 --ft-epochs 5 --min-free-gb 30"
FORCE="--gate-floor 0.5 --gate-force --gate-floor-start 100 --gate-floor-steps 500 --gate-rollback"
CUDA_VISIBLE_DEVICES=1 nohup python -m ekdant.train $FLAGS $FORCE --l2-warmup 2000 --variant sandbox --config configs/v2_sandbox_final.json --out runs/v27_end_warm > v27_end_warm.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 nohup python -m ekdant.train $FLAGS $FORCE --l2-warmup 2000 --variant sandbox --config configs/v2_sandbox_mix.json   --out runs/v27_mix_warm > v27_mix_warm.log 2>&1 &
python -m ekdant.gen_eval compare runs/v25_baseline runs/v26_end_forced runs/v26_mix_forced runs/v27_end_warm runs/v27_mix_warm
```

Fairness note: SmolLM2 gets 2,000 fewer updates than in the other runs
(17,620 of 19,620 in PubMedQA), so a win here is not from extra backbone
training. The log shows `L2 warm-up - SmolLM2 frozen` at step 0 and
`L2 warm-up done` at step 2,000.

## A3d. More epochs: the three models again (T41) — done, results in A7e

The whole model is trained, as before (no LoRA): every SmolLM2 weight and
all of L2. The only change, applied **identically to all three models**, is
more training: **3 PubMedQA epochs** (was 1) and **5 MedQuAD epochs** (was 3).
Because of the longer training, the old `v22_*` runs are **not** comparable —
run all three fresh:

| # | run | config | trained params |
|---|---|---|---|
| 1 | `v25_baseline` | `configs/v2_baseline.json` | 134,515,008 (SmolLM2) |
| 2 | `v25_end` | `configs/v2_sandbox_final.json` | 154,109,952 (SmolLM2 + L2) |
| 3 | `v25_mix` | `configs/v2_sandbox_mix.json` | 154,123,776 (SmolLM2 + shared L2 at 9 sites) |

```bash
cd ~/work/Ekdant-LLM && git pull && cd 09-Code
python -m pytest -q                          # all tests must pass
nvidia-smi                                   # pick GPUs with >= 30 GB free (not GPU 0)
FLAGS="--task gen --batch-size 8 --grad-accum 4 --epochs 3 --ft-epochs 5 --min-free-gb 30"
```

**Fastest — three GPUs at once** (wall-clock = the mix, the slowest run):

```bash
CUDA_VISIBLE_DEVICES=1 nohup python -m ekdant.train $FLAGS --variant baseline --config configs/v2_baseline.json     --out runs/v25_baseline > v25_baseline.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 nohup python -m ekdant.train $FLAGS --variant sandbox  --config configs/v2_sandbox_final.json --out runs/v25_end      > v25_end.log      2>&1 &
CUDA_VISIBLE_DEVICES=3 nohup python -m ekdant.train $FLAGS --variant sandbox  --config configs/v2_sandbox_mix.json   --out runs/v25_mix      > v25_mix.log      2>&1 &
```

**Or one GPU, one after another:**

```bash
export CUDA_VISIBLE_DEVICES=2
nohup bash -c "
python -m ekdant.train $FLAGS --variant baseline --config configs/v2_baseline.json     --out runs/v25_baseline > v25_baseline.log 2>&1;
python -m ekdant.train $FLAGS --variant sandbox  --config configs/v2_sandbox_final.json --out runs/v25_end      > v25_end.log      2>&1;
python -m ekdant.train $FLAGS --variant sandbox  --config configs/v2_sandbox_mix.json   --out runs/v25_mix      > v25_mix.log      2>&1
" > v25_all.log 2>&1 &
```

Time: three times the PubMedQA data, so roughly **3× the A3 times** (A3 baseline
took 1 h 20 min) — a rough guess, not measured: baseline ~4 h, end ~5 h,
mix ~9–10 h. A run can be resumed with the **same** flags plus `--resume`.

Afterwards:

```bash
python -m ekdant.gen_eval compare runs/v25_baseline runs/v25_end runs/v25_mix
```

Copy the three `results.json` files and logs back for the thesis.

## A3. The v2.2 experiment: four runs, one after another

Four models with **identical flags** (seed 17, 1 PubMedQA epoch, 3 MedQuAD
epochs, gate LR 1e-3, L2 matrices LR 1e-4), differing **only** in where L2
sits:

| # | run (`--out`) | config | L2 |
|---|---|---|---|
| 1 | `runs/v22_baseline` | `configs/v2_baseline.json` | none — SmolLM2 alone |
| 2 | `runs/v22_mid` | `configs/v2_sandbox.json` | once, after layer 20 of 30 (T35) |
| 3 | `runs/v22_multi` | `configs/v2_sandbox_multi.json` | **the same L2** after layers 10, 20 and 30, each site with its own gate and norms (T36) |
| 4 | `runs/v22_end` | `configs/v2_sandbox_final.json` | once, after the final norm (the v2.0 placement) |

Parameters: baseline 134,515,008; run 2 +19,595,520; run 3 +19,598,976
(one shared L2 — only 3,456 more than run 2); run 4 +19,594,944.

**Gate control (v2.3, T37) — all sandbox runs:** (1) **boost** — the gate LR is 10× higher at the start of phase 1 (1e-2), fading smoothly to 1e-3 over the first 1,000 steps (`--gate-boost 10 --gate-boost-steps 1000`); (2) **soft cap** — the effective gate is `1.0 · tanh(θ / 1.0)`: 0 at init, the same slope there, never above 1 (`"gate_cap": 1.0` in the configs); (3) **brake** — if L2's gradient norm jumps above 3× its running average or L2's size `l2` exceeds 50 (`--brake-spike 3 --brake-l2-max 50`), every gate is multiplied by 0.9 and the L2 and gate LRs are halved; each healthy step they recover ×1.01 (floor 0.05). Brake events are logged (`brake: …`), counted in `cost.brake_events`, and the brake state is saved in `last.pt`. The baseline is unaffected.

Why 1 epoch: with 2 PubMedQA epochs both models got worse on the benchmark
(v2.1: 3.914 vs 3.782 with 1 epoch), so the 1-epoch recipe is kept.

```bash
cd ~/work/Ekdant-LLM && git pull && cd 09-Code
python -m pytest -q                          # all tests must pass
nvidia-smi                                   # pick ONE GPU with >= 40 GB free (run 3 needs the most)
export CUDA_VISIBLE_DEVICES=2                # <- the GPU you picked
FLAGS="--task gen --batch-size 8 --grad-accum 4 --epochs 1 --ft-epochs 3 --min-free-gb 40"

nohup bash -c "
python -m ekdant.train $FLAGS --variant baseline --config configs/v2_baseline.json       --out runs/v22_baseline > v22_baseline.log 2>&1;
python -m ekdant.train $FLAGS --variant sandbox  --config configs/v2_sandbox.json        --out runs/v22_mid      > v22_mid.log      2>&1;
python -m ekdant.train $FLAGS --variant sandbox  --config configs/v2_sandbox_multi.json  --out runs/v22_multi    > v22_multi.log    2>&1;
python -m ekdant.train $FLAGS --variant sandbox  --config configs/v2_sandbox_final.json  --out runs/v22_end      > v22_end.log      2>&1
" > v22_all.log 2>&1 &

tail -f v22_baseline.log                     # then v22_mid.log, v22_multi.log, v22_end.log
```

The four runs start one after another; if one fails, the next one still
starts (`;`). Each refuses to start with less than 40 GB free on its GPU. If
you have two free GPUs, you can instead split the four commands over them —
the results are the same, only the wall-clock changes.

**Expected time** (from the measured runs; run 3 is an estimate): baseline
~1 h 20 min, run 2 ~1 h 45 min, run 3 ~2 h 30 min (L2 runs three times per
token), run 4 ~1 h 40 min — about **7 hours** in total. Peak memory: 16.6 GB
(baseline), 22.9 GB (one L2), run 3 estimated ~35 GB.

**If run 3 runs out of memory:** all four must use the same batch, so re-run
all four with `--batch-size 4 --grad-accum 8` (still 32 sequences). If run 3
is unstable (many `warning: non-finite` lines), set `"addon_shared": false` in
`configs/v2_sandbox_multi.json` (three separate L2 copies, +58.8M parameters)
and re-run only run 3 — say so next to its result.

When all four have finished:

```bash
python -m ekdant.gen_eval compare runs/v22_baseline runs/v22_mid runs/v22_multi runs/v22_end
```

It compares every L2 run with the baseline (A6). Copy the four
`runs/v22_*/results.json` files and the four logs back for the thesis.

**Settings (all runs):** backbone LR 5e-5, L2 matrices 1e-4 (`--addon-lr`,
T34), every gate 1e-3 (`--gate-lr`, T35), cosine per phase with 200 warm-up
steps, effective batch 32 sequences, bf16 on A100, gradient clip 1.0 applied
**separately** to the backbone and the add-on (so the add-on can never shrink
the backbone's update), sequences ≤ 1,024 tokens, answers ≤ 512 tokens.

**Earlier experiments, for reference:** the v2.0 tie (L2 at the end, gate LR
1e-4, 1 epoch) is A7a; v2.1 (L2 after layer 20, 2 epochs) is A7c.

## A3b. Next experiments (after A3): confirm the win, then one lever at a time

All runs use the same flags as A3 (1 PubMedQA epoch). Runs 1–2 repeat the
winning comparison with a **new seed**; runs 3–6 each change **one thing**
against the end placement and are compared with the existing seed-17 baseline
`runs/v22_baseline` (so no new baseline is needed for them). One GPU,
one after another — about 9–10 hours for all six; run 2 and run 4 are the most
important if you must choose.

```bash
cd ~/work/Ekdant-LLM && git pull && cd 09-Code
python -m pytest -q                          # all tests must pass
nvidia-smi                                   # ONE GPU with >= 30 GB free
export CUDA_VISIBLE_DEVICES=2                # <- the GPU you picked
FLAGS="--task gen --batch-size 8 --grad-accum 4 --epochs 1 --ft-epochs 3 --min-free-gb 30"
END="--variant sandbox --config configs/v2_sandbox_final.json"

nohup bash -c "
python -m ekdant.train $FLAGS --variant baseline --config configs/v2_baseline.json --seed 23 --out runs/v23_baseline_s23 > v23_baseline_s23.log 2>&1;
python -m ekdant.train $FLAGS $END --seed 23                                         --out runs/v23_end_s23      > v23_end_s23.log      2>&1;
python -m ekdant.train $FLAGS $END --addon-lr 3e-4                                    --out runs/v23_end_lr3e4    > v23_end_lr3e4.log    2>&1;
python -m ekdant.train $FLAGS $END --gate-floor 0.7                                   --out runs/v23_end_floor07  > v23_end_floor07.log  2>&1;
python -m ekdant.train $FLAGS --variant sandbox --config configs/v2_sandbox_final_k8.json     --out runs/v23_end_k8     > v23_end_k8.log     2>&1;
python -m ekdant.train $FLAGS --variant sandbox --config configs/v2_sandbox_final_lowest.json --out runs/v23_end_lowest > v23_end_lowest.log 2>&1
" > v23_all.log 2>&1 &
```

| # | run | what changes | question |
|---|---|---|---|
| 1 | `v23_baseline_s23` | seed 23 | baseline for run 2 |
| 2 | `v23_end_s23` | seed 23 | does the end-placement win repeat with new data order and split? |
| 3 | `v23_end_lr3e4` | L2 learning rate 1e-4 → 3e-4 | does L2 gain more if it learns faster? |
| 4 | `v23_end_floor07` | gate forced open to 0.7 (T39) | does L2 help when it must contribute a lot? |
| 5 | `v23_end_k8` | 8 hypotheses instead of 4 | do more hypotheses help? |
| 6 | `v23_end_lowest` | pick the hypothesis closest to the anchor instead of averaging | is picking better than averaging? |

**Run 4 — the forced-open gate (`--gate-floor 0.7`).** For the first 200
steps the gate behaves as before, so L2 learns first; then a minimum opening
rises smoothly from 0 to 0.7 over 2,000 steps (`--gate-floor-start`,
`--gate-floor-steps`) and is held. The network can still move the gate
between 0.4 and 1.0 around that floor. If L2 starts bursting, the brake fires
and **moves the ramp back** by 200 steps, so an unstable L2 is never pushed
open — the gate opens fast, then slows down instead of exploding. Watch
`|g|=` climb towards 0.7 and `brake=` stay near 1.00. Caution: at the end,
`g = 0.7` replaces 70 % of SmolLM2's final state with L2's, so the loss may
rise at first — that is the experiment.

Compare after all six:

```bash
python -m ekdant.gen_eval compare runs/v23_baseline_s23 runs/v23_end_s23
python -m ekdant.gen_eval compare runs/v22_baseline runs/v22_end runs/v23_end_lr3e4 runs/v23_end_floor07 runs/v23_end_k8 runs/v23_end_lowest
```

Copy the six `results.json` files and logs back for the thesis.

## A3c. The "mix": L2 inside and at the end (T40)

*Superseded by A3d (the same three models with more epochs).*

Three models, identical flags (seed 17, 1 PubMedQA epoch, gate control on):

| # | run | config | L2 |
|---|---|---|---|
| 1 | baseline | `configs/v2_baseline.json` | none |
| 2 | end | `configs/v2_sandbox_final.json` | once, after the final norm |
| 3 | **mix** | `configs/v2_sandbox_mix.json` | **the same L2** after layers 10, 15, 20, 22, 24, 26, 28, 30 **and** at the end — 9 sites, each with its own gate and norms |

The mix shares one set of L2 weights: 19,608,768 parameters (+14,976 over a
single L2). It recomputes L2 in the backward pass instead of storing it
(`"sandbox_checkpoint": true`) — identical numbers (tested), far less memory —
because 9 stored sites would need ~70 GB. Expect it to take **~3–3.5 h** (L2
runs 9 times per token).

**Runs 1 and 2 already exist** with exactly these settings (`runs/v22_baseline`,
`runs/v22_end`, A3/A7d) — the quickest path is to run only the mix:

```bash
cd ~/work/Ekdant-LLM && git pull && cd 09-Code
python -m pytest -q                          # all tests must pass
nvidia-smi                                   # ONE GPU with >= 30 GB free
export CUDA_VISIBLE_DEVICES=2
FLAGS="--task gen --batch-size 8 --grad-accum 4 --epochs 1 --ft-epochs 3 --min-free-gb 30"
nohup python -m ekdant.train $FLAGS --variant sandbox --config configs/v2_sandbox_mix.json --out runs/v24_mix > v24_mix.log 2>&1 &

# afterwards:
python -m ekdant.gen_eval compare runs/v22_baseline runs/v22_end runs/v24_mix
```

**Or all three fresh** (~6 h, one after another):

```bash
nohup bash -c "
python -m ekdant.train $FLAGS --variant baseline --config configs/v2_baseline.json     --out runs/v24_baseline > v24_baseline.log 2>&1;
python -m ekdant.train $FLAGS --variant sandbox  --config configs/v2_sandbox_final.json --out runs/v24_end      > v24_end.log      2>&1;
python -m ekdant.train $FLAGS --variant sandbox  --config configs/v2_sandbox_mix.json   --out runs/v24_mix      > v24_mix.log      2>&1
" > v24_all.log 2>&1 &
python -m ekdant.gen_eval compare runs/v24_baseline runs/v24_end runs/v24_mix
```

Watch `|g|=` (the mean of the 9 gates) and `brake=`; `results.json`
`test.gate_per_site` lists the 9 gates in order (layers 10 … 30, then the end).

## A4. Watching a run

```
variant=sandbox addon=sandbox backbone=HuggingFaceTB/SmolLM2-135M params total=… addon=19.59M device=cuda:0
rows pubmedqa=…(-dropped) pubmedqa_held=2000(-0) medquad_ft=… medquad_val=… medquad_bench=…
zero-shot ppl pubmedqa_held=… medquad_val=… medquad_bench=…
[pubmedqa] ep0 step 50/… loss=… lr=… gnorm=<backbone>/<add-on> |g|=… l2=… brake=1.00 eta=…
[pubmedqa] ep0 25% val pubmedqa_held ppl=…
[medquad_ft] ep0 done … val medquad_val ppl=…
[medquad_ft] ep0 new best medquad_val -> best.pt
final benchmark uses best.pt (medquad_val nll …)
[test medquad_bench] ppl=… rouge_l=… token_f1=… n=…
[test pubmedqa_held] ppl=… rouge_l=… token_f1=…
wrote runs/v2_sandbox/results.json
```

- **ppl** (perplexity) — how surprised the model is by the reference answer;
  **lower is better**. It is the main number.
- **l2** (sandbox arm only) — typical size (RMS) of L2's output before its
  normalisation. It should stay roughly flat (order 1–10). A steady climb by
  ×2 every few hundred steps is the drift behind T32–T34 — report it.
- **brake** (sandbox arm) — the L2 learning-rate factor of the brake (1.00 =
  no braking). A `brake: L2 burst at step …` line means the brake fired (gates
  ×0.9, L2 LRs halved). A few are fine; many in a row means L2 is unstable —
  report it.
- **|g|** — mean size of the add-on's gate. 0 means the model is not using the
  add-on at all; watch whether it grows.
- `(-dropped)` — rows that could not fit 1,024 tokens even with the abstract
  trimmed (expected to be 0 or near 0).

## A5. Resume

Re-run the exact same command with `--resume` added. `last.pt` is written at
every phase-1 validation point (each 25 % of the epoch) and every epoch end,
and stores the optimiser state and the position inside the epoch, so a resumed
run continues **exactly** where it stopped (tested). The checkpoint also stores
the flags that fix the data order and schedule; a resume with a different
`--variant`, `--batch-size`, `--grad-accum`, LR, epochs, `--eval-fraction`,
`--limit` or `--seed` is refused. A fresh run refuses to start in a folder that
already has `last.pt`. Wall-clock in `cost` adds up across resumes.

`--eval-only` (with an existing `--out`) skips training and re-runs the final
protocol.

## A6. Compare runs

```bash
python -m ekdant.gen_eval compare runs/v2_baseline runs/v2_sandbox
```

It prints, per arm, the benchmark perplexity, ROUGE-L, token F1, gate size and
PubMedQA held-out perplexity. Then, for the sandbox against the baseline, it gives
the **per-token NLL difference with a 95 % confidence interval** (a paired
bootstrap that resamples whole questions, weighted by answer tokens exactly
like the headline perplexity). **Negative = better than the
baseline. A difference is real only if the interval does not contain 0;
otherwise report a tie.**

How to read it:

| outcome | meaning |
|---|---|
| interval entirely below 0 | the sandbox arm predicts the reference answers better — but it also has 19.59M more parameters, so this does not by itself show the debate mechanism is the cause |
| interval entirely above 0 | the sandbox arm is worse |
| interval contains 0 | a tie — report it (the thesis pre-committed to this) |

## A7. `results.json` (v2)

| key | what |
|---|---|
| `zero_shot.{pubmedqa_held,medquad_val,medquad_bench}` | untrained scores (`nll`, `ppl`, `tokens`, `n`); written only by a fresh run, never from loaded weights |
| `history[]` | every validation point: stage, epoch, fraction of epoch, `val`, train loss, gate size |
| `phase1` | PubMedQA held-out + MedQuAD val after phase 1 |
| `selected` | which checkpoint ran the benchmark, and both validation NLLs |
| `test.medquad_bench` | **the benchmark**: `ppl`, `by_type` (per question type), `rouge_l`, `token_f1` (1,000 generated answers), per-row lists for the bootstrap |
| `test.pubmedqa_held` | retention of phase 1 after the fine-tune (+ ROUGE-L/F1 on 500 rows) |
| `test.gate_magnitude` | final mean `|g|` |
| `cost` | params, tokens seen, wall-clock, peak GPU memory — report these with every number |

`addon` inside an evaluation holds the sandbox diagnostics (`anchor_energy`,
`trajectory_variance`, `spread_ratio`, over answer tokens) for the sandbox arm.

## A7n. Pair loss on the flipped pairs, three seeds (2026-11-11)

Sources: `progress_a3s.log` (every step exit 0, no Traceback),
`reason_pair.md` (pair5 against pairbase), `reason_pair_vs_ev.md` and
`gain_pair_vs_ev.md` (against evbase), `gain_pair.md`, `gain_ev.md`,
`gain_ev_vs_old.md` (now complete), the six `pair*` training logs and
`mcq_pair*` logs. Charts: `08-Thesis/figures/update_1..5_*.png`; summary
for the supervisor: `08-Thesis/Professor_Update_2026-11-11.md`.

**1. The pair loss trained as intended:** `pair=` falls from 0.25-0.30 at
step 50 to 0.10-0.14 at the end of stage 1 in every run (log 2 = 0.69
would mean the same answer on both versions).

**2. It hurts SmolLM2 alone** (pairbase − evbase): PubMedQA **−4.97\***
(61.3 → 56.3 %), uses the abstract **−8.17\*** (8.8 → 0.6 points: the
model answers almost the same with and without the abstract), follows the
flipped evidence +2.85 (CI touches 0), explanation ROUGE-L −1.99\*.

**3. With L2 it does not** (pair5 − pairbase, `reason_pair.md`):

| Measure | pairbase | pair5 | Difference [95 % CI] | Per seed |
|---|---|---|---|---|
| PubMedQA % right | 56.3 | 60.6 | **+4.27 [+3.10, +5.57]\*** | +4.6\* / +6.0\* / +2.2\* |
| right, true yes / true no | 48.2 / 87.9 | 59.7 / 81.8 | +11.47\* / −6.11\* | |
| % answers yes | 34.6 | 44.1 | +9.43\* | |
| without the abstract | 55.7 | 55.5 | −0.17 [−0.57, +0.17] | |
| test 2: uses the abstract | 0.6 | 5.1 | **+4.43 [+3.13, +5.80]\*** | +4.8\* / +5.8\* / +2.7\* |
| test 3: follows the evidence | 81.5 | 82.5 | +1.02 [−0.81, +2.85] | −1.2 / +3.7\* / +0.6 |

The first starred test-2 gain of L2 on all three seeds. The pre-registered
rule (starred gains on test 2 **and** test 3) is still **not met**.

**4. But L2 does not make the difference at test time.** Switching L2 off
(`mcq_pair5_*`): PubMedQA 60.1 → 59.0, 58.3 → 57.9, 63.3 → 63.6; MedQuAD
per-token NLL +0.0014-0.0017 (ev5: PubMedQA −7.3 / −9.5 / −5.5 points,
NLL +0.045-0.064). The gate ended smaller (|g| 0.015 for pair5_s17
against 0.027 for ev5_s17). So pair5 without L2 is still about 4 points
better than pairbase: the gain is in SmolLM2's own weights, trained next
to L2. L2 changed how the backbone trained (it kept it from collapsing
under the pair loss), it does not compute the answer. This cannot be
called L2 reasoning.

**5. Against the evidence-data models:** pair5 − evbase PubMedQA −0.70
(n.s.), uses the abstract −3.73\*, follows the evidence +3.86\* (trained-
like), explanation ROUGE-L −3.15\*, names the right answer −3.50\*. The pair
loss gives no model better than evbase / ev5.

**6. Writing answers:** MedQuAD ppl pair5 − pairbase −0.08 %\*, ROUGE-L
from the logs 0.3055 / 0.2942 / 0.2817 against 0.3039 / 0.2943 / 0.2869:
no consistent change.

**7. A3r gain reports, now complete** (`gain_ev.md`): ev5 − evbase MedMCQA
−0.02, MedQA +0.03, PubMedQA −0.10, average −0.03 (none starred);
MedQuAD ppl −0.15 %\*, explanation ppl −1.46 %\*. Against the old baseline
(`gain_ev_vs_old.md`): evbase average +1.25\*, ev5 +1.22\* (v5 +0.72\*);
MedQuAD ppl −0.89 %\* / −1.04 %\*; explanation ppl −5.33 %\* / −6.72 %\*;
PubMedQA conclusion ppl +11.7 %\* / +12.7 %\* worse (less conclusion text
is trained).

**Decision:** the pair loss is not kept. The evidence data (T61) is the
best recipe: evbase / ev5 PubMedQA 61.3 / 61.2 %, average +1.25\* /
+1.22\* over the old baseline. No experiment so far shows that L2 reasons
better.

## A7m. Train the decision from the evidence, three seeds (2026-11-11)

Sources: `reason_ev.md` (ev5 against evbase), `reason_ev_vs_old.md` (every
arm against the old baseline), the six training logs, `mcq_ev5_s17.log`,
`mcq_evbase_s17.log`. `gain_ev.md` / `gain_ev_vs_old.md` failed at first (MCQ missing
for four runs); A3s step 0 completed them, numbers in A7n point 7.

**1. The data change works, for both arms.** Against the old baseline
(no `--evidence`):

| Measure | old baseline | v5 (old data) | evbase | ev5 |
|---|---|---|---|---|
| PubMedQA % right | 58.0 | 60.0 (+2.07\*) | 61.3 (+3.30\*) | 61.2 (+3.20\*) |
| % answers yes | 49.7 | 60.8 | 40.8 | 39.7 |
| test 2: uses the abstract | 5.9 | 6.0 (+0.17) | 8.8 (+2.93, CI −0.13…+5.83) | 7.7 (+1.87) |
| test 3: follows the evidence | 27.4 | 30.7 (+3.25) | 78.7 (+51.22\*) | 79.9 (+52.44\*) |
| test 3: same answer both times | 69.3 | 65.7 | 13.8 (−55.49\*) | 12.2 (−57.11\*) |

Without L2, the new data beats v5 on PubMedQA. Test 3 is no longer unseen
for these runs (the same flip was trained on other questions), so its jump
shows the training worked, not general reasoning. Test 2 is the unseen
check: up but not starred. The preference turned around: both arms now
say "no" 59-60 % of the time (true-no 87-88 % right, true-yes 57-58 %).

**2. L2 adds nothing on top (ev5 − evbase, same data, `reason_ev.md`):**
PubMedQA −0.10 [−0.70, +0.47]; test 2 "uses the abstract" **−1.07\***
[−1.93, −0.27] (L2 uses the abstract *less*); test 3 "follows the
evidence" +1.22 [−0.20, +2.85] (one seed starred); without the abstract
+0.97\*. **Pre-registered rule (starred gain on tests 2 and 3): not met.**

**3. Writing answers (training logs):** MedQuAD benchmark ppl ev5 / evbase
seed 23: 3.757 / 3.762, seed 31: 3.795 / 3.801 (seed 17 evbase log was
overwritten; ev5 3.744); ROUGE-L 0.2962 / 0.2898 and 0.2864 / 0.2893 —
no consistent difference. L2 off: MedQuAD ppl rises 4.5-6.6 % (3.744 →
3.990, 3.757 → 3.934, 3.795 → 3.967), so ev5 does depend on L2. Stage 1
is a fifth of the old text: the whole ev5_s17 run took 0.9 h. MCQ seed 17 only: MedMCQA 27.5 / 27.3,
MedQA 26.5 / 27.1, PubMedQA 61.9 / 61.6 (ev5 / evbase); ev5 with L2 off
PubMedQA 54.6.

**Next:** the pair loss (T63, A3s), same cost.

## A7l. Reasoning tests, L2 warm-up and LoRA, three seeds (2026-11-09)

Sources: `reason_v5.md`, `reason_v5.log`, `gain_warm.md`, `gain_warm_vs_v5.md`,
`reason_warm.md`, `gain_lora.md`, `reason_lora.md`, the 15 training logs
`v5warm_*`, `midwarm_*`, `v5lora_*`, `midlora_*`, `lora_baseline_*` (seeds
17 / 23 / 31) and `mcq_v5warm_*`, `mcq_midwarm_*`, `mcq_midlora_*`. Every run
finished without an error. Baselines as in A7k (`v22_baseline`,
`v22s23_baseline`, `v5_baseline_s31`); v5 = `v22_end`, `v22s23_end`,
`v5_s31`. * = the 95 % CI excludes 0. `reason_flips.md` and the
`mcq_v5lora_*` / `mcq_lora_baseline_*` logs were not brought back (the
scores are in the gain reports).

The logs confirm the setup: every warm-up run logs "L2 warm-up - SmolLM2
frozen" at step 0 and "warm-up done" at step 2,000; the LoRA runs train
24.48M of 158.99M parameters (`lora_r=16`), the LoRA baseline 4.88M of
139.40M.

**1. Reasoning tests on v5 (A3p, `reason_v5.md`).** The rule set before the
run: L2 reasons better from evidence only if test 2 **and** test 3 show a
starred gain. No model passes.

| Model | Test 1: where the gain comes from | Test 2: uses the abstract | Test 3: follows the flipped evidence |
|---|---|---|---|
| v5 | answers yes +11.03\* points more often; right on true-yes +10.99\*, on true-no −11.83\* | +0.17 [−1.77, +2.00] | +3.25 [−1.83, +8.94] |
| v5drop | yes +2.77\*; true-yes +3.14\*, true-no −2.27\* | +0.60 [−0.43, +1.57] | +3.25 [−0.00, +6.50] |
| v5out | yes +5.97\*; true-yes +5.80\*, true-no −6.21\* | +0.27 [−0.90, +1.40] | +4.07 [+0.81, +8.13]\* (seeds +3.7 / +7.9\* / +0.6) |

v5's PubMedQA gain (+2.07\*) is an answer preference: it says yes more
often, gains on the yes questions and loses almost as much on the no
questions (the set has 552 yes and 338 no questions, so the net is
positive). It gains as much without the abstract (+1.90\*). Only v5out shows
a starred test-3 gain, carried by one seed, and it fails test 2. **None of
the results is evidence that L2 reasons better.**

**2. Warm-up, then the whole model (`gain_warm.md`, `gain_warm_vs_v5.md`).**

| Model | PubMedQA | MedMCQA | MedQA | MedQuAD ppl | Explanation ppl | PubMedQA conclusion ppl |
|---|---|---|---|---|---|---|
| v5warm vs baseline | −15.00\* (58.0 → 43.0 %) | +0.10 | −0.08 | −1.93 %\* | −6.54 %\* | +0.09 % |
| midwarm vs baseline | −15.07\* (58.0 → 42.9 %) | −0.18 | −0.60 | −2.07 %\* | −7.01 %\* | +0.18 % |
| v5warm vs v5 | −17.07\* | +0.17 | −0.24 | −1.78 %\* | −4.85 %\* | +0.55 %\* |
| midwarm vs v5 | −17.13\* | −0.11 | −0.76 | −1.92 %\* | −5.33 %\* | +0.63 %\* |

- The best perplexity gains of the thesis (MedQuAD −2 %, the experts'
  explanations −7 %), about twelve times v5's.
- PubMedQA collapses: 85 % of the answers are "no" (baseline 50 %), so the
  reasoning tests all get worse ("uses the abstract" −11.33\* / −13.47\*,
  "follows the evidence" −11.38\* / −12.40\*).
- The collapse is in SmolLM2, not in L2: with L2 switched off PubMedQA is
  38–44 % in every run, and L2 on adds 2–4 points (`mcq_*warm*.log`).
- The model leans less on L2: switching L2 off costs +0.035–0.036 per-token
  NLL on MedQuAD (v5warm) and +0.015–0.019 (midwarm), against +0.086 for v5.
  Most of the perplexity gain is SmolLM2's own.
- Names the right answer in its explanation: no change (v5warm −0.00,
  midwarm +0.17, CIs include 0).

**3. Warm-up, then LoRA (`gain_lora.md`, `reason_lora.md`).** LoRA alone
breaks PubMedQA: the LoRA baseline (no L2) and both LoRA + L2 models answer
"no" to every PubMedQA question (33.8 % = the share of "no" questions). On
the plain baseline the LoRA runs lose (average −7.64\* / −7.67\*, MedQuAD ppl
+5.30 %\* / +4.79 %\*). Against the LoRA baseline:

| Model | MedMCQA | MedQA | MedQuAD ppl | Explanation ppl | PubMedQA conclusion ppl |
|---|---|---|---|---|---|
| v5lora | −0.17 | +0.97 [+0.24, +1.68]\* (seeds +1.0 / +1.7\* / +0.2) | −1.69 %\* | +2.80 %\* worse | +3.49 %\* worse |
| midlora | −0.03 | +0.73 [−0.05, +1.47] | −2.17 %\* | +1.16 %\* worse | +1.83 %\* worse |

The reasoning tests cannot tell them apart (all always answer "no"); the
one difference is midlora using the abstract less (−2.23\*).

**4. Answer generation (MedQuAD, 1,000 generated answers per run, word
overlap with the reference answer; from the training logs, mean of seeds
17 / 23 / 31; no CI is computed for these):**

| Model | ROUGE-L | F1 | ROUGE-L vs its baseline, per seed |
|---|---|---|---|
| baseline | 30.08 | 36.49 | - |
| v5 | 30.28 (+0.20) | 36.76 (+0.26) | +0.6 / +0.2 / −0.2 |
| v5warm | 29.94 (−0.14) | 36.38 (−0.11) | +0.4 / −0.6 / −0.2 |
| midwarm | 30.34 (+0.26) | 36.90 (+0.40) | +0.1 / −0.1 / +0.7 |
| LoRA baseline | 27.02 (−3.06) | 32.65 (−3.85) | −3.2 / −3.2 / −2.8 |
| v5lora vs LoRA baseline | 27.95 (+0.93) | 33.69 (+1.04) | +1.3 / +0.3 / +1.1 |
| midlora vs LoRA baseline | 28.35 (+1.33) | 34.13 (+1.49) | +1.8 / +1.1 / +1.1 |

With full fine-tuning L2 does not change the written answers: every
difference is below a point and changes sign between seeds, while one
model varies by about 3 points between seeds. With LoRA, L2 adds about one
point in every seed, but all LoRA models write worse answers than the full
fine-tuned ones. The written explanations (`gain_warm.md`): ROUGE-L v5warm
+0.04, midwarm −0.12 (no star); v5lora −1.31\*, midlora −0.43.

**Decision:** v5 (= the v22 recipe) stays the final model. Its PubMedQA gain
is an answer preference, not reasoning; L2 warm-up gives the best
perplexity but moves SmolLM2 to answering "no" and lowers the reliance on
L2; LoRA does not suit this task (it answers "no" to every PubMedQA question even without L2).

## A7k. v5 (the v22 recipe) on three seeds, L2 dropout and the output-scale fix (2026-11-08)

Sources: `gain_v5_repeat.md`, `gain_v5.md`, `gain_v5drop_vs_v5.md`,
`gain_v5out_vs_v5.md`, `v5_s17.log`, `v5_s31.log`, `v5drop_s17/23/31.log`,
`v5out_s17/23/31.log`, `mcq_v5*.log`. All eight trainings wrote
`results.json`. "v5" on three seeds = `v22_end`, `v22s23_end`, `v5_s31`;
baselines `v22_baseline`, `v22s23_baseline`, `v5_baseline_s31`. * = the 95 %
CI excludes 0. The three `leaderboard_v5_*.md` and the `out_norm` check were
not brought back; the gain reports cover the same benchmarks.

**1. v5 reproduces v22** (`gain_v5_repeat.md`, `v5_s17` against `v22_end`,
same seed 17): every benchmark within noise. PubMedQA +0.20 [−0.80, +1.20],
average +0.08 [−0.30, +0.44], MedQuAD ppl 3.776 for both (+0.01 %), names
the right answer −1.50 [−3.50, 0.00]. Today's code gives the v22 model.

**2. v5 against the baseline, three seeds** (`gain_v5.md`):

| | PubMedQA | Average | MedQuAD ppl | Explanation ppl | PubMedQA conclusion ppl |
|---|---|---|---|---|---|
| v5 | +2.07 [+0.57, +3.73]\* (58.0 → 60.0 %) | +0.72 [+0.17, +1.31]\* | −0.16 %\* | −1.78 %\* | −0.45 %\* |
| v5drop | +0.97 [+0.23, +1.73]\* | +0.36 [+0.06, +0.66]\* | −0.10 %\* | −0.59 %\* | −0.15 %\* |
| v5out | +1.13 [+0.10, +2.23]\* | +0.37 [−0.02, +0.77] | −0.23 %\* | −0.92 %\* | −0.10 %\* |

v5's PubMedQA gain per seed: +1.5 / +3.2\* / +1.5 (17 / 23 / 31). MedMCQA
and MedQA: no model differs from the baseline (all within ±0.2 points, no
star). Names the right answer in its explanation: no model differs from the
baseline (v5 −0.67, v5drop −0.33, v5out −1.33, all CIs include 0).

**3. L2 dropout against v5** (`gain_v5drop_vs_v5.md`): not better. PubMedQA
−1.10 [−2.47, +0.23], average −0.36 [−0.86, +0.09], explanation ppl
+1.21 %\* worse, MedQuAD ppl +0.06 %\* worse, PubMedQA conclusion ppl
+0.30 %\* worse. What it did change: the model no longer leans on L2.
Switching L2 off at test costs v5drop only +0.002 per-token NLL on MedQuAD
(s17 3.779 → 3.787, s23 3.792 → 3.799, s31 3.832 → 3.839) against +0.086 /
+0.072 for v5 (s17 3.776 → 4.117, s31 3.830 → 4.114); the PubMedQA held-out
ppl with L2 off is 8.19 / 8.16 / 8.28 for v5drop against 10.03 / 9.76 for
v5. Its gate ended lower (|g| 0.019–0.021 against 0.025–0.028). So dropout
removed the co-adaptation, and what L2 then adds on its own is small: most
of the v5 / v22 "L2 off" drop is the backbone handing work to L2, not a
measure of what L2 adds.

**4. The output-scale fix against v5** (`gain_v5out_vs_v5.md`): not better.
PubMedQA −0.93 [−1.93, −0.00]\*, average −0.35 [−0.72, −0.01]\*,
explanation ppl +0.87 %\* worse, PubMedQA conclusion ppl +0.35 %\* worse;
only MedQuAD ppl is −0.07 %\* better (tiny). The gate did not open further:
|g| at the end of training 0.029–0.030 (v5out) against 0.025–0.028 (v5);
during the PubMedQA stage the two seed-17 runs track each other
(0.0148 / 0.0157 at step 1250, 0.0177 / 0.0176 at step 6050). The L2-off
drop grew (MedQuAD +0.131 / +0.113 / +0.095 NLL for seeds 17 / 23 / 31,
held-out PubMedQA ppl 10.54 / 9.32 / 9.41): the model leaned more on L2,
without a better result. So the output scale was not what kept the gate
small.

**5. Confidence:** the model's own top-word probability gives AUROC
0.904–0.906 in every run (no change).

**Decision** (rules in A3o): neither L2 dropout nor the output-scale fix
shows a starred gain over v5, so **v5 (= the v22 recipe) stays the final
model**, now on three seeds: PubMedQA +2.07\* points (+3.6 %), average
+0.72\*, explanation ppl −1.78 %\*, no change on MedMCQA / MedQA. These are
perplexity and % right gains; they are not evidence of reasoning.

## A7j. L2 v4 and the explanation benchmark, two seeds (2026-11-07)

Sources: `gain_v4.md`, `gain_v4_vs_v22.md`, `leaderboard_v4_s17.md`,
`leaderboard_v4_s23.md`, `mcq_explain_old.log`, `mcq_v4_s17.log`,
`mcq_v4_s23.log`, `v4_mix.log`, `v4_s23_mix.log`. Seeds 17 and 23 pooled;
`*` = paired 95 % CI excludes 0.

**v4 against v22 (`gain_v4_vs_v22.md`):**

| test | v22 | v4 | v4 − v22 [95 % CI] |
|---|---|---|---|
| PubMedQA % | 60.1 | 58.7 | −1.35 [−2.70, +0.00] |
| average % | 37.9 | 37.4 | **−0.49 [−1.02, −0.01]\*** |
| MedMCQA / MedQA % | 27.2 / 26.3 | 27.4 / 26.0 | +0.23 / −0.35 (noise) |
| MedQuAD ppl | 3.783 | 3.779 | −0.12 %\* |
| MedMCQA explanation ppl | 26.364 | 26.278 | −0.32 %\* |
| MedMCQA explanation names the right answer % | 16.5 | 18.0 | +1.50 [−0.50, +3.50] |
| PubMedQA conclusion ppl | 10.045 | 10.057 | +0.12 %\* (worse) |
| PubMedQA conclusion ROUGE-L | 22.4 | 22.0 | −0.44\* (worse) |

**Every model against the baseline (`gain_v4.md`):**

| model | PubMedQA points (relative) | average points | MedMCQA explanation ppl | names the right answer |
|---|---|---|---|---|
| **v22** | **+2.35\* (+4.1 %)** | **+0.86\*** | −1.91 %\* | −0.25 |
| v3b | +2.05 (+3.6 %) | +0.78\* | −1.88 %\* | −1.00 |
| v4 | +1.00 (+1.7 %) | +0.37 | −2.23 %\* | +1.25 |

- **v4 is not better than v22** (decision rule of A3n): it is worse on
  the average (starred) and on PubMedQA; its only starred gain over v22
  (explanation ppl −0.32 %) is too small to matter. We go back to v22.
- v4 does use L2: the gate stays open (`tgate` 1.0–1.1); with L2 off
  MedQuAD ppl 3.771 → 4.189 (seed 17) and 3.787 → 4.220 (seed 23), and the
  MedMCQA explanation ppl 26.2 → 32.0 (seed 17). Using L2 more did not give
  better answers.
- **The explanation benchmark:** every model names the right answer in
  only about 16–18 % of its own explanations, and no L2 version changes
  that beyond noise. Every L2 model predicts the experts' explanations
  about 2 % better than the baseline (starred), which is perplexity, not
  evidence of reasoning.
- L2's confidence again does not beat the model's own probability (AUROC
  0.79 / 0.78 vs 0.906).

## A7i. L2 v3c and the confidence test, two seeds (2026-11-05)

Sources: `leaderboard_v3c_s17.md`, `leaderboard_v3c_s23.md`,
`mcq_rescore.log` (v22, v3b and both baselines re-scored with the confidence
test; it also gives the valid v3b seed-23 score), `mcq_v3c_s17.log`,
`mcq_v3c_s23.log`, `v3c_end.log`, `v3c_s23_end.log`. `*` = paired 95 % CI
excludes 0; (+x) = vs the baseline of the same seed.

**% right and perplexity:**

| | baseline | v22 | v3b | v3c |
|---|---|---|---|---|
| Seed 17 average | 37.2 | **37.8** (+0.6) | 37.7 (+0.5) | **37.8** (+0.5) |
| Seed 17 PubMedQA | 58.9 | **60.4** (+1.5) | 59.9 (+1.0) | 60.0 (+1.1) |
| Seed 23 average | 36.8 | **37.9** (+1.1\*) | **37.9** (+1.1\*) | 37.8 (+1.0\*) |
| Seed 23 PubMedQA | 56.5 | **59.7** (+3.2\*) | 59.6 (+3.1\*) | 59.2 (+2.7\*) |
| Two-seed mean, average / PubMedQA | 37.0 / 57.7 | 37.85 / 60.05 | 37.8 / 59.75 | 37.8 / 59.6 |
| Seed 17 MedQuAD ppl | 3.783 | 3.776 (−0.2 %\*) | **3.765** (−0.5 %\*) | 3.766 (−0.5 %\*) |
| Seed 23 MedQuAD ppl | 3.796 | 3.790 (−0.2 %\*) | **3.778** (−0.5 %\*) | 3.779 (−0.5 %\*) |
| PubMedQA with L2 off, seed 17 / 23 | — | −6.3\* / −6.5\* | −12.5\* / −10.2\* | −12.4\* / −11.2\* |
| training time, seed 17 / 23 | 1.3 / 1.1 h | 1.5 / 1.5 h | 1.8 / 2.2 h | 2.1 / 3.5 h |

MedMCQA and MedQA stay at 25.6–27.5 % for every model (chance 25 %). The
corrected v3b seed-23 score (re-scored from the finished checkpoint) is
PubMedQA 59.6 %, ppl 3.778; the old row (49.3 %, ppl 9.190) is replaced.

**Thinking time (PubMedQA, vs the trained setting):**

| | debate x0 | debate x1 | debate x2 | debate x3 | steps 0 | steps 4 | steps 32 |
|---|---|---|---|---|---|---|---|
| v3b, seed 17 / 23 (trained x1) | −12.9\* / −10.1\* | trained | −6.5\* / −2.6\* | — | +0.8 / −0.1 | +0.0 / +0.3 | −9.0\* / −5.6\* |
| v3c, seed 17 / 23 (trained x2) | −11.7\* / −10.1\* | +0.4 / −0.7 | trained | −0.2 / **+1.0\*** | −0.2 / +0.0 | +0.7 / +0.8 | −12.6\* / −5.0\* |

**Does the model know when it is right?** AUROC: 0.5 = no idea, 1 = perfect.
Sure / unsure = % right on the half of the questions the signal is surest /
least sure about.

| | own probability | L2 confidence |
|---|---|---|
| next word (MedQuAD), v3b seed 17 / 23 | **0.906 / 0.906** | 0.814 / 0.818 |
| next word (MedQuAD), v3c seed 17 / 23 | **0.906 / 0.906** | 0.809 / 0.813 |
| PubMedQA AUROC, v3c seed 17 / 23 | **0.617 / 0.597** | 0.528 / 0.523 |
| PubMedQA sure / unsure half, v3c seed 17 | **68.2 / 51.8** | 61.6 / 58.4 |
| PubMedQA sure / unsure half, v3c seed 23 | **64.2 / 54.2** | 61.2 / 57.2 |
| MedMCQA / MedQA AUROC, v3c seed 17 | 0.509 / 0.451 | 0.509 / 0.492 |

The own probability of the baselines and v22 is the same kind of signal
(PubMedQA AUROC 0.563–0.602, next word 0.905–0.906).

**Reading:**

1. **L2 helps over training the model alone:** every L2 model beats its
   baseline; on seed 23 significantly (+1.0 to +1.1\* average, +2.7 to
   +3.2\* PubMedQA), on seed 17 in the same direction within noise. Perplexity
   is lower on both seeds for every L2 model (\*).
2. **The v3 parts do not answer better than v22:** v22, v3b and v3c are
   within 0.1–0.4 points of each other on both seeds. v3b/v3c lower the
   perplexity more than v22 (−0.5 % vs −0.2 % against the baseline, both
   seeds); v3 vs v22 directly was not tested.
3. **Training two passes (v3c) removed the penalty of a second pass**
   (v3b −6.5\* / −2.6\*, v3c harmless) **but brought no gain:** one pass
   instead of two changes nothing (+0.4 / −0.7, noise).
4. **L2's confidence does not beat the model's own probability** (next word
   0.81 vs 0.906; PubMedQA 0.52–0.53 vs 0.60–0.62). On MedMCQA / MedQA
   neither signal knows (about 0.5).
5. **The model relies on L2 more with v3** (PubMedQA −10 to −12.5\* with L2
   off vs about −6.4\* for v22), without answering better.

## A7h. L2 v3b on two seeds (2026-11-05)

Sources: `leaderboard_v3b_s17.md`, `mcq_v3b.log`, `v3b_end.log`,
`v3b_s23_end (1).log` (the full seed-23 log), `leaderboard_v3b_s23.md`.
`*` = paired 95 % CI excludes 0.

**Seed 17 (`v3b_end` vs `v22_baseline`, `v22_end`, `v3_end`):**

| | baseline | v22_end | v3_end | v3b_end |
|---|---|---|---|---|
| MedMCQA / MedQA % right | 27.2 / 25.6 | 27.2 / 25.9 | 27.3 / 25.6 | 27.5 / 25.7 |
| PubMedQA % right | 58.9 | **60.4** | 58.3 | 59.9 (+1.0, noise) |
| Average | 37.2 | **37.8** | 37.1 | 37.7 (+0.5, noise) |
| MedQuAD ppl | 3.783 | 3.776 (−0.2 %\*) | 3.764 (−0.5 %\*) | 3.765 (−0.5 %\*) |
| PubMedQA with L2 off | — | 54.1 (−6.3\*) | 47.0 (−11.3\*) | 47.4 (**−12.5\***) |
| MedMCQA with L2 off | — | −0.0 | −0.4 | **−0.8\*** |
| debate x0 / x2 | — | −7.2\* / −0.4 | −14.5\* / +1.9 | −12.9\* / **−6.5\*** |
| descent 0 / 32 steps | — | −0.1 / −2.4\* | +1.5 / −10.3\* | +0.8 / −9.0\* |
| confidence AUROC | — | — | not measured | **0.814** (0.786 on right next words vs 0.521 on wrong) |
| training time | 1.3 h | 1.5 h | 1.9 h | 1.8 h |

**Seed 23 (`v3b_s23_end`), from the training log:** MedQuAD ppl **3.778**
(v22s23_end 3.790, baseline 3.796); L2 off +0.1016 per-token NLL [+0.0994,
+0.1038]\*; **confidence AUROC 0.818** (0.785 vs 0.515); ROUGE-L / F1 29.8 /
36.2 (v22s23_end 30.2 / 36.6). **Its row in `leaderboard_v3b_s23.md` is
invalid** (PubMedQA 49.3 %, ppl 9.190, no training time): the A3k chain was
started twice, and the second copy scored the checkpoint of the first copy
at about step 1,200 of PubMedQA. Re-scored in A3l.

**Seed-23 CI of the v22 model (asked in A7g):** `v22s23_end` vs
`v22s23_baseline`: PubMedQA **+3.2\*** points, average **+1.1\*** points —
the end-placement gain is significant on this seed.

**What the v3b logs show (the T53 fixes):**

1. **The per-token gate no longer shuts L2 off:** `tgate` 1.04 → lowest 0.52
   (steps 500–1,400), then up to 1.2 (step 3,000) and 1.5–1.6 for the rest of
   PubMedQA, 1.84 in MedQuAD (v3: 0.06 at step 500).
2. **The trajectories still mostly agree:** `vote` 0.80–0.82 in PubMedQA
   (v3: 0.78–0.83), 0.71 at the end of MedQuAD (v3: 0.75); spread ratio 0.0528
   (v3: 0.0518). The per-trajectory query did not break the agreement.
3. **No false brake at the start of MedQuAD** (v3: one at step 1). Seed 17 had
   two real bursts in PubMedQA (steps 301 and 3,087), handled by the brake.
4. **The confidence is real:** AUROC 0.814 / 0.818 on the two seeds.

**Reading:** v3b fixes v3's answers (58.3 → 59.9 %), makes the model depend
on L2 more than any earlier model, and has a confidence that tells right from
wrong next words; but on seed 17 it answers no better than v22 (59.9 vs
60.4 %), and thinking longer hurts (a second pass −6.5\*) because L2 was
only trained with one pass. Whether the confidence beats the model's own
probability was not measured yet. Both addressed in A3l (T54).

## A7g. Seed-23 repeat and L2 v3 (2026-11-05)

Sources: `mcq_all3.log` (seed 23), `leaderboard_v3.md`, `mcq_v3.log`,
`v3_end.log`. v22 recipe (1 PubMedQA + 3 MedQuAD epochs), one run each.
`*` = paired 95 % CI excludes 0.

**Seed 23 (another data split) — the L2 gain repeats:**

| | seed 17 | seed 23 | mean |
|---|---|---|---|
| baseline, PubMedQA % right | 58.9 | 56.5 | 57.7 |
| **L2 at the end**, PubMedQA % right | **60.4** | **59.7** | **60.05** (+2.35, +4.1 % relative) |
| baseline, MedQuAD ppl | 3.783 | 3.796 | |
| **L2 at the end**, MedQuAD ppl | **3.776** | **3.790** | |
| PubMedQA with L2 off | 54.1 (−6.3\*) | 53.2 (−6.5\*) | |
| debate skipped | −7.2\* | −5.2\* | |

All three end-placement runs of this recipe (59.6, 60.4, 59.7) are at or
above the best of the five same-recipe baselines (56.5–59.7). The seed-23
pair's own CI has not been computed yet (`mcq --compare --baseline
v22s23_baseline runs/v22s23_baseline runs/v22s23_end`).

**L2 v3 (`v3_end`, `configs/v3_sandbox_end.json`, seed 17) vs `v22_baseline` / `v22_end`:**

| | baseline | v22_end | v3_end |
|---|---|---|---|
| PubMedQA % right | 58.9 | **60.4** | 58.3 (−0.6, noise) |
| MedQuAD ppl | 3.783 | 3.776 (−0.2 %\*) | **3.764 (−0.5 %\*)** — best of all models |
| ROUGE-L / F1 | 31.4 / 37.9 | 32.0 / 38.5 | 31.5 / 37.8 |
| PubMedQA with L2 off | — | 54.1 (−6.3\*) | **47.0 (−11.3\*)** |
| debate skipped | — | −7.2\* | **−14.5\*** |
| descent 16 / 32 steps | — | −0.4 / −2.4\* | −3.1\* / −10.3\* |
| L2 params, training time | —, 1.3 h | 19.6M, 1.5 h | 21.9M, 1.9 h |

- v3 made L2 central (without it the model is below plain SmolLM2: 47.0 vs
  51.7 %) and gave the best perplexity, but not better answers.
- With the aligned anchor, the descent pulls back to the model's own state:
  32 steps (48.0 %) ≈ L2 off (47.0 %). In v3 the debate is the thinking part.

**What the v3 training log shows (`v3_end.log`) — fixed in T53:**

1. **The per-token gate switched L2 off for the reasoning phase:** `tgate`
   1.06 → 0.03–0.06 by step 500 of PubMedQA, ~0.1–0.6 for the rest of
   phase 1; only in MedQuAD did it open (1.4 → 1.73).
2. **The debate collapsed into agreement:** `vote` 0.69 → 0.83, spread
   ratio 0.0518 at the end (floor 0.05) — the 5 trajectories started almost
   equal and read the text with the same query, so they read the same thing.
3. **A false brake at step 1 of MedQuAD** (new data, larger gradients): L2
   LR halved, gates ×0.9.
4. **Confidence:** `conf=` followed the share of right tokens (~0.55 in
   PubMedQA, 0.6–0.76 in MedQuAD), but nothing measured whether it is higher
   on the right tokens.

## A7f. Benchmark of every model: % right, L2 off, thinking time (2026-11-02)

Every finished model scored by `python -m ekdant.gen_eval mcq --all`
(T46–T49) on the same multiple-choice questions: MedMCQA validation (4,170,
chance 25 %), MedQA-USMLE test (1,273, chance 25 %), PubMedQA pqa_labeled
(1,000, yes / no / maybe, chance 33 %). Answer = the option with the highest
mean log-probability per token. `*` = paired 95 % bootstrap CI excludes 0.
Seed 17 for every run, one run per model. Sources: `leaderboard.md`,
`leaderboard_v22.md`, `mcq_all.log`, `mcq_all2.log` (the forced v26 models
re-scored with their gate floor after T49).

**MedMCQA and MedQA sit at chance for every model** (25–28 %), plain SmolLM2
included: a 135M model lacks the exam knowledge. **PubMedQA** (the answer is
in the abstract) is the test that separates the models; plain SmolLM2 51.7 %.

**v22 recipe (1 PubMedQA + 3 MedQuAD epochs) vs `v22_baseline`:**

| model | L2 | MedMCQA | MedQA | PubMedQA | average | MedQuAD ppl | ROUGE-L | F1 | PubMedQA with L2 off |
|---|---|---|---|---|---|---|---|---|---|
| `v22_baseline` | — | 27.2 | 25.6 | 58.9 | 37.2 | 3.783 | 31.4 | 37.9 | — |
| **`v22_end`** | end, free | 27.2 | 25.9 | **60.4** (+1.5) | **37.8** (+0.6) | **3.776** (−0.2 %\*) | **32.0** | **38.5** | 54.1 (−6.3\*) |
| `v22_mid` | after layer 20 | 27.3 | 26.0 | 59.8 (+0.9) | 37.7 (+0.5\*) | 3.782 (−0.0 %\*) | 31.5 | 37.9 | 59.2 (−0.6) |
| `v22_multi` | layers 10/20/30 | 27.4 | 25.8 | 59.3 (+0.4) | 37.5 (+0.2) | 3.779 (−0.1 %\*) | 31.7 | 38.2 | 58.3 (−1.0) |

- **Best model: `v22_end`.** Against its baseline: PubMedQA +1.5 points
  (+2.5 % relative), average +0.6 points (+1.6 %), perplexity −0.2 % (real),
  ROUGE-L +1.9 %, F1 +1.6 %; cost +19.6M parameters (+14.6 %), +0.2 h.
  **The accuracy gain is within noise** on 1,000 questions; four same-recipe
  baseline runs gave PubMedQA 58.9–59.7.
- **`v22_end` depends on L2:** L2 off −6.3 points\*, debate skipped −7.2\*
  — below its own baseline, so the backbone handed part of the job to L2.
- `v22_mid`'s real +0.5 average does not come from L2 at answer time: L2 off
  changes almost nothing (ppl 3.781, PubMedQA 59.2).

**v25 recipe (3 + 5 epochs) vs `v25_baseline`; v26 = forced L2 (re-scored, T49):**

| model | L2 | MedMCQA | MedQA | PubMedQA | average | MedQuAD ppl | PubMedQA with L2 off |
|---|---|---|---|---|---|---|---|
| `v25_baseline` | — | 27.5 | 25.4 | **57.1** | **36.7** | 3.925 | — |
| `v25_end` | end, free | 27.4 | 26.1 | 54.9 | 36.1 | 3.921 | 55.3 |
| `v25_mix` | mix (9 sites), free | 27.8 | 26.1 | 54.4 | 36.1 | 3.918 | 54.2 |
| `v26_end_forced` | end, forced (floor 0.5) | 26.8 | 26.0 | 50.9 | 34.6 | 4.026 | 51.8 |
| `v26_mix_forced` | mix, forced (floor 0.4) | 27.5 | 25.9 | 48.1 | 33.8 | 4.066 | 33.8 |

- **The longer recipe overfits every model:** PubMedQA held-out perplexity
  is best after epoch 1 and worse after epochs 2–3; baseline 58.9 → 57.1 %,
  benchmark ppl 3.78 → 3.93. It hurt the L2 models more (end −5.5 points vs
  baseline −1.8). Use the v22 recipe for new runs.
- **Forcing L2 made answers worse** (−6 to −9 PubMedQA points vs
  `v25_baseline`), although it made the model depend on L2 (`v26_mix_forced`
  with L2 off: 33.8 %, chance).

**Thinking time (PubMedQA % right; same trained model, more / fewer
anchored-descent steps, trained 8):**

| model | 0 | 4 | **8** | 16 | 32 |
|---|---|---|---|---|---|
| `v25_end` | 53.1\* | 53.7\* | 54.9 | 55.5 | 57.7\* |
| `v25_mix` | 52.7\* | 53.5\* | 54.4 | 56.2\* | 57.1\* |
| `v22_end` | 60.3 | 60.5 | 60.4 | 60.0 | 58.0\* |
| `v26_end_forced` | 57.9 | 55.5 | 50.9 | 43.0 | 33.9 |
| `v26_mix_forced` | 61.2 | 55.0 | 48.1 | 35.1 | 25.7 |

- `v25_end` / `v25_mix`: fewer steps cost accuracy and more steps help —
  the pattern expected from step-by-step refinement; at 32 steps they reach
  the baseline's level (57.1), not above it. One seed, six settings per model
  (multiple comparisons).
- `v22_end`: flat, 32 steps hurt; the debate is what matters (debate skipped
  −7.2\*).
- Forced models: the opposite — the descent hurts them. `v26_mix_forced`
  with 0 steps (61.2 %) is the highest PubMedQA score of any setting, but the
  setting was picked after seeing the test, so it is **not** a result; it
  would need choosing on validation data first.

**Verdict.** L2 gives a small real perplexity gain and the best accuracy
(`v22_end`), and the best model clearly depends on L2, but no accuracy gain
is significant yet. Next: the seed-23 repeat of `v22_baseline` / `v22_end`
(A3i) and L2 v3 (A3j), which fixes the gaps found in L2 (T50–T52).

## A7a. Paired results (2026-10-24, the thesis numbers)

Both arms with the A3 flags, seed 17, one A100 each (`v2_baseline-part3.log`,
`v2_sandbox-part3.log`; results in `09-Code/Runs/`, git-ignored).

| | baseline | sandbox |
|---|---|---|
| params | 134,515,008 | 154,109,952 (+19,594,944) |
| MedQuAD benchmark ppl (8,258 answers) | 3.7817 | **3.7795** |
| MedQuAD validation ppl | 3.958 | 3.956 |
| PubMedQA held-out ppl, after phase 1 → final | 7.536 → 8.191 | 7.534 → 8.188 |
| ROUGE-L / token F1 (1,000 generated) | 0.3127 / 0.3770 | 0.3137 / 0.3789 |
| gate `|g|` / L2 size `l2` | — | 0.0054 / 0.7–5.2 |
| wall-clock, peak GPU memory | 4,612 s, 16.6 GB | 5,807 s (+26 %), 22.8 GB |
| skipped steps | 0 | 0 |

`python -m ekdant.gen_eval compare`: per-token NLL **−0.0006, 95 % CI
[−0.0007, −0.0005]** — the interval excludes 0, but the effect is 0.06 % of
perplexity. Three same-seed baseline runs gave benchmark ppl 3.782 each and
ROUGE-L 0.3127–0.3155 / F1 0.3770–0.3797, so the generation scores tie.
**Verdict: a practical tie;** the network kept L2's gate almost closed.

## A7e. v25 results: 3 PubMedQA + 5 MedQuAD epochs (2026-10-29)

Seed 17, L2 optional (gates free). MedQuAD benchmark: 8,258 questions, 1,000
generated answers. NLL difference vs baseline, paired bootstrap 95 % CI.

| run | bench ppl | ROUGE-L | F1 | PubMedQA held ppl | final `|g|` | Δ NLL vs baseline [95 % CI] | time |
|---|---|---|---|---|---|---|---|
| `v25_baseline` | 3.925 | 0.3087 | 0.3762 | 8.916 | — | — | ~2 h 45 min |
| `v25_end` | 3.921 | **0.3137** | **0.3810** | 8.913 | 0.0746 | −0.0011 [−0.0015, −0.0008] | ~3 h 50 min |
| `v25_mix` | **3.918** | 0.3092 | 0.3762 | **8.887** | 0.1192 | **−0.0019 [−0.0022, −0.0015]** | ~16 h 40 min |

- Both L2 placements beat the baseline (CIs exclude 0); the mix gains most in
  perplexity. ROUGE-L/F1 differences are within same-seed noise (~0.003).
- More epochs hurt every arm: PubMedQA val ppl is best after epoch 1 (7.68)
  and rises in epochs 2–3 (7.78); benchmark ppl 3.93 vs 3.78 at 1 + 3 epochs.
- The gates were free: both first closed (end 0.023 → 0.015, mix 0.062 →
  0.052 by step 6,500), then opened as L2 became useful, fastest in MedQuAD.
- Stable: no skipped steps; 2 brake events in the mix (steps 6,040/6,043, l2 3.1).

## A7d. v2.2 four-run results (2026-10-27, the current thesis numbers)

`v22_*.log`; identical flags; no skipped steps, **no brake events**.

| run (seed 17, 1 epoch, gate control) | benchmark ppl | per-token NLL vs baseline (95 % CI) | ROUGE-L / F1 | PubMedQA ppl | \|g\| | peak mem |
|---|---|---|---|---|---|---|
| baseline | 3.7826 | — | 0.3144 / 0.3788 | 8.205 | — | 16.6 GB |
| L2 after layer 20 | 3.7815 | −0.0003 [−0.0003, −0.0002] | 0.3152 / 0.3792 | 8.208 | 0.063 | 22.9 GB |
| L2 at layers 10/20/30 (shared) | 3.7792 | −0.0009 [−0.0010, −0.0008] | 0.3171 / 0.3820 | 8.196 | 0.071 (0.037 / 0.050 / 0.127) | 34.9 GB |
| **L2 at the end** | **3.7761** | **−0.0017 [−0.0019, −0.0016]** | **0.3202 / 0.3852** | **8.176** | 0.028 | 22.8 GB |

Every L2 run beats the baseline beyond its interval; **L2 at the end wins on every
measure** (−0.17 % perplexity; ROUGE-L / F1 +0.006, above the 0.3127–0.3155 /
0.3770–0.3797 spread of three same-seed baselines; less PubMedQA forgetting). The
three-depth run opened its deepest gate most. Wall-clock: baseline 4,613 s, end
5,274 s (+14 %); the two inner runs shared their GPU with other jobs, so their
times (≈ 4 h) are not comparable. One seed — confirm with `--seed 23`.

## A7c. v2.1 results (L2 after layer 20, 2 PubMedQA epochs, 2026-10-24)

`v21_baseline.log`, `v21_sandbox.log`; seed 17, gate LR 1e-3.

| | baseline | L2 after layer 20 |
|---|---|---|
| MedQuAD benchmark ppl | 3.914 | **3.913** |
| per-token NLL vs baseline (95 % CI) | — | −0.0002 [−0.0003, −0.0001] |
| ROUGE-L / token F1 | 0.3111 / 0.3726 | 0.3065 / 0.3682 |
| PubMedQA held-out ppl, after phase 1 → final | 7.593 → 8.340 | 7.592 → 8.333 |
| gate `|g|` / L2 size `l2` | — | 0.029 (still rising) / 0.3–16 |
| wall-clock, peak memory | 8,053 s, 16.6 GB | 10,491 s (+30 %), 22.9 GB |

A tie again, and the **second PubMedQA epoch hurt both** (benchmark 3.914 vs
3.782 with 1 epoch; MedQuAD validation 4.106 vs 3.958) — hence the 1-epoch
recipe of A3.

## A7b. Reference numbers (first baseline run, 2026-10-23)

One seed, one shared A100 (`CUDA_VISIBLE_DEVICES=1`), the flags in A3. Phase 1
took 1 h 02 m 48 s; each MedQuAD epoch about 2 min 10 s; about 1 h 15 min end
to end including generation.

| measured on | before training | after PubMedQA | final |
|---|---|---|---|
| MedQuAD benchmark half (8,258 answers) — **ppl** | 7.578 | — | **3.782** |
| MedQuAD validation questions — ppl | 7.508 | — | 3.958 |
| PubMedQA held-out (2,000) — ppl | 9.703 | 7.534 | 8.192 |

Phase-1 validation curve (PubMedQA held-out ppl at 25/50/75/100 %): 7.811,
7.660, 7.567, 7.534. MedQuAD validation per epoch: 4.314, 3.986, 3.958 (all
three new bests). Generated answers (1,000 benchmark questions): ROUGE-L
0.316, token F1 0.380. Training loss stayed near 2.0 with backbone gradient
norm 1.4–2.0 throughout; no skipped steps.

The first sandbox run diverged at about step 400 (T32) and is being repeated
with the fixed code. Re-run both arms into new folders (for example
`runs/v2b_baseline`, `runs/v2b_sandbox`) so this run stays as a reference for
run-to-run variation.

## A8. v2 troubleshooting

| symptom | fix |
|---|---|
| `error: GPU n has only x GB free` | other users' jobs fill that GPU — pick another with `CUDA_VISIBLE_DEVICES` |
| `error: CUDA is not available` | the GPU/driver is broken in this container; fix it (the run will not silently use the CPU). `--gpu cpu` only for smoke runs |
| `error: this run was started with different settings` | resume with the original flags (the message lists them) |
| `CUDA out of memory` mid-run | both arms to `--batch-size 4 --grad-accum 8`, then `--resume` |
| `expected m1 and m2 to have the same dtype … BFloat16` | old code: transformers 5 loads SmolLM2 in bf16; fixed (the backbone is cast to float32) — `git pull` |
| sandbox log: `gnorm` jumps to huge values or `inf`, loss in the thousands, then `OverflowError: math range error` | old code (T32, fixed): the L2 output reached the logits unnormalised. `git pull`, delete `runs/v2_sandbox`, re-run the sandbox arm only (the baseline is unaffected) |
| sandbox stops with `20 consecutive non-finite steps` around step 200 (gnorm 10¹¹+) | old code (T33, fixed): the debate rounds compounded their size; `git pull` (debate pre-norm), delete that run folder, re-run the sandbox arm |
| many `brake: L2 burst` lines and `brake=` falling towards 0.05 | L2 keeps spiking; the brake holds it, but the gate cannot open. Report the log; a gentler `--brake-spike 4` or a lower `--gate-boost` are the knobs (T37) |
| `warning: non-finite loss/gradient at step … - update skipped` | the guard dropped one bad update (T32). A few are harmless; after `--max-bad-steps` (20) in a row the run stops — report it |
| `|g|` stays ≈ 0 for the whole run | the model chose not to use the add-on; that is a result — report it |
| `ModuleNotFoundError: transformers` | `pip install -e .` again (v2 added the dependency) |
| `OSError: We couldn't connect to 'https://huggingface.co' to load the files, and couldn't find them in the cached files` on the first v2 run | old code (T31, fixed): the one-time download for an empty cache was blocked inside `transformers` 4.x. `git pull`; on old code, put `HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0` in front of the first run |
| tests fail with `LlamaForCausalLM requires the PyTorch library`; log says `PyTorch >= 2.6 is required but found 2.2.2` | `transformers` 5.x was installed; it needs PyTorch ≥ 2.6. `git pull && pip install -e .` installs the pinned `transformers<5` (T30) |

---

# Part B — v1: from-scratch MCQ pilot (kept for reproducibility)

Every v1 command below still works unchanged (`--task mcq` is the default).

## Quick start (v1)

```bash
python -m ekdant.train --variant baseline --out /tmp/bas --limit 64 --epochs 1 --ft-epochs 1 --batch-size 4 --no-compile
python -m ekdant.train --variant sandbox  --out /tmp/sbx --limit 64 --epochs 1 --ft-epochs 1 --batch-size 4 --no-compile
# real training + benchmark: §3.3 (one model at a time, GPU)
```

---

## 0. What you are running

The code (`09-Code/src/ekdant/`) is **T + L2**: `embed → T (windowed dense
Transformer) → L2 (sandbox) → head`. The thesis's L1 SSM layer is specified
but not implemented, and is not in this package.

The experiment is an **architecture-matched A/B**: two models identical in
every setting except `use_sandbox`.

| variant | total params | embeddings | T (12 blocks) | L2 sandbox | config |
|---|---|---|---|---|---|
| `baseline` | **43.53M** | 16.78M | 26.75M | — | `configs/baseline_50m.json` |
| `sandbox` | **50.09M** | 16.78M | 26.75M | 6.56M | `configs/sandbox_50m.json` |

The embedding counts include all 32,768 allocated rows; the tokenizer learns
26,766 entries, so 6,002 rows (3.07M parameters, identical in both models) are
never used. Any accuracy difference between the two models comes from L2 —
but the sandbox model is also 15 % larger and does more work per token, so
always report it as *architecture-matched, not parameter-matched*.

**The protocol in one picture** (one command runs all of it, in order):

```
MedMCQA train (182,496 rows) ──► phase 1: train
MedMCQA validation (4,170 usable) ──► score after phase 1 · pick the checkpoint · measure forgetting
MedQA train (10,256) ── seed-locked split ──┬─ 60 % (6,106) ──► phase 2: fine-tune
                                            └─ 40 % (4,072) ──► THE BENCHMARK — never trained on, scored once
MedQA test (1,273) ──► second untouched number
```

The model is never trained on both datasets at once, never sees the 40 %
benchmark during training, and never picks a checkpoint with it.

---

## 1. Prerequisites

| need | notes |
|---|---|
| Python 3.10+ | verified on 3.11 and 3.12 |
| PyTorch 2.2+ | CUDA GPU for real runs; CPU is fine for tests and smoke runs. Exact pins and tested versions: Part A1 and `09-Code/requirements.txt` |
| internet on the first run | MedMCQA (~183k rows) and MedQA (~11k rows) download into the Hugging Face cache once; after that everything runs offline |
| disk | a few GB for the dataset cache + ~0.5 GB per run folder |
| GPU memory | modest: batches are padded only to the longest row in the batch (MedMCQA p50/p99 = 34/118 tokens, MedQA 173/364, max 857). A 16 GB T4 runs batch 6 × accumulation 8 comfortably |

Pure PyTorch — no `flash-attn`, `mamba-ssm`, `triton` or `causal-conv1d`.

---

## 2. Install

```bash
cd 09-Code
pip install -e .[dev]                     # package + pytest
python -c "import ekdant; print('ok')"    # must print ok
```

> [!important]
> `pip install -e .` needs the **trailing dot**. Without it pip prints
> `-e option requires 1 argument`, nothing is installed, and training later
> fails with `ModuleNotFoundError: No module named 'ekdant'`.

`pyproject.toml` pins `datasets>=2.19,<5` and `pyarrow>=12,<21`, so the
install works on both numpy 1.x (conda/Jupyter images) and numpy 2.x.

### Linux / Kaggle / Jupyter notes

- Use `pip` and `python` from the **same** environment (on conda images:
  `/opt/conda/bin/pip` and `/opt/conda/bin/python`).
- PyTorch is preinstalled on most Kaggle/Jupyter images; `pip install -e .`
  reuses it.
- Do **not** upgrade numpy on a conda image — it breaks the prebuilt
  pandas/scipy. If an old clone pulled a pyarrow that needs numpy 2:
  `pip install "datasets==3.6.0" "pyarrow<21"`.
- No-install fallback (from `09-Code/`):
  `PYTHONPATH=src python -m ekdant.train ...`

### First run and the dataset cache

Datasets are downloaded once, then always read from the local cache — the
code runs in offline mode by default so a flaky network can never stall
training (T19). On an empty cache it goes online exactly once to download,
then switches back. If a fresh machine fails with
`Couldn't reach 'openlifescienceai/medmcqa' on the Hub (OfflineModeIsEnabled)`,
you are on code from before that fix (T26): `git pull`, or put
`HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0` in front of the first command.

---

## 3. Train

### 3.1 Smoke test first (~2 min per model, CPU is fine)

```bash
python -m ekdant.train --variant baseline --out /tmp/bas --limit 64 --epochs 1 --ft-epochs 1 --batch-size 4 --no-compile
python -m ekdant.train --variant sandbox  --out /tmp/sbx --limit 64 --epochs 1 --ft-epochs 1 --batch-size 4 --no-compile
```

`--limit 64` uses 64 rows per dataset. It checks the whole pipeline — tokenizer,
both phases, checkpoints, the benchmark, `results.json` — in a couple of
minutes. Accuracy will be near chance; that is expected. Smoke numbers are
never results.

### 3.2 The recipe

| setting | value | why |
|---|---|---|
| batch | `--batch-size 6 --grad-accum 8` (effective 48) | fits a 16 GB T4; same effective batch as the 24 × 2 default |
| phase 1 | all of MedMCQA, `--epochs N`, lr 3e-4 cosine, 200 warmup steps | see the warning below for choosing N |
| phase 2 | 60 % of MedQA, `--ft-epochs 10 --ft-lr 5e-5` | only 6,106 rows — a longer or hotter fine-tune memorises them (T21) |
| answer weight | `--answer-weight 10` | the answer letter is 1 token in ~34–173; without this, almost none of the gradient trains the actual decision (T22) |
| seed | `--seed 17` (default) | also fixes the 60/40 MedQA split — identical for both models |

> [!warning] **Choosing `--epochs` (phase 1) — read before a long run (T25).**
> A 100-epoch baseline run reached 33.33 % MedMCQA validation after phase 1 —
> the same as a 3-epoch run (33.31 %) — with training loss 0.58 against
> validation loss 4.61. Phase 1 memorises MedMCQA long before epoch 100. Every
> phase-1 epoch now prints a `monitor medmcqa_val` line: run once, see where
> that curve stops rising, and use roughly that many epochs for both models.
> With the current recipe the curve peaked at epoch 1 (20-epoch run: 27.36 →
> 33.33 → 32.16 → 32.13 %; 2-epoch run: 32.57 → 33.91 %), so **use `--epochs 2`**.

Step counts at effective batch 48: phase 1 = **3,802 optimizer steps per
epoch**; phase 2 = **128 per epoch** (1,280 for 10 epochs). For example
`--epochs 2` gives 7,604 + 1,280 = **8,884** steps; `--epochs 100` gave 381,480.

### 3.3 Full A/B — commands

Run **one model at a time**; each uses the whole GPU. Keep every flag
identical between the two runs (only `--variant` and `--out` change) — any
other difference invalidates the comparison.

```bash
cd 09-Code
FLAGS="--batch-size 6 --grad-accum 8 --epochs 2 --ft-lr 5e-5 --ft-epochs 10 --answer-weight 10"

# 1) baseline first
nohup python -m ekdant.train --variant baseline --out runs/baseline $FLAGS > baseline.log 2>&1 &
tail -f baseline.log                  # Ctrl-C stops watching, not training

# 2) after baseline.log ends with "wrote runs/baseline/results.json":
#    give the sandbox model the identical vocabulary, then start it
mkdir -p runs/sandbox && cp runs/baseline/tokenizer.json runs/sandbox/
nohup python -m ekdant.train --variant sandbox --out runs/sandbox $FLAGS > sandbox.log 2>&1 &
tail -f sandbox.log
```

`--epochs 2` is where the phase-1 validation curve peaked (§3.2, §6.3). Multi-GPU: replace
`python -m` with `torchrun --nproc_per_node=4 -m` (still one model at a
time; `--batch-size` is per GPU, so the effective batch grows with GPUs).

Notes:
- **Use a new `--out` for each new run.** The script refuses to start in a
  folder that already holds `last.pt`, so it can never overwrite a finished
  or paused run by accident. Use `--resume` (§4) to continue one.
- The tokenizer copy is optional — both runs train the same tokenizer from the
  same seeded sample (both logged runs learned 26,766 entries) — but copying
  guarantees an identical vocabulary.

### 3.4 How long it takes (16 GB T4)

Measured on the baseline: **~6.3 optimizer steps/s ≈ 10 min per MedMCQA epoch**
(fp16, ~11.9k tokens/s); one phase-2 epoch ≈ 25 s; each MedMCQA-validation
check adds a few seconds per epoch. The sandbox model does K = 4 trajectories,
2 debate rounds and 8 descent steps per token — **estimated** at ~1.5× the
baseline on a T4 (its first `eta=` line tells you).

**Measured on a shared 80 GB GPU** (2-epoch recipe, batch 6 × 8): baseline
18m42s + 15m08s for the two MedMCQA epochs (~7.9k tokens/s), ~31 s per
fine-tune epoch, ~45 min end to end. Sandbox 23m15s + 18m25s (~6.5k tokens/s,
**~1.2× the baseline**). The first epoch includes `torch.compile` warm-up.

| `--epochs` | optimizer steps | baseline | sandbox (est.) |
|---|---|---|---|
| 3 | ~12.7K | ~35 min | ~55 min |
| 14 | ~54.5K | ~2.5 h | ~3.8 h |
| 40 | ~153K | ~6.8 h | ~10 h |
| 100 | ~381K | ~17 h | ~26 h |

The first `eta=` lines of a run are inflated by `torch.compile` warm-up
(~150 s) and settle within a few hundred steps.

### 3.5 Watching progress

Real lines from a finished baseline run (note: that run used the older
recipe, so its phase 2 shows `100 epochs ... lr 0.0003` instead of the
recipe's `10 epochs = 1280 steps, lr 5e-05`):

```
=== stage medmcqa  n=182496 (epoch 0+) | 3802 opt/epoch x 100 epochs = 380200 steps, lr 0.0003 cosine, warmup 200 ===
[medmcqa] ep0 step 100/380200 (0%) loss=6.8995 lr=1.50e-04 gnorm=4.09 tok/s=1206 eta=165h39m20s
[medmcqa] ep0 done loss=3.7137 gnorm=1.55 lr_end=3.00e-04 tok/s=9631 time=12m25s
[phase1 test medmcqa_val] acc=33.33% loss=4.6092 n=4170  (after MedMCQA training, before MedQA fine-tune)
=== stage medqa_ft  n=6106 (epoch 0+) | 128 opt/epoch x 100 epochs = 12800 steps, lr 0.0003 cosine, warmup 200 ===
[medqa_ft] ep0 done loss=3.4885 gnorm=4.76 lr_end=1.90e-04 tok/s=44108 time=0m24s
[medqa_ft] ep0 eval medmcqa_val acc=31.80% loss=3.7552 n=4170
[medqa_ft] ep0 new best medmcqa_val 31.80% -> best.pt
selection on medmcqa_val: last.pt=27.58%  best.pt=31.80%
final benchmark uses best.pt (medmcqa_val 31.80%)
[test medqa_bench] acc=26.89% loss=2.7601 n=4072
[test medqa_test] acc=27.02% loss=2.7900 n=1273
```

Two line types were added after that run (format shown from a smoke run; its
numbers mean nothing):

```
[medmcqa] ep0 sandbox anchor_energy=247.9 trajectory_variance=0.2805 spread_ratio=0.281
[medmcqa] ep0 monitor medmcqa_val acc=32.81% loss=8.9922 n=64
```

| line / field | meaning — and what healthy looks like |
|---|---|
| `step X/Y (%)` | optimizer steps into the current phase — your "how far along" number |
| `loss` | running average of the training loss; should fall |
| `lr` | rises during the 200 warm-up steps, then decays (cosine) to ~0 at the end of each phase |
| `gnorm` | gradient norm before clipping at 1.0; ~0.5–3 is normal, a collapse toward 0 means training stalled |
| `tok/s`, `eta` | throughput and time left in the **phase** |
| `epN done …` | epoch summary: mean training loss, mean gnorm, lr at epoch end, wall time |
| `epN monitor medmcqa_val …` | phase 1 only: validation accuracy each epoch, **monitoring only**. When it stops rising, more phase-1 epochs are memorisation (T25) |
| `epN sandbox …` | sandbox model only: average `anchor_energy`, `trajectory_variance`, `spread_ratio` (ρ) over real tokens. ρ stuck below 0.05 means the trajectories collapsed into one and L2 is doing nothing |
| `[phase1 test medmcqa_val]` | MedMCQA validation after phase 1 — the "before" number for forgetting |
| `epN eval medmcqa_val …` / `new best … -> best.pt` | phase 2: validation each epoch; a new best saves `best.pt` |
| `selection on medmcqa_val …` | the final pick: whichever of `best.pt` / `last.pt` scores higher on validation (ties keep `best.pt`) |
| `[test medqa_bench]` | **the benchmark** — appears once, at the very end |

### 3.6 What one command does, step by step

1. Loads the config (`--config`, else `configs/<variant>_50m.json`; `baseline`
   always forces `use_sandbox=False`).
2. Trains a BPE tokenizer on 20,000 MedMCQA prompts (budget 32,768; it learns
   26,766) and saves `<out>/tokenizer.json` — or reuses one already there.
3. **Phase 1:** trains on all 182,496 labelled MedMCQA rows for `--epochs`
   epochs (the 326 rows without an answer are dropped), checking MedMCQA
   validation every `--eval-every` epochs for monitoring, then records the
   phase-1 result in `results.json → phase1`.
4. **Phase 2:** fine-tunes on the 60 % MedQA partition (6,106 rows) for
   `--ft-epochs` epochs at `--ft-lr`, with its own warm-up and cosine. After
   each epoch it saves `last.pt`, scores MedMCQA validation, and saves `best.pt`
   on a new best.
5. **Final protocol:** picks the better of `best.pt` / `last.pt` on MedMCQA
   validation, then scores the 40 % MedQA benchmark (once) and the official
   MedQA test, and writes everything to `results.json`.

### 3.7 All flags

| flag | default | meaning |
|---|---|---|
| `--variant` | required | `baseline` or `sandbox` |
| `--out` | required | run folder (checkpoints, tokenizer, results) — new folder per run |
| `--config` | `configs/<variant>_50m.json` | custom model config JSON |
| `--batch-size` | 24 | per GPU |
| `--grad-accum` | 2 | effective batch = batch × accum × number of GPUs |
| `--lr` | 3e-4 | phase-1 peak learning rate (cosine) |
| `--warmup` | 200 | warm-up optimizer steps, per phase |
| `--epochs` | 3 | phase-1 (MedMCQA) epochs |
| `--ft-lr` | = `--lr` | phase-2 (MedQA) peak learning rate — use `5e-5` |
| `--ft-epochs` | = `--epochs` | phase-2 epochs — use `10` |
| `--answer-weight` | 0.0 | extra loss on the answer letter — use `10` (`0` = plain language-model loss) |
| `--seed` | 17 | randomness **and** the 60/40 MedQA split — keep identical across models |
| `--eval-every` | 1 | score MedMCQA validation every N epochs (phase 1: monitoring; phase 2: also `best.pt`); `0` = only at the end |
| `--log-every` | 100 | progress line every N optimizer steps (`0` = epoch summaries only) |
| `--limit` | none | rows per dataset — smoke tests only |
| `--no-compile` | off | skip `torch.compile` (use on CPU, or if compile crashes) |
| `--resume` | off | continue an interrupted run (§4) |
| `--eval-only` | off | no training; re-run the final protocol on a finished run (§5.2) |

---

## 4. Resuming an interrupted run

Re-run the **exact same command** with `--resume` added:

```bash
nohup python -m ekdant.train --variant sandbox --out runs/sandbox $FLAGS --resume >> sandbox.log 2>&1 &
```

A checkpoint (`last.pt`) is written after every epoch, so at most one epoch is
lost. On resume:

| restored | from |
|---|---|
| model weights, finished (phase, epoch) pairs — those are skipped | `last.pt` |
| learning-rate position inside the current phase, epoch counter, history, best validation score | `last.pt` |
| tokenizer (never retrained) and the exact model config | `<out>/tokenizer.json`, `<out>/config.json` |
| the phase-1 result | `<out>/results.json` |

Not restored: the optimizer's internal state (expect a small loss bump on the
first resumed batch) and the shuffle order (rows after the break may come in a
different order — the 60/40 split itself never changes). Keep `--epochs`,
`--ft-epochs`, `--ft-lr` and `--answer-weight` the same as the original run;
changing them shifts which epochs count as finished.

---

## 5. Testing

### 5.1 Unit suite (CPU, ~10 s)

```bash
python -m pytest            # 346 tests
```

Covers: parameter accounting and config consistency; layer T (causal + window
mask, no future leakage, GQA, RoPE); the sandbox (K trajectories, debate,
descent moves the readout, collapse floor, per-position `lowest_energy`
readout, padding-free diagnostics); end-to-end loss decrease for both models;
the data layer (both dataset schemas, rejection rules, offline/online toggle);
the evaluator (answer position, sample-weighted loss); the learning-rate
schedule and gradient-accumulation flush; and the seed-locked 60/40 split.

### 5.2 Re-score a finished run (no training)

```bash
python -m ekdant.train --variant sandbox --out runs/sandbox --eval-only --no-compile
```

Needs `last.pt` and `tokenizer.json` in `--out`. Runs the same final protocol
as training (pick `best.pt` vs `last.pt` on validation → benchmark) and
rewrites `results.json`, keeping the recorded phase-1 result. Useful for
re-scoring on another machine (CPU works, just slower).

---

## 6. Benchmarking

### 6.1 What is measured

**Letter accuracy:** at the position right before the answer letter, the
model's scores for the four letter tokens (A–D) are compared and the highest
one is its answer. No free-form generation.

**Chance is not 25 %.** The answer letters are not balanced, so a model that always outputs the most common letter scores the *majority rate*: MedMCQA validation **32.11 %** (always A), `medqa_bench` **25.69 %** (always B), `medqa_test` **27.73 %** (always A). Compare every accuracy with these, and check `pred_counts` — a model piled on one letter has learned only the label prior (T27).

Every evaluation in `results.json` also stores `pred_counts` (how often the
model chose each letter), `gold_counts` and `majority_accuracy`, and the log
line ends with `pred A/B/C/D=… majority=…%`.

| key in `results.json` | rows | role |
|---|---|---|
| `test.medqa_bench` | 4,072 | **the benchmark — the number you quote.** Never trained on, never used to pick a checkpoint, scored once |
| `test.medqa_test` | 1,273 | official MedQA test — a second clean number |
| `phase1.medmcqa_val` → `test.medmcqa_val` | 4,170 | MedMCQA before → after the MedQA fine-tune: how much it forgot. Report the change, not the final value alone (validation also chose the checkpoint) |
| `selected` | — | which checkpoint (`best.pt` / `last.pt`) produced the benchmark numbers |

MedMCQA's public **test** split has no answers (`cop = -1` on every row) and is
never scored (T18).

### 6.2 Compare the two models

```bash
python - <<'PY'
import json
for v in ("baseline", "sandbox"):
    r = json.load(open(f"runs/{v}/results.json"))
    t, s = r["test"], r["selected"]
    p1 = r.get("phase1", {}).get("medmcqa_val", {}).get("accuracy")
    print(f"{v:9s} params={r['params']/1e6:.2f}M ckpt={s['checkpoint']}  "
          f"medqa_bench={t['medqa_bench']['accuracy']*100:.2f}%  "
          f"medqa_test={t['medqa_test']['accuracy']*100:.2f}%  "
          f"medmcqa_val {(p1 or 0)*100:.2f}% -> {t['medmcqa_val']['accuracy']*100:.2f}%")
PY
```

**Is the difference real?** With one seed and ~4,000 benchmark rows, the
noise on an accuracy is about ±0.7 points. A gap smaller than ~2 points is a
tie — report it as one. A tie is a publishable result for this thesis.

### 6.3 Reference numbers (what a real run looks like)

**2-epoch baseline, current recipe** (`--epochs 2 --ft-lr 5e-5 --ft-epochs 10
--answer-weight 10`, batch 6 × 8, one seed, shared 80 GB GPU): MedMCQA
validation 32.57 % after epoch 0 and **33.91 %** after phase 1 (majority 32.11 %);
best fine-tune checkpoint 34.39 % (fine-tune epoch 1); `medqa_bench` **25.44 %**
(majority 25.69 %); `medqa_test` **29.62 %** (majority 27.73 %). Only the MedQA
test number clears its majority rate, by 1.9 points (noise ±1.3). The sandbox
run with the same flags reached 32.23 % after phase 1, then stopped with a CUDA
out-of-memory error at the start of phase 2 because other processes held the
shared GPU. It was not re-run: v1 was superseded by v2 (Part A, T28).

A 20-epoch baseline with the same recipe was stopped early: its monitor line
peaked at epoch 1 (33.33 %) and fell after, while training loss kept dropping —
the reason the recipe now uses `--epochs 2`.

**3-epoch A/B** (T4, batch 6 × 8, one seed). It predates the 60/40 protocol —
it fine-tuned on all of MedQA and has no `medqa_bench` — so never compare it
with a new `medqa_bench`:

| model | params | MedMCQA val (4,170) | MedQA test (1,273) |
|---|---|---|---|
| baseline | 43.53M | 33.31 % | 25.69 % |
| sandbox | 50.09M | 32.01 % | 26.08 % |

A tie: the MedMCQA gap (1.3 points) is within noise, and MedQA sat at chance
because its fine-tune was only ~638 optimizer steps.

**100-epoch baseline, older recipe** (no `--ft-lr`/`--ft-epochs`, so phase 2
ran 100 epochs at 3e-4): MedMCQA validation **33.33 %** after phase 1
(training loss 0.58 vs validation loss 4.61), selected checkpoint 31.80 %,
`medqa_bench` **26.89 %**, `medqa_test` **27.02 %**. Ninety-seven extra
phase-1 epochs bought nothing over the 3-epoch run (T25).

**40-epoch pilot** (older still: fine-tuned on all 10,178 MedQA rows and
watched the MedQA test every epoch): MedQA test 26.79 % after phase 1, best
28.44 % at fine-tune epoch 4; fine-tune training loss fell to 0.05 while
MedMCQA validation dropped from 34.75 % to 28.80 % — the memorisation and
forgetting that the `--ft-*` and `--answer-weight` flags address (T21/T22).

### 6.4 What to report with every number (cost rule C8)

Total parameters; training tokens × K (the sandbox runs K = 4 trajectories,
2 debate rounds and 8 descent steps per token); estimated FLOPs; wall-clock;
and for the sandbox model the `spread_ratio` (ρ) trace from
`history[*].sandbox`. Always state that the comparison is architecture-matched,
not parameter-matched (+6.56M parameters and roughly 2–3× the per-token compute
for the sandbox model). `--limit` runs are never results.

---

## 7. Outputs (per run folder)

```
runs/<variant>/
  tokenizer.json   BPE vocabulary (reused on resume)
  config.json      exact model config of this run (used on resume)
  last.pt          checkpoint after every epoch — the resume point
  best.pt          checkpoint at the best phase-2 validation score
  results.json     variant, use_sandbox, params,
                   history   one entry per epoch: stage, epoch, loss, lr, gnorm,
                             test{medmcqa_val} when scored,
                             sandbox{anchor_energy, trajectory_variance, spread_ratio} (sandbox model),
                   phase1    {medmcqa_val}  — after phase 1,
                   test      {medmcqa_val, medqa_bench, medqa_test} — each {loss, accuracy, n[, sandbox]},
                   selected  {checkpoint, selected_on, best_val_accuracy, last_val_accuracy}
```

`results.json` is rewritten during training, so a crash never loses the
numbers already measured. The benchmark belongs to the checkpoint named in
`selected.checkpoint`.

---

## 8. Troubleshooting

| symptom | cause and fix |
|---|---|
| `ModuleNotFoundError: No module named 'ekdant'` | install missed the trailing dot: `pip install -e .` from inside `09-Code/` |
| `Couldn't reach 'openlifescienceai/medmcqa' on the Hub (OfflineModeIsEnabled)` on a fresh machine | old code (T26, fixed): the one-time download for an empty cache was blocked. `git pull`, or run the first command once with `HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0` in front |
| first run is slow | the datasets are downloading into the cache — one time only |
| run refuses to start: `last.pt exists but --resume was not passed` | by design: pick a new `--out`, or add `--resume` to continue that run |
| hangs right before an evaluation, no output | old code (T19, fixed): a network check stalled. `git pull` — loading is now offline-first |
| `pyarrow requires NumPy 2.0` | old clone without version caps: `git pull && pip install -e .`, or `pip install "datasets==3.6.0" "pyarrow<21"`; never upgrade numpy on a conda image |
| `torch.amp has no attribute GradScaler` | torch < 2.3 (old Kaggle images): fixed in code — `git pull`. On T4/P100 (no bf16) the run switches to fp16 automatically and says so |
| out of GPU memory | first run `nvidia-smi`: if other processes hold the GPU (the error lists them, e.g. "Process … has 54.82 GiB memory in use" while PyTorch itself holds ~4 GiB), wait or move to a free GPU — the batch is not the problem. Otherwise lower `--batch-size` and raise `--grad-accum` to keep the effective batch at 48. Phase 2 (MedQA, ~5× longer prompts) needs more memory than phase 1 |
| accuracy ≈ the majority rate, `pred_counts` piled on one letter | the model learned only the label prior (T27) — not a 25 %-chance result. Report it against the majority rate |
| `torch.compile` crashes or is slow | add `--no-compile` |
| phase-1 training loss keeps falling but validation stops improving | memorisation (T25) — use fewer `--epochs` |
| fine-tune loss near 0 but benchmark near the majority rate | MedQA memorised (T21) — use `--ft-lr 5e-5 --ft-epochs 10` |
| sandbox `spread_ratio` stuck below 0.05 | the K trajectories collapsed (T8); report it — it is a result. Raising `rho_min` is the first knob to try |
| accuracy exactly 0.00 % on thousands of rows | very old code (T17, fixed): `git pull` |
| "accuracy" equals how often the model says A | very old code scoring the unlabelled MedMCQA test split (T18, fixed): `git pull` |
| answer tokens are lowercase `a b c d` | expected: the tokenizer lower-cases text, and `a` is also the English article. Both models share this |
| `lowest_energy` readout gave batch-dependent outputs | old code (T24, fixed); the default readout is `mean`, so no logged run was affected |
| CPU-only machine | tests, smoke runs and `--eval-only` work (`--no-compile`); real training needs a GPU |

More: [06-Training-Eval/13_Debugging_Guide.md](06-Training-Eval/13_Debugging_Guide.md) ·
full issue log: [07-Management/10_Known_Issues.md](07-Management/10_Known_Issues.md) ·
next steps: [07-Management/11_Future_Work.md](07-Management/11_Future_Work.md).

---

## 9. Checklist for a publishable A/B

- [ ] `python -m pytest` passes on the machine you train on
- [ ] smoke test of both models passes
- [ ] phase-1 epoch count chosen from the `monitor medmcqa_val` curve
- [ ] both models run with **identical** flags (only `--variant` / `--out` differ), same `--seed`
- [ ] sandbox run uses the baseline's `tokenizer.json`
- [ ] both `results.json` files exist; quote `test.medqa_bench`, plus `medqa_test` and the MedMCQA before → after change
- [ ] cost report (§6.4) and the sandbox ρ trace attached
- [ ] stated: one seed, architecture-matched, differences under ~2 points are a tie
