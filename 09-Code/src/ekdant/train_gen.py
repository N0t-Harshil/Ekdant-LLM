"""v2 training: pretrained backbone + add-on on generative medical QA
(spec 07-Management/30).  Started through ``python -m ekdant.train --task gen``.

    zero-shot   perplexity of the untrained arm on every evaluation set
    phase 1     PubMedQA (question + abstract -> conclusion), validation on
                2,000 held-out rows every --eval-fraction of the epoch
    phase 2     MedQuAD fine-tune half; validation slice each epoch -> best.pt
    final       better of best.pt / last.pt on the validation slice, then the
                MedQuAD benchmark half (scored once) + PubMedQA held-out

Arms: baseline (the backbone alone) and sandbox (backbone + L2).  Both start
identical (zero-init gate) and see identical data in identical order.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import os
import random
import time
from typing import Dict, List, Optional, Tuple

import torch

from ekdant.backbone import apply_hf_token, load_backbone, load_tokenizer, native_bf16
from ekdant.gen_data import (
    GenDataset,
    evidence_examples,
    exclude_questions,
    gen_collate,
    holdout,
    load_medlfqa,
    load_medquad,
    load_pubmedqa,
    load_reasoning,
    pair_order,
    pubmedqa_test_keys,
    question_key,
    split_by_question,
)
from ekdant.gen_eval import (NLIJudge, _rows, answer_nll, by_type, factuality_scores,
                             generate_greedy, paired_bootstrap, score_generations)
from ekdant.model import EkdantLM, V2Config, count_parameters, is_lora_param
from ekdant.train import fmt_duration, log, lr_at

STAGES = ("pubmedqa", "medquad_ft")
ADDON = {"baseline": "none", "sandbox": "sandbox"}
ROW_KEYS = ("row_nll", "row_tokens", "row_idx")


def pick_device(gpu: str, min_free_gb: float) -> torch.device:
    """The requested GPU (``auto`` = most free memory), refusing to start
    below ``min_free_gb`` free - the pod's GPUs are shared and GPU 0 is often
    nearly full.  CPU only when asked for (``--gpu cpu``): a broken CUDA must
    not turn a GPU run into a silent multi-day CPU run."""
    if gpu == "cpu":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        log("error: CUDA is not available - check the GPU/driver, or pass "
            "--gpu cpu for a CPU run (tests and smoke runs only)")
        raise SystemExit(1)
    if gpu == "auto":
        free = {i: torch.cuda.mem_get_info(i)[0]
                for i in range(torch.cuda.device_count())}
        idx = max(free, key=free.get)
    else:
        idx = int(gpu)
    f, t = torch.cuda.mem_get_info(idx)
    log(f"GPU {idx}: {f/1e9:.1f} GB free of {t/1e9:.1f} GB")
    if f / 1e9 < min_free_gb:
        log(f"error: GPU {idx} has only {f/1e9:.1f} GB free (< --min-free-gb "
            f"{min_free_gb:g}). Other jobs are using it - pick a free GPU "
            f"with CUDA_VISIBLE_DEVICES=<n> (check nvidia-smi) or --gpu auto")
        raise SystemExit(1)
    torch.cuda.set_device(idx)
    return torch.device("cuda", idx)


# Flags that fix the data order, the schedule or the arm: a resume with any
# of them changed would skip the wrong batches or mislabel the run.
RUN_KEYS = ("variant", "batch_size", "grad_accum", "lr", "addon_lr", "gate_lr",
            "gate_boost", "gate_boost_steps", "brake_spike", "brake_l2_max",
            "gate_floor", "gate_floor_start", "gate_floor_steps",
            "gate_force", "gate_rollback", "max_rollbacks", "snapshot_every", "floor_slowdown",
            "floor_step_down", "gate_floor_min", "l2_warmup", "l2_drop", "lora_r", "evidence", "pair_loss",
            "lora_alpha", "warmup",
            "epochs", "ft_epochs", "eval_fraction", "pubmed_holdout", "limit",
            "seed", "stage1", "medlfqa")


def phase1_eval_points(nb: int, eval_fraction: float, grad_accum: int) -> set:
    """Batch counts (on optimiser-step boundaries, before the epoch end) at
    which phase 1 validates and checkpoints mid-epoch."""
    k = int(round(1 / eval_fraction))
    pts = {math.ceil(i * nb / k / grad_accum) * grad_accum for i in range(1, k)}
    return {p for p in pts if 0 < p < nb}


def clip_grads(model: EkdantLM, max_norm: float):
    """Clip the backbone and the add-on separately, so the add-on's gradient
    can never shrink the backbone's update (the baseline has no add-on)."""
    addon = list(model.addon.parameters()) if model.addon is not None else []
    ids = {id(p) for p in addon}
    backbone = [p for p in model.parameters() if id(p) not in ids]
    bn = float(torch.nn.utils.clip_grad_norm_(backbone, max_norm))
    an = float(torch.nn.utils.clip_grad_norm_(addon, max_norm)) if addon else 0.0
    return bn, an


def l2_dropped(seed: int, stage: int, step: int, p: float) -> bool:
    """T57 L2 dropout: is L2 switched off for this optimiser step?  Drawn
    from (seed, stage, step) alone, so a resumed run drops the same steps."""
    return p > 0 and random.Random(seed * 1_000_003 + stage * 100_003 + step).random() < p


def gate_boost(step: int, boost: float, steps: int) -> float:
    """Gate-LR multiplier: ``boost`` at step 0, fading smoothly (cosine) to
    1 at ``steps`` - the gate opens fast while L2 is new (T37)."""
    if boost <= 1.0 or steps <= 0 or step >= steps:
        return 1.0
    return 1.0 + (boost - 1.0) * 0.5 * (1.0 + math.cos(math.pi * step / steps))


class GateBrake:
    """Brake for L2 (T37).  A step 'bursts' when L2's gradient norm exceeds
    ``spike`` x its running average, or L2's internal size exceeds
    ``l2_max`` - the signs that preceded the T32/T33 explosions.  On a burst
    the L2/gate LR factor is multiplied by ``cut`` (never below
    ``min_factor``); every healthy step it recovers by ``recover`` up to 1.
    The caller also shrinks the gates on a burst.  Non-finite steps are the
    skip guard's job and are ignored here."""

    def __init__(self, spike: float = 3.0, l2_max: float = 50.0,
                 cut: float = 0.5, recover: float = 1.01,
                 min_factor: float = 0.05, warmup: int = 20):
        self.spike, self.l2_max, self.cut = spike, l2_max, cut
        self.recover, self.min_factor, self.warmup = recover, min_factor, warmup
        self.factor, self.ema, self.seen, self.events = 1.0, None, 0, 0

    def update(self, gn_addon: float, l2_rms: Optional[float]) -> bool:
        if not math.isfinite(gn_addon):
            return False
        big_l2 = l2_rms is not None and l2_rms > self.l2_max
        spiked = (self.ema is not None and self.seen >= self.warmup
                  and gn_addon > self.spike * self.ema)
        self.seen += 1
        if big_l2 or spiked:
            self.factor = max(self.min_factor, self.factor * self.cut)
            self.events += 1
            if self.ema is not None:
                # T45: the average still follows (capped at the spike level),
                # so a lasting rise in L2's gradient becomes the new normal
                # instead of a burst on every step forever
                self.ema = 0.95 * self.ema + 0.05 * min(gn_addon, self.spike * self.ema)
            return True
        self.ema = gn_addon if self.ema is None else 0.95 * self.ema + 0.05 * gn_addon
        self.factor = min(1.0, self.factor * self.recover)
        return False

    def rewarm(self) -> None:
        """A new stage (other data) changes L2's normal gradient size: learn
        it again before judging bursts (T53: v3_end braked at step 1 of the
        MedQuAD stage).  The LR factor and the event count are kept."""
        self.ema, self.seen = None, 0

    def state_dict(self) -> Dict:
        return {"factor": self.factor, "ema": self.ema, "seen": self.seen,
                "events": self.events}

    def load_state_dict(self, d: Dict) -> None:
        self.factor, self.ema = d["factor"], d["ema"]
        self.seen, self.events = d["seen"], d["events"]


class GateRamp:
    """Scheduled minimum gate opening (T39).  After ``start`` healthy steps
    the floor rises smoothly (cosine) to ``target`` over ``steps`` steps,
    then holds.  Starting late gives L2 time to learn before it is forced to
    contribute; a brake event moves the ramp back by ``backoff`` x ``steps``
    (the gate closes a little), so an unstable L2 is never pushed open.

    ``rollback`` (T43): the trainer went back to an earlier snapshot - the
    ramp returns to that position, re-opens ``slowdown`` x more slowly and
    holds ``step_down`` lower, never below ``min_target`` (default 0.8 x
    target).  T45: the rise restarts from the floor the snapshot had (capped
    at the new target), so a rollback lowers the floor by at most
    ``step_down`` - never towards 0 - and the ramp length is capped."""

    def __init__(self, target: float = 0.0, start: int = 200,
                 steps: int = 2000, backoff: float = 0.1,
                 slowdown: float = 2.0, step_down: float = 0.05,
                 min_target: Optional[float] = None):
        self.target, self.start, self.steps = target, start, max(1, steps)
        self.backoff, self.pos = backoff, 0
        self.slowdown, self.step_down = slowdown, step_down
        self.min_target = 0.8 * target if min_target is None or min_target < 0 \
            else min_target
        self.rollbacks = 0
        # the current rise: from ``base`` at position ``seg`` to ``target``
        self.base, self.seg = 0.0, start
        self.max_steps = 16 * self.steps

    def floor_at(self, pos: int) -> float:
        if self.target <= 0:
            return 0.0
        p = min(1.0, max(0.0, (pos - self.seg) / self.steps))
        return self.base + (self.target - self.base) * 0.5 * (1.0 - math.cos(math.pi * p))

    def floor(self) -> float:
        return self.floor_at(self.pos)

    def step(self, burst: bool) -> None:
        if burst:
            self.pos = max(0, self.pos - int(self.backoff * self.steps))
        else:
            self.pos += 1

    def rollback(self, pos: int) -> None:
        was = self.floor_at(pos)
        self.pos = pos
        self.steps = min(self.max_steps, max(1, int(round(self.steps * self.slowdown))))
        self.target = max(self.min_target, self.target - self.step_down)
        self.base, self.seg = min(was, self.target), pos
        self.rollbacks += 1

    def state_dict(self) -> Dict:
        return {"pos": self.pos, "target": self.target, "steps": self.steps,
                "rollbacks": self.rollbacks, "base": self.base, "seg": self.seg}

    def load_state_dict(self, d: Dict) -> None:
        self.pos = int(d["pos"])
        self.target = float(d.get("target", self.target))
        self.steps = int(d.get("steps", self.steps))
        self.rollbacks = int(d.get("rollbacks", 0))
        self.base = float(d.get("base", 0.0))
        self.seg = int(d.get("seg", self.start))


def _cpu_copy(obj):
    if torch.is_tensor(obj):
        return obj.detach().to("cpu", copy=True)
    if isinstance(obj, dict):
        return {k: _cpu_copy(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_cpu_copy(v) for v in obj]
    return copy.deepcopy(obj)


def take_snapshot(model, opt, pos: int = 0) -> Dict:
    """In-memory copy (on the CPU) of the weights, the optimiser state and
    the ramp position - the "last good state" a rollback returns to (T43)."""
    return {"model": _cpu_copy(model.state_dict()),
            "opt": _cpu_copy(opt.state_dict()), "pos": pos}


def restore_snapshot(model, opt, snap: Dict) -> None:
    model.load_state_dict(snap["model"])
    opt.load_state_dict(_cpu_copy(snap["opt"]))


def save_checkpoint(state: Dict, path: str) -> None:
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def apply_addon_layer(cfg: V2Config, layer: Optional[int]) -> V2Config:
    """``--addon-layer``: one insertion depth for this run (after decoder
    layer k, -1 = after the final norm), so every depth of the placement study
    runs from the same config file."""
    if layer is not None:
        cfg.addon_layer = int(layer)
        cfg.addon_layers = []
    return cfg


def check_addon_layer_on_resume(cfg: V2Config, layer: Optional[int]) -> None:
    """A resumed run keeps its depth; another ``--addon-layer`` is an error."""
    if layer is not None and int(layer) != cfg.addon_layer:
        log(f"error: this run was started with --addon-layer {cfg.addon_layer} "
            f"(now {layer}) - resume with the original depth")
        raise SystemExit(1)


def explore_weight(step: int, weight: float, steps: int) -> float:
    """Early-exploration bonus of the sandbox 0.1.0: ``weight`` at step 0,
    fading linearly to 0 at ``steps`` (stage 1 only)."""
    if weight <= 0 or steps <= 0:
        return 0.0
    return weight * max(0.0, 1.0 - step / steps)


def apply_role_objectives(cfg: V2Config, args) -> V2Config:
    """``--r3-loss`` / ``--cand-loss`` / ``--explore`` / ``--explore-steps``
    (fresh runs): written into the config, so a resume and gen_eval rebuild
    the same model."""
    for flag, key in (("r3_loss", "sandbox_r3_loss"), ("cand_loss", "sandbox_cand_loss"),
                      ("wta", "sandbox_wta"), ("balance", "sandbox_balance"),
                      ("explore", "sandbox_explore"), ("explore_steps", "sandbox_explore_steps")):
        v = getattr(args, flag, None)
        if v is not None:
            setattr(cfg, key, v)
    return cfg


def v01_stats(aux: Dict) -> Optional[Dict]:
    """Sandbox v0.1.0 diagnostics of the last forward, as plain lists."""
    if "sel_p" not in aux:
        return None
    return {k: aux[k].detach().float().cpu().tolist()
            for k in ("sel_p", "sel_top", "sel_entropy", "cand_cos", "delta_rms")}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m ekdant.train --task gen")
    ap.add_argument("--variant", choices=sorted(ADDON), required=True)
    ap.add_argument("--addon-layer", type=int, default=None,
                    help="insertion depth for this run: after decoder layer k "
                         "(1-based), -1 = after the final norm; default: the "
                         "config's addon_layer (Ekdant v0.1.0 placement study)")
    ap.add_argument("--config", default=None,
                    help="default: configs/v2_<variant>.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5, help="backbone LR")
    ap.add_argument("--addon-lr", type=float, default=1e-4,
                    help="add-on + gate LR (1e-3 kept inflating L2's weights, "
                         "T34)")
    ap.add_argument("--gate-lr", type=float, default=1e-3,
                    help="LR of L2's 576-entry gate alone (T35); its "
                         "matrices keep --addon-lr")
    ap.add_argument("--lora-r", type=int, default=0,
                    help="LoRA rank on SmolLM2 (T60): its own weights stay frozen and "
                         "rank-r adapters learn at --lr; 0 = full fine-tuning (default)")
    ap.add_argument("--lora-alpha", type=float, default=32.0,
                    help="LoRA scale (update = alpha / r * B A x)")
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=1, help="phase-1 epochs")
    ap.add_argument("--ft-epochs", type=int, default=3, help="phase-2 epochs")
    ap.add_argument("--eval-fraction", type=float, default=0.25,
                    help="phase-1 validation every this fraction of an epoch")
    ap.add_argument("--pubmed-holdout", type=int, default=2000)
    ap.add_argument("--gen-subset", type=int, default=1000,
                    help="MedQuAD benchmark rows scored by generation")
    ap.add_argument("--gen-subset-pubmed", type=int, default=500)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--max-new-pubmed", type=int, default=128)
    ap.add_argument("--gen-batch", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None,
                    help="rows per dataset (smoke runs only, never results)")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--gpu", default="auto",
                    help="auto (most free memory), an index, or cpu")
    ap.add_argument("--min-free-gb", type=float, default=20.0)
    ap.add_argument("--gate-boost", type=float, default=10.0,
                    help="gate LR multiplier at the start of phase 1, fading "
                         "to 1 over --gate-boost-steps (T37; 1 = off)")
    ap.add_argument("--gate-boost-steps", type=int, default=1000)
    ap.add_argument("--brake-spike", type=float, default=3.0,
                    help="brake when L2's gradient norm exceeds this x its "
                         "running average (T37)")
    ap.add_argument("--brake-l2-max", type=float, default=50.0,
                    help="brake when L2's internal size exceeds this (T37)")
    ap.add_argument("--gate-floor", type=float, default=0.0,
                    help="force the gates open to this minimum (e.g. 0.7) by "
                         "a smooth ramp, then hold it (T39; 0 = off)")
    ap.add_argument("--gate-floor-start", type=int, default=200,
                    help="healthy steps before the ramp starts (L2 learns first)")
    ap.add_argument("--gate-floor-steps", type=int, default=2000,
                    help="steps over which the floor ramps up")
    ap.add_argument("--gate-force", action="store_true",
                    help="forced L2 (T42): --gate-floor becomes a hard minimum "
                         "and L2 cannot be switched off")
    ap.add_argument("--l2-warmup", type=int, default=0,
                    help="T44: SmolLM2 frozen for the first N optimiser steps of "
                         "phase 1, so L2 learns before it competes (0 = off)")
    ap.add_argument("--l2-drop", type=float, default=0.0,
                    help="T57: L2 switched off for this share of the optimiser "
                         "steps (e.g. 0.3), so SmolLM2 cannot hand its own job "
                         "to L2 and L2 must add on top (0 = off)")
    ap.add_argument("--r3-loss", type=float, default=None,
                    help="sandbox 0.1.0 role objective: R3 predicts whether the next "
                         "token is right (BCE weight; default: the config's, 0)")
    ap.add_argument("--cand-loss", type=float, default=None,
                    help="sandbox 0.1.0 role objective: each candidate's own next-token "
                         "loss (weight; end placement only; default: the config's, 0)")
    ap.add_argument("--explore", type=float, default=None,
                    help="sandbox 0.1.0: gate-entropy bonus, fading to 0 over "
                         "--explore-steps stage-1 steps (default: the config's, 0)")
    ap.add_argument("--explore-steps", type=int, default=None)
    ap.add_argument("--wta", type=float, default=None,
                    help="T67 outcome-trained selection (weight; sandbox 0.1.0 / 0.2.0 "
                         "at the end): the candidate that predicts the next token best "
                         "wins and the router learns to pick it")
    ap.add_argument("--balance", type=float, default=None,
                    help="T67 sandbox 0.2.0: load balancing over the branch groups (weight)")
    ap.add_argument("--stage1", choices=("pubmedqa", "reasoning"), default="pubmedqa",
                    help="stage-1 data: PubMedQA pqa_artificial (v0.0.x protocol) or "
                         "medical-o1-reasoning-SFT, question -> reasoning -> final "
                         "answer (Ekdant v0.1.0; rows longer than max_answer are "
                         "dropped, not cut)")
    ap.add_argument("--medlfqa", action="store_true",
                    help="Ekdant v0.1.0 benchmark: MedLFQA reference-answer "
                         "perplexity, generated answers (ROUGE-L, F1) and their "
                         "factuality (comprehensiveness, hallucination) judged by "
                         "an NLI model; its questions are removed from training")
    ap.add_argument("--gen-subset-medlfqa", type=int, default=1000)
    ap.add_argument("--max-new-medlfqa", type=int, default=256)
    ap.add_argument("--nli-batch", type=int, default=32)
    ap.add_argument("--evidence", action="store_true",
                    help="T61: phase 1 trains the yes / no decision from the "
                         "evidence - balanced yes / no rows (decision + "
                         "conclusion) and conclusion-only rows flipped by one "
                         "negation; PubMedQA benchmark questions excluded")
    ap.add_argument("--pair-loss", type=float, default=0.0,
                    help="T63: weight of the pair loss on the flipped pairs "
                         "(needs --evidence and an even --batch-size): both "
                         "rows of a pair share a batch and the yes / no "
                         "margin must flip between them (0 = off)")
    ap.add_argument("--gate-rollback", action="store_true",
                    help="T43: on a burst go back to the last snapshot and "
                         "re-open the floor more slowly and a little lower")
    ap.add_argument("--max-rollbacks", type=int, default=3,
                    help="T45: rollbacks to the same snapshot before the "
                         "trainer falls back to the brake")
    ap.add_argument("--snapshot-every", type=int, default=100,
                    help="optimiser steps between in-memory snapshots")
    ap.add_argument("--floor-slowdown", type=float, default=2.0,
                    help="after a rollback the floor ramp takes this x longer")
    ap.add_argument("--floor-step-down", type=float, default=0.05,
                    help="after a rollback the floor target drops by this")
    ap.add_argument("--gate-floor-min", type=float, default=-1.0,
                    help="lowest floor target rollbacks may reach "
                         "(-1 = 0.8 x --gate-floor)")
    ap.add_argument("--brake-warmup", type=int, default=20,
                    help="steps before gradient spikes are judged")
    ap.add_argument("--max-bad-steps", type=int, default=20,
                    help="stop after this many consecutive optimiser steps "
                         "skipped for a non-finite loss or gradient")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    return ap


def pair_margin_loss(logits: torch.Tensor, labels: torch.Tensor,
                     pairs: List[int], answers: List[str],
                     yes_id: int, no_id: int) -> Tuple[torch.Tensor, int]:
    """T63 (PairCFR-style, Qiu et al. ACL 2024): for every flipped pair whose
    two rows are both in the batch, the decision margin m = logit(yes) -
    logit(no) at the first answer token must be larger on the row whose
    answer is yes than on its flipped twin: softplus(m_no_row - m_yes_row).
    Plain cross-entropy trains each row alone; this term only pays when the
    model gives both versions of the evidence the same answer.  Uses the
    logits the forward already made - no extra pass.  Returns (mean loss,
    pairs used); 0 when the batch holds no complete pair."""
    first = (labels != -100).float().argmax(1)          # first answer token
    rows: Dict[int, Dict[str, int]] = {}
    for r, (p, a) in enumerate(zip(pairs, answers)):
        if p >= 0 and a in ("yes", "no") and int(first[r]) > 0:
            rows.setdefault(p, {})[a] = r
    done = [(v["yes"], v["no"]) for v in rows.values() if len(v) == 2]
    if not done:
        return logits.new_zeros(()).float(), 0
    y = torch.tensor([a for a, _ in done], device=logits.device)
    n = torch.tensor([b for _, b in done], device=logits.device)
    lg = logits[torch.arange(len(pairs), device=logits.device), first.long() - 1].float()
    m = lg[:, yes_id] - lg[:, no_id]
    return torch.nn.functional.softplus(m[n] - m[y]).mean(), len(done)


def _batches(ds: GenDataset, bs: int, order: Optional[List[int]] = None):
    order = list(range(len(ds))) if order is None else order
    return [order[i:i + bs] for i in range(0, len(order), bs)]


def _strip_rows(r: Dict) -> Dict:
    return {k: v for k, v in r.items() if k not in ROW_KEYS}


def main(argv: Optional[List[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    last_path = os.path.join(args.out, "last.pt")
    best_path = os.path.join(args.out, "best.pt")
    res_path = os.path.join(args.out, "results.json")
    resume = args.resume or args.eval_only
    if not resume and os.path.exists(last_path):
        log(f"error: {last_path} exists but --resume was not passed - pass "
            f"--resume, or use a new --out directory")
        raise SystemExit(1)
    if resume and not os.path.exists(last_path):
        log(f"error: {last_path} not found - nothing to resume/evaluate")
        raise SystemExit(1)
    if args.pair_loss < 0:
        log("error: --pair-loss must be >= 0")
        raise SystemExit(1)
    if args.pair_loss and not args.evidence:
        log("error: --pair-loss needs --evidence (the flipped pairs)")
        raise SystemExit(1)
    if args.stage1 != "pubmedqa" and (args.evidence or args.pair_loss):
        log("error: --evidence / --pair-loss rebuild PubMedQA: they need --stage1 pubmedqa")
        raise SystemExit(1)
    if args.pair_loss and args.batch_size % 2:
        log("error: --pair-loss needs an even --batch-size (pairs share a batch)")
        raise SystemExit(1)

    device = pick_device(args.gpu, args.min_free_gb)
    ckpt = torch.load(last_path, map_location="cpu", weights_only=False) \
        if resume else None
    if ckpt is not None:
        saved = ckpt.get("run_args", {})
        keys = (("variant", "limit", "seed", "pubmed_holdout")
                if args.eval_only else RUN_KEYS)
        diff = [f"--{k.replace('_', '-')} {saved[k]} (now {getattr(args, k)})"
                for k in keys if k in saved and saved[k] != getattr(args, k)]
        if diff:
            log("error: this run was started with different settings - resume "
                "with the original ones: " + ", ".join(diff))
            raise SystemExit(1)
        cfg = V2Config.from_dict(ckpt["cfg"])
        check_addon_layer_on_resume(cfg, args.addon_layer)
    else:
        cfg_path = args.config or os.path.join("configs",
                                               f"v2_{args.variant}.json")
        with open(cfg_path, encoding="utf-8") as f:
            raw = json.load(f)
        if "addon" in raw and raw["addon"] != ADDON[args.variant]:
            log(f"error: {cfg_path} has addon={raw['addon']!r} but --variant "
                f"{args.variant} needs addon={ADDON[args.variant]!r}")
            raise SystemExit(1)
        cfg = V2Config.from_dict({**V2Config().to_dict(), **raw})
        cfg.addon = ADDON[args.variant]
        apply_addon_layer(cfg, args.addon_layer)
        apply_role_objectives(cfg, args)
        cfg.validate()       # the arm and depth are set now (one config, both arms)
        if args.l2_warmup > 0 and cfg.addon == "none":
            log("error: --l2-warmup needs L2 (the baseline would train nothing)")
            raise SystemExit(1)
        if args.l2_drop and cfg.addon == "none":
            log("error: --l2-drop needs L2 (the baseline has nothing to drop)")
            raise SystemExit(1)
        if not 0.0 <= args.l2_drop < 1.0:
            log("error: --l2-drop must be in [0, 1)")
            raise SystemExit(1)
        if args.l2_drop and args.gate_force:
            log("error: --l2-drop switches L2 off, --gate-force forbids that")
            raise SystemExit(1)
        if args.gate_force and args.gate_floor <= 0:
            log("error: --gate-force needs --gate-floor > 0 (the minimum gate)")
            raise SystemExit(1)
        cfg.gate_force = args.gate_force
        if args.lora_r < 0:
            log("error: --lora-r must be >= 0")
            raise SystemExit(1)
        cfg.lora_r, cfg.lora_alpha = args.lora_r, args.lora_alpha      # T60

    log(f"hugging face token: {apply_hf_token(cfg.hf_token_file)}")
    torch.manual_seed(args.seed)
    tok = load_tokenizer(cfg.backbone)
    model = EkdantLM(cfg, load_backbone(cfg.backbone)).to(device)
    opt = torch.optim.AdamW(model.param_groups(args.lr, args.addon_lr,
                                               gate_lr=args.gate_lr),
                            betas=(0.9, 0.95))
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
    use_bf16 = native_bf16(device)       # T66: a T4 trains in float32
    autocast = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) \
        if use_bf16 else (lambda: torch.autocast(device.type, enabled=False))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    yes_no = None
    if args.pair_loss:          # T63: the answer tokens the margin compares
        ids_ = [tok(" " + w, add_special_tokens=False)["input_ids"] for w in ("yes", "no")]
        if any(len(i) != 1 for i in ids_):
            log(f"error: --pair-loss needs ' yes' and ' no' to be one token each, got {ids_}")
            raise SystemExit(1)
        yes_no = (ids_[0][0], ids_[1][0])
    log(f"variant={args.variant} addon={cfg.addon} backbone={cfg.backbone} "
        f"params total={count_parameters(model, False)/1e6:.2f}M "
        f"trainable={count_parameters(model)/1e6:.2f}M lora_r={cfg.lora_r} "
        f"addon={model.addon_params()/1e6:.2f}M device={device}")

    # ---- data (identical for every arm: same seed, same splits) ----
    # Ekdant v0.1.0: the MedLFQA benchmark's questions never reach training
    lfqa = load_medlfqa(args.limit, args.seed) if args.medlfqa else []
    lfqa_keys = {question_key(e.question) for e in lfqa}
    protocol: Dict = {"stage1": args.stage1, "medlfqa": bool(lfqa)}
    pub = (load_reasoning if args.stage1 == "reasoning" else load_pubmedqa)(
        args.limit, args.seed)
    if lfqa:
        pub, protocol["removed_stage1"] = exclude_questions(pub, lfqa_keys)
    pub_train, pub_held = holdout(pub, min(args.pubmed_holdout, len(pub) // 10),
                                  args.seed)
    ev = None
    if args.evidence:      # T61: train the decision, from the evidence
        pub_train, ev = evidence_examples(pub_train, args.seed, pubmedqa_test_keys())
        log("evidence data (T61): " + " ".join(f"{k}={v}" for k, v in ev.items()))
    mq = load_medquad(args.limit, args.seed)
    if lfqa:
        mq, protocol["removed_medquad"] = exclude_questions(mq, lfqa_keys)
    ft, val, bench = split_by_question(mq, args.seed)
    mk = lambda ex, cut=True: GenDataset(ex, tok, cfg.max_seq_len, cfg.max_answer,  # noqa: E731
                                         cut_long=cut)
    cut1 = args.stage1 != "reasoning"     # a cut reasoning row loses its answer
    data = {"pubmedqa": mk(pub_train, cut1), "pubmedqa_held": mk(pub_held, cut1),
            "medquad_ft": mk(ft), "medquad_val": mk(val),
            "medquad_bench": mk(bench)}
    if lfqa:
        data["medlfqa"] = mk(lfqa)
    protocol["dropped_long"] = {k: v.dropped_long for k, v in data.items()}
    log("rows " + " ".join(f"{k}={len(v)}(-{v.dropped})" for k, v in data.items())
        + f" | stage1={args.stage1}" + (f" medlfqa removed from training: stage1 "
        f"{protocol['removed_stage1']}, medquad {protocol['removed_medquad']}" if lfqa else ""))

    def collate(rows):
        return gen_collate(rows, pad)

    def score(name: str) -> Dict:
        ds = data[name]
        loader = (collate([ds[i] for i in b]) for b in _batches(ds, args.batch_size))
        return answer_nll(model, loader, device, autocast)

    def gen_scores(name: str, n: int, max_new: int) -> Dict:
        ds = data[name]
        rows = sorted(random.Random(args.seed).sample(range(len(ds)),
                                                      min(n, len(ds))))
        outs = generate_greedy(model, [ds.prompt_ids(i) for i in rows], max_new,
                               device, tok.eos_token_id, pad, args.gen_batch,
                               autocast)
        preds = [tok.decode(o, skip_special_tokens=True).strip() for o in outs]
        g = score_generations(preds, [ds.example(i).answer for i in rows])
        g["gen_n"] = g.pop("n")  # keep "n" = rows scored for perplexity
        return g

    results: Dict = {}
    if resume and os.path.exists(res_path):
        with open(res_path, encoding="utf-8") as f:
            results = json.load(f)
    results.update({"variant": args.variant, "addon": cfg.addon,
                    "config": cfg.to_dict(), "params_total": count_parameters(model, False),
                    "params_trainable": count_parameters(model),
                    "params_addon": model.addon_params()})
    if ev is not None:
        results["evidence_data"] = ev
    results["protocol"] = protocol

    def write() -> None:
        with open(res_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=1)

    if ckpt is None:  # loaded weights are trained: never label them zero-shot
        results["zero_shot"] = {k: _strip_rows(score(k)) for k in
                                ("pubmedqa_held", "medquad_val", "medquad_bench")}
        log("zero-shot ppl " + " ".join(
            f"{k}={v['ppl']:.3f}" for k, v in results["zero_shot"].items()))
        write()
    elif "zero_shot" not in results:
        log("note: no zero-shot record in results.json (it is only measured "
            "at the start of a fresh run)")

    st = (ckpt or {})
    st_stage, st_epoch, st_done = st.get("stage", 0), st.get("epoch", 0), \
        st.get("batches_done", 0)
    history: List[Dict] = list(st.get("history", []))
    best_val = float(st.get("best_val_nll", float("inf")))
    tokens_seen = int(st.get("tokens_seen", 0))
    opt_step = int(st.get("opt_step", 0))
    wall_prev = float(st.get("wall_clock_s", 0.0))
    skipped_steps = int(st.get("skipped_steps", 0))
    dropped_steps = int(st.get("l2_dropped_steps", 0))
    l2_drop = float({**vars(args), **st.get("run_args", {})}.get("l2_drop", 0.0))
    brake =GateBrake(spike=args.brake_spike, l2_max=args.brake_l2_max,
                      warmup=args.brake_warmup)
    if "brake" in st:
        brake.load_state_dict(st["brake"])
    # a checkpoint's own floor settings (--eval-only passes none of them)
    fl = {**vars(args), **st.get("run_args", {})}
    ramp = GateRamp(fl["gate_floor"], fl["gate_floor_start"], fl["gate_floor_steps"],
                    slowdown=fl["floor_slowdown"], step_down=fl["floor_step_down"],
                    min_target=fl["gate_floor_min"])
    rollback_on = args.gate_rollback and not args.eval_only
    frozen = False

    def set_frozen(on: bool) -> None:
        nonlocal frozen
        if on != frozen:
            # with LoRA (T60) only the adapters are ever unfrozen
            for n, p in model.lm.named_parameters():
                if cfg.lora_r == 0 or is_lora_param(n):
                    p.requires_grad_(not on)
            frozen = on
    snap: Optional[Dict] = None
    snap_rollbacks = 0      # rollbacks to the current snapshot (T45)
    if "gate_ramp" in st:
        ramp.load_state_dict(st["gate_ramp"])
    if model.addon is not None:
        model.addon.set_gate_floor(ramp.floor())
    bad_streak = 0
    t_start = time.time()

    def checkpoint(stage: int, epoch: int, done: int) -> None:
        save_checkpoint({"model": model.state_dict(), "optimizer": opt.state_dict(),
                         "cfg": cfg.to_dict(), "stage": stage, "epoch": epoch,
                         "batches_done": done, "opt_step": opt_step,
                         "history": history, "best_val_nll": best_val,
                         "tokens_seen": tokens_seen,
                         "skipped_steps": skipped_steps,
                         "l2_dropped_steps": dropped_steps,
                         "brake": brake.state_dict(),
                         "gate_ramp": ramp.state_dict(),
                         "wall_clock_s": wall_prev + time.time() - t_start,
                         "run_args": {k: getattr(args, k) for k in RUN_KEYS}},
                        last_path)

    for si, stage in enumerate(STAGES if not args.eval_only else ()):
        epochs = args.epochs if si == 0 else args.ft_epochs
        if si < st_stage:
            continue
        if si > st_stage:
            st_epoch, st_done, opt_step = 0, 0, 0
        ds = data[stage]
        nb = math.ceil(len(ds) / args.batch_size)
        total_opt = math.ceil(nb / args.grad_accum) * epochs
        eval_at = (phase1_eval_points(nb, args.eval_fraction, args.grad_accum)
                   if si == 0 else set())
        if rollback_on and model.addon is not None:
            snap = take_snapshot(model, opt, ramp.pos)   # never back into a previous stage
            snap_rollbacks = 0
        log(f"\n=== stage {stage} n={len(ds)} | {nb} batches x {epochs} epochs, "
            f"{total_opt} opt steps ===")
        for epoch in range(st_epoch, epochs):
            g = torch.Generator().manual_seed(args.seed * 1000 + si * 100 + epoch)
            paired = si == 0 and yes_no is not None        # T63
            batches = _batches(ds, args.batch_size,
                               pair_order(ds, g) if paired
                               else torch.randperm(len(ds), generator=g).tolist())
            skip = st_done if (si, epoch) == (st_stage, st_epoch) else 0
            if si > 0 and epoch == 0 and skip == 0:
                brake.rewarm()
            model.train()
            opt.zero_grad(set_to_none=True)
            t0, loss_ema, group_bad, l2_rms = time.time(), None, False, None
            pair_ema, pair_n = None, 0
            l2_conf = None
            v01 = None              # sandbox v0.1.0 diagnostics (spec 8.2)
            v01_grad: Dict = {}
            for bi in range(skip, nb):
                # T44 warm-up: SmolLM2 frozen, only L2 learns
                warm = si == 0 and opt_step < args.l2_warmup
                if warm != frozen:
                    set_frozen(warm)
                    log(f"[{stage}] step {opt_step}: L2 warm-up "
                        + ("- SmolLM2 frozen, only L2 learns" if warm
                           else "done - LoRA adapters train, SmolLM2's own "
                                "weights stay frozen" if cfg.lora_r > 0
                           else "done - SmolLM2 trains again"))
                # T57: L2 off for this whole optimiser step (never while
                # only L2 trains)
                drop = (model.addon is not None and not warm
                        and l2_dropped(args.seed, si, opt_step, l2_drop))
                model.set_explore(explore_weight(opt_step, cfg.sandbox_explore,
                                                 cfg.sandbox_explore_steps)
                                  if si == 0 else 0.0)
                b = collate([ds[i] for i in batches[bi]])
                ids, mask = b["input_ids"].to(device), b["attention_mask"].to(device)
                with autocast(), (model.l2_off() if drop else contextlib.nullcontext()):
                    out = model(ids, attention_mask=mask,
                                labels=b["labels"].to(device))
                loss = out.loss
                if paired:
                    ex_ = [ds.examples[int(i)] for i in b["idx"]]
                    lp, n_ = pair_margin_loss(out.logits, b["labels"].to(device),
                                              [e.pair for e in ex_],
                                              [e.answer for e in ex_], *yes_no)
                    if n_:
                        pair_n += n_
                        pv = lp.item()
                        pair_ema = pv if pair_ema is None else 0.98 * pair_ema + 0.02 * pv
                        loss = loss + args.pair_loss * lp
                if "consensus_rms" in out.aux:
                    l2_rms = float(out.aux["consensus_rms"])
                v01 = v01_stats(out.aux) or v01
                if v01 is not None:
                    v01["role_losses"] = {k: float(out.aux[k]) for k in
                                          ("lm_ce", "loss_r3", "loss_cand", "explore_entropy",
                                           "wta_win_h", "wta_router_acc", "wta_gain",
                                           "balance")
                                          if k in out.aux}
                if "learned_confidence" in out.aux:      # L2 v3 (T51)
                    l2_conf = (float(out.aux["learned_confidence"]),
                               float(out.aux["vote_support"]),
                               float(out.aux["token_gate"]))
                tokens_seen += int(mask.sum())
                lv = out.loss.item()      # logged: the LM loss alone (T63)
                # T32 guard: a non-finite loss or gradient never reaches the
                # weights; the whole accumulation group is dropped.
                if math.isfinite(lv) and math.isfinite(loss.item()):
                    (loss / args.grad_accum).backward()
                    loss_ema = lv if loss_ema is None else 0.98 * loss_ema + 0.02 * lv
                else:
                    group_bad = True
                if (bi + 1) % args.grad_accum == 0 or bi + 1 == nb:
                    v01_grad = model.role_grad_norms() or v01_grad
                    gn_backbone, gn_addon = clip_grads(model, 1.0)
                    if group_bad or not (math.isfinite(gn_backbone)
                                         and math.isfinite(gn_addon)):
                        skipped_steps += 1
                        bad_streak += 1
                        log(f"[{stage}] warning: non-finite loss/gradient at "
                            f"step {opt_step + 1} - update skipped "
                            f"({bad_streak} in a row, {skipped_steps} total)")
                        if bad_streak >= args.max_bad_steps:
                            log(f"error: {bad_streak} consecutive non-finite "
                                f"steps - training has diverged; stopping "
                                f"(last.pt holds the last good checkpoint)")
                            raise SystemExit(1)
                    else:
                        f = lr_at(opt_step, total_opt, 1.0, args.warmup)
                        # a dropped step has no L2 gradient: not a sample
                        # of L2's normal size, so the brake skips it
                        burst = (model.addon is not None and not drop
                                 and brake.update(gn_addon, l2_rms))
                        dropped_steps += int(drop)
                        rolled = (burst and snap is not None
                                  and snap_rollbacks < args.max_rollbacks)
                        if burst and snap is not None and not rolled:
                            log(f"[{stage}] rollback limit: {snap_rollbacks} rollbacks "
                                f"to the same snapshot did not help - using the "
                                f"brake instead until the next healthy snapshot")
                        if rolled:
                            # T43: back to the last good state; re-open
                            # slower and a little less far; this step's
                            # update is dropped
                            restore_snapshot(model, opt, snap)
                            snap_rollbacks += 1
                            ramp.rollback(snap["pos"])
                            model.addon.set_gate_floor(ramp.floor())
                            log(f"[{stage}] rollback: L2 burst at step {opt_step + 1} "
                                f"(gnorm {gn_addon:.3g}, l2 {l2_rms}) - back to the "
                                f"snapshot, floor target {ramp.target:.3g} over "
                                f"{ramp.steps} steps, L2 LR factor {brake.factor:.3g} "
                                f"({ramp.rollbacks} rollbacks)")
                        elif model.addon is not None:
                            ramp.step(burst)
                            model.addon.set_gate_floor(ramp.floor())
                        if burst and not rolled:
                            # burst: close the gates a little; L2 LRs cut
                            with torch.no_grad():
                                for gt in model.addon.gates():
                                    gt.mul_(0.9)
                            log(f"[{stage}] brake: L2 burst at step {opt_step + 1} "
                                f"(gnorm {gn_addon:.3g}, l2 {l2_rms}) - gates x0.9, "
                                f"L2 LR factor {brake.factor:.3g} "
                                f"({brake.events} events)")
                        boost = gate_boost(opt_step, args.gate_boost,
                                           args.gate_boost_steps) if si == 0 else 1.0
                        for grp in opt.param_groups:
                            kind = grp.get("kind", "backbone")
                            mult = (brake.factor * (boost if kind == "gate" else 1.0)
                                    if kind in ("addon", "gate") else 1.0)
                            grp["lr"] = grp["base_lr"] * f * mult
                        if not rolled:
                            opt.step()
                            if (snap is not None and not burst
                                    and (opt_step + 1) % args.snapshot_every == 0):
                                snap = take_snapshot(model, opt, ramp.pos)
                                snap_rollbacks = 0
                        bad_streak = 0
                    opt.zero_grad(set_to_none=True)
                    group_bad = False
                    opt_step += 1
                    if (args.log_every and opt_step % args.log_every == 0
                            and loss_ema is not None):
                        el = time.time() - t0
                        rate = (bi + 1 - skip) / max(el, 1e-9)
                        log(f"[{stage}] ep{epoch} step {opt_step}/{total_opt} "
                            f"loss={loss_ema:.4f} lr={opt.param_groups[0]['lr']:.2e} "
                            f"gnorm={gn_backbone:.2f}/{gn_addon:.2f} "
                            f"|g|={model.addon.gate_magnitude() if model.addon else 0:.4f} "
                            + (f"l2={l2_rms:.3g} brake={brake.factor:.2f} "
                               if l2_rms is not None else "")
                            + ("conf={:.3f} vote={:.3f} tgate={:.3f} ".format(*l2_conf)
                               if l2_conf is not None else "")
                            + (f"pair={pair_ema:.4f} " if pair_ema is not None else "")
                            + ("sel=" + "/".join(f"{v:.2f}" for v in v01["sel_top"])
                               + f" H={v01['sel_entropy']:.3f} gr="
                               + "/".join(f"{v:.2g}" for v in v01_grad.values()) + " "
                               if v01 is not None else "")
                            + ("".join(f"{k.split('_')[-1]}={v:.3f} " for k, v in
                                       v01["role_losses"].items())
                               if v01 is not None and v01.get("role_losses") else "") +
                            f"eta={fmt_duration((nb - bi - 1) / max(rate, 1e-9))}")
                if si == 0 and bi + 1 in eval_at:
                    r = score("pubmedqa_held")
                    history.append({"stage": stage, "epoch": epoch,
                                    "at": (bi + 1) / nb, "val": _strip_rows(r)})
                    log(f"[{stage}] ep{epoch} {100*(bi+1)/nb:.0f}% "
                        f"val pubmedqa_held ppl={r['ppl']:.3f}")
                    checkpoint(si, epoch, bi + 1)
                    model.train()
            val_name = "pubmedqa_held" if si == 0 else "medquad_val"
            r = score(val_name)
            entry = {"stage": stage, "epoch": epoch, "at": 1.0,
                     "train_loss": loss_ema, "val": _strip_rows(r),
                     "l2_rms": l2_rms,
                     "gate_magnitude": model.addon.gate_magnitude()
                     if model.addon else 0.0,
                     "gate_per_site": model.addon.site_gate_magnitudes()
                     if model.addon else []}
            if v01 is not None:
                entry["sandbox_v01"] = {**v01, "grad": v01_grad}
            if paired:
                entry.update(pair_loss=pair_ema, pairs_used=pair_n)
            history.append(entry)
            log(f"[{stage}] ep{epoch} done loss={loss_ema or float('nan'):.4f} val {val_name} "
                f"ppl={r['ppl']:.3f} time={fmt_duration(time.time()-t0)}")
            if si == 1 and r["nll"] < best_val:
                best_val = r["nll"]
                save_checkpoint({"model": model.state_dict(), "epoch": epoch,
                                 "val_nll": best_val}, best_path)
                log(f"[{stage}] ep{epoch} new best medquad_val -> best.pt")
            checkpoint(si, epoch + 1, 0)
        st_epoch, st_done = 0, 0
        if si == 0 and "phase1" not in results:
            results["phase1"] = {k: _strip_rows(score(k))
                                 for k in ("pubmedqa_held", "medquad_val")}
            results["history"] = history
            write()

    set_frozen(False)

    # ---- final protocol: better of best/last on the validation slice ----
    scores = {"last.pt": score("medquad_val")["nll"]}
    chosen = "last.pt"
    if os.path.exists(best_path):
        last_state = {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict(torch.load(best_path, map_location="cpu",
                                         weights_only=False)["model"])
        scores["best.pt"] = score("medquad_val")["nll"]
        if scores["best.pt"] <= scores["last.pt"]:
            chosen = "best.pt"
        else:
            model.load_state_dict(last_state)
    results["selected"] = {"checkpoint": chosen, "selected_on": "medquad_val",
                           "val_nll": scores}
    log(f"final benchmark uses {chosen} (medquad_val nll {scores[chosen]:.4f})")

    b = score("medquad_bench")
    exb = data["medquad_bench"].examples
    b["by_type"] = by_type(b, exb)
    b["row_group"] = [question_key(exb[i].question) for i in b["row_idx"]]
    b.update(gen_scores("medquad_bench", args.gen_subset, args.max_new))
    p = _strip_rows(score("pubmedqa_held"))
    p.update(gen_scores("pubmedqa_held", args.gen_subset_pubmed,
                        args.max_new_pubmed))
    lf = None
    if "medlfqa" in data:
        # Ekdant v0.1.0 benchmark: perplexity, generation, factuality
        dl = data["medlfqa"]
        lf = score("medlfqa")
        lf["row_group"] = [question_key(dl.examples[i].question) for i in lf["row_idx"]]
        rows = sorted(random.Random(args.seed).sample(
            range(len(dl)), min(args.gen_subset_medlfqa, len(dl))))
        outs = generate_greedy(model, [dl.prompt_ids(i) for i in rows],
                               args.max_new_medlfqa, device, tok.eos_token_id, pad,
                               args.gen_batch, autocast)
        preds = [tok.decode(o, skip_special_tokens=True).strip() for o in outs]
        exs = [dl.example(i) for i in rows]
        g = score_generations(preds, [e.answer for e in exs])
        lf["rouge_l"], lf["token_f1"], lf["gen_n"] = g["rouge_l"], g["token_f1"], g["n"]
        judge = NLIJudge(device=device, batch_size=args.nli_batch)
        fact = factuality_scores(preds, exs, judge)
        del judge
        fact["fact_n"] = fact.pop("n")
        lf.update(fact)
        lf["gen_idx"] = rows
        lf["gen_group"] = [question_key(e.question) for e in exs]
        with open(os.path.join(args.out, "medlfqa_generations.jsonl"), "w",
                  encoding="utf-8") as f:
            for i, e, pr in zip(rows, exs, preds):
                f.write(json.dumps({"row": i, "question": e.question,
                                    "reference": e.answer, "generated": pr}) + "\n")
    wall = wall_prev + time.time() - t_start
    results["history"] = history
    results["test"] = {"medquad_bench": b, "pubmedqa_held": p,
                       **({"medlfqa": lf} if lf is not None else {}),
                       "gate_magnitude": model.addon.gate_magnitude()
                       if model.addon else 0.0,
                       "gate_per_site": model.addon.site_gate_magnitudes()
                       if model.addon else []}
    if model.addon is not None:
        # T44 L2-off test: the same model with every L2 site switched off;
        # the NLL rise is how much the trained model depends on L2
        with model.l2_off():
            bo = score("medquad_bench")
            po = _strip_rows(score("pubmedqa_held"))
        on, off = _rows(b), _rows(bo)
        keys = sorted(set(on) & set(off))
        grp = dict(zip(b["row_idx"], b["row_group"]))
        imp = paired_bootstrap([on[k][0] for k in keys], [off[k][0] for k in keys],
                               [grp[k] for k in keys],
                               weights=[on[k][1] for k in keys])
        results["test"]["l2_off"] = {"medquad_bench": _strip_rows(bo),
                                     "pubmedqa_held": po, "importance": imp}
        if lf is not None:
            with model.l2_off():
                lo = score("medlfqa")
            on, off = _rows(lf), _rows(lo)
            keys = sorted(set(on) & set(off))
            lgrp = dict(zip(lf["row_idx"], lf["row_group"]))
            results["test"]["l2_off"]["medlfqa"] = _strip_rows(lo)
            results["test"]["l2_off"]["importance_medlfqa"] = paired_bootstrap(
                [on[k][0] for k in keys], [off[k][0] for k in keys],
                [lgrp[k] for k in keys], weights=[on[k][1] for k in keys])
        log(f"[test L2 off] medquad_bench ppl={bo['ppl']:.3f} (with L2 {b['ppl']:.3f}): "
            f"per-token NLL {imp['diff']:+.4f} 95% CI [{imp['lo']:+.4f}, "
            f"{imp['hi']:+.4f}]; pubmedqa_held ppl={po['ppl']:.3f}")
    results["cost"] = {"params_total": count_parameters(model, False),
                       "params_trainable": count_parameters(model),
                       "params_addon": model.addon_params(),
                       "tokens_seen": tokens_seen, "wall_clock_s": wall,
                       "skipped_steps": skipped_steps,
                       "l2_dropped_steps": dropped_steps,
                       "brake_events": brake.events,
                       "rollbacks": ramp.rollbacks,
                       "peak_mem_gb": torch.cuda.max_memory_allocated(device) / 1e9
                       if device.type == "cuda" else 0.0}
    log(f"[test medquad_bench] ppl={b['ppl']:.3f} rouge_l={b['rouge_l']:.4f} "
        f"token_f1={b['token_f1']:.4f} n={b['n']} generated={b['gen_n']}")
    if "confidence" in b:
        c = b["confidence"]
        log(f"[test confidence] AUROC={c['auroc']:.3f} (0.5 = no idea) - "
            f"mean confidence {c['conf_right']:.3f} on right next tokens vs "
            f"{c['conf_wrong']:.3f} on wrong ones (accuracy {c['accuracy']:.3f})")
    if "own_confidence" in b:
        log(f"[test confidence] the model's own top-word probability: "
            f"AUROC={b['own_confidence']['auroc']:.3f} (L2's confidence adds "
            f"something only if it beats this)")
    log(f"[test pubmedqa_held] ppl={p['ppl']:.3f} rouge_l={p['rouge_l']:.4f} "
        f"token_f1={p['token_f1']:.4f}")
    if lf is not None:
        log(f"[test medlfqa] ppl={lf['ppl']:.3f} rouge_l={lf['rouge_l']:.4f} "
            f"token_f1={lf['token_f1']:.4f} comprehensiveness={lf['comprehensiveness']:.2f} "
            f"hallucination={lf['hallucination']:.2f} (generated {lf['gen_n']}, "
            f"{lf['n_statements']} statements judged)")
    write()
    log(f"\nwrote {res_path}")
