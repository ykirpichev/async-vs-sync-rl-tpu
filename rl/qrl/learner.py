"""Learner process: TorchTPU (device "tpu") or CPU trainer for the GRPO loop.

One optimizer step per rollout batch. The learner never holds an old-policy
copy: the loss compares its own forward pass with the behavior log-probs the
rollout engine recorded. Master weights and AdamW state live in fp32 on the
host; the device holds bf16 weights and gradients.
"""
import argparse
import json
import math
import os
import time

import torch

from .channel import Channel, EventLog, wait_until
from .grpo import LossConfig, behavior_diagnostics, group_advantages, policy_loss, recomputed_old_loss


def get_device(name):
    if name == "tpu":
        import torch_tpu  # noqa: F401  registers the "tpu" device

        return torch.device("tpu")
    return torch.device(name)


def checkpoint_keys(model_path):
    idx = os.path.join(model_path, "model.safetensors.index.json")
    if os.path.exists(idx):
        return set(json.load(open(idx))["weight_map"])
    from safetensors import safe_open

    with safe_open(os.path.join(model_path, "model.safetensors"), "pt") as f:
        return set(f.keys())


def export_name_map(param_names, ckpt_keys):
    """Map trainer parameter names to the checkpoint's names, which vLLM's loader expects."""
    out = {}
    for n in param_names:
        cands = [n]
        if n.startswith("model."):
            cands.append("model.language_model." + n[len("model."):])
        hit = next((c for c in cands if c in ckpt_keys), None)
        if hit is None:
            if n == "lm_head.weight":
                continue  # tied to embed_tokens
            raise KeyError(f"no checkpoint key for {n}")
        out[n] = hit
    return out


def token_logprobs(model, input_ids, targets, chunk=512, with_entropy=False):
    """Log-probs of targets[:, t] given input_ids[:, :t+1], chunked over the vocab projection.
    with_entropy also returns the per-position policy entropy (no grad; one extra lm_head pass)."""
    from torch.utils.checkpoint import checkpoint

    hidden = model.model(input_ids=input_ids).last_hidden_state
    lm_head = model.get_output_embeddings()

    def piece(h, y):
        logits = lm_head(h).float()
        return torch.gather(logits.log_softmax(-1), -1, y.unsqueeze(-1)).squeeze(-1)

    outs, ents = [], []
    for s in range(0, hidden.shape[1], chunk):
        h, y = hidden[:, s:s + chunk], targets[:, s:s + chunk]
        outs.append(checkpoint(piece, h, y, use_reentrant=False) if torch.is_grad_enabled() else piece(h, y))
        if with_entropy:
            with torch.no_grad():
                lp_all = lm_head(h.detach()).float().log_softmax(-1)
                ents.append(-(lp_all.exp() * lp_all).sum(-1))
    lp = torch.cat(outs, dim=1)
    return (lp, torch.cat(ents, dim=1)) if with_entropy else lp


def aggregate_stats(stats_acc):
    """Token-weighted means across microbatches; *_max / *_min keys take the extreme."""
    if not stats_acc:
        return {}
    tot = sum(s["tokens"] for s in stats_acc) or 1.0
    out = {}
    for k in stats_acc[0]:
        if k == "tokens":
            continue
        vals = [s[k] for s in stats_acc if k in s]
        if k.endswith("_max"):
            out[k] = max(vals)
        elif k.endswith("_min"):
            out[k] = min(vals)
        else:
            out[k] = sum(s[k] * s["tokens"] for s in stats_acc if k in s) / tot
    return out


def bucket_len(n, quantum, cap):
    return min(cap, int(math.ceil(n / quantum) * quantum))


def _plan_microbatches(lengths, mb_size, quantum, cap, mb_tokens=None, max_rows=16):
    """Groups of indices (sorted by length) and their padded length. With mb_tokens, each group holds
    as many rows as fit in the token budget at its bucketed length, so short sequences share a dispatch."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    plan, s = [], 0
    while s < len(order):
        if mb_tokens:
            # Sorted ascending, so the group's padded length is set by its last member.
            rows = 1
            while (s + rows < len(order) and rows < max_rows
                   and (rows + 1) * bucket_len(lengths[order[s + rows]], quantum, cap) <= mb_tokens):
                rows += 1
        else:
            rows = mb_size
        idx = order[s:s + rows]
        plan.append((idx, bucket_len(max(lengths[i] for i in idx), quantum, cap), rows))
        s += rows
    return plan


def make_microbatches(seqs, adv, mb_size, quantum, cap, pad_id, mb_tokens=None):
    """Right-padded fixed-shape microbatches. Causal attention makes right padding harmless."""
    lengths = [len(s["prompt_ids"]) + len(s["completion_ids"]) for s in seqs]
    for idx, L, rows in _plan_microbatches(lengths, mb_size, quantum, cap, mb_tokens):
        mb_size = rows
        ids = torch.full((mb_size, L), pad_id, dtype=torch.long)
        tgt = torch.full((mb_size, L), pad_id, dtype=torch.long)
        behav = torch.zeros((mb_size, L))
        mask = torch.zeros((mb_size, L))
        a = torch.zeros(mb_size)
        for r, i in enumerate(idx):
            p, c = seqs[i]["prompt_ids"], seqs[i]["completion_ids"]
            full = (p + c)[:L + 1]
            n = len(full) - 1
            ids[r, :n] = torch.tensor(full[:-1])
            tgt[r, :n] = torch.tensor(full[1:])
            start = len(p) - 1
            m = min(len(c), L - start)
            behav[r, start:start + m] = torch.tensor(seqs[i]["behav_logp"][:m])
            mask[r, start:start + m] = 1.0
            a[r] = adv[i]
        yield ids, tgt, behav, mask, a


class HostAdamW:
    """fp32 master weights + AdamW on the host; device params are bf16 copies."""

    def __init__(self, params, lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        self.dev = list(params)
        self.master = [p.detach().to("cpu", torch.float32).clone().requires_grad_(True) for p in self.dev]
        self.opt = torch.optim.AdamW(self.master, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)

    def step(self, max_grad_norm):
        for m, p in zip(self.master, self.dev):
            m.grad = None if p.grad is None else p.grad.detach().to("cpu", torch.float32)
        gn = torch.nn.utils.clip_grad_norm_([m for m in self.master if m.grad is not None], max_grad_norm)
        self.opt.step()
        with torch.no_grad():
            for m, p in zip(self.master, self.dev):
                p.copy_(m.detach().to(p.device, p.dtype))
                p.grad = None
        return float(gn)


def train_on_batch(args, model, fwd, opt, kseqs, kadv, loss_cfg, pad_id, dev, step):
    """One rollout batch -> args.updates_per_batch optimizer steps on random disjoint minibatches.

    behavior_logprobs="use": truncated-IS (or PPO) against the sampler's log-probs (baseline).
    behavior_logprobs="none": PPO clip against log-probs recomputed by the trainer before the first
    update; with one update that is lp.detach() (ratio == 1). Sampler log-probs are only diagnostics."""
    U = max(1, min(args.updates_per_batch, len(kseqs)))
    perm = torch.randperm(len(kseqs), generator=torch.Generator().manual_seed(args.seed * 100_003 + step)).tolist()
    parts = [perm[u::U] for u in range(U)]

    def mbs(part):
        ps, pa = [kseqs[i] for i in part], kadv[part]
        return list(make_microbatches(ps, pa, args.micro_batch, args.len_quantum, args.max_model_len, pad_id,
                                      args.mb_tokens))

    part_mbs = [mbs(p) for p in parts]
    old = None
    if args.behavior_logprobs == "none" and U > 1:
        with torch.no_grad():
            old = [[fwd(model, ids.to(dev), tgt.to(dev)).detach() for ids, tgt, *_ in pm] for pm in part_mbs]
    stats_acc, gns = [], []
    for u, (part, pm) in enumerate(zip(parts, part_mbs)):
        denom = torch.tensor(float(sum(min(len(kseqs[i]["completion_ids"]), args.max_model_len) for i in part)))
        for j, (ids, tgt, behav, mask, a) in enumerate(pm):
            ids, tgt, behav, mask, a = (x.to(dev) for x in (ids, tgt, behav, mask, a))
            out = fwd(model, ids, tgt, with_entropy=True) if args.log_entropy else fwd(model, ids, tgt)
            lp, ent = out if args.log_entropy else (out, None)
            if args.behavior_logprobs == "use":
                loss, st = policy_loss(lp, behav, a, mask, loss_cfg, denom=denom.to(dev))
            else:
                ref = lp.detach() if old is None else old[u][j]
                loss, st = recomputed_old_loss(lp, ref, a, mask, loss_cfg, denom=denom.to(dev))
            st.update(behavior_diagnostics(lp, behav, mask, loss_cfg.is_cap))
            if ent is not None:
                st["entropy"] = float((ent * mask).sum() / mask.sum().clamp(min=1.0))
            loss.backward()
            stats_acc.append(st)
        gns.append(opt.step(args.max_grad_norm))
    return stats_acc, gns


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="tpu")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--len-quantum", type=int, default=512)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--loss", default="tis", choices=["tis", "ppo"])
    ap.add_argument("--is-cap", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compile", action="store_true", help="torch.compile(backend='tpu') the forward")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--ckpt-dir", default=None)
    ap.add_argument("--ckpt-steps", default="", help="comma-separated optimizer steps to save for eval")
    ap.add_argument("--ckpt-every", type=int, default=0, help="also save every N steps")
    ap.add_argument("--mb-tokens", type=int, default=0, help="token budget per microbatch (0: fixed --micro-batch)")
    ap.add_argument("--gdn-chunk", type=int, default=0, help="Gated DeltaNet chunk size (0: transformers default)")
    ap.add_argument("--gdn-solve", default="", choices=["", "triangular", "neumann"])
    ap.add_argument("--gdn-contig-grad", action="store_true", help="contiguous beta/g grads (torch.compile fix)")
    ap.add_argument("--num-shards", type=int, default=1, help="rollout engines contributing to each batch")
    ap.add_argument("--keep-weights", type=int, default=2, help="published versions kept (fixed lag k needs k+2)")
    ap.add_argument("--behavior-logprobs", choices=["use", "none"], default="use",
                    help="none = no-IS ablation: PPO clip against trainer-recomputed log-probs; sampler "
                         "log-probs are only logged as diagnostics")
    ap.add_argument("--updates-per-batch", type=int, default=1,
                    help="optimizer steps per rollout batch (random disjoint minibatches)")
    ap.add_argument("--log-entropy", action="store_true", help="log mean policy entropy on trained tokens")
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    from . import gdn_patch

    gdn_desc = gdn_patch.apply(args.gdn_chunk or None, args.gdn_solve or None, args.gdn_contig_grad)
    ch = Channel(args.run_dir, keep_weights=args.keep_weights)
    ev = EventLog(ch, "learner")
    t0 = time.time()
    dev = get_device(args.device)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype)).to(dev)
    model.train()
    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    name_map = export_name_map([n for n, _ in named], checkpoint_keys(args.model))
    opt = HostAdamW([p for _, p in named], lr=args.lr)
    fwd = torch.compile(token_logprobs, backend="tpu", dynamic=False) if args.compile else token_logprobs
    loss_cfg = LossConfig(kind=args.loss, is_cap=args.is_cap)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ckpt_steps = {int(s) for s in args.ckpt_steps.split(",") if s}
    if args.ckpt_every:
        ckpt_steps |= set(range(0, args.steps + 1, args.ckpt_every))
    ev.interval("startup", t0, time.time(), gdn=gdn_desc)

    def export():
        return {name_map[n]: p.detach().to("cpu", torch.bfloat16).contiguous() for n, p in named if n in name_map}

    if 0 in ckpt_steps and args.ckpt_dir:
        os.makedirs(args.ckpt_dir, exist_ok=True)
        from safetensors.torch import save_file
        save_file(export(), os.path.join(args.ckpt_dir, "step00000.safetensors"))

    for step in range(args.steps):
        ts = time.time()
        wait_until(lambda: ch.batch_ready(step, args.num_shards), ch)
        ev.interval("idle_wait_batch", ts, time.time(), step=step)
        batch = ch.take_batch(step, args.num_shards)
        tr0 = time.time()
        seqs, G = batch["seqs"], batch["group_size"]
        rewards = torch.tensor([s["reward"] for s in seqs]).view(-1, G)
        adv = group_advantages(rewards).flatten()
        keep = [i for i in range(len(seqs)) if abs(float(adv[i])) > 1e-8]
        stats_acc, gns = [], []
        if keep:
            stats_acc, gns = train_on_batch(args, model, fwd, opt, [seqs[i] for i in keep], adv[keep], loss_cfg,
                                            pad_id, dev, step)
        version = step + 1
        tr1 = time.time()
        ch.publish_weights(version, export())
        tp1 = time.time()
        if version in ckpt_steps and args.ckpt_dir:
            from safetensors.torch import save_file
            os.makedirs(args.ckpt_dir, exist_ok=True)
            save_file(export(), os.path.join(args.ckpt_dir, f"step{version:05d}.safetensors"))
        tot = sum(s["tokens"] for s in stats_acc) or 1.0
        agg = aggregate_stats(stats_acc)
        agg.setdefault("ratio_max", 1.0)
        ev.interval("train", tr0, tr1, step=step, version=version, staleness=step - batch["version"],
                    behavior_logprobs=args.behavior_logprobs,
                    reward_mean=float(rewards.mean()), informative_groups=int((rewards.std(1) > 0).sum()),
                    groups=int(rewards.shape[0]), train_seqs=len(keep),
                    gen_tokens=sum(len(s["completion_ids"]) for s in seqs),
                    train_tokens=float(tot) if stats_acc else 0.0, grad_norm=gns[-1] if gns else 0.0,
                    grad_norms=gns, **agg)
        ev.interval("publish", tr1, tp1, version=version)
    ev.point("done")


if __name__ == "__main__":
    main()
