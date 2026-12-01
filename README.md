# Async vs sync RL on TPU v6e

Async vs sync RL fine-tuning of Qwen3.5-2B on AIME math problems, on Google TPU v6e with TorchTPU + vLLM.

**Live page:** https://ykirpichev.github.io/async-vs-sync-rl-tpu/

Follow-up study: [Multi-teacher on-policy distillation (MOPD) on TPU v6e](https://ykirpichev.github.io/mopd-tpu/) ([code](https://github.com/ykirpichev/mopd-tpu)).

## TL;DR

- Async at lag 1 is about 1.7× faster than sync (204–211 vs 359.7 s/step), with no detectable accuracy difference.
- Lag 1 is as fast as lag 2, because the learner is the bottleneck; a second version of lag buys nothing.
- Over 60 steps, truncated importance sampling (IS) reaches 20.2% pass@1 vs 15.4% without it. Keep truncated IS.
- Without IS there was no collapse, but the arm stopped improving after step 40.
- Total cost about $162.5 over four rounds ($22.1 + $64.08 + $21.45 + $54.91).

## Layout

```
rl/
  qrl/          GRPO loop: rollout.py (vLLM generator), learner.py (TorchTPU learner), grpo.py (advantages,
                truncated-IS loss), run.py (sync / bounded-staleness async orchestrator), evaluate.py,
                analyze.py, stats.py, report_*.py (per-round analysis)
  tpu/          TPU VM orchestration: drivers, spend guards and the plan configs for each round
  plan/         cost model and re-pricing helpers
  tests/        CPU tests
docs/           the study site (docs/index.html, charts in docs/charts/), served by GitHub Pages from main /docs
src/            React source of the first version of the site (superseded by docs/index.html)
```

The plans for each round are `rl/tpu/plan90.json` (round 2), `rl/tpu/plan25k1.json` (round 3), `rl/tpu/plan65k1long.json` (round 4) and `rl/tpu/plan55sync60.json` (round 4b, the 60-step sync baseline). See [`rl/README.md`](rl/README.md) for the algorithm, the CPU tests and how a TPU run is driven.

The code is the state of the study's working branch at its final results commit (`a6d3917`). The raw per-run results are not part of this repository yet. They are event logs and per-problem correctness counts.

## License

Apache License 2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE).

Data and benchmarks are not included. They are used under their own licenses:

- AIME 1983–2024 (`gneubig/aime-1983-2024`, CC0-1.0), for training.
- AIME 2024 (`HuggingFaceH4/aime_2024`; no license stated, problems © MAA).
- MathArena AIME / HMMT / BRUMO (CC BY-NC-SA 4.0).
