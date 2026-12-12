# Two Strangers, One World

Code, pre-registration and results for a small, pre-registered test of the
mechanisms behind the **Platonic Representation Hypothesis**
([Huh, Cheung, Wang & Isola, 2024, arXiv:2405.07987](https://arxiv.org/abs/2405.07987)).

The test uses tiny networks. It does not test the paper's scaling claim. It
tests the paper's stated *reasons* for convergence (capacity, multitask
pressure, simplicity bias, and the information cap) in a toy world whose
true statistics are known exactly.

## The setup in one paragraph

A Markov-chain world has 4,096 hidden states: shape × colour × row × column.
Two modalities observe it:
- **images:** noisy 3×16×16 renderings;
- **captions:** shuffled tokens in a made-up vocabulary, with synonyms and
  filler words.

An image encoder and a caption encoder are each trained **only on their own
modality**, and the two never see each other's data. Agreement is measured
afterwards on 1,000 held-out paired events, using **mutual k-NN alignment**
(k = 10, as in the paper). The world's exact pointwise-mutual-information
(PMI) kernel is computed from the chain, so alignment "to reality" can be
measured directly.

## Headline results

| Rung | Question | Result |
|---|---|---|
| L0 | Do raw inputs or untrained nets already agree? | No: 0.010–0.041 (chance ≈ 0.010). Gate passed |
| L1 | Bigger nets → more agreement? | **Yes:** 0.155 → 0.547 (width 16 → 512); alignment to the true PMI kernel 0.17 → 0.53 |
| L2 | More random-label tasks → more agreement? | **No:** 0.023 → 0.027 (1 → 64 tasks) |
| L2g* | More *grounded* tasks → more agreement? | **Yes:** 0.024 → 0.508 (same tasks); 0.018 → 0.470 (disjoint tasks) |
| L3* | Weight decay → more agreement? | No effect |
| L4 | Less informative captions → agreement capped by the information ceiling? | Falls 0.536 → 0.075. Within 0.05 of the exact ceiling once captions are lossy |
| L1x† | Same objective, caption network in a *shuffled* world | 0.547 → 0.079, but the network didn't learn that world (0.10). **Inconclusive** |
| L1y† | Same objective, caption network in an equally learnable *relabelled* world | Learned as well (0.79 vs 0.81), yet agreement 0.547 → **0.225**, just under the worlds' exact overlap (0.253). The shared world, not the shared objective, sets agreement |

\* exploratory. L2g was designed after seeing L2; L3 was flagged
exploratory in advance. † controls added after the main study, each
pre-registered before it ran. **Overall verdict under the pre-registered
rule: mixed.** See `PREREGISTRATION.md` (Amendments 1–7) for every
prediction, threshold and verdict.

## Files

| File | What it is |
|---|---|
| `PREREGISTRATION.md` | Hypotheses, thresholds and decision rule, written before training. Results are appended as dated amendments |
| `prh.py` | World, exact PMI kernels, renderers, encoders, metrics (mutual k-NN, linear CKA) |
| `train.py` | Trains one encoder for one cell and saves its eval-set embedding to `results/` |
| `l0_gate.py` | L0 gate check (no training) |
| `sweep.py`, `sweep_l2g.py`, `sweep_l1x.py` | Run all L1–L4 cells (145 runs), the exploratory L2g cells (60 runs), and the controls (`perm` = shuffled world, `relab` = relabelled world; 5 runs each) |
| `analyze.py`, `analyze_l2g.py`, `analyze_l1x.py` | Score every prediction → `results*.md`, `results*.json` (`analyze_l1x.py perm` / `relab` for the controls) |
| `make_figures.py` | Builds the article figures in `article_figures/` |
| `results/` | Saved eval embeddings and loss curves for all 215 trained encoders, so the analysis can be re-run without retraining |
| `*.log` | Sweep logs with per-run timings |

## Reproduce

```bash
pip install -r requirements.txt
python l0_gate.py          # ~1 min
python sweep.py 10         # ~47 min on a 10-core laptop CPU (skips cells already in results/)
python sweep_l2g.py 10     # ~21 min
python sweep_l1x.py perm   # ~4 min  (control L1x)
python sweep_l1x.py relab  # ~8 min  (control L1y)
python analyze.py && python analyze_l2g.py
python analyze_l1x.py perm && python analyze_l1x.py relab
python make_figures.py
```

Everything runs on CPU. The seeds are fixed: world 1234, evaluation set 999,
and training seeds 0–4.

## Notes

- The paper itself is not included. Read it on
  [arXiv](https://arxiv.org/abs/2405.07987). `PREREGISTRATION.md` refers to
  a local copy of v5.
- Article: *Two Strangers, One World* (Medium, link to follow).

## Licence

MIT. See `LICENSE`.
