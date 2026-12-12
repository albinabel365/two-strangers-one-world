# Pre-registration: do tiny networks converge for the paper's stated reasons?

Written 2026-12-12, before any model was trained or any renderer was tuned.
Edits after results are added at the end as dated amendments. Nothing above
the Amendments section is changed afterwards.

Source: Huh, Cheung, Wang, Isola, *The Platonic Representation Hypothesis*,
ICML 2024, arXiv:2405.07987v5 (local copy `../2405.07987v5.pdf`). Section and
figure numbers below refer to that version.

## Scope: what this study does and does not test

The paper makes two kinds of claim:

1. **Empirical scale claim:** real vision and language models align more as
   they get bigger and more capable (Figs 2–4). **Not tested here.** Tiny
   networks are not "scale". Optional rung L5 is a small inference-only
   check on real models and needs separate approval.
2. **Mechanism claims:** why convergence should happen. **Tested here.**
   - *Section 4 (idealised world):* contrastive learners on co-occurrence
     converge to the PMI kernel of P(Z), whatever the modality, when the
     observations are bijective functions of Z.
   - *Section 3.1, Multitask Scaling Hypothesis:* "There are fewer
     representations that are competent for N tasks than there are for
     M < N tasks."
   - *Section 3.2, Capacity Hypothesis:* "Bigger models are more likely to
     converge to a shared representation than smaller models."
   - *Section 3.3, Simplicity Bias Hypothesis:* deep networks prefer simple
     fits, and the bias grows with model size.
   - *Section 6, information cap:* with lossy observations, alignment is
     "capped by the mutual information between the input signals and by the
     capacity of each model".

The toy world gives us what the paper cannot have: the true P(Z), and so the
true PMI kernel K_PMI.

## The synthetic world

**Events Z.** Each event has four factors: shape s ∈ 8, colour c ∈ 8, row
r ∈ 8, column q ∈ 8. That gives 4,096 discrete states.

**Dynamics.** Events follow a stationary Markov chain:
- Position takes a lazy random walk on the 8×8 grid.
- Shape is "sticky" (it changes with probability 0.05 per step).
- Colour depends on shape: each shape has 2 preferred colours, used 80% of
  the time.

So P(Z) has real structure, and K_PMI is not just a product of the factors.
K_PMI is computed exactly from the transition matrix with a co-occurrence
window of W = 2 (the paper's T_window).

**Modality X ("image").** A 3×16×16 image:
- The shape's fixed random 5×5 binary mask, drawn at (r, q), in an RGB colour
  from a fixed random palette indexed by c.
- Per-sample brightness jitter (×U[0.8, 1.2]), pixel noise σ = 0.05, and a
  random sub-cell offset of ±1 px.

**Modality Y ("caption").** Four content tokens (shape, colour, row,
column):
- Each content token is drawn from 3 synonyms.
- The tokens appear in random order, padded with 0–4 filler tokens from a
  20-word filler vocabulary.
- Encoded as a sequence of length 8.

Both observations are noisy but nearly bijective in Z (the noise never
changes which z is decodable). This deliberately violates the paper's
strict-bijection assumption by a small amount. Real data violates it more.

**Nobody sees paired data during training.** Each encoder is trained only on
its own modality. The cross-modal pairing is used **only at evaluation**. Any
alignment therefore comes from shared structure in P(Z), not from a shared
training signal. This is the paper's Section 4 argument in its purest form.

## Models and training (fixed for all rungs unless the rung varies it)

- **X encoder:** MLP on the flattened image, 2 hidden layers of width w,
  ReLU, 32-dimensional output, L2-normalised.
- **Y encoder:** token embedding (dimension w) → mean-pool → MLP with 2
  hidden layers of width w → 32-dimensional output, L2-normalised.
- **Contrastive objective (L1, L3, L4):** InfoNCE with temperature 0.1.
  - Positives: two observations of events within W = 2 steps in a sampled
    trajectory.
  - Negatives: the other items in the batch.
- Adam, lr 1e-3, batch 256, 4,000 steps, weight decay 0 unless varied.
- `torch.set_num_threads(1)`, with up to 12 runs in parallel.
- **Seeds:** 5 per cell, seeds 0–4. One seed fixes the network
  initialisation and the data stream. The world itself (masks, palette,
  synonyms, chain) uses world seed 1234 in every run.

## Measurements

- **Evaluation set:** b = 1,000 events drawn from the stationary
  distribution. Each event gets one fresh X rendering and one fresh Y
  rendering. This set is fixed (seed 999) and never used for training.
- **Primary metric:** mutual k-NN alignment (the paper's Appendix A, Eq. 11)
  with k = 10 and b = 1,000, matching the paper's choice. Chance level is
  about k/(b−1) ≈ 0.010.
  - **A_cross:** mNN(f_X(x_i), f_Y(y_i)), the cross-modal alignment.
  - **A_X→PMI, A_Y→PMI:** mNN between each encoder's kernel and the
    neighbour structure of K_PMI on the same 1,000 events, i.e. alignment to
    "reality".
- **Secondary metrics,** reported but not used for pass/fail:
  - linear CKA;
  - mNN at k ∈ {5, 20, 50}, to check sensitivity to k;
  - final training loss.
- **Uncertainty:** mean ± standard deviation over the 5 seeds. A difference
  "passes" only if the threshold is met **and** the seed-wise ranges (min to
  max) of the two cells being compared do not overlap.

## Rungs and pre-registered predictions

### L0: gate (is the toy too easy?)
- **Measure:** A_cross for (a) raw inputs (flattened pixels vs bag-of-words
  one-hot) and (b) untrained encoders at every width.
- **Gate:** both must be ≤ 0.10. If either is above 0.10, the renderers leak
  structure. Renderer harshness (noise, jitter, synonyms) may then be
  increased **once**, documented as an amendment, before any L1 model is
  trained. L0 is the only rung where tuning is allowed.

### L1: capacity (Section 3.2)
- **Knob:** w ∈ {16, 64, 256, 1024}, contrastive objective.
- **P1a:** A_cross rises monotonically with w (Spearman ρ between w and the
  cell means = 1.0, i.e. no inversions).
- **P1b:** A_cross(w = 1024) − A_cross(w = 16) ≥ 0.10.
- **P1c:** A_X→PMI and A_Y→PMI also rise with w. This is the "toward
  reality" part, not merely "toward each other".

### L2: multitask (Section 3.1)
- **Objective:** replace InfoNCE with supervised heads. Task j is a random
  binary partition of the 4,096 states, given as a fixed random labelling
  per task with world seed 1234. The heads use binary cross-entropy (BCE),
  averaged over tasks.
- **Knob:** T ∈ {1, 4, 16, 64} tasks, w = 256.
- **L2a, same tasks:** both modalities train on the same T partitions.
  - **P2a:** A_cross rises monotonically with T.
  - **P2b:** A_cross(T = 64) − A_cross(T = 1) ≥ 0.10.
- **L2b, different tasks:** X and Y train on **disjoint** sets of T
  partitions. This is the stronger claim, that different objectives still
  converge.
  - **P2c:** A_cross rises with T, and the T = 64 − T = 1 difference is
    ≥ 0.05.

### L3: simplicity bias (Section 3.3)
- **Knob:** weight decay λ ∈ {0, 1e-4, 1e-3, 1e-2}, contrastive objective,
  w = 1024.
- **P3:** A_cross(best λ > 0) − A_cross(λ = 0) ≥ 0.05, among the λ values
  whose final training loss is within 10% of the best.
- The paper attributes the bias mainly to *implicit* mechanisms that we
  cannot switch off, and weight decay is only an explicit proxy. **P3 is
  therefore exploratory.** A fail does not count against the hypothesis.

### L4: information cap (Section 6, Fig. 9 analogue)
- **Knob:** the caption describes m ∈ {4, 3, 2, 1} factors.
  - Dropped factors are removed in a fixed order: column, row, colour.
  - At m = 1 only shape remains.
  - Dropped tokens are replaced by filler.
- The X encoder is unchanged. Contrastive objective, w = 1024.
- **Oracle ceiling:** C(m) = mNN between K_PMI on full Z and K_PMI on the
  lossy caption variable (computed exactly).
- **P4a:** A_cross decreases monotonically as m drops.
- **P4b:** at every m, |A_cross(m) − C(m)| ≤ 0.10, i.e. the trained models
  track the cap that Section 6 predicts.

### L5 (optional, not yet approved): small real-data check
Run inference only with small public pretrained models (3 vision sizes, 3
language-model sizes) on 1,024 public image–caption pairs, with k = 10. Two
checks the paper did not report:
- a **fixed-layer** score next to the paper's **maximum over layer pairs**
  (Appendix C.2);
- the same maximum computed on **untrained** copies, to measure how much the
  maximum inflates the null.

L5 needs model downloads and will be specified in an amendment before it is
run.

## Decision rule (stated before results)

- **Mechanism supported in the toy:** P1a, P1b, P1c, P2a, P2b and P4a all
  pass.
- **Mechanism refuted in the toy:** L0 passes, but P1b and P2b both fail.
  In that case, A_cross stays near the untrained null even when the task is
  solved.
- **Mixed:** anything else. Report each rung on its own, with no overall
  verdict.

The article reports whichever outcome occurs. A failed P2c or P4b is
reported as a finding, not hidden.

## Known limitations, stated now

- Widths of 16–1,024 are not "scale" in the paper's sense. A positive L1 shows
  the capacity *mechanism*, not the scaling law.
- The world is small (4,096 states) and its factors are clean. Real data
  carries far more information that only one modality sees.
- mNN with k = 10 is a local metric, and conclusions may not carry over to
  global metrics. That is why CKA and other k values are reported.
- The contrastive objective matches the paper's Section 4 argument exactly,
  which favours convergence. L2 (supervised partitions) is the less
  favourable objective.

## Amendments

### Amendment 1: L0 result and compute cut (2026-12-12, before any L1–L4 training)

**L0 result (gate passed, no renderer tuning):**

| Comparison | mNN (k = 10) |
|---|---|
| raw pixels vs bag-of-words | 0.041 |
| raw pixels vs K_PMI | 0.116 |
| bag-of-words vs K_PMI | 0.090 |
| untrained encoders, w = 16 / 64 / 256 / 1024 | 0.010 / 0.012 / 0.013 / 0.014 (5 seeds, sd ≤ 0.001) |

Chance is about 0.010.

**Compute.** Timing runs (300 steps; these are not results) showed that a
w = 1024 MLP step takes 0.39 s on one thread. The machine is a laptop CPU
with 2 performance cores and 8 efficiency cores. The grid as written would
take about 2 hours of wall-clock against the agreed budget of about 30
minutes. The following changes are made **before any L1–L4 model is
trained**:

- Steps: 4,000 → **2,000** for every rung.
- L1 widths: {16, 64, 256, 1024} → **{16, 64, 256, 512}**. P1b now reads
  A_cross(w = 512) − A_cross(w = 16) ≥ 0.10.
- L3 and L4 width: 1,024 → **256**.

Everything else is unchanged: hypotheses, thresholds, seeds, metric, k and b.
If any cell's training loss is still falling materially at the end (more
than a 2% drop over the last 10% of steps), that is reported as a caveat.

**Clarifications of the spec as written (no design change):**

- *Jitter:* the row and column spacing is 11/7 ≈ 1.6 px, which is less than
  the ±1 px jitter range. Neighbouring positions can therefore render
  identically. The earlier statement that "the noise never changes which z
  is decodable" is wrong; position is only approximately decodable from X.
- *Weight decay* in L3 is Adam's coupled L2 term (`torch.optim.Adam`
  weight_decay), not AdamW.
- *L4 evaluation captions:* each m is rendered with its own noise seed
  (999 + m).
- *Ties:* kNN ties, which occur for the lossy-caption kernels in L4, are
  broken at random with a fixed seed.

### Amendment 2: results of L1–L4 (2026-12-12, sweep 145/145 runs, 47 min)

The full tables are in `results.md`, produced by `analyze.py` and unedited.
Verdicts by the pre-registered rules:

| Prediction | Verdict | Key number |
|---|---|---|
| P1a A_cross monotone in w | PASS | 0.155 → 0.436 → 0.536 → 0.547 |
| P1b A(512) − A(16) ≥ 0.10 | PASS | +0.392, seed ranges disjoint |
| P1c A_X→PMI rises with w | PASS | 0.170 → 0.534 |
| P1c A_Y→PMI rises with w | FAIL | 0.642 → 0.784 → 0.807 → 0.806 (flat from w = 256; fails only on the 256 → 512 step) |
| P2a / P2b same-task multitask | FAIL | A_cross 0.023 → 0.027 (T = 1 → 64) |
| P2c disjoint-task multitask | FAIL | 0.017 → 0.020 |
| P3 weight decay (exploratory) | FAIL | no gain; λ = 1e-2 is slightly lower (0.517 vs 0.536) |
| P4a A_cross falls as the caption loses factors | PASS | 0.536 → 0.307 → 0.145 → 0.075 |
| P4b A_cross within 0.10 of the ceiling C(m) | FAIL | gaps for m = 4/3/2/1: −0.392 / +0.005 / +0.043 / −0.001 |

**Overall: "Mixed"** under the decision rule. Not all of the core
predictions pass, and P1b passes, so the "refuted" condition does not apply.

**Caveats recorded with the results:**

- **L1 at w = 16:** 4 of 5 seeds were still falling (>2% loss drop in the
  last 10% of steps). Part of the w = 16 → 64 jump may be speed of training
  rather than capacity. From w = 64 upward, no cell was still falling.
- **L2 diagnosis (written after seeing results, so not a pre-registered
  claim):**
  - The X encoder barely fits random partitions (BCE 0.56–0.64, where chance
    is 0.69). Random partitions of the 4,096 states need exact state
    identity, and X only gives position approximately (Amendment 1, jitter).
  - Random partitions also carry no structure of P(Z): they are "tasks" in
    the counting sense, not tasks grounded in reality as the paper's
    Section 4 means.
  - L2 therefore tests "more arbitrary labels". It does not test "more
    grounded tasks", and its failure should not be read as a clean
    refutation of the Multitask Scaling Hypothesis.
  - The contrast with L1 is itself a finding: the same encoders reach
    A_cross 0.54 under a co-occurrence objective and stay at 0.02–0.03 under
    64 random-label objectives.
- **L4:** when the caption is lossy (m ≤ 3), trained alignment sits on the
  exact information ceiling (gaps ≤ 0.043). At m = 4 the ceiling is 0.928
  but the models reach 0.536. There, the binding limit is the models, not
  the information. Section 6 names both limits.

### Amendment 3: EXPLORATORY rung L2g, grounded multitask (2026-12-13, written before any L2g run)

This rung was designed **after** seeing the L2 results, so it is
exploratory. It cannot rescue P2a, P2b or P2c, which stay FAILED.

**Question.** Does alignment rise with the number of tasks when the tasks
reflect the world's structure, instead of being random labels?

**Tasks.** There is a pool of 128 tasks, fixed by world seed 1234. Task j:

1. Picks a structured binary property g_j(z). It is one of the following,
   chosen uniformly:
   - shape in a random set of 4;
   - colour in a random set of 4;
   - row ≥ a random threshold in 2..6;
   - column ≥ a random threshold;
   - a random half-plane over (row, column);
   - the AND of two of the above.
2. Asks the encoder to predict **that property of the next event**. The soft
   target is computed exactly from the chain:
   y_j(z_t) = E[ g_j(z_{t+1}) | z_t ].

So every task is grounded in both the factors and the dynamics of P(Z).

**Setup.** Identical to L2: w = 256, 2,000 steps, BCE (here with soft
targets), 5 seeds, T ∈ {1, 4, 16, 64}.
- *Same tasks:* both modalities use pool tasks 0..T−1.
- *Disjoint tasks:* the Y encoder uses tasks 64..64+T−1.

**Exploratory predictions** (same thresholds as L2, so they can be
compared):
- **E2a:** A_cross rises monotonically with T (same tasks).
- **E2b:** A_cross(64) − A_cross(1) ≥ 0.10, with seed ranges disjoint (same
  tasks).
- **E2c:** monotone, and A_cross(64) − A_cross(1) ≥ 0.05, disjoint (disjoint
  tasks).

### Amendment 4: results of EXPLORATORY rung L2g (2026-12-13, 60/60 runs, 21 min)

The full tables are in `results_l2g.md`, unedited. All runs had settled; no
cell was still falling.

| T | Same grounded tasks: A_cross | Disjoint grounded tasks: A_cross |
|---|---|---|
| 1 | 0.024 ± 0.001 | 0.018 ± 0.002 |
| 4 | 0.121 ± 0.005 | 0.028 ± 0.001 |
| 16 | 0.475 ± 0.010 | 0.197 ± 0.006 |
| 64 | 0.508 ± 0.009 | 0.470 ± 0.012 |

**Verdicts:** E2a PASS, E2b PASS (+0.484), E2c PASS (+0.452). These are
exploratory. P2a, P2b and P2c (random-label tasks) remain FAILED.

**Observations:**

- **Disjoint tasks converge too.** With 64 tasks, two networks trained on
  disjoint sets of grounded tasks reach 0.470. That is close to the
  contrastive objective at the same width (0.536).
- **Metric disagreement at T = 1.** Linear CKA is 0.997 for the same single
  task but mutual k-NN is only 0.024. Both networks collapse onto the one
  task direction, so the global geometry matches, but the neighbour lists
  are arbitrary. This illustrates the paper's remark (Appendix A) that CKA
  and nearest-neighbour metrics measure different things.

### Amendment 5: CONTROL rung L1x, "different world, same objective" (2026-12-13, written before any L1x run)

**Question, from a reader.** Isn't agreement inevitable, since both networks
are trained with the same objective?

This control keeps everything identical except the world the caption network
learns from:
- the objective (InfoNCE on co-occurrence);
- the architecture and width (w = 512);
- the vocabulary and the caption renderer;
- the steps, seeds 0–4 and the evaluation set.

**The shuffled world.** A fixed random permutation π of the 4,096 states
(seed 4321). During training, the caption network sees trajectories of
captions describing π(z_t) instead of z_t. Its world has exactly the same
statistics as the real one up to relabelling: the same stationary
distribution and the same co-occurrence structure. But a caption's words no
longer refer to the states the image network sees.

At evaluation, captions describe the true z_i, as in every other rung. The
image encoders are reused unchanged from L1 at w = 512.

**Predictions:**
- **C1:** A_cross ≤ 0.03 (chance ≈ 0.010; untrained encoders scored 0.014).
  For comparison, the real world at the same width gave 0.547.
- **C2 (learnability check):** the caption network must have learned its own
  world. Its mNN against its own world's PMI kernel,
  K_own(i, j) = PMI(π⁻¹(z_i), π⁻¹(z_j)), must be ≥ 0.20.
  - If C2 fails, the control is **inconclusive**: a low A_cross could then
    simply mean the network learned nothing.

**Known asymmetry.** In the real world, related states share words (for
example, the same shape token). In the shuffled world they don't, so the
shuffled world is harder to learn from the words. C2 exists to measure how
much that matters.

### Amendment 6: L1x result (inconclusive) and CONTROL rung L1y, "relabelled world" (2026-12-13; L1y written before any L1y run)

**L1x result** (`results_l1x.md`, unedited). Both checks fail, so by the
rule in Amendment 5 the control is **inconclusive**.

| Check | Verdict | Number |
|---|---|---|
| C1: A_cross ≤ 0.03 | FAIL | 0.079 ± 0.004 (same width in the real world: 0.547) |
| C2: caption network learned its own world (≥ 0.20) | FAIL | 0.102 (real-world network: 0.806) |

The caption network's loss was 2.28, against 1.38 in the real world. 3 of 5
seeds were still falling.

Diagnosis, written after seeing the result: the network stayed close to its
input geometry, i.e. word overlap. Its mNN against the *true* kernel is
0.093, which matches raw bag-of-words in L0 (0.090). A shuffled world can't
be learned from word overlap, so learnability is a confound here.

**L1y design, an equally learnable different world.** Each fact's values are
relabelled with its own fixed random permutation (σ_shape, σ_colour, σ_row,
σ_column; seed 4322). The caption network trains on captions describing
σ(z_t). To that network this is the real world with its vocabulary renamed,
so its training problem is identical to L1's up to token-ID relabelling. But
its words now refer to different states than the image network's pictures.
Everything else is the same as L1 at w = 512, seeds 0–4. Evaluation captions
describe the true z_i.

**Design constant, computed before training.** O, the mNN between the true
world's PMI kernel and the caption network's own-world kernel on the
evaluation set, is **0.253**. It is not zero because relabelling preserves
equality: "same shape" is still "same shape".

**Predictions:**
- **D1 (learnability):** mNN of the caption network against its own world's
  kernel is ≥ 0.70 (L1 at w = 512: 0.806).
- **D2 (the world, not the objective, sets agreement):** A_cross ≤ O + 0.05
  = 0.303. In the same world at the same width it was 0.547.
- **D3 (quantitative):** A_cross falls in [0.10, 0.20]. This is the L1
  efficiency (0.547 / 0.928 ≈ 0.59) times O = 0.253, which gives ≈ 0.15,
  ± 0.05.

### Amendment 7: L1y results (2026-12-13, 5/5 runs; `results_l1y.md`, unedited)

| Check | Verdict | Number |
|---|---|---|
| D1: caption network learned its own world (≥ 0.70) | PASS | 0.788 ± 0.008. Real world: 0.806. Final loss 1.375 vs 1.378 |
| D2: A_cross ≤ O + 0.05 = 0.303 | PASS | 0.225 ± 0.007, down from 0.547 in the same world |
| D3: A_cross in [0.10, 0.20] | FAIL | 0.225, above the band |

**Reading.** Same objective, same architecture, and equal learning. When the
caption network's world differs from the image network's, agreement falls
from 0.547 to 0.225, just under the exact overlap of the two worlds (0.253).
The shared world, not the shared objective, sets the agreement.

The quantitative guess in D3 was too pessimistic. The networks recovered
about 89% of the worlds' overlap, against about 59% of the same-world
ceiling in L1. A post-hoc guess at why: the part the worlds share
("same shape" structure) is coarse and easy to align.
