### L1x control: same objective, shuffled world (w = 512, 5 seeds)

Exact overlap of the two worlds' PMI kernels O = 0.011

| metric | mean ± sd | min–max |
|---|---|---|
| A_other | 0.079 ± 0.004 | 0.073–0.084 |
| A_real | 0.547 ± 0.007 | 0.537–0.560 |
| own_other | 0.102 ± 0.002 | 0.098–0.104 |
| own_real | 0.806 ± 0.006 | 0.798–0.814 |
| other_vs_true_kernel | 0.093 ± 0.004 | 0.089–0.099 |
| cka_other | 0.073 ± 0.004 | 0.067–0.078 |
| loss_y | 2.276 ± 0.013 | 2.263–2.301 |
| still_falling | 0.600 ± 0.490 | 0.000–1.000 |

### Control verdicts

- FAIL: C1 A_cross <= 0.03 (mean 0.079, max seed 0.084)
- FAIL: C2 caption net learned its own world: mNN vs own kernel >= 0.20 (mean 0.102)
