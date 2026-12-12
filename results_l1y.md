### L1y control: same objective, relabelled world (w = 512, 5 seeds)

Exact overlap of the two worlds' PMI kernels O = 0.253

| metric | mean ± sd | min–max |
|---|---|---|
| A_other | 0.225 ± 0.007 | 0.212–0.232 |
| A_real | 0.547 ± 0.007 | 0.537–0.560 |
| own_other | 0.788 ± 0.008 | 0.778–0.801 |
| own_real | 0.806 ± 0.006 | 0.798–0.814 |
| other_vs_true_kernel | 0.263 ± 0.007 | 0.253–0.271 |
| cka_other | 0.390 ± 0.009 | 0.382–0.407 |
| loss_y | 1.375 ± 0.003 | 1.371–1.378 |
| still_falling | 0.000 ± 0.000 | 0.000–0.000 |

### Control verdicts

- PASS: D1 caption net learned its own world: mNN vs own kernel >= 0.70 (mean 0.788)
- PASS: D2 A_cross <= O + 0.05 = 0.302 (mean 0.225, max seed 0.232)
- FAIL: D3 A_cross in [0.10, 0.20] (mean 0.225)
