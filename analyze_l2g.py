"""Amendment 3 (exploratory): score grounded-multitask rung L2g."""
import json
import numpy as np
import analyze as A   # reuses loaders and helpers (re-runs the main analysis; cheap)

L2g = {T: A.cell(dict(mod="x", w=256, obj="gtasks", T=T, task_off=0), dict(mod="y", w=256, obj="gtasks", T=T, task_off=0)) for T in (1, 4, 16, 64)}
L2gd = {T: A.cell(dict(mod="x", w=256, obj="gtasks", T=T, task_off=0), dict(mod="y", w=256, obj="gtasks", T=T, task_off=64)) for T in (1, 4, 16, 64)}
A.lines.clear()
A.table("L2g grounded multitask, same tasks (EXPLORATORY)", "T", L2g)
A.table("L2g grounded multitask, disjoint tasks (EXPLORATORY)", "T", L2gd)
v = {}
v["E2a monotone A_cross in T (same)"] = A.monotone([A.summ(L2g[T])[0] for T in L2g])
ok, d = A.diff_pass(L2g[1], L2g[64], 0.10); v[f"E2b A(64)-A(1) >= 0.10 disjoint (diff={d:.3f})"] = ok
ok, d = A.diff_pass(L2gd[1], L2gd[64], 0.05)
v[f"E2c monotone and A(64)-A(1) >= 0.05 disjoint (diff={d:.3f})"] = ok and A.monotone([A.summ(L2gd[T])[0] for T in L2gd])
A.P("\n### Exploratory verdicts\n")
for k, ok in v.items():
    A.P(f"- {'PASS' if ok else 'FAIL'}: {k}")
open("results_l2g.md", "w", encoding="utf-8").write("\n".join(A.lines) + "\n")
json.dump(dict(verdict=v, cells={"same": {str(k): x for k, x in L2g.items()}, "disjoint": {str(k): x for k, x in L2gd.items()}}), open("results_l2g.json", "w"), indent=1, default=float)
