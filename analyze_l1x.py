"""Amendments 5-6 (controls): score caption networks trained in a different world.
Usage: python analyze_l1x.py perm   (L1x, shuffled)  |  python analyze_l1x.py relab  (L1y, relabelled)"""
import json
import sys
import numpy as np
import prh
from analyze import load, K, states, world, SEEDS

WORLD = sys.argv[1] if len(sys.argv) > 1 else "perm"
INV = world.perm_inv if WORLD == "perm" else world.relab_inv
K_own = world.pmi_kernel(INV[states])     # caption net's own world, read through its vocabulary
O = prh.mnn(K, K_own)                       # exact overlap of the two worlds' kernels
rows = []
for s in SEEDS:
    ex, _, _ = load(mod="x", w=512, seed=s)
    ey_real, _, _ = load(mod="y", w=512, seed=s)
    ey, ly, fy = load(mod="y", w=512, seed=s, world=WORLD)
    Sx, Sy, Syr = prh.feat_sim(ex), prh.feat_sim(ey), prh.feat_sim(ey_real)
    rows.append(dict(A_other=prh.mnn(Sx, Sy), A_real=prh.mnn(Sx, Syr),
                     own_other=prh.mnn(Sy, K_own), own_real=prh.mnn(Syr, K),
                     other_vs_true_kernel=prh.mnn(Sy, K), cka_other=prh.linear_cka(ex, ey),
                     loss_y=ly, still_falling=fy))
TAG = {"perm": "L1x control: same objective, shuffled world", "relab": "L1y control: same objective, relabelled world"}[WORLD]
lines = [f"### {TAG} (w = 512, 5 seeds)\n", f"Exact overlap of the two worlds' PMI kernels O = {O:.3f}\n", "| metric | mean ± sd | min–max |", "|---|---|---|"]
for k in rows[0]:
    v = np.array([r[k] for r in rows], dtype=float)
    lines.append(f"| {k} | {v.mean():.3f} ± {v.std():.3f} | {v.min():.3f}–{v.max():.3f} |")
A = np.mean([r["A_other"] for r in rows]); own = np.mean([r["own_other"] for r in rows])
amax = max(r["A_other"] for r in rows)
if WORLD == "perm":
    v = {f"C1 A_cross <= 0.03 (mean {A:.3f}, max seed {amax:.3f})": bool(A <= 0.03),
         f"C2 caption net learned its own world: mNN vs own kernel >= 0.20 (mean {own:.3f})": bool(own >= 0.20)}
else:
    v = {f"D1 caption net learned its own world: mNN vs own kernel >= 0.70 (mean {own:.3f})": bool(own >= 0.70),
         f"D2 A_cross <= O + 0.05 = {O + 0.05:.3f} (mean {A:.3f}, max seed {amax:.3f})": bool(A <= O + 0.05),
         f"D3 A_cross in [0.10, 0.20] (mean {A:.3f})": bool(0.10 <= A <= 0.20)}
lines += ["", "### Control verdicts", ""] + [f"- {'PASS' if ok else 'FAIL'}: {k}" for k, ok in v.items()]
print("\n".join(lines))
OUTN = {"perm": "results_l1x", "relab": "results_l1y"}[WORLD]
open(OUTN + ".md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
json.dump(dict(verdict=v, rows=rows, O=O), open(OUTN + ".json", "w"), indent=1, default=float)
