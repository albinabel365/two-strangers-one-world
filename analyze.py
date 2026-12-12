"""Score every rung against the pre-registered predictions (PREREGISTRATION.md + Amendment 1)."""
import json
import os

import numpy as np

import prh
import train

world = prh.World()
states, _, _ = prh.eval_set(world)
K = world.pmi_kernel(states)
K_m = {m: world.pmi_kernel(states, keep) for m, keep in prh.KEEP.items()}
SEEDS = range(5)
out = {}
lines = []


def P(s=""):
    print(s)
    lines.append(s)


def load(**j):
    j.setdefault("obj", "nce")
    d = np.load(os.path.join(train.OUT, train.job_name(j) + ".npz"))
    L = d["losses"]
    still_falling = (L[-200:-100].mean() - L[-100:].mean()) / abs(L[-200:-100].mean()) > 0.02
    return d["emb"], float(d["final_loss"]), bool(still_falling)


def cell(xj, yj, kernel_y=None):
    """Per-seed metrics for an (X job, Y job) pair template."""
    rows = []
    for s in SEEDS:
        ex, lx, fx = load(**xj, seed=s)
        ey, ly, fy = load(**yj, seed=s)
        Sx, Sy = prh.feat_sim(ex), prh.feat_sim(ey)
        r = dict(A=prh.mnn(Sx, Sy), AxP=prh.mnn(Sx, K), AyP=prh.mnn(Sy, K if kernel_y is None else kernel_y),
                 cka=prh.linear_cka(ex, ey), lx=lx, ly=ly, falling=fx or fy)
        for k in (5, 20, 50):
            r[f"A_k{k}"] = prh.mnn(Sx, Sy, k=k)
        rows.append(r)
    return rows


def summ(rows, key="A"):
    v = np.array([r[key] for r in rows])
    return v.mean(), v.std(), v.min(), v.max()


def monotone(means, increasing=True):
    d = np.diff(means)
    return bool(np.all(d > 0) if increasing else np.all(d < 0))


def diff_pass(lo_rows, hi_rows, thr, key="A"):
    lo, hi = summ(lo_rows, key), summ(hi_rows, key)
    return bool(hi[0] - lo[0] >= thr and hi[2] > lo[3]), hi[0] - lo[0]


def table(name, knob, cells, keys=("A", "AxP", "AyP", "cka", "A_k5", "A_k20", "A_k50")):
    P(f"\n### {name}\n")
    P(f"| {knob} | " + " | ".join(keys) + " | loss x | loss y | still falling |")
    P("|---" * (len(keys) + 4) + "|")
    for kv, rows in cells.items():
        vals = []
        for k in keys:
            m, sd, _, _ = summ(rows, k)
            vals.append(f"{m:.3f} ± {sd:.3f}")
        lx = np.mean([r["lx"] for r in rows]); ly = np.mean([r["ly"] for r in rows])
        nf = sum(r["falling"] for r in rows)
        P(f"| {kv} | " + " | ".join(vals) + f" | {lx:.3f} | {ly:.3f} | {nf}/5 |")
    out[name] = {str(k): v for k, v in cells.items()}


verdict = {}

# ---- L1 capacity
L1 = {w: cell(dict(mod="x", w=w), dict(mod="y", w=w)) for w in (16, 64, 256, 512)}
table("L1 capacity (contrastive)", "w", L1)
means = [summ(L1[w])[0] for w in L1]
verdict["P1a monotone A_cross in w"] = monotone(means)
ok, d = diff_pass(L1[16], L1[512], 0.10)
verdict[f"P1b A(512)-A(16) >= 0.10, ranges disjoint (diff={d:.3f})"] = ok
for key in ("AxP", "AyP"):
    mm = [summ(L1[w], key)[0] for w in L1]
    ok2, d2 = diff_pass(L1[16], L1[512], 0.0, key)
    verdict[f"P1c {key} monotone in w and 512>16 disjoint (diff={d2:.3f})"] = monotone(mm) and ok2

# ---- L2 multitask
L2a = {T: cell(dict(mod="x", w=256, obj="tasks", T=T, task_off=0), dict(mod="y", w=256, obj="tasks", T=T, task_off=0)) for T in (1, 4, 16, 64)}
table("L2a multitask, same tasks", "T", L2a)
verdict["P2a monotone A_cross in T"] = monotone([summ(L2a[T])[0] for T in L2a])
ok, d = diff_pass(L2a[1], L2a[64], 0.10)
verdict[f"P2b A(T64)-A(T1) >= 0.10, disjoint (diff={d:.3f})"] = ok
L2b = {T: cell(dict(mod="x", w=256, obj="tasks", T=T, task_off=0), dict(mod="y", w=256, obj="tasks", T=T, task_off=64)) for T in (1, 4, 16, 64)}
table("L2b multitask, disjoint tasks", "T", L2b)
ok, d = diff_pass(L2b[1], L2b[64], 0.05)
verdict[f"P2c monotone and A(T64)-A(T1) >= 0.05, disjoint (diff={d:.3f})"] = monotone([summ(L2b[T])[0] for T in L2b]) and ok

# ---- L3 simplicity (exploratory)
L3 = {wd: cell(dict(mod="x", w=256, wd=wd), dict(mod="y", w=256, wd=wd)) for wd in (0, 1e-4, 1e-3, 1e-2)}
table("L3 weight decay (exploratory)", "wd", L3)
bx = min(np.mean([r["lx"] for r in L3[wd]]) for wd in L3)
by = min(np.mean([r["ly"] for r in L3[wd]]) for wd in L3)
elig = [wd for wd in L3 if wd > 0 and np.mean([r["lx"] for r in L3[wd]]) <= 1.1 * bx and np.mean([r["ly"] for r in L3[wd]]) <= 1.1 * by]
if elig:
    best = max(elig, key=lambda wd: summ(L3[wd])[0])
    ok, d = diff_pass(L3[0], L3[best], 0.05)
    verdict[f"P3 (exploratory) best eligible wd={best} minus wd=0 >= 0.05, disjoint (diff={d:.3f}; eligible={elig})"] = ok
else:
    verdict["P3 (exploratory) no wd>0 within 10% of best loss"] = False

# ---- L4 information cap
C = {m: prh.mnn(K, K_m[m]) for m in (4, 3, 2, 1)}
L4 = {m: cell(dict(mod="x", w=256), dict(mod="y", w=256, m=m), kernel_y=K_m[m]) for m in (4, 3, 2, 1)}
table("L4 caption keeps m factors (AyP is vs the lossy-caption PMI kernel)", "m", L4)
P("\nOracle ceiling C(m) = mNN(K_PMI full, K_PMI lossy): " + ", ".join(f"m={m}: {c:.3f}" for m, c in C.items()))
verdict["P4a A_cross decreases monotonically as m drops"] = monotone([summ(L4[m])[0] for m in L4], increasing=False)
gaps = {m: summ(L4[m])[0] - C[m] for m in L4}
verdict["P4b |A(m)-C(m)| <= 0.10 for all m (gaps " + ", ".join(f"{m}:{g:+.3f}" for m, g in gaps.items()) + ")"] = all(abs(g) <= 0.10 for g in gaps.values())

P("\n### Verdicts\n")
for k, v in verdict.items():
    P(f"- {'PASS' if v else 'FAIL'}: {k}")
core = [k for k in verdict if k.split()[0] in ("P1a", "P1b", "P1c", "P2a", "P2b", "P4a")]
P(f"\nCore predictions passed: {sum(verdict[k] for k in core)}/{len(core)}")
open("results.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
json.dump(dict(verdict=verdict, C=C, cells=out), open("results.json", "w"), indent=1, default=float)
