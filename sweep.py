"""Run every L1-L4 cell (Amendment 1 grid) in a process pool. Cached cells are skipped."""
import sys, time
from multiprocessing import Pool
import train

def jobs():
    J = []
    S = range(5)
    for w in (512, 256, 64, 16):                       # L1 capacity
        for mod in "xy":
            J += [dict(mod=mod, w=w, seed=s, obj="nce") for s in S]
    for wd in (1e-4, 1e-3, 1e-2):                      # L3 simplicity (wd=0 is L1 w=256)
        for mod in "xy":
            J += [dict(mod=mod, w=256, seed=s, obj="nce", wd=wd) for s in S]
    for m in (3, 2, 1):                                # L4 info cap (m=4 is L1 w=256)
        J += [dict(mod="y", w=256, seed=s, obj="nce", m=m) for s in S]
    for T in (64, 16, 4, 1):                           # L2a same tasks, L2b disjoint tasks for Y
        for mod in "xy":
            J += [dict(mod=mod, w=256, seed=s, obj="tasks", T=T, task_off=0) for s in S]
        J += [dict(mod="y", w=256, seed=s, obj="tasks", T=T, task_off=64) for s in S]
    return J

if __name__ == "__main__":
    J = jobs()
    print(len(J), "jobs", flush=True)
    t0 = time.time()
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 10) as p:
        for i, r in enumerate(p.imap_unordered(train.run, J), 1):
            print(f"[{i}/{len(J)} {time.time()-t0:.0f}s] {r}", flush=True)
    print("done", flush=True)
