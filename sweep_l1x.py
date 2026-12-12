"""Amendments 5-6 (controls): train caption networks in a different world. Usage: python sweep_l1x.py perm|relab"""
import sys, time
from multiprocessing import Pool
import train

if __name__ == "__main__":
    J = [dict(mod="y", w=512, seed=s, obj="nce", world=sys.argv[1]) for s in range(5)]
    t0 = time.time()
    with Pool(5) as p:
        for i, r in enumerate(p.imap_unordered(train.run, J), 1):
            print(f"[{i}/5 {time.time()-t0:.0f}s] {r}", flush=True)
    print("done", flush=True)
