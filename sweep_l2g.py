"""Amendment 3 (exploratory): grounded multitask rung L2g."""
import sys, time
from multiprocessing import Pool
import train

def jobs():
    J = []
    for T in (64, 16, 4, 1):
        for s in range(5):
            J += [dict(mod="x", w=256, seed=s, obj="gtasks", T=T, task_off=0),
                  dict(mod="y", w=256, seed=s, obj="gtasks", T=T, task_off=0),
                  dict(mod="y", w=256, seed=s, obj="gtasks", T=T, task_off=64)]
    return J

if __name__ == "__main__":
    J = jobs(); print(len(J), "jobs", flush=True); t0 = time.time()
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 10) as p:
        for i, r in enumerate(p.imap_unordered(train.run, J), 1):
            print(f"[{i}/{len(J)} {time.time()-t0:.0f}s] {r}", flush=True)
    print("done", flush=True)
