"""L0 gate: cross-modal mNN of raw inputs and of untrained encoders must be <= 0.10."""
import numpy as np
import torch

import prh

world = prh.World()
states, x, ys = prh.eval_set(world)
y = ys[4]
bow = np.zeros((len(y), prh.VOCAB))
for i, row in enumerate(y.numpy()):
    for t in row:
        if t:
            bow[i, t] += 1
K = world.pmi_kernel(states)
print(f"chance ~ {10/999:.3f}")
print(f"raw pixels vs bag-of-words : mNN = {prh.mnn(prh.feat_sim(x.numpy()), prh.feat_sim(bow)):.3f}")
print(f"raw pixels vs K_PMI        : mNN = {prh.mnn(prh.feat_sim(x.numpy()), K):.3f}")
print(f"bag-of-words vs K_PMI      : mNN = {prh.mnn(prh.feat_sim(bow), K):.3f}")
for w in (16, 64, 256, 1024):
    vals = []
    for seed in range(5):
        torch.manual_seed(seed)
        ex, ey = prh.XEnc(w), prh.YEnc(w)
        with torch.no_grad():
            vals.append(prh.mnn(prh.feat_sim(ex(x).numpy()), prh.feat_sim(ey(y).numpy())))
    print(f"untrained w={w:5d}: mNN = {np.mean(vals):.3f} ± {np.std(vals):.3f} (max {max(vals):.3f})")
