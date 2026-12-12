"""Train one encoder for one cell and save its eval-set embedding.
A job is a dict: rung, mod ('x'|'y'), w, seed, obj ('nce'|'tasks'),
T (tasks), task_off (partition offset), wd, m (caption factors)."""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import prh

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
STEPS, BATCH, LR, TEMP = 2000, 256, 1e-3, 0.1   # Amendment 1


def job_name(j):
    return f"{j['mod']}_w{j['w']}_{j['obj']}_T{j.get('T',0)}o{j.get('task_off',0)}_wd{j.get('wd',0)}_m{j.get('m',4)}_s{j['seed']}" + (f"_{j['world']}" if j.get("world") in ("perm", "relab") else "")


def run(j):
    torch.set_num_threads(1)
    name = job_name(j)
    path = os.path.join(OUT, name + ".npz")
    if os.path.exists(path):
        return name, "cached"
    t0 = time.time()
    world = prh.World()
    torch.manual_seed(j["seed"])
    gen = torch.Generator().manual_seed(10_000 + j["seed"])
    keep = prh.KEEP[j.get("m", 4)]
    enc = prh.XEnc(j["w"]) if j["mod"] == "x" else prh.YEnc(j["w"])
    render = (lambda i: world.render_x(i, gen)) if j["mod"] == "x" else (lambda i: world.render_y(i, gen, keep))
    if j.get("world") == "perm":                      # Amendment 5: caption net lives in a shuffled world
        assert j["mod"] == "y"
        render = lambda i: world.render_y(world._t_perm[i], gen, keep)
    if j.get("world") == "relab":                     # Amendment 6: equally learnable relabelled world
        assert j["mod"] == "y"
        render = lambda i: world.render_y(world._t_relab[i], gen, keep)
    head = None
    params = list(enc.parameters())
    if j["obj"] in ("tasks", "gtasks"):
        T, off = j["T"], j.get("task_off", 0)
        src = world.partitions if j["obj"] == "tasks" else world.gtargets
        labels = torch.tensor(src[off:off + T].T)   # (4096, T)
        head = torch.nn.Linear(prh.EMB_DIM, T)
        params += list(head.parameters())
    opt = torch.optim.Adam(params, lr=LR, weight_decay=j.get("wd", 0.0))
    losses = []
    for step in range(STEPS):
        if j["obj"] == "nce":
            a, b = world.positive_pairs(BATCH, gen)
            za = F.normalize(enc(render(a)), dim=1)
            zb = F.normalize(enc(render(b)), dim=1)
            logits = za @ zb.T / TEMP
            tgt = torch.arange(BATCH)
            loss = 0.5 * (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.T, tgt))
        else:
            a = world.sample_stationary(BATCH, gen)
            loss = F.binary_cross_entropy_with_logits(head(enc(render(a))), labels[a])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    states, x, ys = prh.eval_set(world)
    enc.eval()
    with torch.no_grad():
        emb = enc(x if j["mod"] == "x" else ys[j.get("m", 4)]).numpy()
    np.savez(path, emb=emb, final_loss=np.mean(losses[-200:]), losses=np.array(losses), job=json.dumps(j), secs=time.time() - t0)
    return name, f"{time.time()-t0:.0f}s loss={np.mean(losses[-200:]):.3f}"


if __name__ == "__main__":
    print(run(json.loads(sys.argv[1])))
