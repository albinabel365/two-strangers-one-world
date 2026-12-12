"""Build every figure and table image for the article -> article_figures/*.png
Numbers come from results.json, results_l2g.json and the saved embeddings."""
import json
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

import prh
import train

HERE = Path(__file__).parent
OUT = HERE / "article_figures"
OUT.mkdir(exist_ok=True)
TEXT, TEXT2, GRID, SURF = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#ffffff"
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9a9a9a"   # validated (dataviz validator, all-pairs)
BLUE_BG, ORANGE_BG, AQUA_BG, GREY_BG = "#eaf3fd", "#fdeee6", "#e3f7f2", "#f2f2f2"
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "axes.edgecolor": "#c8c8c8",
                     "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
                     "axes.spines.top": False, "axes.spines.right": False})

R = json.load(open(HERE / "results.json"))
RG = json.load(open(HERE / "results_l2g.json")) if (HERE / "results_l2g.json").exists() else None
world = prh.World()
states, X_EVAL, Y_EVAL = prh.eval_set(world)


def save(fig, name):
    fig.savefig(OUT / name, dpi=170, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    print("wrote", name)


def stats(rows, key="A"):
    v = np.array([r[key] for r in rows])
    return v.mean(), v.std(), v


# ---------------------------------------------------------------- caption words
SYL_C, SYL_V = "bdfgklmnprstvz", "aeiou"
_g = np.random.default_rng(7)
WORDS = {0: ""}
_used = set()
for t in range(1, prh.VOCAB):
    while True:
        w = "".join(_g.choice(list(SYL_C)) + _g.choice(list(SYL_V)) for _ in range(2 if t < prh.V_FILL else 1))
        if w not in _used:
            _used.add(w); WORDS[t] = w; break


def caption_text(tokens):
    return " ".join(WORDS[int(t)] for t in tokens if int(t))


def img_of(idx_tensor_row):
    return idx_tensor_row.reshape(3, prh.IMG, prh.IMG).permute(1, 2, 0).clamp(0, 1).numpy()


def box(ax, x, y, w, h, text, fc, ec, fs=10, bold=False, color=TEXT):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color,
            fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, x0, y0, x1, y1, color=TEXT2, style="-|>", ls="-"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle=style, color=color, lw=1.4, ls=ls))


# ---------------------------------------------------------------- fig01 setup
def fig01():
    gen = torch.Generator().manual_seed(3)
    i = torch.tensor([prh.World.index(2, 5, 3, 4)])
    x = world.render_x(i, gen)[0]
    y = world.render_y(i, gen)[0]
    fig = plt.figure(figsize=(11, 5.2))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_axis_off()
    box(ax, 0.02, 0.36, 0.2, 0.3, "THE WORLD (Z)\n\n4,096 hidden states\nshape × colour × row × column\nmoving step by step\n(a known Markov chain)", GREY_BG, GREY, 9.5)
    box(ax, 0.30, 0.66, 0.17, 0.2, "CAMERA\nrenders a noisy\n16×16 picture (X)", BLUE_BG, BLUE, 9.5)
    box(ax, 0.30, 0.14, 0.17, 0.2, "SCRIBE\nwrites a caption in\nmade-up words (Y)", ORANGE_BG, ORANGE, 9.5)
    arrow(ax, 0.22, 0.56, 0.30, 0.74); arrow(ax, 0.22, 0.46, 0.30, 0.25)
    iax = fig.add_axes([0.495, 0.66, 0.085, 0.2]); iax.imshow(img_of(x), interpolation="nearest"); iax.set_xticks([]); iax.set_yticks([])
    words = caption_text(y).split(); h = (len(words) + 1) // 2
    ax.text(0.54, 0.31, "“" + " ".join(words[:h]) + "\n" + " ".join(words[h:]) + "”", ha="center", va="center", fontsize=8.8, style="italic", color=TEXT)
    box(ax, 0.62, 0.66, 0.17, 0.2, "IMAGE NETWORK\ntrained ONLY on images:\n“which pictures happen\nclose together in time?”", BLUE_BG, BLUE, 8.8)
    box(ax, 0.62, 0.14, 0.17, 0.2, "CAPTION NETWORK\ntrained ONLY on captions:\n“which captions happen\nclose together in time?”", ORANGE_BG, ORANGE, 8.8)
    arrow(ax, 0.585, 0.76, 0.62, 0.76); arrow(ax, 0.47, 0.24, 0.62, 0.24)
    ax.plot([0.705, 0.705], [0.37, 0.63], color=TEXT2, lw=1.2, ls=(0, (3, 3)))
    ax.text(0.715, 0.5, "never see each\nother's data", fontsize=8.5, color=TEXT2, va="center")
    box(ax, 0.83, 0.36, 0.155, 0.3, "THE EXAM\n\n1,000 new events,\nshown to both.\nDo they pick the\nsame neighbours?", AQUA_BG, AQUA, 9.5)
    arrow(ax, 0.79, 0.76, 0.86, 0.66, color=AQUA); arrow(ax, 0.79, 0.24, 0.86, 0.36, color=AQUA)
    save(fig, "fig01_the_setup.png")


# ---------------------------------------------------------------- fig02 world strip
def fig02():
    gen = torch.Generator().manual_seed(11)
    idx = torch.tensor([prh.World.index(4, 1, 2, 2)])
    seq = [idx]
    for _ in range(6):
        seq.append(world.step(seq[-1], gen))
    fig, axs = plt.subplots(1, 7, figsize=(13, 3.1))
    for k, (ax, i) in enumerate(zip(axs, seq)):
        x = world.render_x(i, gen)[0]; y = world.render_y(i, gen)[0]
        s, c, r, q = prh.World.factors(int(i))
        ax.imshow(img_of(x), interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"t = {k}", fontsize=9, color=TEXT2)
        words = caption_text(y).split(); h = (len(words) + 1) // 2
        ax.text(0.5, -0.08, "“" + " ".join(words[:h]) + "\n" + " ".join(words[h:]) + "”", transform=ax.transAxes, ha="center", va="top", fontsize=8, style="italic")
        ax.text(0.5, -0.45, f"shape {s} · colour {c}\nrow {r} · col {q}", transform=ax.transAxes, ha="center", va="top", fontsize=7.2, color=TEXT2)
    fig.suptitle("Seven steps of the toy world: the picture (top), the caption (middle), and the hidden truth (grey)", fontsize=10.5, color=TEXT, y=1.02)
    save(fig, "fig02_the_world_moving.png")


# ---------------------------------------------------------------- fig03 mutual kNN
def fig03():
    j = dict(w=512, seed=0, obj="nce")
    ex = np.load(HERE / "results" / (train.job_name(dict(mod="x", **j)) + ".npz"))["emb"]
    ey = np.load(HERE / "results" / (train.job_name(dict(mod="y", **j)) + ".npz"))["emb"]
    Sx, Sy = prh.feat_sim(ex), prh.feat_sim(ey)
    np.fill_diagonal(Sx, -np.inf); np.fill_diagonal(Sy, -np.inf)
    nx, ny = np.argsort(-Sx, 1)[:, :10], np.argsort(-Sy, 1)[:, :10]
    ov = np.array([len(set(a) & set(b)) for a, b in zip(nx, ny)])
    q = int(np.where(ov == 6)[0][0]) if (ov == 6).any() else int(np.argmin(abs(ov - 5)))
    shared = set(nx[q]) & set(ny[q])
    fig = plt.figure(figsize=(12, 3.6))
    qa = fig.add_axes([0.0, 0.3, 0.1, 0.4]); qa.imshow(img_of(X_EVAL[q]), interpolation="nearest"); qa.set_xticks([]); qa.set_yticks([])
    qa.set_title("the event", fontsize=9.5, color=TEXT)
    for row, (lst, label, col) in enumerate([(nx[q], "image network's\n10 nearest", BLUE), (ny[q], "caption network's\n10 nearest", ORANGE)]):
        yb = 0.53 - row * 0.45
        fig.text(0.115, yb + 0.17, label, fontsize=9, color=TEXT, va="center")
        for k, n in enumerate(lst):
            a = fig.add_axes([0.21 + k * 0.071, yb, 0.062, 0.36])
            a.imshow(img_of(X_EVAL[n]), interpolation="nearest"); a.set_xticks([]); a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(True)
                sp.set_color(AQUA if n in shared else "#dddddd"); sp.set_linewidth(3 if n in shared else 1)
    fig.text(0.935, 0.5, f"{len(shared)} of 10\nshared\n\nscore for\nthis event\n= {len(shared)/10:.1f}", fontsize=10, color=TEXT, va="center", ha="center")
    fig.text(0.5, -0.04, "Shared neighbours outlined in aqua. Caption neighbours are shown as their pictures so you can compare. "
             "Mutual k-NN alignment = this overlap averaged over all 1,000 events (k = 10). Chance ≈ 0.01.",
             fontsize=8.5, color=TEXT2, ha="center")
    save(fig, "fig03_mutual_nearest_neighbours.png")


# ---------------------------------------------------------------- fig04 ladder
def fig04():
    rungs = [("L0", "The gate", "Do untrained\nnetworks already\nagree?", GREY_BG, GREY),
             ("L1", "Capacity", "Bigger networks\n→ more\nagreement?", BLUE_BG, BLUE),
             ("L2", "Many tasks", "More random-label\ntasks → more\nagreement?", BLUE_BG, BLUE),
             ("L2g", "Grounded tasks", "More tasks about\nthe world → more?\n(exploratory)", AQUA_BG, AQUA),
             ("L3", "Simplicity", "Weight decay\n→ more?\n(exploratory)", BLUE_BG, BLUE),
             ("L4", "Information cap", "Captions say less\n→ agreement\ncapped?", ORANGE_BG, ORANGE)]
    fig = plt.figure(figsize=(10.5, 4.4))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_axis_off()
    for k, (tag, name, q, fc, ec) in enumerate(rungs):
        x = 0.015 + k * 0.162
        y = 0.08 + k * 0.1
        box(ax, x, y, 0.145, 0.34, f"{tag}\n{name}\n\n{q}", fc, ec, 9)
    ax.text(0.01, 0.95, "The ladder: each rung tests one reason the paper gives for convergence", fontsize=11.5, fontweight="bold", color=TEXT)
    save(fig, "fig04_the_ladder.png")


# ---------------------------------------------------------------- fig05 L0 gate
def fig05():
    # numbers from l0_gate.py output, recorded in PREREGISTRATION.md Amendment 1
    items = [("chance", 0.010), ("untrained, width 16", 0.010), ("untrained, width 64", 0.012),
             ("untrained, width 256", 0.013), ("untrained, width 1024", 0.014), ("raw pixels vs raw words", 0.041)]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ys = np.arange(len(items))[::-1]
    ax.barh(ys, [v for _, v in items], color=[GREY] + [BLUE] * 5, height=0.55)
    for y, (n, v) in zip(ys, items):
        ax.text(v + 0.002, y, f"{v:.3f}", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(ys); ax.set_yticklabels([n for n, _ in items], color=TEXT)
    ax.axvline(0.10, color=ORANGE, lw=2, ls=(0, (4, 3)))
    ax.text(0.102, 2.5, "gate:\nmust stay\nbelow 0.10", ha="left", va="center", fontsize=9, color=TEXT)
    ax.set_xlim(0, 0.125); ax.set_xlabel("image–caption alignment (mutual k-NN, k = 10)")
    ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
    ax.set_title("Before any training, nothing agrees: the toy is not rigged", loc="left", fontsize=11, color=TEXT)
    save(fig, "fig05_the_gate.png")


# ---------------------------------------------------------------- fig06 capacity
def fig06():
    L1 = R["cells"]["L1 capacity (contrastive)"]
    ws = [16, 64, 256, 512]
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    for key, col, lab in (("A", BLUE, "image ↔ caption"), ("AxP", ORANGE, "image ↔ true world kernel (PMI)")):
        m = [stats(L1[str(w)], key)[0] for w in ws]
        for w in ws:
            ax.scatter([w] * 5, stats(L1[str(w)], key)[2], s=14, color=col, alpha=0.35, lw=0)
        ax.plot(ws, m, color=col, lw=2, marker="o", ms=8, mec=SURF, mew=2)
        ax.text(580, m[-1] + (0.05 if key == "A" else -0.05), f"{lab}\n{m[-1]:.2f}", fontsize=9, color=TEXT, va="center")
    ax.axhline(0.01, color=GREY, lw=1, ls=":"); ax.text(17, 0.025, "chance 0.01", fontsize=8.5, color=TEXT2)
    ax.set_xscale("log"); ax.set_xticks(ws); ax.set_xticklabels(ws); ax.set_xlim(12, 2600); ax.set_ylim(0, 0.7)
    ax.set_xlabel("hidden width of each network"); ax.set_ylabel("mutual k-NN alignment (k = 10)")
    ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
    ax.set_title("L1: bigger networks agree more, with each other and with reality", loc="left", fontsize=11, color=TEXT)
    ax.text(12.5, -0.13, "Large dots: mean of 5 seeds. Small dots: individual seeds. The two networks never saw each other's data.", fontsize=8, color=TEXT2, transform=ax.transData)
    save(fig, "fig06_capacity.png")


# ---------------------------------------------------------------- fig06b control
def fig06b():
    XC = json.load(open(HERE / "results_l1x.json")); YC = json.load(open(HERE / "results_l1y.json"))
    m = lambda rows, k: float(np.mean([r[k] for r in rows]))
    groups = [("same world\n(L1)", YC["rows"], "A_real", "own_real", 0.928),
              ("relabelled world\n(equally learnable)", YC["rows"], "A_other", "own_other", YC["O"]),
              ("shuffled world\n(hard to learn)", XC["rows"], "A_other", "own_other", XC["O"])]
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    w = 0.34
    for g, (lab, rows, ka, ko, ov) in enumerate(groups):
        for off, k, col in ((-w / 2, ko, ORANGE), (w / 2, ka, BLUE)):
            v = m(rows, k)
            ax.bar(g + off, v, width=w - 0.04, color=col)
            ax.scatter([g + off] * len(rows), [r[k] for r in rows], s=10, color=TEXT2, zorder=3, lw=0)
            if k == ka and abs(v + 0.03 - ov) < 0.06:
                ax.text(g + off, v - 0.05, f"{v:.2f}", ha="center", fontsize=9.5, color=SURF, fontweight="bold")
            else:
                ax.text(g + off, v + 0.02, f"{v:.2f}", ha="center", fontsize=9.5, color=TEXT)
        ax.plot([g + w / 2 - 0.17, g + w / 2 + 0.17], [ov, ov], color=TEXT, lw=1.6, ls=(0, (3, 2)))
        ax.text(g + w / 2 + 0.19, ov, f"worlds\noverlap {ov:.2f}", fontsize=7.8, color=TEXT2, va="center")
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    ax.legend(handles=[Patch(color=ORANGE, label="caption network vs its OWN world's truth (did it learn?)"),
                       Patch(color=BLUE, label="image ↔ caption agreement"),
                       Line2D([], [], color=TEXT, lw=1.6, ls=(0, (3, 2)), label="how much the two worlds overlap (exact)")],
              loc="upper right", fontsize=8.3, frameon=False)
    ax.set_xticks(range(3)); ax.set_xticklabels([g[0] for g in groups], color=TEXT)
    ax.set_xlim(-0.5, 2.85); ax.set_ylim(0, 1.15); ax.set_ylabel("mutual k-NN alignment (k = 10)")
    ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
    ax.set_title("The control: same objective, same networks, different worlds (width 512)", loc="left", fontsize=11, color=TEXT)
    save(fig, "fig06b_control_other_worlds.png")


# ---------------------------------------------------------------- fig07 objectives
def fig07():
    Ts = [1, 4, 16, 64]
    series = [(R["cells"]["L2a multitask, same tasks"], BLUE, "-", "random labels, same tasks"),
              (R["cells"]["L2b multitask, disjoint tasks"], BLUE, (0, (4, 3)), "random labels, different tasks"),
              (RG["cells"]["same"], ORANGE, "-", "grounded tasks, same tasks"),
              (RG["cells"]["disjoint"], ORANGE, (0, (4, 3)), "grounded tasks, different tasks")]
    nce = stats(R["cells"]["L1 capacity (contrastive)"]["256"])[0]
    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    for cells, col, ls, lab in series:
        m = [stats(cells[str(T)])[0] for T in Ts]
        ax.plot(Ts, m, color=col, ls=ls, lw=2, marker="o", ms=7, mec=SURF, mew=1.5)
        if col == ORANGE:
            ax.text(75, m[-1] + (0.012 if ls == "-" else -0.012), f"{lab}: {m[-1]:.2f}", fontsize=8.6, color=TEXT, va="center")
    ax.text(75, 0.055, "random labels, same or different\ntasks: 0.02–0.03 (solid = same,\ndashed = different)", fontsize=8.6, color=TEXT, va="center")
    ax.axhline(nce, color=AQUA, lw=2)
    ax.text(1, nce + 0.02, f"co-occurrence (contrastive) objective, same width: {nce:.2f}", fontsize=8.8, color=TEXT)
    ax.set_xscale("log"); ax.set_xticks(Ts); ax.set_xticklabels(Ts); ax.set_xlim(0.8, 700)
    ax.set_ylim(0, 0.62); ax.set_xlabel("number of tasks each network is trained on")
    ax.set_ylabel("image ↔ caption alignment")
    ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
    ax.set_title("L2 and L2g: it is not how many tasks, it is what the tasks are about", loc="left", fontsize=11, color=TEXT)
    save(fig, "fig07_tasks.png")


# ---------------------------------------------------------------- fig08 information cap
def fig08():
    L4 = R["cells"]["L4 caption keeps m factors (AyP is vs the lossy-caption PMI kernel)"]
    C = R["C"]
    ms = [4, 3, 2, 1]
    a = [stats(L4[str(m)])[0] for m in ms]
    c = [C[str(m)] for m in ms]
    fig, ax = plt.subplots(figsize=(7.8, 4.3))
    xs = np.arange(4)
    ax.plot(xs, c, color=GREY, lw=2, ls=(0, (4, 3)), marker="s", ms=7)
    ax.plot(xs, a, color=BLUE, lw=2, marker="o", ms=8, mec=SURF, mew=2)
    for x, ai, ci in zip(xs, a, c):
        ax.text(x - 0.06, ai + 0.04, f"{ai:.2f}", fontsize=9, color=TEXT, ha="right" if x else "left")
        if x == 0:
            ax.text(x + 0.07, ci, f"{ci:.2f}", fontsize=9, color=TEXT2, va="center")
    ax.text(0.1, 0.86, "information ceiling (exact)", fontsize=9, color=TEXT2)
    ax.text(0.3, 0.49, "trained networks", fontsize=9, color=TEXT)
    ax.annotate("gap: the networks,\nnot the data, are the limit", xy=(0, 0.72), xytext=(0.45, 0.66), fontsize=8.6, color=TEXT2,
                arrowprops=dict(arrowstyle="-", color=GREY))
    ax.annotate("networks sit on the ceiling", xy=(2, 0.13), xytext=(1.9, 0.33), fontsize=8.6, color=TEXT2,
                arrowprops=dict(arrowstyle="-", color=GREY))
    ax.set_xticks(xs); ax.set_xticklabels(["4\n(all)", "3\n(no column)", "2\n(shape+colour)", "1\n(shape only)"])
    ax.set_xlabel("how many of the 4 facts the caption still mentions"); ax.set_ylabel("image ↔ caption alignment")
    ax.set_ylim(0, 1.0); ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
    ax.set_title("L4: when the caption says less, agreement hits a ceiling set by information", loc="left", fontsize=11, color=TEXT)
    save(fig, "fig08_information_cap.png")


# ---------------------------------------------------------------- table pngs
def table_png(name, title, header, rows, widths, note=None, status_col=None):
    n = len(rows)
    fig_w = 1.25 * sum(widths)
    fig_h = 0.46 * (n + 1) + 0.6 + (0.75 if note else 0)
    fig = plt.figure(figsize=(fig_w, fig_h))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off()
    rh = 0.46 / fig_h
    top = 1 - 0.6 / fig_h
    ax.text(0.01, 1 - 0.2 / fig_h, title, fontsize=11.5, fontweight="bold", color=TEXT, va="top")
    xs = np.cumsum([0] + widths)[:-1] / sum(widths)
    ws = np.array(widths) / sum(widths)
    y = top - rh
    ax.add_patch(Rectangle((0, y), 1, rh, color="#f2f2f2", lw=0))
    for jx, h in enumerate(header):
        ax.text(xs[jx] + 0.01, y + rh / 2, h, fontsize=9.3, fontweight="bold", color=TEXT, va="center")
    for i, row in enumerate(rows):
        y = top - rh * (i + 2)
        if status_col is not None:
            st = row[status_col]
            bg = AQUA_BG if st == "PASS" else GREY_BG if st == "INCONCL." else ORANGE_BG if st == "FAIL" else BLUE_BG
            ax.add_patch(Rectangle((xs[status_col], y + 0.1 * rh), ws[status_col] - 0.005, 0.8 * rh, color=bg, lw=0))
        ax.plot([0, 1], [y, y], color=GRID, lw=0.8)
        for jx, cell in enumerate(row):
            ax.text(xs[jx] + 0.01, y + rh / 2, cell, fontsize=8.8, color=TEXT, va="center",
                    fontweight="bold" if (status_col is not None and jx == status_col) else "normal")
    if note:
        ax.text(0.01, 0.15 / fig_h + 0.02, note, fontsize=8, color=TEXT2, va="bottom")
    save(fig, name)


def tables():
    rows = [["Toy world", "4,096 hidden states, known exactly", "Shape × colour × row × column, moving as a Markov chain"],
            ["Image (X)", "3×16×16 picture", "Coloured stamp + brightness jitter, pixel noise, ±1 px wobble"],
            ["Caption (Y)", "4 content words + 0–4 filler words", "3 synonyms per fact, random word order"],
            ["Networks", "2 hidden-layer MLPs, 32-d output", "Each trained alone on its own modality"],
            ["Objective", "InfoNCE (contrastive) on co-occurrence", "Positives = events 1–2 steps apart"],
            ["Metric", "mutual k-NN, k = 10, 1,000 events", "Same as the paper; chance ≈ 0.01"],
            ["Repeats", "5 seeds per cell", "2,000 steps, CPU only"]]
    L4c = R["cells"]["L4 caption keeps m factors (AyP is vs the lossy-caption PMI kernel)"]
    rows4 = []
    for m, lab in ((4, "4 (all facts)"), (3, "3 (no column)"), (2, "2 (shape, colour)"), (1, "1 (shape only)")):
        a4, c4 = stats(L4c[str(m)])[0], R["C"][str(m)]
        rows4.append([lab, f"{a4:.3f}", f"{c4:.3f}", f"{a4-c4:+.3f}", "networks" if abs(a4 - c4) > 0.10 else "information"])
    table_png("fig08b_table_information_cap.png", "L4: trained agreement vs the exact information ceiling",
              ["Facts in caption", "Networks reached", "Exact ceiling", "Gap", "What limits agreement"], rows4,
              [2.2, 1.7, 1.5, 1.0, 2.2], note="Mean of 5 seeds; seed standard deviation <= 0.005. Ceiling = mutual k-NN between the true PMI kernels of the full world and of the lossy caption.")
    table_png("fig09_table_setup.png", "The experiment at a glance", ["Part", "What", "Detail"], rows, [1.3, 3.2, 4.6])

    v = R["verdict"]; vg = RG["verdict"]

    def find(d, prefix):
        k = [k for k in d if k.startswith(prefix)][0]
        return "PASS" if d[k] else "FAIL"
    L1 = R["cells"]["L1 capacity (contrastive)"]; L4 = R["cells"]["L4 caption keeps m factors (AyP is vs the lossy-caption PMI kernel)"]
    a = lambda c, k="A": f"{stats(c, k)[0]:.2f}"
    YC = json.load(open(HERE / "results_l1y.json")); XC = json.load(open(HERE / "results_l1x.json"))
    ym = lambda k: np.mean([r[k] for r in YC["rows"]])
    findy = lambda pre: "PASS" if [ok for k, ok in YC["verdict"].items() if k.startswith(pre)][0] else "FAIL"
    rows = [["P1a/b", "Bigger networks agree more", f"{a(L1['16'])} → {a(L1['512'])} (width 16 → 512)", find(v, "P1b")],
            ["P1c", "…and agree more with reality (image)", f"{a(L1['16'],'AxP')} → {a(L1['512'],'AxP')}", find(v, "P1c AxP")],
            ["P1c", "…and with reality (caption)", f"{a(L1['16'],'AyP')} → {a(L1['256'],'AyP')} → {a(L1['512'],'AyP')} (flat at top)", find(v, "P1c AyP")],
            ["D1†", "Relabelled world is learned as well", f"{ym('own_other'):.2f} vs its own world (same world: {ym('own_real'):.2f})", findy("D1")],
            ["D2†", "…but agreement drops to what the worlds share", f"{ym('A_real'):.2f} → {ym('A_other'):.2f} (worlds overlap {YC['O']:.2f})", findy("D2")],
            ["D3†", "…to between 0.10 and 0.20 (my numeric guess)", f"{ym('A_other'):.2f}, above the band", findy("D3")],
            ["C1/2†", "Shuffled world (first control)", f"→ {np.mean([r['A_other'] for r in XC['rows']]):.2f}, but not learned ({np.mean([r['own_other'] for r in XC['rows']]):.2f})", "INCONCL."],
            ["P2a/b", "More random-label tasks → more agreement", f"{a(R['cells']['L2a multitask, same tasks']['1'])} → {a(R['cells']['L2a multitask, same tasks']['64'])} (1 → 64 tasks)", find(v, "P2b")],
            ["P2c", "…even with different tasks", f"{a(R['cells']['L2b multitask, disjoint tasks']['1'])} → {a(R['cells']['L2b multitask, disjoint tasks']['64'])}", find(v, "P2c")],
            ["E2a/b*", "More grounded tasks → more agreement", f"{a(RG['cells']['same']['1'])} → {a(RG['cells']['same']['64'])}", find(vg, "E2b")],
            ["E2c*", "…even with different grounded tasks", f"{a(RG['cells']['disjoint']['1'])} → {a(RG['cells']['disjoint']['64'])}", find(vg, "E2c")],
            ["P3*", "Weight decay → more agreement", f"{a(R['cells']['L3 weight decay (exploratory)']['0'])} → {a(R['cells']['L3 weight decay (exploratory)']['0.01'])} (none → strong)", find(v, "P3")],
            ["P4a", "Less informative captions → less agreement", f"{a(L4['4'])} → {a(L4['3'])} → {a(L4['2'])} → {a(L4['1'])}", find(v, "P4a")],
            ["P4b", "Agreement sits on the information ceiling", "yes for 3, 2, 1 facts; no for 4 (0.54 vs 0.93)", find(v, "P4b")]]
    table_png("fig10_scorecard.png", "The scorecard: every prediction, written down before the run",
              ["ID", "Prediction", "What happened", "Verdict"], rows, [0.8, 3.6, 4.1, 0.9],
              note="* exploratory (L2g was designed after seeing L2; P3 was flagged exploratory in advance). † controls added after the main study (Amendments 5–6),\neach pre-registered before it ran. Overall verdict on the original predictions, by the pre-registered rule: MIXED.",
              status_col=3)


if __name__ == "__main__":
    for f in (fig01, fig02, fig03, fig04, fig05, fig06, fig06b, fig07, fig08, tables):
        f()
