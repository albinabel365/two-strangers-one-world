"""Toy world, renderers, encoders, metrics for the Platonic Representation
Hypothesis mechanism study. See PREREGISTRATION.md for the spec."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_S = N_C = N_R = N_Q = 8
N_STATES = N_S * N_C * N_R * N_Q          # 4096
WORLD_SEED = 1234
EVAL_SEED = 999
P_SHAPE_CHANGE = 0.05
P_COLOUR_CHANGE = 0.2
W = 2                                      # co-occurrence window (lags 1..W)
IMG = 16
MASK = 5
JITTER = 1
BRIGHT = (0.8, 1.2)
PIX_NOISE = 0.05
SEQ_LEN = 8
N_SYN = 3
N_FILLER = 20
MAX_FILLER = 4
EMB_DIM = 32

# vocab: 0 = pad, then shape/colour/row/col synonyms, then filler
V_SHAPE = 1
V_COLOUR = V_SHAPE + N_S * N_SYN
V_ROW = V_COLOUR + N_C * N_SYN
V_COL = V_ROW + N_R * N_SYN
V_FILL = V_COL + N_Q * N_SYN
VOCAB = V_FILL + N_FILLER


class World:
    def __init__(self, seed=WORLD_SEED):
        g = np.random.default_rng(seed)
        self.masks = (g.random((N_S, MASK, MASK)) < 0.5).astype(np.float32)
        for m in self.masks:                       # never empty
            m[MASK // 2, MASK // 2] = 1.0
        self.palette = g.random((N_C, 3)).astype(np.float32)
        pref = np.stack([g.choice(N_C, 2, replace=False) for _ in range(N_S)])
        pcs = np.full((N_S, N_C), 0.2 / (N_C - 2))
        for s in range(N_S):
            pcs[s, pref[s]] = 0.4
        self.p_c_given_s = pcs                      # (8, 8)
        self.partitions = (g.random((128, N_STATES)) < 0.5).astype(np.float32)
        self._t_masks = torch.tensor(self.masks)
        self._t_pal = torch.tensor(self.palette)
        self._t_pcs = torch.tensor(pcs, dtype=torch.float32)
        self._build_exact()
        self._build_grounded_tasks()
        # Amendment 5: fixed relabelling of states for the shuffled-world control
        self.perm = np.random.default_rng(4321).permutation(N_STATES)
        self.perm_inv = np.argsort(self.perm)
        self._t_perm = torch.tensor(self.perm)
        # Amendment 6: per-fact relabelling (equally learnable different world)
        g6 = np.random.default_rng(4322)
        sig = [g6.permutation(8) for _ in range(4)]
        f = self.factors(np.arange(N_STATES))
        self.relab = self.index(*(sig[k][f[k]] for k in range(4)))
        self.relab_inv = np.argsort(self.relab)
        self._t_relab = torch.tensor(self.relab)

    def _build_grounded_tasks(self, n=128, seed=WORLD_SEED + 1):
        """Amendment 3: structured properties g_j(z), target = E[g_j(z_{t+1}) | z_t]."""
        g = np.random.default_rng(seed)
        s, c, r, q = self.factors(np.arange(N_STATES))

        def prop():
            kind = g.integers(5)
            if kind == 0:
                return np.isin(s, g.choice(8, 4, replace=False)), "shape in set"
            if kind == 1:
                return np.isin(c, g.choice(8, 4, replace=False)), "colour in set"
            if kind == 2:
                return r >= g.integers(2, 7), "row >= t"
            if kind == 3:
                return q >= g.integers(2, 7), "col >= t"
            a = g.normal(size=2)
            return a[0] * (r - 3.5) + a[1] * (q - 3.5) + g.normal() > 0, "half-plane"

        G, self.gtask_desc = [], []
        for _ in range(n):
            if g.random() < 1 / 6:
                (p1, d1), (p2, d2) = prop(), prop()
                G.append(p1 & p2); self.gtask_desc.append(f"{d1} AND {d2}")
            else:
                p, d = prop(); G.append(p); self.gtask_desc.append(d)
        G = np.stack(G).astype(np.float64)                     # (n, 4096)
        P1 = np.kron(self.P_sc, self.P_pos)                     # one-step transition
        self.gtargets = (G @ P1.T).astype(np.float32)           # E[g(z_{t+1}) | z_t]

    # ---------- exact statistics ----------
    def _build_exact(self):
        # position chain: lazy walk, stay 0.5, else one of 4 dirs; off-grid -> stay
        P_pos = np.zeros((64, 64))
        for r in range(8):
            for q in range(8):
                i = r * 8 + q
                P_pos[i, i] += 0.5
                for dr, dq in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    rr, qq = r + dr, q + dq
                    j = rr * 8 + qq if (0 <= rr < 8 and 0 <= qq < 8) else i
                    P_pos[i, j] += 0.125
        # (shape, colour) chain
        P_sc = np.zeros((64, 64))
        pcs = self.p_c_given_s
        for s in range(8):
            for c in range(8):
                i = s * 8 + c
                for s2 in range(8):
                    for c2 in range(8):
                        j = s2 * 8 + c2
                        p = P_SHAPE_CHANGE / 8 * pcs[s2, c2]
                        if s2 == s:
                            p += (1 - P_SHAPE_CHANGE) * (
                                (1 - P_COLOUR_CHANGE) * (c2 == c) + P_COLOUR_CHANGE * pcs[s, c2])
                        P_sc[i, j] = p
        pi_sc = (pcs / 8).reshape(-1)
        pi_pos = np.full(64, 1 / 64)
        # state index = sc*64 + pos  (sc = s*8+c, pos = r*8+q)
        self.pi = np.kron(pi_sc, pi_pos)
        # chains are independent, so P^l = kron(P_sc^l, P_pos^l)
        Pl = np.zeros((N_STATES, N_STATES))
        for l in range(1, W + 1):
            Pl += np.kron(np.linalg.matrix_power(P_sc, l), np.linalg.matrix_power(P_pos, l))
        Pl /= W
        self.P_coor = self.pi[:, None] * Pl       # symmetric (reversible chain)
        self.P_sc, self.P_pos = P_sc, P_pos

    @staticmethod
    def factors(idx):
        idx = np.asarray(idx)
        sc, pos = idx // 64, idx % 64
        return sc // 8, sc % 8, pos // 8, pos % 8

    @staticmethod
    def index(s, c, r, q):
        return (s * 8 + c) * 64 + r * 8 + q

    def pmi_kernel(self, states, keep=(0, 1, 2, 3)):
        """Exact K_PMI among `states`, for the variable that keeps only the
        listed factors (0=s,1=c,2=r,3=q). Zero co-occurrence -> -1e9."""
        f = np.stack(self.factors(np.arange(N_STATES)), 1)
        key = np.zeros(N_STATES, dtype=np.int64)
        for k in keep:
            key = key * 8 + f[:, k]
        uniq, grp = np.unique(key, return_inverse=True)
        G = len(uniq)
        M = np.zeros((N_STATES, G))
        M[np.arange(N_STATES), grp] = 1
        Pc = M.T @ self.P_coor @ M
        pg = M.T @ self.pi
        with np.errstate(divide="ignore"):
            pmi = np.log(Pc / (pg[:, None] * pg[None, :]))
        pmi[~np.isfinite(pmi)] = -1e9
        gs = grp[np.asarray(states)]
        return pmi[np.ix_(gs, gs)]

    # ---------- sampling ----------
    def sample_stationary(self, n, gen):
        idx = torch.multinomial(torch.tensor(self.pi, dtype=torch.float32), n, replacement=True, generator=gen)
        return idx

    def step(self, idx, gen):
        sc, pos = idx // 64, idx % 64
        s, c, r, q = sc // 8, sc % 8, pos // 8, pos % 8
        n = idx.shape[0]
        u = torch.rand(n, generator=gen)
        d = torch.randint(0, 4, (n,), generator=gen)
        move = u >= 0.5
        dr = torch.where(d == 0, 1, torch.where(d == 1, -1, 0))
        dq = torch.where(d == 2, 1, torch.where(d == 3, -1, 0))
        rr, qq = r + dr * move, q + dq * move
        ok = (rr >= 0) & (rr < 8) & (qq >= 0) & (qq < 8)
        r, q = torch.where(ok, rr, r), torch.where(ok, qq, q)
        sh = torch.rand(n, generator=gen) < P_SHAPE_CHANGE
        s = torch.where(sh, torch.randint(0, 8, (n,), generator=gen), s)
        cc = sh | (torch.rand(n, generator=gen) < P_COLOUR_CHANGE)
        newc = torch.multinomial(self._t_pcs[s], 1, generator=gen).squeeze(1)
        c = torch.where(cc, newc, c)
        return (s * 8 + c) * 64 + r * 8 + q

    def positive_pairs(self, n, gen):
        a = self.sample_stationary(n, gen)
        b = self.step(a, gen)
        two = torch.rand(n, generator=gen) < 0.5      # lag 1 or 2, equally
        b = torch.where(two, self.step(b, gen), b)
        return a, b

    # ---------- renderers ----------
    def render_x(self, idx, gen):
        sc, pos = idx // 64, idx % 64
        s, c, r, q = sc // 8, sc % 8, pos // 8, pos % 8
        n = idx.shape[0]
        span = IMG - MASK
        oy = torch.round(r.float() * span / 7).long() + torch.randint(-JITTER, JITTER + 1, (n,), generator=gen)
        ox = torch.round(q.float() * span / 7).long() + torch.randint(-JITTER, JITTER + 1, (n,), generator=gen)
        oy, ox = oy.clamp(0, span), ox.clamp(0, span)
        ar = torch.arange(IMG)
        ii = ar[None, :, None] - oy[:, None, None]
        jj = ar[None, None, :] - ox[:, None, None]
        valid = (ii >= 0) & (ii < MASK) & (jj >= 0) & (jj < MASK)
        m = self._t_masks[s[:, None, None], ii.clamp(0, MASK - 1), jj.clamp(0, MASK - 1)] * valid
        bright = BRIGHT[0] + (BRIGHT[1] - BRIGHT[0]) * torch.rand(n, generator=gen)
        img = m[:, None] * self._t_pal[c][:, :, None, None] * bright[:, None, None, None]
        img = img + PIX_NOISE * torch.randn(img.shape, generator=gen)
        return img.reshape(n, -1)

    def render_y(self, idx, gen, keep=(0, 1, 2, 3)):
        sc, pos = idx // 64, idx % 64
        fac = [sc // 8, sc % 8, pos // 8, pos % 8]
        base = [V_SHAPE, V_COLOUR, V_ROW, V_COL]
        n = idx.shape[0]
        toks = torch.zeros(n, SEQ_LEN, dtype=torch.long)
        for k in range(4):
            syn = torch.randint(0, N_SYN, (n,), generator=gen)
            content = base[k] + fac[k] * N_SYN + syn
            filler = V_FILL + torch.randint(0, N_FILLER, (n,), generator=gen)
            toks[:, k] = content if k in keep else filler
        nf = torch.randint(0, MAX_FILLER + 1, (n,), generator=gen)
        extra = V_FILL + torch.randint(0, N_FILLER, (n, MAX_FILLER), generator=gen)
        extra[torch.arange(MAX_FILLER)[None, :] >= nf[:, None]] = 0
        toks[:, 4:] = extra
        # shuffle the non-pad tokens: random keys, pads sorted to the end
        keys = torch.rand(n, SEQ_LEN, generator=gen) + (toks == 0).float() * 2
        order = keys.argsort(1)
        return toks.gather(1, order)


# ---------- encoders ----------
class XEnc(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3 * IMG * IMG, w), nn.ReLU(), nn.Linear(w, w), nn.ReLU(), nn.Linear(w, EMB_DIM))

    def forward(self, x):
        return self.net(x)


class YEnc(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, w, padding_idx=0)
        self.net = nn.Sequential(nn.Linear(w, w), nn.ReLU(), nn.Linear(w, w), nn.ReLU(), nn.Linear(w, EMB_DIM))

    def forward(self, t):
        e = self.emb(t)
        mask = (t != 0).float()[..., None]
        return self.net((e * mask).sum(1) / mask.sum(1).clamp(min=1))


# ---------- metrics ----------
def knn_sets(S, k, rng):
    S = S + rng.random(S.shape) * 1e-9          # random tie-break
    np.fill_diagonal(S, -np.inf)
    return np.argpartition(-S, k, axis=1)[:, :k]


def mnn(SA, SB, k=10, seed=0):
    """Mutual k-NN alignment (paper App. A, Eq. 11) given two similarity matrices."""
    rng = np.random.default_rng(seed)
    A, B = knn_sets(SA.copy(), k, rng), knn_sets(SB.copy(), k, rng)
    return float(np.mean([len(set(a) & set(b)) / k for a, b in zip(A, B)]))


def feat_sim(f):
    f = np.asarray(f, dtype=np.float64)
    f = f / np.linalg.norm(f, axis=1, keepdims=True).clip(1e-12)
    return f @ f.T


def linear_cka(X, Y):
    X = X - X.mean(0)
    Y = Y - Y.mean(0)
    hsic = np.linalg.norm(X.T @ Y) ** 2
    return float(hsic / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)))


def eval_set(world):
    g = np.random.default_rng(EVAL_SEED)
    states = g.choice(N_STATES, 1000, replace=False, p=world.pi)
    gen = torch.Generator().manual_seed(EVAL_SEED)
    idx = torch.tensor(states)
    x = world.render_x(idx, gen)
    ys = {}
    for m, keep in KEEP.items():
        gy = torch.Generator().manual_seed(EVAL_SEED + m)
        ys[m] = world.render_y(idx, gy, keep)
    return states, x, ys


# caption keeps m factors; drop order: column, row, colour
KEEP = {4: (0, 1, 2, 3), 3: (0, 1, 2), 2: (0, 1), 1: (0,)}
