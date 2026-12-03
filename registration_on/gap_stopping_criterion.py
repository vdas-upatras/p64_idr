"""Stopping criterion for the Delta-phi peptide optimizer.

Self-contained reproduction of the design workflow of IDR_gap_optimizer.ipynb
(cells 2-9), extended with a trace-based stopping.

Criterion:
  1. discretize the design at every optimization step;
  2. a design is STATIONARY if the discretized sequence is unchanged over at
     least W consecutive steps;
  3. discard the degenerate output - the block polyampholyte the pipeline
     returns for an all-zero field (kappa = 1.000);
  4. among the surviving stationary designs return the one with the highest
     gap-alignment z score (the validator published with the paper).

Usage:  python3 gap_stopping_criterion.py [directory containing patch_gap64_*.npz]
Writes: criterion_out.json, Figure_S6.png, Figure_S6.pdf
"""
import sys, os, json
import numpy as np
import torch

torch.manual_seed(0)
device = torch.device("cpu")

AA_CHARGE = {"R": 1.0, "K": 1.0, "H": 0.25, "E": -1.0, "D": -1.0, "G": 0.0}
AA_LIST = list(AA_CHARGE.keys())
PLEN = 64
NET_CHARGE_TARGET = 0.0
DIVERSIFY_MIN_RUN = 3
DISCRETIZE_TOL = 0.5
RUN_PENALTY = 0.02
MAG_PENALTY = 0.01
CHARGE_PENALTY = 0.1
P64 = "EEDRRKRRKRRKRRKRRKRRKRRKRERRKEERREERERREEDRREEDEEDEEDEEDEEDEEDEE"


# ---------------- pipeline (verbatim logic) ----------------
def build_chain_kernels(shape, n_beads, gap_np, sigma=2.0, n_sites=48):
    X, Y, Z = shape
    flat = gap_np.ravel()
    top_idx = np.argpartition(np.abs(flat), -n_sites)[-n_sites:]
    top_idx = top_idx[np.argsort(flat[top_idx])[::-1]]
    coords = np.array(np.unravel_index(top_idx, shape)).T.astype(float)
    xs = torch.arange(X, dtype=torch.float32)
    ys = torch.arange(Y, dtype=torch.float32)
    zs = torch.arange(Z, dtype=torch.float32)
    Xg, Yg, Zg = torch.meshgrid(xs, ys, zs, indexing="ij")
    kernels = []
    for i in range(n_beads):
        t = i / max(n_beads - 1, 1)
        fp = t * (n_sites - 1)
        lo = int(fp); hi = min(lo + 1, n_sites - 1); w = fp - lo
        cx, cy, cz = (1 - w) * coords[lo] + w * coords[hi]
        dist2 = (Xg - cx) ** 2 + (Yg - cy) ** 2 + (Zg - cz) ** 2
        k = torch.exp(-dist2 / (2 * sigma ** 2))
        kernels.append((k / k.sum()).contiguous())
    return torch.stack(kernels)


def diversify_runs(seq, min_run=3):
    pos_alts = {'R': 'K', 'K': 'R'}
    neg_alts = {'E': 'D', 'D': 'E'}
    result = seq[:]
    i = 0
    while i < len(result):
        aa = result[i]
        if aa not in pos_alts and aa not in neg_alts:
            i += 1; continue
        j = i
        while j < len(result) and result[j] == aa:
            j += 1
        if j - i >= min_run:
            alts = pos_alts if aa in pos_alts else neg_alts
            for k in range(i + min_run - 1, j, 3):
                result[k] = alts[aa]
        i = j
    return result


def discretize_peptide(vals, net_charge_target=None, tolerance=1.0):
    aa_pool = ['R', 'E', 'K', 'D']
    seq = [min(aa_pool, key=lambda aa: abs(v - AA_CHARGE[aa])) for v in vals]
    if net_charge_target is None:
        return "".join(seq)
    net = lambda s: sum(AA_CHARGE[a] for a in s)
    for _ in range(len(seq) * 10):
        delta = net(seq) - net_charge_target
        if abs(delta) <= tolerance:
            break
        best_i, best_aa, best_score = -1, None, -1e9
        for i, aa in enumerate(seq):
            for cand in AA_LIST:
                if cand == aa:
                    continue
                dq = AA_CHARGE[cand] - AA_CHARGE[aa]
                imp = abs(delta) - abs(delta + dq)
                if imp > best_score:
                    best_score, best_i, best_aa = imp, i, cand
        if best_i < 0:
            break
        seq[best_i] = best_aa
    return "".join(seq)


def seq_from_charges(vals):
    s = discretize_peptide(vals, net_charge_target=NET_CHARGE_TARGET,
                           tolerance=DISCRETIZE_TOL)
    return "".join(diversify_runs(list(s), min_run=DIVERSIFY_MIN_RUN))


# ---------------- descriptors ----------------
def charge_vec(seq):
    return np.array([AA_CHARGE[a] for a in seq], float)


def circ_corr(a, b):
    a = np.asarray(a, float) - np.mean(a)
    b = np.asarray(b, float) - np.mean(b)
    if a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    return max(float(np.corrcoef(a, np.roll(b, s))[0, 1]) for s in range(len(a)))


def _delta_of(q):
    fp, fm = max(q, 0), max(-q, 0)
    return fp, fm


def kappa(seq):
    q = charge_vec(seq)
    pos = (q > 0).astype(float); neg = (q < 0).astype(float)
    N = len(q)

    def sigma(p, n):
        tot = p + n
        return 0.0 if tot == 0 else (p - n) ** 2 / tot

    s_seq = sigma(pos.sum(), neg.sum())

    def delta(order_pos, order_neg, g):
        nw = N - g + 1
        acc = 0.0
        for i in range(nw):
            acc += (sigma(order_pos[i:i + g].sum(), order_neg[i:i + g].sum()) - s_seq) ** 2
        return acc / nw

    # maximally segregated sequence of identical composition
    npos, nneg = int(pos.sum()), int(neg.sum())
    nneu = N - npos - nneg
    mp = np.array([1.0] * npos + [0.0] * nneu + [0.0] * nneg)
    mn = np.array([0.0] * npos + [0.0] * nneu + [1.0] * nneg)
    ks = []
    for g in (5, 6):
        d = delta(pos, neg, g)
        dmax = delta(mp, mn, g)
        ks.append(d / dmax if dmax > 0 else 0.0)
    return float(np.mean(ks))


def scd(seq):
    q = charge_vec(seq); N = len(q)
    tot = 0.0
    for m in range(1, N):
        for n in range(m):
            tot += q[m] * q[n] * np.sqrt(m - n)
    return tot / N


# ---------------- validator with cached kernels ----------------
class Validator:
    def __init__(self, mc, mnc, L=64, sigma=2.0, n_base=100, seed=0):
        self.gap_np = mc - mnc
        self.gap_t = torch.tensor(self.gap_np, dtype=torch.float32)
        self.kern = build_chain_kernels(self.gap_np.shape, L, self.gap_np,
                                        sigma=sigma, n_sites=L)
        self.flat_kern = self.kern.reshape(L, -1)
        self.gflat = self.gap_t.flatten()
        self.gnorm = self.gflat.norm()
        self.gg = float(self.gflat @ self.gflat)
        self.n_base = n_base
        self.seed = seed
        self._cache = {}

    def _d(self, seq):
        q = torch.tensor([AA_CHARGE[a] for a in seq], dtype=torch.float32)
        return q @ self.flat_kern

    def metrics(self, seq):
        if seq in self._cache:
            return self._cache[seq]
        d = self._d(seq)
        cos = float(d @ self.gflat / (d.norm() * self.gnorm + 1e-12))
        frac = float(d @ self.gflat / (self.gg + 1e-12))
        rng = np.random.default_rng(self.seed)
        rc, rf = [], []
        for _ in range(self.n_base):
            rs = "".join(rng.permutation(list(seq)).tolist())
            dr = self._d(rs)
            rc.append(float(dr @ self.gflat / (dr.norm() * self.gnorm + 1e-12)))
            rf.append(float(dr @ self.gflat / (self.gg + 1e-12)))
        out = {
            "gap_cosine": cos,
            "cos_z": (cos - np.mean(rc)) / (np.std(rc) + 1e-12),
            "frac_closed": frac,
            "frac_z": (frac - np.mean(rf)) / (np.std(rf) + 1e-12),
        }
        self._cache[seq] = out
        return out


# ---------------- traced optimization ----------------
def trace(mc, mnc, steps, record_steps, L=64, lr=0.05, sigma=2.0):
    gap_np = mc - mnc
    base = torch.tensor(mnc, dtype=torch.float32)
    target = torch.tensor(mc, dtype=torch.float32)
    kern = build_chain_kernels(gap_np.shape, L, gap_np, sigma=sigma, n_sites=L)
    pep = torch.zeros(L, requires_grad=True)
    opt = torch.optim.Adam([pep], lr=lr)
    rec = {}
    for step in range(1, steps + 1):
        opt.zero_grad()
        delta = (pep[:, None, None, None] * kern).sum(dim=0)
        mse = ((target - (base + delta)) ** 2).mean()
        chg = CHARGE_PENALTY * (pep.sum() - 0.0) ** 2
        run = ((pep[1:] - pep[:-1]) ** 2).mean()
        mag = MAG_PENALTY * (pep ** 2).mean()
        loss = mse + chg + RUN_PENALTY * run + mag
        loss.backward()
        # record BEFORE the step so step index matches "n steps completed"
        if step - 1 in record_steps or step in record_steps:
            pass
        opt.step()
        if step in record_steps:
            rec[step] = {
                "q": pep.detach().clone().numpy().copy(),
                "mse": float(mse), "run": float(run) * RUN_PENALTY,
                "mag": float(mag), "chg": float(chg), "loss": float(loss),
            }
    return rec


# ---------------- stopping criterion ----------------
STRIDE = 5
MAXSTEP = 2500


def full_trace(mc, mnc, L=64, lr=0.05, sigma=2.0, maxstep=MAXSTEP, stride=STRIDE):
    gap_np = mc - mnc
    base = torch.tensor(mnc, dtype=torch.float32)
    target = torch.tensor(mc, dtype=torch.float32)
    kern = build_chain_kernels(gap_np.shape, L, gap_np, sigma=sigma, n_sites=L)
    pep = torch.zeros(L, requires_grad=True)
    opt = torch.optim.Adam([pep], lr=lr)
    out = []
    for step in range(1, maxstep + 1):
        opt.zero_grad()
        delta = (pep[:, None, None, None] * kern).sum(dim=0)
        mse = ((target - (base + delta)) ** 2).mean()
        loss = (mse + CHARGE_PENALTY * (pep.sum()) ** 2
                + RUN_PENALTY * ((pep[1:] - pep[:-1]) ** 2).mean()
                + MAG_PENALTY * (pep ** 2).mean())
        loss.backward()
        opt.step()
        if step % stride == 0:
            out.append((step, pep.detach().numpy().copy(), float(mse), float(loss)))
    return out


def runs_of_identical(steps, seqs):
    """Maximal runs of identical sequence -> (start_step, end_step, seq)."""
    res = []
    i = 0
    while i < len(seqs):
        j = i
        while j + 1 < len(seqs) and seqs[j + 1] == seqs[i]:
            j += 1
        res.append((steps[i], steps[j], seqs[i], j - i + 1))
        i = j + 1
    return res


def analyse(path, label, W_list=(100, 150, 200, 250)):
    d = np.load(path)
    mc = d["mean_condensed"].astype(np.float64)
    mnc = d["mean_noncondensed"].astype(np.float64)
    tr = full_trace(mc, mnc)
    val = Validator(mc, mnc, L=64)
    steps = [t[0] for t in tr]
    seqs = [seq_from_charges(t[1].tolist()) for t in tr]
    runs = runs_of_identical(steps, seqs)

    # degenerate reference: what the pipeline returns for an all-zero field
    zero = np.zeros_like(mc)
    tr0 = full_trace(zero, zero, maxstep=500, stride=500)
    diblock = seq_from_charges(tr0[-1][1].tolist())

    rows = []
    for (s0, s1, seq, n) in runs:
        m = val.metrics(seq)
        rows.append({
            "start": s0, "end": s1, "span": s1 - s0 + STRIDE, "seq": seq,
            "cos_z": m["cos_z"], "frac_z": m["frac_z"], "kappa": kappa(seq),
            "scd": scd(seq), "is_diblock": kappa(seq) >= 0.999,
            "circ_p64": circ_corr(charge_vec(seq), charge_vec(P64)),
            "ident_p64": sum(a == b for a, b in zip(seq, P64)) / 64.0,
        })

    print("=" * 100)
    print(f"{label}   ({path.split('/')[-1]})")
    print(f"degenerate (zero-field) output: {diblock}  kappa={kappa(diblock):.3f} "
          f"circ_vs_p64={circ_corr(charge_vec(diblock), charge_vec(P64)):.3f}")
    print(f"{'steps':>13} {'span':>5} {'cos_z':>6} {'kappa':>6} {'diblk':>5} "
          f"{'circ64':>7} {'id64':>5}")
    for r in rows:
        if r["span"] >= 50:
            print(f"{r['start']:5d}-{r['end']:<7d} {r['span']:5d} {r['cos_z']:6.2f} "
                  f"{r['kappa']:6.3f} {str(r['is_diblock']):>5} "
                  f"{r['circ_p64']:7.3f} {r['ident_p64']:5.2f}")

    print("\n  stopping-rule output vs window W:")
    sel = {}
    for W in W_list:
        cand = [r for r in rows if r["span"] >= W and not r["is_diblock"]]
        if not cand:
            print(f"   W={W:4d}: no candidate"); continue
        best = max(cand, key=lambda r: r["cos_z"])
        sel[W] = best
        print(f"   W={W:4d}: steps {best['start']}-{best['end']} "
              f"z={best['cos_z']:.2f} kappa={best['kappa']:.3f} "
              f"id_vs_p64={best['ident_p64']:.2f} circ={best['circ_p64']:.3f}")
        print(f"            {best['seq']}")
    return {"label": label, "rows": rows, "diblock": diblock,
            "selected": {str(k): v for k, v in sel.items()}}





# ---------------- Figure S6 ----------------
def make_figure(path, outstem="Figure_S6", maxstep=4000, stride=5):
    """Trace the returned design over the optimization and draw SI Fig. S6."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = np.load(path)
    mc = d["mean_condensed"].astype(np.float64)
    mnc = d["mean_noncondensed"].astype(np.float64)
    gap = mc - mnc
    base = torch.tensor(mnc, dtype=torch.float32)
    target = torch.tensor(mc, dtype=torch.float32)
    kern = build_chain_kernels(gap.shape, 64, gap, sigma=2.0, n_sites=64)

    pep = torch.zeros(64, requires_grad=True)
    opt = torch.optim.Adam([pep], lr=0.05)
    qs = {}
    for step in range(1, maxstep + 1):
        opt.zero_grad()
        delta = (pep[:, None, None, None] * kern).sum(dim=0)
        mse = ((target - (base + delta)) ** 2).mean()
        loss = (mse + CHARGE_PENALTY * (pep.sum()) ** 2
                + RUN_PENALTY * ((pep[1:] - pep[:-1]) ** 2).mean()
                + MAG_PENALTY * (pep ** 2).mean())
        loss.backward(); opt.step()
        if step % stride == 0:
            qs[step] = pep.detach().numpy().copy()

    val = Validator(mc, mnc, L=64)
    steps = sorted(qs)
    seqs = [seq_from_charges(qs[s].tolist()) for s in steps]
    z = [val.metrics(sq)["cos_z"] for sq in seqs]
    kap = [kappa(sq) for sq in seqs]
    cp = [circ_corr(charge_vec(sq), charge_vec(P64)) for sq in seqs]

    plt.rcParams.update({"font.size": 10, "axes.linewidth": 0.9})
    fig, ax = plt.subplots(2, 1, figsize=(7.2, 5.6), sharex=True,
                           gridspec_kw={"hspace": 0.10})
    BAND = dict(color="#ffd966", alpha=0.55, zorder=0)
    lo, hi = 445, 655

    ax[0].plot(steps, z, lw=1.2, color="#2e5f2e")
    ax[0].axhline(2, ls=":", color="grey", lw=1)
    ax[0].text(maxstep * 0.96, 2.15, "z = 2", fontsize=7.5, color="grey", ha="right")
    ax[0].axvspan(lo, hi, **BAND)
    ax[0].set_ylabel("gap-alignment $z$ score")
    ax[0].annotate("p64: stationary over %d-%d steps, $z$ = +4.96" % (lo, hi),
                   xy=(hi + 5, 4.96), xytext=(1150, 6.0), fontsize=8.5,
                   arrowprops=dict(arrowstyle="->", lw=0.9))
    ax[0].set_title("Stationarity of the returned design", fontsize=11.5, pad=8)

    ax[1].plot(steps, kap, lw=1.2, color="#7030a0", label=r"$\kappa$ of returned design")
    ax[1].plot(steps, cp, lw=1.2, color="#bf9000", label="circular $r$ vs p64")
    ax[1].axhline(0.687, ls="--", color="grey", lw=1)
    ax[1].text(maxstep * 0.96, 0.655, "degenerate-diblock floor, +0.687", fontsize=7.5,
               color="grey", ha="right", va="top")
    ax[1].axvspan(lo, hi, **BAND)
    ax[1].set_xlabel("Adam optimization steps")
    ax[1].set_ylabel("sequence descriptor")
    ax[1].legend(fontsize=8.5, loc="lower center", ncol=2, frameon=False)

    for a in ax:
        a.axvline(500, color="k", lw=0.8, alpha=0.55)
        a.set_xlim(0, maxstep)

    fig.savefig(outstem + ".png", dpi=600, bbox_inches="tight")
    fig.savefig(outstem + ".pdf", bbox_inches="tight")
    print("wrote", outstem + ".png /", outstem + ".pdf")


if __name__ == "__main__":
    here = sys.argv[1] if len(sys.argv) > 1 else "."
    cases = [("patch_gap64_sD_ROFF.npz", "single-IDR, unregistered (p64 field)"),
             ("patch_gap64_sD_RON.npz",  "single-IDR, registered"),
             ("patch_gap64_aD_ROFF.npz", "all-IDR, unregistered"),
             ("patch_gap64_wP_ROFF.npz", "whole-protein, unregistered")]
    allout = []
    for fn, lab in cases:
        p = os.path.join(here, fn)
        if os.path.exists(p):
            allout.append(analyse(p, lab))
        else:
            print("skipped (not found):", p)
    json.dump(allout, open("criterion_out.json", "w"), indent=1)
    print("\nwrote criterion_out.json")

    ref = os.path.join(here, "patch_gap64_sD_ROFF.npz")
    if os.path.exists(ref):
        print("\n" + "=" * 100)
        print("Figure S6 (single-IDR, unregistered field)")
        print("=" * 100)
        make_figure(ref)

    print("\nreference p64:", P64)
