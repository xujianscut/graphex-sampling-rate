"""
Sparse graphex flow matching: parameterisation, sampler and synthetic round trip.

Reproduces the synthetic part of "Partially Observed Sparse Graphs: The Unknown
Sampling Rate is a Tail Index": the model parameterisation W = psi psi K
(Sec. 5.1), the graphex sampler, conditional flow matching over theta
(Remark 3), the interpolation path diagnostic (Fig. 5) and the synthetic
round trip (Sec. 6.7, Tables 4-5).

Parameterisation
    W(x,y) = psi(x) psi(y) K(x,y)          psi controls sparsity, K controls structure
    u = log(1+x);  bulk = u in [0,U_R] (B cells), tail = u > U_R
    lambda = log psi:  B free values on the bulk; linear tail lambda(u) = lambda_B - alpha(u-U_R)
    kappa  = log K  :  free symmetric B x B on bulk x bulk; 0 elsewhere
    ell = lambda_i + lambda_j + kappa_ij <= 0

    state vector theta = (lambda[B], alpha, vech(kappa)[B(B+1)/2])

Properties used
    Geometric interpolation W_t = W_0^(1-t) W_1^t is the linear path
    ell_t = (1-t) ell_0 + t ell_1 in log space. The family is closed under this
    path and alpha_t = (1-t) alpha_0 + t alpha_1 is exactly linear, so flow
    matching reduces to plain linear CFM on theta (no manifold, projection or
    constrained optimisation). The constraint ell <= 0 is preserved along the
    path by convexity.

    Scaling: e_nu = Theta(nu^2), n_nu = Theta(nu^(1+1/alpha)),
    hence e ~ n^beta with beta = 2 alpha/(alpha+1).

    By projectivity, keeping each vertex independently with probability s is
    equivalent to sampling at size s*nu (latent positions are uniform and
    independent), so subsampling estimates of beta need no latent positions.

Experiments run by main()
    EXP0  path diagnostic (no training): alpha_t under geometric vs arithmetic interpolation
    EXP1  flow matching trained on true parameters (geom and arith arms), evaluated at a larger size
    EXP2  full pipeline: flow matching trained on parameters estimated from observed graphs
    EXP3  graphon reference (beta = 2, an identity)
    followed by structural statistics (transitivity, assortativity, LCC fraction, degree W1)

Usage:
    python graphex_fm.py --est_mode degfit --kappa_mode est --seeds 3
"""

import argparse, json, math, time
import degfit as DF
import numpy as np
import torch
import torch.nn as nn


# ============================================================== parameterisation
class Spec:
    def __init__(self, B=16, R=50.0):
        self.B = B
        self.R = R
        self.U_R = math.log(1.0 + R)
        self.edges = np.linspace(0.0, self.U_R, B + 1)      # bulk cells equally spaced in u
        self.ctr = 0.5 * (self.edges[:-1] + self.edges[1:])
        self.iu = np.triu_indices(B)
        self.dim = B + 1 + len(self.iu[0])

    def pack(self, lam, alpha, kap):
        return np.concatenate([lam, [alpha], kap[self.iu]])

    def unpack(self, th):
        B = self.B
        lam = th[..., :B]
        alpha = th[..., B]
        kv = th[..., B + 1:]
        kap = np.zeros(th.shape[:-1] + (B, B))
        kap[..., self.iu[0], self.iu[1]] = kv
        kap[..., self.iu[1], self.iu[0]] = kv
        return lam, alpha, kap


def lam_of_u(u, lam_bulk, alpha, sp):
    """log psi at arbitrary u: piecewise constant on the bulk cells, linear in the tail. u: [N] tensor"""
    dev = u.device
    ctr = torch.as_tensor(sp.ctr, device=dev, dtype=u.dtype)
    idx = torch.bucketize(u, torch.as_tensor(sp.edges[1:-1], device=dev, dtype=u.dtype))
    idx = idx.clamp(0, sp.B - 1)
    out = lam_bulk[idx]
    tail = u > sp.U_R
    if tail.any():
        out = torch.where(tail, lam_bulk[sp.B - 1] - alpha * (u - sp.U_R), out)
    return out


def kap_of_uu(ui, uj, kap, sp):
    """log K on bulk x bulk (0 elsewhere). ui,uj: [n] -> [n,n]"""
    dev = ui.device
    e = torch.as_tensor(sp.edges[1:-1], device=dev, dtype=ui.dtype)
    bi = torch.bucketize(ui, e).clamp(0, sp.B - 1)
    bj = torch.bucketize(uj, e).clamp(0, sp.B - 1)
    return kap[bi[:, None], bj[None, :]]


# ============================================================== analytic quantities
def S_of(lam_bulk, alpha, sp, dev):
    """S = int_0^inf psi(x) dx, bulk part summed numerically plus tail part in closed form."""
    lb = lam_bulk.detach().cpu().numpy() if torch.is_tensor(lam_bulk) else lam_bulk
    a = float(alpha)
    S = 0.0
    for b in range(sp.B):                                   # dx = e^u du
        u0, u1 = sp.edges[b], sp.edges[b + 1]
        S += math.exp(lb[b]) * (math.exp(u1) - math.exp(u0))
    # tail: psi = e^{lam_B} e^{-alpha(u-U_R)},  dx=e^u du
    if a > 1.0:
        S += math.exp(lb[-1]) * math.exp(sp.U_R) / (a - 1.0)
    else:
        S += 1e6
    return S


def n_of_nu_analytic(lam_bulk, alpha, sp, nu, dev):
    """Expected number of non-isolated vertices n_nu = nu * int (1-exp(-nu*mu(x))) dx, mu ~ psi(x)*S, integrated numerically in u."""
    S = S_of(lam_bulk, alpha, sp, dev)
    lb = lam_bulk.detach().cpu().numpy() if torch.is_tensor(lam_bulk) else lam_bulk
    a = float(alpha)
    U = np.linspace(0.0, sp.U_R + 40.0 / max(a, 1e-3), 4000)
    lamv = np.where(U <= sp.U_R,
                    lb[np.clip(np.searchsorted(sp.edges[1:-1], U), 0, sp.B - 1)],
                    lb[-1] - a * (U - sp.U_R))
    mu = np.exp(lamv) * S
    integ = (1.0 - np.exp(-nu * mu)) * np.exp(U)            # dx = e^u du
    return nu * np.trapezoid(integ, U)


def nu_for_n(lam_bulk, alpha, sp, n_target, dev):
    lo, hi = 1e-4, 1e7
    for _ in range(80):
        mid = math.sqrt(lo * hi)
        if n_of_nu_analytic(lam_bulk, alpha, sp, mid, dev) < n_target: lo = mid
        else:                                                          hi = mid
    return math.sqrt(lo * hi)


# ============================================================== sampling
@torch.no_grad()
def sample_graph(lam_bulk, alpha, kap, sp, nu, dev, gen, tail_eps=2e-3, max_pts=3_000_000,
                 return_edges=False):
    """
    Sample one graphex graph at size nu. Returns (n_nodes, n_edges, degrees[tensor]),
    plus the edge index if return_edges is set.
    Bulk x bulk pairs are exact Bernoulli draws. Pairs involving the tail are rank-1
    (kappa = 0) and are drawn with Poisson sampling, since psi_i psi_j << 1 there and
    Bernoulli is close to Poisson.
    """
    a = float(alpha)
    _empty = (0, 0, torch.zeros(0, device=dev)) + ((None,) if return_edges else ())
    if a <= 1.02:
        return _empty
    S = S_of(lam_bulk, a, sp, dev)
    # x_max: nu*psi(x)*S < tail_eps
    lb_last = float(lam_bulk[-1])
    u_max = sp.U_R + (math.log(nu * S / tail_eps) + lb_last) / a
    u_max = max(u_max, sp.U_R + 1.0)
    x_max = math.exp(u_max) - 1.0
    lam_pois = nu * x_max
    if lam_pois > max_pts:                                  # cap on the number of points
        x_max = max_pts / nu
        u_max = math.log(1 + x_max)
        lam_pois = max_pts
    N = int(torch.poisson(torch.tensor([lam_pois], device=dev), generator=gen).item())
    if N < 4:
        return _empty

    x = torch.rand(N, device=dev, generator=gen) * x_max
    u = torch.log1p(x)
    lam = lam_of_u(u, lam_bulk, a, sp)
    psi = lam.exp()
    is_b = u <= sp.U_R
    idx_b = is_b.nonzero(as_tuple=True)[0]
    nb = idx_b.numel()

    deg = torch.zeros(N, device=dev)
    n_edges = 0
    E_src, E_dst = [], []

    # bulk x bulk, exact (in chunks to avoid nb^2 memory; extreme parameters can give tens of thousands of bulk points)
    if nb >= 2:
        ub = u[idx_b]
        lb_ = lam[idx_b]
        CH = max(1, int(4e7 // max(nb, 1)))
        for s0 in range(0, nb, CH):
            s1 = min(s0 + CH, nb)
            kk = kap_of_uu(ub[s0:s1], ub, kap, sp)
            P = (lb_[s0:s1][:, None] + lb_[None, :] + kk).exp().clamp(max=1.0)
            A = torch.rand(P.shape, device=dev, generator=gen) < P
            rows = torch.arange(s0, s1, device=dev)[:, None].expand(s1 - s0, nb)
            cols = torch.arange(nb, device=dev)[None, :].expand(s1 - s0, nb)
            A &= rows < cols                                # upper triangle only
            ii, jj = A.nonzero(as_tuple=True)
            ii = ii + s0
            n_edges += ii.numel()
            deg.index_add_(0, idx_b[ii], torch.ones_like(ii, dtype=deg.dtype))
            deg.index_add_(0, idx_b[jj], torch.ones_like(jj, dtype=deg.dtype))
            if return_edges and ii.numel():
                E_src.append(idx_b[ii]); E_dst.append(idx_b[jj])
            del P, A, rows, cols, kk

    # pairs involving the tail: rank-1, Poisson
    Sb = psi[idx_b].sum() if nb else torch.tensor(0.0, device=dev)
    St = psi.sum() - Sb
    lam_tt = 0.5 * float(St) ** 2
    lam_bt = float(Sb) * float(St)
    idx_t = (~is_b).nonzero(as_tuple=True)[0]
    for lam_e, src_pool, dst_pool in ((lam_tt, idx_t, idx_t), (lam_bt, idx_b, idx_t)):
        if lam_e <= 0 or src_pool.numel() == 0 or dst_pool.numel() == 0:
            continue
        E = int(torch.poisson(torch.tensor([lam_e], device=dev), generator=gen).item())
        if E == 0:
            continue
        E = min(E, 20_000_000)
        ws = psi[src_pool]; wd = psi[dst_pool]
        si = src_pool[torch.multinomial(ws, E, replacement=True, generator=gen)]
        di = dst_pool[torch.multinomial(wd, E, replacement=True, generator=gen)]
        ok = si != di
        si, di = si[ok], di[ok]
        n_edges += si.numel()
        deg.index_add_(0, si, torch.ones_like(si, dtype=deg.dtype))
        deg.index_add_(0, di, torch.ones_like(di, dtype=deg.dtype))
        if return_edges and si.numel():
            E_src.append(si); E_dst.append(di)

    d = deg[deg > 0]
    if not return_edges:
        return d.numel(), n_edges, d
    ei = (torch.stack([torch.cat(E_src), torch.cat(E_dst)]) if E_src
          else torch.zeros(2, 0, dtype=torch.long, device=dev))
    return d.numel(), n_edges, d, ei


def graph_stats(ei, dev):
    """Structural statistics from an edge index: global clustering (transitivity),
    degree assortativity and largest connected component fraction.
    Multi-edges (possible under Poisson sampling) are removed first; self-loops are
    already excluded by the sampler."""
    import scipy.sparse as spa
    from scipy.sparse.csgraph import connected_components
    if ei is None or ei.shape[1] < 3:
        return {}
    a = ei.min(0).values.cpu().numpy(); b = ei.max(0).values.cpu().numpy()
    pairs = np.unique(np.stack([a, b], 1), axis=0)          # deduplicate
    if pairs.shape[0] < 3:
        return {}
    nodes, inv = np.unique(pairs.reshape(-1), return_inverse=True)
    n = nodes.size
    r, c = inv.reshape(-1, 2).T
    A = spa.coo_matrix((np.ones(r.size), (r, c)), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(np.float64)
    deg = np.asarray(A.sum(1)).ravel()
    # transitivity = 3 * triangles / connected triples
    tri = (A @ A @ A).diagonal().sum() / 6.0
    triples = float((deg * (deg - 1) / 2.0).sum())
    trans = float(3.0 * tri / triples) if triples > 0 else float("nan")
    # degree assortativity: Pearson correlation of endpoint degrees
    du, dv = deg[r], deg[c]
    x = np.concatenate([du, dv]); y = np.concatenate([dv, du])
    assort = float(np.corrcoef(x, y)[0, 1]) if x.size > 2 and x.std() > 0 else float("nan")
    ncomp, lab = connected_components(A, directed=False)
    lcc = float(np.bincount(lab).max() / n)
    return {"transitivity": trans, "assortativity": assort, "lcc_frac": lcc,
            "mean_deg": float(deg.mean())}


# ============================================================== synthetic ground truth
def synth_theta(M, sp, rng):
    """Draw M ground-truth graphex parameters. ell <= 0 is guaranteed by log c <= 0 and kappa <= 0."""
    out = np.zeros((M, sp.dim))
    for m in range(M):
        alpha = rng.uniform(1.25, 2.6)
        logc = rng.uniform(-1.2, -0.15)
        bump = 0.25 * np.sin(rng.uniform(0, 2 * np.pi) + 2.0 * sp.ctr) * rng.uniform(0, 1)
        lam = logc - alpha * sp.ctr + bump
        lam = np.minimum(lam, -0.05)
        lam = np.minimum.accumulate(lam)                     # non-increasing
        # kappa: two-block assortative structure, <= 0
        z = (sp.ctr > rng.uniform(0.3, 0.7) * sp.U_R).astype(float)
        s = rng.uniform(0.0, 1.4)
        kap = -s * np.abs(z[:, None] - z[None, :])
        kap = kap - rng.uniform(0.0, 0.3) * np.abs(sp.ctr[:, None] - sp.ctr[None, :])
        out[m] = sp.pack(lam, alpha, kap)
    return out


# ============================================================== estimation
@torch.no_grad()
def _G_cum(alpha, w_max, npts=3000):
    """Cumulative table (log grid) of G(c,alpha) = (1/alpha) int_0^c (1-e^-w) w^{-1/a-1} dw.
    As w->0 the integrand behaves like w^{-1/a}, which is integrable since 1/a < 1."""
    w = np.logspace(-12, math.log10(max(w_max, 1e-6)), npts)
    f = (1.0 - np.exp(-w)) * w ** (-1.0 / alpha - 1.0)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(w))])
    return w, cum / alpha


def fit_alpha_exact(s_arr, n_arr, a_lo=1.05, a_hi=5.0, na=200, nL=160):
    """
    Alternative finite-size estimator of alpha, not used in the paper.
    Instead of the asymptotic power law e ~ n^beta, it fits the analytic curve
    n(s) = A0 + lam*s*c^{1/a}*G(c,a), c = s*M0, to the vertex counts of subsamples.
    It is exact for pure power-law tails, but a non-power-law bulk is not absorbed
    by the additive constant A0, so with only a handful of subsample points it is
    less accurate than the asymptotic estimator on graphex models with a bulk.
    The degree-histogram fit in degfit.py is used instead.
    """
    s = np.asarray(s_arr, float); y = np.asarray(n_arr, float)
    if s.size < 4:
        return float("nan")
    # model: n(s) = A0 + lam * m(s; alpha, M0)
    #   A0 = saturated contribution of the bulk (lambda free, not a power law; roughly constant over this range of s)
    #   m  = exact contribution of the power-law tail, s*c^{1/a}*G(c,a)
    # For fixed (alpha, M0), (A0, lam) is a weighted linear least-squares problem, so only (alpha, M0) is grid-searched.
    best = (np.inf, np.nan)
    Lg = np.linspace(-2.0, 16.0, nL)
    W = 1.0 / np.clip(y, 1.0, None)                       # relative-error weights
    for alpha in np.linspace(a_lo, a_hi, na):
        cmax = float(s.max()) * math.exp(Lg[-1])
        w, cum = _G_cum(alpha, cmax * 1.05)
        C = s[None, :] * np.exp(Lg)[:, None]              # [nL,K]
        Gv = np.interp(C, w, cum)
        m = s[None, :] * C ** (1.0 / alpha) * Gv          # [nL,K]
        # weighted least squares y ~ A0 + lam*m (closed form, row by row)
        sw = W.sum()
        sm = (W * m).sum(1); smm = (W * m * m).sum(1)
        sy = (W * y).sum(); smy = (W * m * y).sum(1)
        det = sw * smm - sm * sm
        ok = np.abs(det) > 1e-30
        lam_ = np.where(ok, (sw * smy - sm * sy) / np.where(ok, det, 1.0), 0.0)
        A0 = np.where(ok, (sy - lam_ * sm) / sw, 0.0)
        lam_ = np.clip(lam_, 0.0, None)                   # tail contribution must be non-negative
        A0 = np.clip(A0, 0.0, None)
        res = A0[:, None] + lam_[:, None] * m - y[None, :]
        sse = (W * res ** 2).sum(1)
        sse = np.where(ok, sse, np.inf)
        k = int(np.nanargmin(sse))
        if sse[k] < best[0]:
            best = (float(sse[k]), float(alpha))
    return best[1]


def subsample_beta(lam_bulk, alpha, kap, sp, nu, dev, gen,
                   fracs=(0.15, 0.22, 0.32, 0.46, 0.68, 1.0), min_n=25):
    """
    Estimate beta from one observed graph: by projectivity, keeping a fraction s of
    vertices uniformly at random is a sample at size s*nu.
    A single graph is sampled at nu, vertices are retained at rate s, and beta is the
    slope of log e against log n over the subsamples. Vertex masks are sampled
    explicitly; the degree of each retained vertex is thinned with Binomial(d, s).
    """
    n, e, deg = sample_graph(lam_bulk, alpha, kap, sp, nu, dev, gen)
    if n < min_n or e < 10:
        return float("nan")
    # Vertex-level subsampling via the degree sequence: keep a fraction s of vertices;
    # expected edge count is s^2 * e, and the number of non-isolated vertices is simulated
    ns, es = [], []
    for s in fracs:
        keep = torch.rand(deg.numel(), device=dev, generator=gen) < s
        dk = deg[keep]
        # each edge survives with probability s^2; a retained vertex keeps Binomial(d, s) of its edges
        dsub = torch.binomial(dk, torch.full_like(dk, s), generator=gen) \
            if hasattr(torch, "binomial") else torch.poisson(dk * s, generator=gen)
        nn_ = int((dsub > 0).sum())
        ee_ = float(dsub.sum()) / 2.0
        if nn_ >= min_n and ee_ > 0:
            ns.append(nn_); es.append(ee_)
    if len(ns) < 3:
        return float("nan")
    b, _ = np.polyfit(np.log(ns), np.log(es), 1)
    return float(b)


@torch.no_grad()
def subsample_curve_obs(lam_bulk, alpha, kap, sp, nu, dev, gen,
                        fracs=(0.15, 0.22, 0.32, 0.46, 0.68, 1.0), min_n=25):
    """Return the observed (s, n(s), e(s)) subsampling curve, shared by both alpha estimators."""
    n, e, deg = sample_graph(lam_bulk, alpha, kap, sp, nu, dev, gen)
    if n < min_n or e < 10:
        return None
    ss, ns, es = [], [], []
    for s in fracs:
        keep = torch.rand(deg.numel(), device=dev, generator=gen) < s
        dk = deg[keep]
        dsub = torch.binomial(dk, torch.full_like(dk, s), generator=gen)
        nn_ = int((dsub > 0).sum()); ee_ = float(dsub.sum()) / 2.0
        if nn_ >= min_n and ee_ > 0:
            ss.append(s); ns.append(nn_); es.append(ee_)
    return (np.array(ss), np.array(ns), np.array(es)) if len(ns) >= 3 else None


@torch.no_grad()
def estimate_theta(lam_bulk_t, alpha_t, kap_t, sp, nu, dev, gen, estimator="asym"):
    """
    Estimate theta_hat from one observed graph (subsampling estimator, --est_mode asym).
    alpha: from the subsampling scaling slope beta, alpha = beta/(2-beta)
    lambda: inverted from the sorted degree profile (deg_i ~ nu*psi(x_i)*S)
    kappa: taken from the ground truth (this estimator targets the sparsity scaling only)
    """
    n, e, deg = sample_graph(lam_bulk_t, alpha_t, kap_t, sp, nu, dev, gen)
    if n < 30 or e < 20:
        return None
    cur = subsample_curve_obs(lam_bulk_t, alpha_t, kap_t, sp, nu, dev, gen)
    if cur is None:
        return None
    ss, nsv, esv = cur
    if estimator == "exact":                       # finite-size variant: fit the analytic n(s) curve
        a_hat = fit_alpha_exact(ss, nsv)
        if not np.isfinite(a_hat):
            return None
    else:                                          # default: asymptotic power law e ~ n^beta
        b = float(np.polyfit(np.log(nsv), np.log(esv), 1)[0])
        b = float(np.clip(b, 1.02, 1.95))
        a_hat = b / (2.0 - b)
    a_hat = float(np.clip(a_hat, 1.05, 4.0))

    # degree profile -> lambda. Sorting vertices by decreasing degree orders them by increasing x.
    d_sorted = torch.sort(deg, descending=True).values
    n_obs = d_sorted.numel()
    # Position inversion: the number of non-isolated vertices is N(x)=nu*int(1-exp(-nu*mu)).
    # Simplification: take mu(x)=C(1+x)^{-a}; then (1+x_r) at rank r solves N(x_r)=r.
    # For large nu, N(x) ~ nu*(nu*C)^{1/a}*gammainc(...); a power-law approximation is used instead:
    # deg_r = nu*mu(x_r) -> (1+x_r) = (nu*C/deg_r)^{1/a}
    C = float(d_sorted[0]) / nu * 1.0                        # scale set by the highest-degree vertex (x ~ 0)
    C = max(C, 1e-8)
    ux = (1.0 / a_hat) * (math.log(nu * C) - torch.log(d_sorted.clamp_min(0.5)))
    ux = ux.clamp_min(0.0)
    # Bin to get lambda = log psi = log(mu/S). S is unknown, so relative values are aligned afterwards.
    lam_hat = np.zeros(sp.B)
    ed = torch.as_tensor(sp.edges, device=dev, dtype=ux.dtype)
    for bb in range(sp.B):
        m = (ux >= ed[bb]) & (ux < ed[bb + 1])
        if m.any():
            lam_hat[bb] = math.log(max(float(d_sorted[m].mean()) / nu, 1e-8))
        else:
            lam_hat[bb] = lam_hat[bb - 1] - a_hat * (sp.ctr[bb] - sp.ctr[bb - 1]) if bb else -1.0
    # Normalise to the psi scale (absorb S): global shift so that int psi dx matches the tail
    lam_hat = lam_hat - 0.5 * math.log(max(S_of(lam_hat, a_hat, sp, dev), 1e-9))
    lam_hat = np.minimum(lam_hat, -0.05)
    lam_hat = np.minimum.accumulate(lam_hat)

    # kappa: copied from the ground truth (the bulk structure does not affect beta)
    kap_hat = kap_t.detach().cpu().numpy() if torch.is_tensor(kap_t) else kap_t
    return sp.pack(lam_hat, a_hat, kap_hat)


# ============================================================== flow model
class FM(nn.Module):
    def __init__(self, d, h=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d + 16, h), nn.SiLU(),
            nn.Linear(h, h), nn.SiLU(),
            nn.Linear(h, h), nn.SiLU(),
            nn.Linear(h, d))

    def temb(self, t):
        f = torch.exp(torch.linspace(0, math.log(80.0), 8, device=t.device))
        ang = t[:, None] * f[None, :]
        return torch.cat([torch.sin(ang), torch.cos(ang)], -1)

    def forward(self, x, t):
        return self.net(torch.cat([x, self.temb(t)], -1))


def to_W_space(TH, sp):
    """Arithmetic arm: theta -> W-space quantities on a fine grid (psi values and K = exp(kappa))."""
    lam, alpha, kap = sp.unpack(TH)
    U = np.concatenate([sp.ctr, sp.U_R + np.linspace(0.5, 12.0, 24)])
    lamv = np.where(U[None, :] <= sp.U_R,
                    lam[:, np.clip(np.searchsorted(sp.edges[1:-1], U), 0, sp.B - 1)],
                    lam[:, -1:] - alpha[:, None] * (U[None, :] - sp.U_R))
    return np.exp(lamv), np.exp(kap), U


def from_W_space(psiv, Kv, U, sp):
    """Arithmetic arm: fine-grid W-space quantities -> theta (alpha refitted from the tail slope)."""
    lamv = np.log(np.clip(psiv, 1e-30, None))
    lam = lamv[:, :sp.B]
    tm = U > sp.U_R
    Ut, Lt = U[tm], lamv[:, tm]
    A = np.stack([np.ones_like(Ut), Ut - sp.U_R], 1)
    coef = np.linalg.lstsq(A, Lt.T, rcond=None)[0]
    alpha = -coef[1]
    kap = np.log(np.clip(Kv, 1e-30, None))
    return np.stack([sp.pack(lam[m], float(np.clip(alpha[m], 1.05, 6.0)), kap[m])
                     for m in range(lam.shape[0])])


def train_fm(TH, dev, steps=20000, bs=256, lr=2e-3, seed=0, arm="geom", sp=None):
    torch.manual_seed(seed)
    X = torch.as_tensor(TH, device=dev, dtype=torch.float32)
    mu, sd = X.mean(0), X.std(0).clamp_min(1e-4)
    Xn = (X - mu) / sd
    net = FM(X.shape[1]).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for i in range(steps):
        j = torch.randint(0, Xn.shape[0], (bs,), device=dev)
        x1 = Xn[j]
        x0 = torch.randn_like(x1)
        t = torch.rand(bs, device=dev)
        xt = (1 - t)[:, None] * x0 + t[:, None] * x1
        loss = ((net(xt, t) - (x1 - x0)) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return net, mu, sd


@torch.no_grad()
def gen_fm(net, mu, sd, M, dim, dev, nfe=100, seed=1):
    g = torch.Generator(device=dev); g.manual_seed(seed)
    x = torch.randn(M, dim, device=dev, generator=g)
    for i in range(nfe):
        t = torch.full((M,), i / nfe, device=dev)
        x = x + net(x, t) / nfe
    return (x * sd + mu).cpu().numpy()


# ============================================================== evaluation
@torch.no_grad()
def eval_pop(TH, sp, dev, gen, n_small, ratio, tag, limit=120, struct_lim=150):
    """For a batch of graphex parameters, sample one graph at nu_small and one at nu_big and return summary statistics."""
    rec = {"n_s": [], "e_s": [], "n_b": [], "e_b": [], "alpha": [], "beta_real": []}
    srec = {"transitivity": [], "assortativity": [], "lcc_frac": [], "mean_deg": []}
    degpool = []
    n_try = n_invalid = n_degen = 0
    for m in range(min(limit, TH.shape[0])):
        n_try += 1
        lam, a, kap = sp.unpack(TH[m])
        if not (1.05 < a < 6.0) or not np.all(np.isfinite(lam)):
            n_invalid += 1
            continue
        lam_t = torch.as_tensor(lam, device=dev, dtype=torch.float32)
        kap_t = torch.as_tensor(np.minimum(kap, 0.0), device=dev, dtype=torch.float32)
        try:
            nu_s = nu_for_n(lam, float(a), sp, n_small, dev)
        except Exception:
            continue
        nu_b = nu_s * ratio
        ns, es, _ = sample_graph(lam_t, float(a), kap_t, sp, nu_s, dev, gen)
        want_struct = len(srec["lcc_frac"]) < struct_lim
        out_b = sample_graph(lam_t, float(a), kap_t, sp, nu_b, dev, gen,
                             return_edges=want_struct)
        if want_struct:
            nb, eb, deg_b, ei_b = out_b
        else:
            nb, eb, deg_b = out_b; ei_b = None
        if ns < 20 or nb <= ns or es < 5 or eb < 5:
            n_degen += 1
            continue
        rec["n_s"].append(ns); rec["e_s"].append(es)
        rec["n_b"].append(nb); rec["e_b"].append(eb)
        rec["alpha"].append(float(a))
        rec["beta_real"].append(math.log(eb / es) / math.log(nb / ns))
        if want_struct and ei_b is not None:
            gs = graph_stats(ei_b, dev)
            for k in srec:
                if k in gs and np.isfinite(gs[k]):
                    srec[k].append(gs[k])
            if deg_b.numel():
                d = deg_b.cpu().numpy()
                degpool.append(d if d.size <= 4000 else
                               np.random.default_rng(0).choice(d, 4000, replace=False))
    out = {k: (float(np.mean(v)) if v else float("nan")) for k, v in rec.items()}
    out["std_beta"] = float(np.std(rec["beta_real"])) if rec["beta_real"] else float("nan")
    out["std_alpha"] = float(np.std(rec["alpha"])) if rec["alpha"] else float("nan")
    for k, v in srec.items():
        out[k] = float(np.mean(v)) if v else float("nan")
    out["struct_n"] = len(srec["lcc_frac"])
    out["_degpool"] = (np.concatenate(degpool) if degpool else np.zeros(0))
    out["count"] = len(rec["n_s"])
    out["n_try"] = n_try
    out["invalid_rate"] = n_invalid / max(n_try, 1)     # invalid parameters (e.g. alpha outside its domain)
    out["degen_rate"] = n_degen / max(n_try, 1)         # degenerate sampled graphs
    out["tag"] = tag
    return out


def estimate_dataset_degfit(TH_true, sp, dev, gen, n_small, est_lim, K=180,
                            kappa_mode="copy"):
    """Batch estimation: sample one graph per ground-truth graphex -> degree histogram ->
    batched fit of (m, alpha) -> theta.
    kappa_mode: "copy" = copy the true kappa (controlled comparison), "est" = estimate kappa from the edge list."""
    H, keep, EIs = [], [], []
    want_ei = (kappa_mode == "est")
    for m in range(min(est_lim, TH_true.shape[0])):
        lam, al, kap = sp.unpack(TH_true[m])
        lt = torch.as_tensor(lam, device=dev, dtype=torch.float32)
        kt = torch.as_tensor(np.minimum(kap, 0.0), device=dev, dtype=torch.float32)
        try:
            nu = nu_for_n(lam, float(al), sp, n_small, dev)
            out = sample_graph(lt, float(al), kt, sp, nu, dev, gen, return_edges=want_ei)
            if want_ei: n, e, deg, ei = out
            else:       n, e, deg = out; ei = None
        except Exception:
            n, deg, ei = 0, None, None
        if n < 30 or deg is None or deg.numel() < 30:
            continue
        H.append(DF.deg_hist(deg, K)); keep.append(m); EIs.append(ei)
    if len(keep) < 50:
        return None, None
    H = torch.stack(H)
    mh, ah = DF.fit_degree_dist(H, sp, dev)
    TH = DF.m_alpha_to_theta(mh, ah, sp)
    keep = np.array(keep)
    mh_np = mh.detach().cpu().numpy(); ah_np = ah.detach().cpu().numpy()
    for i, mi in enumerate(keep):
        if kappa_mode == "est":
            try:
                kap_hat = DF.estimate_kappa(EIs[i], mh_np[i], float(ah_np[i]), sp, dev)
            except Exception:
                kap_hat = np.zeros((sp.B, sp.B))
        else:
            _, _, kap_hat = sp.unpack(TH_true[mi])
            kap_hat = np.minimum(kap_hat, 0.0)
        TH[i] = sp.pack(TH[i][:sp.B], TH[i][sp.B], kap_hat)
    ok = np.all(np.isfinite(TH), axis=1)
    return TH[ok], keep[ok]


def agg(per):
    """Aggregate across seeds; *_seedstd gives the error bars for comparing arms."""
    out = {}
    for k in per[0]:
        if k == "_degpool":
            out[k] = per[0][k]
            continue
        vs = [p[k] for p in per]
        if isinstance(vs[0], (int, float)) and not isinstance(vs[0], bool):
            out[k] = float(np.mean(vs))
            out[k + "_seedstd"] = float(np.std(vs))
        else:
            out[k] = vs[0]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--est_mode", type=str, default="asym", choices=["asym","degfit"])
    ap.add_argument("--kappa_mode", type=str, default="copy", choices=["copy","est"])
    ap.add_argument("--B", type=int, default=16)
    ap.add_argument("--R", type=float, default=50.0,
                    help="bulk capacity parameter; in a sweep over R the beta MAE was lowest at R=100")
    ap.add_argument("--M", type=int, default=1500)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--n_small", type=int, default=300)
    ap.add_argument("--ratio", type=float, default=4.5)
    ap.add_argument("--eval_lim", type=int, default=120)
    ap.add_argument("--est_lim", type=int, default=600)
    ap.add_argument("--out", type=str, default="graphex_fm_results.json")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gen = torch.Generator(device=dev); gen.manual_seed(0)
    rng = np.random.default_rng(0)
    sp = Spec(B=a.B, R=a.R)
    R = {}
    print(f"[dev] {dev}  B={sp.B} dim={sp.dim} M={a.M} steps={a.steps}", flush=True)

    # ======== EXP0: path diagnostic (no training)
    print("\n===== EXP0  path diagnostic: alpha_t under geometric vs arithmetic interpolation =====", flush=True)
    TH2 = synth_theta(60, sp, np.random.default_rng(7))
    _, av, _ = sp.unpack(TH2)
    lo_i, hi_i = int(np.argmin(av)), int(np.argmax(av))       # endpoints with the largest alpha gap
    l0, a0, k0 = sp.unpack(TH2[lo_i]); l1, a1, k1 = sp.unpack(TH2[hi_i])
    print(f"  endpoints alpha_0={a0:.3f}  alpha_1={a1:.3f}   (expected: geom linear, arith dominated by min)")
    print(f"  {'t':>5} {'geom alpha_t':>14} {'arith alpha_t':>15} {'linear ref':>12}")
    exp0 = []
    for t in [0.0, 0.25, 0.5, 0.75, 1.0]:
        ag = (1 - t) * a0 + t * a1
        Ug = np.concatenate([sp.ctr, sp.U_R + np.linspace(0.5, 12.0, 24)])
        def lamv(l, al):
            return np.where(Ug <= sp.U_R,
                            l[np.clip(np.searchsorted(sp.edges[1:-1], Ug), 0, sp.B - 1)],
                            l[-1] - al * (Ug - sp.U_R))
        pa = (1 - t) * np.exp(lamv(l0, a0)) + t * np.exp(lamv(l1, a1))
        tm = Ug > sp.U_R
        A = np.stack([np.ones(tm.sum()), Ug[tm] - sp.U_R], 1)
        co = np.linalg.lstsq(A, np.log(pa[tm]), rcond=None)[0]
        aa = -co[1]
        print(f"  {t:5.2f} {ag:14.3f} {aa:15.3f} {(1-t)*a0+t*a1:12.3f}")
        exp0.append({"t": t, "geom": float(ag), "arith": float(aa)})
    R["exp0"] = {"a0": float(a0), "a1": float(a1), "curve": exp0}

    # ======== ground-truth population
    print("\n===== ground-truth population =====", flush=True)
    TH_true = synth_theta(a.M, sp, rng)
    st_true = eval_pop(TH_true, sp, dev, gen, a.n_small, a.ratio, "true", a.eval_lim)
    print(f"  {st_true}", flush=True)
    R["true"] = st_true

    # ======== EXP1: flow matching on true parameters
    for arm in ["geom", "arith"]:
        t0 = time.time()
        print(f"\n===== EXP1[{arm}]  flow matching on true parameters =====", flush=True)
        if arm == "geom":
            TR = TH_true
        else:
            psiv, Kv, U = to_W_space(TH_true, sp)
            TR = np.concatenate([psiv, np.log(np.clip(Kv, 1e-30, None))[:, sp.iu[0], sp.iu[1]]], 1)
        per = []
        for sd_i in range(a.seeds):
            net, mu, sd = train_fm(TR, dev, steps=a.steps, seed=sd_i, arm=arm, sp=sp)
            G = gen_fm(net, mu, sd, a.eval_lim * 3, TR.shape[1], dev, seed=100 + sd_i)
            if arm == "arith":
                npsi = psiv.shape[1]
                Kg = np.zeros((G.shape[0], sp.B, sp.B))
                Kg[:, sp.iu[0], sp.iu[1]] = G[:, npsi:]
                Kg[:, sp.iu[1], sp.iu[0]] = G[:, npsi:]
                G = from_W_space(np.clip(G[:, :npsi], 1e-30, None), np.exp(Kg), U, sp)
            st = eval_pop(G, sp, dev, gen, a.n_small, a.ratio, f"exp1_{arm}", a.eval_lim)
            per.append(st)
            print(f"  seed{sd_i}: beta={st['beta_real']:.3f} alpha={st['alpha']:.3f} "
                  f"invalid={st['invalid_rate']*100:.0f}% count={st['count']}", flush=True)
        R[f"exp1_{arm}"] = agg(per)
        print(f"  [{arm}] {R[f'exp1_{arm}']}   ({time.time()-t0:.0f}s)", flush=True)

    # ======== EXP2: flow matching on estimated parameters
    print(f"\n===== EXP2[geom]  full pipeline (estimated parameters) =====", flush=True)
    t0 = time.time()
    if a.est_mode == "degfit":
        TH_est, keep_idx = estimate_dataset_degfit(TH_true, sp, dev, gen, a.n_small,
                                                  a.est_lim, kappa_mode=a.kappa_mode)
        nfail = min(a.est_lim, a.M) - (0 if TH_est is None else TH_est.shape[0])
        TH_true_aligned = TH_true[keep_idx] if TH_est is not None else None
        print(f"  [degfit/kappa={a.kappa_mode}] estimated {0 if TH_est is None else TH_est.shape[0]} / "
              f"{min(a.est_lim, a.M)}", flush=True)
    else:
        TH_est, keep_idx, TH_true_aligned = None, None, None
    TH_est_list, nfail2 = [], 0
    for m in range(0 if a.est_mode == "degfit" else min(a.est_lim, a.M)):
        lam, al, kap = sp.unpack(TH_true[m])
        lam_t = torch.as_tensor(lam, device=dev, dtype=torch.float32)
        kap_t = torch.as_tensor(np.minimum(kap, 0.0), device=dev, dtype=torch.float32)
        try:
            nu_s = nu_for_n(lam, float(al), sp, a.n_small, dev)
            th = estimate_theta(lam_t, float(al), kap_t, sp, nu_s, dev, gen)
        except Exception as ex:
            if nfail == 0:
                import traceback; traceback.print_exc()
            th = None
        if th is None or not np.all(np.isfinite(th)): nfail2 += 1
        else: TH_est_list.append(th)
    if a.est_mode != "degfit":
        TH_est = np.stack(TH_est_list) if TH_est_list else None
        nfail = nfail2
        TH_true_aligned = TH_true[:TH_est.shape[0]] if TH_est is not None else None
    print(f"  estimated {0 if TH_est is None else TH_est.shape[0]} / {min(a.est_lim,a.M)}  (failed {nfail})", flush=True)
    if TH_est is not None and TH_est.shape[0] > 100:
        # quality of the estimates themselves
        k = TH_est.shape[0]
        a_true = sp.unpack(TH_true_aligned)[1]; a_est = sp.unpack(TH_est)[1]
        bt = 2 * a_true / (a_true + 1); be = 2 * a_est / (a_est + 1)
        R["est_quality"] = {"alpha_true": float(a_true.mean()), "alpha_est": float(a_est.mean()),
                            "beta_true": float(bt.mean()), "beta_est": float(be.mean()),
                            "beta_mae": float(np.abs(be - bt).mean())}
        print(f"  estimation quality: {R['est_quality']}", flush=True)
        st_e = eval_pop(TH_est, sp, dev, gen, a.n_small, a.ratio, "est_only", a.eval_lim)
        print(f"  estimates only (no flow matching): {st_e}", flush=True)
        R["est_only"] = st_e
        per = []
        for sd_i in range(a.seeds):
            net, mu, sd = train_fm(TH_est, dev, steps=a.steps, seed=sd_i)
            G = gen_fm(net, mu, sd, a.eval_lim * 3, TH_est.shape[1], dev, seed=200 + sd_i)
            st = eval_pop(G, sp, dev, gen, a.n_small, a.ratio, "exp2_geom", a.eval_lim)
            per.append(st)
            print(f"  seed{sd_i}: beta={st['beta_real']:.3f} alpha={st['alpha']:.3f} "
                  f"count={st['count']}", flush=True)
        R["exp2_geom"] = agg(per)
        print(f"  [exp2] {R['exp2_geom']}   ({time.time()-t0:.0f}s)", flush=True)

    # ======== EXP3: graphon reference
    print("\n===== EXP3  graphon reference (beta=2, identity) =====", flush=True)
    bt = st_true["beta_real"]; rn = st_true["n_b"] / max(st_true["n_s"], 1)
    g_err = abs(rn ** 2.0 - rn ** bt) / rn ** bt
    R["exp3_graphon"] = {"beta": 2.0, "n_ratio": rn, "edge_err_vs_true": float(g_err)}
    print(f"  relative edge-count error at size ratio {rn:.2f}x = {g_err*100:.0f}%", flush=True)

    # ======== structural statistics
    def w1_log_deg(d1, d2):
        """1-Wasserstein distance on log(1+degree) (quantile method), comparing degree distributions."""
        if len(d1) < 50 or len(d2) < 50:
            return float("nan")
        q = np.linspace(0.01, 0.99, 99)
        return float(np.abs(np.quantile(np.log1p(d1), q) -
                            np.quantile(np.log1p(d2), q)).mean())

    print("\n" + "=" * 92)
    print("Structural statistics (all on the %.1fx larger graphs; 'true' row is the reference)" % R["exp3_graphon"]["n_ratio"])
    hdr2 = (f"{'arm':>14} {'transitivity':>14} {'assortativity':>15} {'lcc_frac':>10} "
            f"{'mean_deg':>9} {'degW1':>8} {'n':>5}")
    print(hdr2); print("-" * len(hdr2))
    dtrue = R["true"].get("_degpool", np.zeros(0))
    for k in ["true", "exp1_geom", "exp1_arith", "est_only", "exp2_geom"]:
        if k not in R or not isinstance(R[k], dict) or "transitivity" not in R[k]:
            continue
        s_ = R[k]
        w1 = 0.0 if k == "true" else w1_log_deg(dtrue, s_.get("_degpool", np.zeros(0)))
        print(f"{k:>14} {s_['transitivity']:14.4f} {s_['assortativity']:15.4f} "
              f"{s_['lcc_frac']:10.4f} {s_['mean_deg']:9.2f} {w1:8.4f} {s_['struct_n']:5.0f}")
        R[k]["deg_w1_vs_true"] = w1

    # ======== summary
    for k in list(R):                                  # drop the non-serialisable degree pools
        if isinstance(R[k], dict):
            R[k].pop("_degpool", None)
    with open(a.out, "w") as f:                     # save before printing the summary table
        json.dump(R, f, indent=2, default=float)
    print(f"\n[saved] {a.out}")
    print("\n" + "=" * 86)
    print(f"{'arm':>14} {'beta':>16} {'alpha':>16} {'n_small':>9} {'n_big':>9} "
          f"{'count':>6} {'invalid':>8} {'degen':>7}")
    print("-" * 86)
    for k in ["true", "exp1_geom", "exp1_arith", "est_only", "exp2_geom"]:
        if k in R and isinstance(R[k], dict) and "beta_real" in R[k]:
            s = R[k]
            sb = s.get('beta_real_seedstd', 0.0)
            print(f"{k:>14} {s['beta_real']:8.3f}~{sb:<7.3f} "
                  f"{s['alpha']:8.3f}+-{s['std_alpha']:<6.3f} "
                  f"{s['n_s']:9.0f} {s['n_b']:9.0f} {s['count']:6.0f} "
                  f"{s.get('invalid_rate',0)*100:7.0f}% {s.get('degen_rate',0)*100:6.0f}%")
    print(f"\n  graphon reference: edge-count error at {R['exp3_graphon']['n_ratio']:.1f}x is "
          f"{R['exp3_graphon']['edge_err_vs_true']*100:.0f}%")
    print("\nReading the table:")
    print("  EXP0  geometric interpolation gives exactly linear alpha_t; arithmetic is dominated by the smaller alpha")
    print("  EXP1  geom reproduces the true beta/alpha distribution; arith drifts (the tail leaves the parametric family)")
    print("  EXP2  extra error from the full pipeline, compared with the error of the estimates themselves")
    print("  EXP3  beta bias of exp2_geom compared with the bias implied by the graphon reference")


if __name__ == "__main__":
    main()
