"""
Parametric graphex fit from the degree histogram, jointly estimating (lambda, alpha).

Reproduces the estimator of Sec. 5.2 of "Partially Observed Sparse Graphs: The
Unknown Sampling Rate is a Tail Index": closed-form expected degree counts
(Eq. 14), the Poisson likelihood fit over a grid of tail indices, and the bulk
kernel (kappa) estimate from the observed edge list. The degree histogram
has many more bins than an aggregate n(s) curve has points, and the bulk (high
degrees) and the tail (low degrees) occupy separate parts of it.

Model (nu = 1 convention, the scale is absorbed into mu)
    degree at position x ~ Poisson(mu(x));  u = log(1+x);  m(u) = log mu(u)
    bulk: m free on B cells (non-increasing);  tail: m(u) = m_R - alpha(u-U_R)
    N_k = sum_b Poisson(k; mu_b) * dx_b
          + e^{U_R} * mu_R^{1/a} / (a * k!) * gamma_lower(k - 1/a, mu_R)
    The tail term follows from the substitution w = mu_R e^{-a v} and is a closed-form
    lower incomplete Gamma function, so no numerical integration is needed.
    For large k, N_k ~ k^{-1-1/a}, consistent with P(D>=d) ~ d^{-1/a}.

Likelihood
    Vertices form a Poisson process and each receives its degree independently, so by
    thinning the counts {number of vertices with degree k} are independent across k and
    exactly Poisson(N_k). The Poisson NLL is therefore the exact likelihood.

Optimisation
    alpha is one-dimensional and torch.igamma is not differentiable in its first
    argument, so alpha is grid-searched; for each alpha, m is optimised with Adam for
    all graphs in a batch (igamma is differentiable in its second argument).

Usage (library module, imported by graphex_fm.py, real_adequacy.py and baselines.py):
    m_hat, alpha_hat = fit_degree_dist(deg_hist(deg, K)[None, :], graphex_fm.Spec(B=16), "cpu")
"""

import math
import numpy as np
import torch


def _lgamma(x):
    return torch.lgamma(x)


def _gammainc(a, x):
    """Regularised lower incomplete Gamma P(a,x), via torch.special.gammainc or torch.igamma."""
    f = getattr(torch.special, "gammainc", None) or torch.igamma
    return f(a, x)


def model_Nk(m, alpha, kk, dx, U_R):
    """
    Expected number of vertices with degree k (Eq. 14).
    m: [M,B] (log mu on the bulk cells); alpha: scalar; kk: [K] (degrees, >=1)
    dx: [B] cell widths dx = e^{u_{b+1}} - e^{u_b}. Returns N_k: [M,K]
    """
    mu = m.exp()                                            # [M,B]
    # bulk: sum_b Poisson(k; mu_b) * dx_b
    lp = (-mu[:, :, None]
          + kk[None, None, :] * m[:, :, None]
          - _lgamma(kk + 1.0)[None, None, :])               # [M,B,K]
    Nb = (lp.exp() * dx[None, :, None]).sum(1)              # [M,K]
    # tail: e^{U_R} mu_R^{1/a} / (a k!) * Gamma(k-1/a) * P(k-1/a, mu_R)
    muR = mu[:, -1:]                                        # [M,1]
    mR = m[:, -1:]
    a_ = kk[None, :] - 1.0 / alpha                          # [1,K]  (k>=1>1/a>0)
    a_ = a_.clamp_min(1e-3).expand(m.shape[0], -1)
    P = _gammainc(a_, muR.expand_as(a_))
    log_tail = (U_R + mR / alpha - math.log(alpha)
                + _lgamma(a_) + torch.log(P.clamp_min(1e-30))
                - _lgamma(kk + 1.0)[None, :])
    return Nb + log_tail.exp()


def fit_degree_dist(hist, sp, dev, alpha_grid=None, steps=260, lr=0.08, verbose=False):
    """
    hist: [M,K] observed degree histograms (vertex counts for k=1..K).
    Returns (m_hat [M,B], alpha_hat [M]).
    For each alpha on the grid, m is optimised for all graphs in the batch; the
    alpha with the best likelihood is then selected per graph.
    """
    M, K = hist.shape
    B = sp.B
    kk = torch.arange(1, K + 1, device=dev, dtype=torch.float32)
    ed = torch.as_tensor(sp.edges, device=dev, dtype=torch.float32)
    dx = ed[1:].exp() - ed[:-1].exp()                        # [B]
    H = torch.as_tensor(hist, device=dev, dtype=torch.float32)
    if alpha_grid is None:
        alpha_grid = np.linspace(1.08, 4.2, 30)

    best_loss = torch.full((M,), float("inf"), device=dev)
    best_m = torch.zeros(M, B, device=dev)
    best_a = torch.full((M,), float("nan"), device=dev)

    # initialisation: scale from the mean degree, decreasing linearly in u
    d_mean = (H * kk[None, :]).sum(1) / H.sum(1).clamp_min(1.0)
    for alpha in alpha_grid:
        m0 = torch.log(d_mean.clamp_min(0.3))[:, None] - alpha * torch.as_tensor(
            sp.ctr, device=dev, dtype=torch.float32)[None, :]
        head = m0[:, :1].clone().requires_grad_(True)
        # non-increasing: m_b = head - cumsum(softplus(delta))
        delta = torch.zeros(M, B - 1, device=dev, requires_grad=True)
        with torch.no_grad():
            d0 = (m0[:, :-1] - m0[:, 1:]).clamp_min(1e-3)
            delta.copy_(torch.log(torch.expm1(d0).clamp_min(1e-6)))
        opt = torch.optim.Adam([head, delta], lr=lr)
        for t in range(steps):
            m = torch.cat([head, head - torch.cumsum(
                torch.nn.functional.softplus(delta), 1)], 1)
            N = model_Nk(m, float(alpha), kk, dx, sp.U_R).clamp_min(1e-12)
            loss_pg = (N - H * torch.log(N)).sum(1)          # Poisson NLL (per graph)
            opt.zero_grad(); loss_pg.sum().backward(); opt.step()
        with torch.no_grad():
            m = torch.cat([head, head - torch.cumsum(
                torch.nn.functional.softplus(delta), 1)], 1)
            N = model_Nk(m, float(alpha), kk, dx, sp.U_R).clamp_min(1e-12)
            L = (N - H * torch.log(N)).sum(1)
            upd = L < best_loss
            best_loss = torch.where(upd, L, best_loss)
            best_a = torch.where(upd, torch.full_like(best_a, float(alpha)), best_a)
            best_m = torch.where(upd[:, None], m, best_m)
        if verbose:
            print(f"   alpha={alpha:.2f}  median NLL={L.median().item():.1f}", flush=True)
    return best_m, best_a


def m_alpha_to_theta(m, alpha, sp):
    """log mu and alpha -> theta = (lambda, alpha, kappa=0), using mu = psi*S with S = sqrt(int mu dx)."""
    m = m.detach().cpu().numpy(); alpha = alpha.detach().cpu().numpy()
    dx = np.exp(sp.edges[1:]) - np.exp(sp.edges[:-1])
    out = np.zeros((m.shape[0], sp.dim))
    for i in range(m.shape[0]):
        a = float(alpha[i])
        if not np.isfinite(a) or a <= 1.02:
            out[i] = np.nan; continue
        Imu = float((np.exp(m[i]) * dx).sum() + math.exp(m[i, -1] + sp.U_R) / (a - 1.0))
        S = math.sqrt(max(Imu, 1e-12))
        lam = m[i] - math.log(S)
        lam = np.minimum(lam, -0.05)
        lam = np.minimum.accumulate(lam)
        out[i] = sp.pack(lam, a, np.zeros((sp.B, sp.B)))
    return out


def deg_hist(deg, K):
    """Degree tensor -> histogram of length K (k=1..K)."""
    d = deg.long().clamp(0, K)
    h = torch.bincount(d, minlength=K + 1)[1:K + 1]
    return h.float()


# ============================================================== kappa estimation
def assign_positions(node_deg, m, alpha, sp):
    """
    Assign a latent position u to each observed vertex from the fitted m.
    The cumulative count of non-isolated vertices C(u) = int_0^u (1-e^{-mu}) e^v dv is
    monotone, so the rank r in decreasing degree order is inverted to u_r.
    node_deg: [n] numpy array (sorted in decreasing order). Returns u_hat [n].
    """
    a = float(alpha)
    U = np.linspace(0.0, sp.U_R + 40.0 / max(a, 1e-3), 4000)
    mv = np.where(U <= sp.U_R,
                  m[np.clip(np.searchsorted(sp.edges[1:-1], U), 0, sp.B - 1)],
                  m[-1] - a * (U - sp.U_R))
    integ = (1.0 - np.exp(-np.exp(mv))) * np.exp(U)          # dx = e^u du
    C = np.concatenate([[0.0], np.cumsum(0.5 * (integ[1:] + integ[:-1]) * np.diff(U))])
    r = np.arange(1, len(node_deg) + 1, dtype=float)
    return np.interp(np.clip(r, 0, C[-1]), C, U)


def estimate_kappa(ei, m, alpha, sp, dev, n_coarse=4, pseudo=4.0, lo=-4.0, hi=0.0):
    """
    Estimate kappa from the observed edge list: log ratio of observed edge counts to the
    rank-1 prediction (psi_i psi_j) within bulk cells.
    The bulk holds at most about e^{U_R}-1 vertices (about 50 at n=300), so a 16x16 grid
    has too few edges; kappa is estimated on n_coarse coarse cells and expanded as a
    block-constant matrix. The pseudo-count `pseudo` shrinks kappa towards 0 at low counts.
    """
    if ei is None or ei.shape[1] < 5:
        return np.zeros((sp.B, sp.B))
    e = ei.cpu().numpy()
    ids, inv = np.unique(e.reshape(-1), return_inverse=True)
    deg = np.bincount(inv, minlength=ids.size).astype(float)
    order = np.argsort(-deg)
    rank_of = np.empty(ids.size, dtype=np.int64); rank_of[order] = np.arange(ids.size)
    u_sorted = assign_positions(deg[order], m, alpha, sp)
    u_hat = np.empty(ids.size); u_hat[order] = u_sorted

    a = float(alpha)
    dx = np.exp(sp.edges[1:]) - np.exp(sp.edges[:-1])
    Imu = float((np.exp(m) * dx).sum() + math.exp(m[-1] + sp.U_R) / max(a - 1.0, 1e-6))
    S = math.sqrt(max(Imu, 1e-12))
    lam_of = np.where(u_hat <= sp.U_R,
                      m[np.clip(np.searchsorted(sp.edges[1:-1], u_hat), 0, sp.B - 1)],
                      m[-1] - a * (u_hat - sp.U_R)) - math.log(S)
    psi = np.exp(lam_of)

    # coarse cells (bulk only)
    cedges = np.linspace(0.0, sp.U_R, n_coarse + 1)
    cb = np.clip(np.searchsorted(cedges[1:-1], u_hat), 0, n_coarse - 1)
    inb = u_hat <= sp.U_R
    E = np.zeros((n_coarse, n_coarse)); W = np.zeros((n_coarse, n_coarse))
    # observed edge counts (both endpoints in the bulk)
    r_, c_ = inv.reshape(-1, 2).T
    both = inb[r_] & inb[c_]
    if both.sum():
        np.add.at(E, (cb[r_[both]], cb[c_[both]]), 1.0)
        E = E + E.T - np.diag(np.diag(E))
    # rank-1 expectation
    for p in range(n_coarse):
        sp_p = psi[inb & (cb == p)].sum()
        for q in range(n_coarse):
            sq = psi[inb & (cb == q)].sum()
            W[p, q] = sp_p * sq * (0.5 if p == q else 1.0)
    kap_c = np.log((E + pseudo) / (W + pseudo))
    kap_c = 0.5 * (kap_c + kap_c.T)
    kap_c = np.clip(kap_c, lo, hi)
    # block-constant expansion to B x B
    idx = np.clip(np.searchsorted(cedges[1:-1], sp.ctr), 0, n_coarse - 1)
    return kap_c[np.ix_(idx, idx)]
