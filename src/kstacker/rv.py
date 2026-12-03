"""Radial velocities for joint direct-imaging + RV fits (needs `kstacker[rv]`)."""
from pathlib import Path

import numpy as np

try:
    from .orbital_geometry import mean_motion, solve_equinoctial_kepler # relative import
except ImportError:
    from orbital_geometry import mean_motion, solve_equinoctial_kepler # absolute import


AU_PER_YR_TO_M_PER_S = 149597870700.0 / (365.25 * 86400.0) # meters per AU / second per year
MJUP_IN_MSUN = 9.5458e-4

# Units: mp [Msun], jit/rot_sig/gr_sig [m/s], rot_P/rot_rho/gr_P0 [d].
# Offsets and slopes per instrument are not sampled: rv_log_likelihood marginalises them analytically.
RV_DEFAULTS = {
    "mp": (1e-3, 1e-5, 0.1, 1e-4), # (start, low, high, scale)
    "jit": (1.0, 0.0, 100.0, 1.0),
    "rot_sig": (5.0, 0.01, 50.0, 1.0),
    "rot_P": (11.2, 10.0, 13.0, 0.1),
    "rot_rho": (30.0, 12.0, 500.0, 5.0),
    "rot_eta": (0.5, 0.05, 3.0, 0.1),
    "gr_sig": (1.0, 0.01, 20.0, 1.0),
    "gr_P0": (0.3, 0.01, 5.0, 0.1),
}

LOG_UNIFORM = {"mp", "rot_sig", "rot_rho", "rot_eta", "gr_sig", "gr_P0"} # which RV parameters prior are not uniform but log_uniform


def load_dace_rv_data(data_dir, *, outlier_cut=5.0):
    """Read every DACE `<star>_<INSTRUMENT>.rdb` file of `data_dir`, preprocessed as in the RV notebook.

    Per instrument: centre on the median, drop |v| > outlier_cut * MAD/0.6745.
    Instruments are ordered by first observation; points are sorted by date.
    Times `t` are Julian years: the imaging `times_years` must use the same scale.
    """
    import pandas as pd

    frames = [
        pd.read_csv(path, sep="\t", skiprows=[1]).assign(instrument=path.stem.split("_", 1)[1])
        for path in sorted(Path(data_dir).glob("*.rdb"))
    ]
    rv = pd.concat(frames, ignore_index=True)

    rv["y"] = rv["vrad"] - rv.groupby("instrument")["vrad"].transform("median")
    mad = rv.groupby("instrument")["y"].transform(lambda x: (x - x.median()).abs().median())
    outlier = rv["y"].abs() > outlier_cut * mad / 0.6745
    print(f"[rv] {int(outlier.sum())} outlier(s) removed")
    rv = rv[~outlier]

    rv["t"] = 2000.0 + (np.asarray(rv["rjd"], dtype=float) + 2400000.0 - 2451545.0) / 365.25 # RJD (DACE) + 2400000 (JD) - 2451545 (J2000)
    instruments = rv.groupby("instrument")["rjd"].min().sort_values().index.tolist()
    t_mid = rv.groupby("instrument")["t"].mean()[instruments].to_numpy()
    rv = rv.sort_values("rjd")
    t, inst = rv["t"].to_numpy(), pd.Categorical(rv["instrument"], categories=instruments).codes.astype(int)

    if any(len(np.unique(t[inst == j])) < 2 for j in range(len(instruments))):
        raise ValueError("each RV instrument needs >= 2 distinct dates (offset + slope)")
    A = np.zeros((len(t), 2 * len(instruments)))           # (N, 2 n_inst) design matrix of offsets and slopes
    A[np.arange(len(t)), 2 * inst] = 1.0                   # offset column of each point's instrument
    A[np.arange(len(t)), 2 * inst + 1] = t - t_mid[inst]   # slope column

    return dict(
        rjd=rv["rjd"].to_numpy(), t=t, y=rv["y"].to_numpy(),
        yerr=rv["svrad"].to_numpy(), instruments=instruments, t_mid=t_mid, inst=inst, A=A,
    )


def stellar_rv(theta, mp, t, t_ref):
    """Stellar RV [m/s], shape (W, N).

    theta (W, 7) = (a, la0, m0, h, k, p, q) with m0 the total mass [Msun],
    mp (W,) planet mass [Msun], t (N,) Julian years, la0 the mean longitude at t_ref.
    """
    a, la0, m0, h, k, p, q = np.atleast_2d(theta).T[:, :, None]   # (param, walker, time)
    mp = np.reshape(mp, (-1, 1)) # (walker, time)
    n = mean_motion(a, m0)
    F = solve_equinoctial_kepler(la0 + n * (np.asarray(t) - t_ref), h, k)
    cF, sF = np.cos(F), np.sin(F)
    beta = 1.0 / (1.0 + np.sqrt(1.0 - h * h - k * k))
    na2_r = n * a / (1.0 - k * cF - h * sF)                        # n a² / r, r = a (1 - k cos F - h sin F)
    vX = na2_r * (beta * h * k * cF - (1.0 - beta * h * h) * sF)
    vY = na2_r * ((1.0 - beta * k * k) * cF - beta * h * k * sF)
    vz = 2.0 * np.sqrt(1.0 - p * p - q * q) * (q * vY - p * vX)    # planet, +z away from observer
    return -(mp / m0) * vz * AU_PER_YR_TO_M_PER_S


def rv_parameters(instruments, start=None, bounds=None):
    """RV parameters: mp, jit per instrument, activity.

    `start` / `bounds` override the defaults parameters value, e.g. `jit_APF_1`.
    Returns names, start, low, high, scale, is_log.
    """
    if start is None:
        start = {}
    if bounds is None:
        bounds = {}
    names = ["mp"] + [f"jit_{inst}" for inst in instruments] + ["rot_sig", "rot_P", "rot_rho", "rot_eta", "gr_sig", "gr_P0"]
    rows = []
    for name in names:
        x0, lo, hi, scale = RV_DEFAULTS["jit" if name.startswith("jit_") else name]
        lo, hi = bounds.get(name, (lo, hi))
        rows.append((start.get(name, x0), lo, hi, scale))
    x0, lo, hi, scale = np.array(rows, dtype=float).T
    return names, x0, lo, hi, scale, np.array([n in LOG_UNIFORM for n in names])


def rv_log_prior(x, low, high, is_log):
    """Uniform and log-uniform prior."""
    x = np.atleast_2d(x) # (W)
    inside = np.all((x > low) & (x < high), axis=1)
    lin = ~is_log
    logp_uniform = -np.sum(np.log(high[lin] - low[lin])) # sum of uniform priors
    with np.errstate(invalid="ignore", divide="ignore"): # ignore warning log(<0)
        logp_loguniform = -np.sum(np.log(np.log(high[is_log] / low[is_log])) + np.log(x[:, is_log]), axis=1)
    return np.where(inside, logp_uniform + logp_loguniform, -np.inf)


def rv_covariance(data):
    """spleaf covariance: errors + jitter per instrument + rotation (ESP, 4 harmonics) + granulation (SHO).
    Values are placeholders, set by rv_log_likelihood. GP timescales are in days, hence rjd."""
    from spleaf import cov, term

    jitters = {f"jit_{j}": term.InstrumentJitter(data["inst"] == j, 1.0) for j in range(len(data["instruments"]))}
    return cov.Cov(data["rjd"], err=term.Error(data["yerr"]), **jitters,
                   rot=term.ESPKernel(5.0, 11.2, 30.0, 0.5, nharm=4), gr=term.SHOKernel(1.0, 0.3, 1 / np.sqrt(2)))


def _gp_names(n_inst):
    """spleaf names of the RV parameters after mp: jitters, then rotation and granulation."""
    return [f"jit_{j}.sig" for j in range(n_inst)] + ["rot.sig", "rot.P", "rot.rho", "rot.eta", "gr.sig", "gr.P0"]


def _marginalise(cov, r, A):
    """Marginal lnL over beta (flat improper prior, constants dropped) and beta_hat = M^-1 b.
    `cov` must already hold the jitters and GP (set_param)."""
    # whitening w(v) = D^-1/2 L^-1 v, so that w(u) . w(v) = u^T C^-1 v
    Wz = np.array([cov.solveL(v) for v in np.column_stack([r, A]).T]) / cov.sqD()
    z, W = Wz[0], Wz[1:]                     # (N,), (2 n_inst, N)
    M, b = W @ W.T, W @ z                    # A^T C^-1 A, A^T C^-1 r
    beta = np.linalg.solve(M, b)
    return cov.loglike(r) + 0.5 * b @ beta - 0.5 * np.linalg.slogdet(M)[1], beta


def rv_log_likelihood(theta, x, data, cov, t_ref):
    """RV log-likelihood (W,), analytically marginalised over the offset and slope of each instrument
    (flat improper prior, constant terms dropped): lnL(r) + 1/2 b^T M^-1 b - 1/2 ln det M,
    with r the residuals before offsets, M = A^T C^-1 A and b = A^T C^-1 r.

    theta (W, 7): orbit (a, la0, m0, h, k, p, q), shared with imaging.
    x (W, n_rv): RV-only parameters, in rv_parameters order (mp, jit per instrument, GP).
    """
    theta, x = np.atleast_2d(theta), np.atleast_2d(x)
    residuals = data["y"] - stellar_rv(theta, x[:, 0], data["t"], t_ref)   # (W, N), before offsets
    names = _gp_names(len(data["instruments"]))
    lnl = np.full(len(x), -np.inf) # array of shape W with -inf as fill value
    for w in range(len(x)): # spleaf is not vectorised over walkers
        try:
            cov.set_param(x[w, 1:], names) # update jitters and GP, Cholesky of C
            lnl[w] = _marginalise(cov, residuals[w], data["A"])[0]
        except Exception: # invalid GP parameters -> -inf
            pass
    return np.where(np.isfinite(lnl), lnl, -np.inf)


def rv_offsets(theta, x, data, cov, t_ref):
    """beta_hat = M^-1 b, offset and slope of each instrument (A column order) for one sample (theta (7,), x (n_rv,)).
    It is the mean of beta given (theta, x): the marginalised offsets are recovered this way."""
    cov.set_param(x[1:], _gp_names(len(data["instruments"])))
    return _marginalise(cov, data["y"] - stellar_rv(theta, x[0], data["t"], t_ref)[0], data["A"])[1]


def fit_rv_start(theta0, x0, data, cov, t_ref, low, high, scale, a_bounds):
    """RV-only L-BFGS-B fit of the MCMC starting point, as in the notebook: m0, p, q fixed, a, la0, h, k and x free.

    -(p, q) gives the same HCI sky track but the opposite RV (planet in front or behind target plan): keep the sign with the best lnL_RV at the start.
    Returns the fitted theta (7,), x (n_rv,) and lnL_RV.
    """
    from scipy.optimize import minimize

    both = np.array([theta0, theta0 * [1, 1, 1, 1, 1, -1, -1]], dtype=float) # (p, q) and -(p, q)
    theta0 = both[np.argmax(rv_log_likelihood(both, [x0, x0], data, cov, t_ref))] # we take the best likelihood between (p, q) and -(p, q)

    free = [0, 1, 3, 4] # a, la0, h, k
    z_scale = np.r_[0.1, 0.1, 0.1, 0.1, scale] # scale theta, x
    lo = np.r_[a_bounds[0], -np.inf, -0.7, -0.7, low] # bounds theta, x
    hi = np.r_[a_bounds[1], np.inf, 0.7, 0.7, high]

    def unpack(z):
        v = z * z_scale # unscale params
        theta = theta0.copy()
        theta[free] = v[:4]
        return theta, v[4:]

    def neg_lnl(z):
        return -rv_log_likelihood(*unpack(z), data, cov, t_ref)[0] # [0] because the function return 2D (W,)

    fit = minimize(neg_lnl, np.r_[theta0[free], x0] / z_scale, method="L-BFGS-B",
                   bounds=list(zip(lo / z_scale, hi / z_scale)))
    theta, x = unpack(fit.x)
    theta[1] %= 2.0 * np.pi # kstacker la0 in [0, 2 pi]
    return theta, x, -fit.fun


def build_rv(cfg, yaml_dir, t_ref):
    """The `rv` dict used by kstacker mcmc, from the YAML `rv:` block (data_dir relative to the YAML)."""
    data = load_dace_rv_data(Path(yaml_dir) / cfg["data_dir"], outlier_cut=float(cfg.get("outlier_cut", 5.0)))
    names, x0, low, high, scale, is_log = rv_parameters(data["instruments"], cfg.get("start"), cfg.get("bounds"))
    return dict(data=data, cov=rv_covariance(data), t_ref=t_ref, names=names,
                x0=x0, low=low, high=high, scale=scale, is_log=is_log)

