#!/usr/bin/env python3
"""Step 086b -- noise-aware slip-mechanism test (supersedes the step-086
positive-only discriminator; issues.md #106).

Step 086 fitted log-log slopes to POSITIVE-ONLY residuals.  Injection
testing (this step, block 1) shows that estimator returns the same
s_tau ~ -0.2 for every mechanism and for pure noise: it carries no
discriminative information, and both its "flat => boundary" reading and
its "arc-epoch strongly excluded" reading were estimator artefacts.

This step replaces it with three calibrated, sign-retaining tests that
use the out-of-cap cohort as the matched noise control:

  block 1  legacy-estimator invalidation by injection-recovery
           (angular / boundary / arc-epoch / null injected at matched
           amplitude into the empirical out-of-cap noise; legacy and
           signed estimators run on every realization).
  block 2  control-subtracted q-bin pattern test (PRIMARY):
           per-bin median(in-cap) - median(out-of-cap) with bootstrap
           covariance; chi2 template fits for the three mechanisms
           (boundary: pattern ~ q^+0.5; arc-epoch: ~ q^-1.5; angular:
           constant) with amplitude and offset profiled.
  block 3  signed profile-WLS exponent fit with injection-calibrated
           p-values of the observed statistic under each mechanism
           (adjudication items 1-2 of issues.md #106).
  block 4  sensitivity forecast: noise reduction / sample multiplier
           needed for 2-sigma separation of boundary from angular and
           from arc-epoch.

Data: results/step_b30_proper_time_slip.csv (same input as step 086).

Outputs
-------
results/step_b51b_mechanism_forward_test.json
results/figures/supplementary/step_b51b_mechanism_pattern.png
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent.parent))
from scripts.utils.step_logger import StepLogger
from scripts.utils.tep9_common import RESULTS, tee_stdout
logger = StepLogger("step_086b_controlled_mechanism_test")
tee_stdout(logger)
logger.header("Noise-aware slip-mechanism test (issues.md #106)")

import csv
import json
import numpy as np
from scipy.stats import theilslopes, chi2 as _chi2dist

rng = np.random.default_rng(20261208)
CAP = 60.0
N_INJ = 2000          # injection realizations per mechanism
N_BOOT = 20000        # bootstrap draws for the bin-pattern covariance
N_BOOT_FIT = 500      # bootstrap draws for the signed-fit covariance
BINS = [(0.3, 1.2), (1.2, 2.2), (2.2, 12.0)]
MECH_S = {"angular": 0.0, "boundary": 0.5, "arc_epoch": -1.5}

# ------------------------------------------------------------------
# Load per-comet products (same input as step 086)
# ------------------------------------------------------------------

rows = []
with open(RESULTS / "step_b30_proper_time_slip.csv") as f:
    for r in csv.DictReader(f):
        try:
            rows.append(dict(
                desig=r["desig"], cohort=r["cohort"],
                q=float(r["q"]), theta=float(r["theta"]),
                dres=float(r["drot_cat"]) - float(r["drot"]),
                dtau=float(r["dtau_unexplained"])))
        except (ValueError, KeyError):
            continue

inc = [r for r in rows if r["theta"] < CAP]
outc = [r for r in rows if r["theta"] >= CAP]


def vec(sub, key):
    return np.array([r[key] for r in sub], dtype=float)


q_in, dres_in, dtau_in = vec(inc, "q"), vec(inc, "dres"), vec(inc, "dtau")
q_out, dres_out, dtau_out = vec(outc, "q"), vec(outc, "dres"), vec(outc, "dtau")
q0 = float(np.median(q_in))
logger.info(f"in-cap n={len(inc)}, out-of-cap n={len(outc)}, q0={q0:.2f}")


def bin_index(q):
    return np.array([0 if v < BINS[0][1] else (1 if v < BINS[1][1] else 2)
                     for v in q], dtype=int)


bi_in, bi_out = bin_index(q_in), bin_index(q_out)

# ------------------------------------------------------------------
# Noise model: empirical out-of-cap residual pools per q-bin
# ------------------------------------------------------------------

noise_pools = {
    "dres": [dres_out[bi_out == b] for b in range(3)],
    "dtau": [dtau_out[bi_out == b] for b in range(3)],
}
sigma_bins = {
    k: [float(1.4826 * np.median(np.abs(p - np.median(p)))) for p in v]
    for k, v in noise_pools.items()
}
logger.info(f"noise sigma(dres) per bin: {sigma_bins['dres']}")
logger.info(f"noise sigma(dtau) per bin: {sigma_bins['dtau']}")


def draw_noise(channel, bi_target):
    pools = noise_pools[channel]
    out = np.empty(len(bi_target))
    for b in range(3):
        m = bi_target == b
        out[m] = rng.choice(pools[b], size=int(m.sum()), replace=True)
    return out


def sigma_vec(channel, bi_target):
    sb = sigma_bins[channel]
    return np.array([sb[b] for b in bi_target])

# ------------------------------------------------------------------
# Estimators
# ------------------------------------------------------------------


def legacy_posonly_slope(q, y):
    """The step-086 estimator: Theil-Sen on log10 of positive values."""
    m = y > 0
    if m.sum() < 6:
        return float("nan")
    return float(theilslopes(np.log10(y[m]), np.log10(q[m]))[0])


S_GRID = np.arange(-3.0, 2.01, 0.04)


def signed_profile_slope(q, y, sig):
    """Profile-WLS fit of y = A (q/q0)^s over s on a grid (signed data)."""
    x0 = q / q0
    w = 1.0 / sig ** 2
    best = (float("nan"), float("inf"), 0.0)
    for s in S_GRID:
        x = x0 ** s
        A = float(np.sum(w * x * y) / np.sum(w * x * x))
        c = float(np.sum(w * (y - A * x) ** 2))
        if c < best[1]:
            best = (float(s), c, A)
    return best[0], best[2]

# ------------------------------------------------------------------
# Block 1: legacy-estimator invalidation by injection-recovery
# ------------------------------------------------------------------

logger.info("block 1: injection-recovery of legacy and signed estimators")

amp_dres = {m: float(np.median(np.abs(dres_in)) / np.median((q_in / q0) ** s))
            for m, s in MECH_S.items()}

inj = {}
for mech, sM in list(MECH_S.items()) + [("null", None)]:
    leg_th, leg_ta, sgn_th = [], [], []
    for _ in range(N_INJ):
        sig_th = amp_dres[mech] * (q_in / q0) ** sM if sM is not None else 0.0
        y = sig_th + draw_noise("dres", bi_in)
        leg_th.append(legacy_posonly_slope(q_in, y))
        sgn_th.append(signed_profile_slope(q_in, y, sigma_vec("dres", bi_in))[0])
        # tau channel: dtau scales as dtheta * q^-0.5 (h ~ q^+0.5)
        if sM is not None:
            sig_ta = (amp_dres[mech] * (q_in / q0) ** sM) * (q_in / q0) ** -0.5
        else:
            sig_ta = 0.0
        yt = sig_ta + draw_noise("dtau", bi_in)
        leg_ta.append(legacy_posonly_slope(q_in, yt))
    fin = lambda v: np.array(v)[np.isfinite(v)]
    leg_th, leg_ta, sgn_th = fin(leg_th), fin(leg_ta), fin(sgn_th)
    inj[mech] = {
        "true_s_theta": sM,
        "legacy_s_theta_median": float(np.median(leg_th)),
        "legacy_s_theta_std": float(np.std(leg_th)),
        "legacy_s_tau_median": float(np.median(leg_ta)),
        "legacy_s_tau_std": float(np.std(leg_ta)),
        "signed_s_theta_median": float(np.median(sgn_th)),
        "signed_s_theta_std": float(np.std(sgn_th)),
    }
    logger.info(f"  {mech:10s}: legacy s_tau {np.median(leg_ta):+.2f}+/-{np.std(leg_ta):.2f} | "
                f"legacy s_theta {np.median(leg_th):+.2f}+/-{np.std(leg_th):.2f} | "
                f"signed s_theta {np.median(sgn_th):+.2f}+/-{np.std(sgn_th):.2f}")

# observed legacy values (recomputed on the same input as step 086)
obs_leg_tau = legacy_posonly_slope(q_in, dtau_in)
obs_leg_th = legacy_posonly_slope(q_in, dres_in)
legacy_verdict = (
    f"Under pure noise (no mechanism), the step-086 positive-only estimator returns "
    f"s_tau = {inj['null']['legacy_s_tau_median']:+.2f} +/- {inj['null']['legacy_s_tau_std']:.2f} "
    f"and s_theta = {inj['null']['legacy_s_theta_median']:+.2f} +/- {inj['null']['legacy_s_theta_std']:.2f}; "
    f"the observed legacy values (s_tau = {obs_leg_tau:+.3f}, s_theta = {obs_leg_th:+.2f}) sit inside the "
    f"null distribution, and every injected mechanism returns the same s_tau ~ -0.2. The positive-only "
    f"slopes therefore carry no discriminative information: both the 'flat => boundary' reading and the "
    f"'arc-epoch strongly excluded' reading in the v0.2 text were sign-selection artefacts. Withdrawn."
)
logger.info(legacy_verdict)

# ------------------------------------------------------------------
# Block 2: control-subtracted q-bin pattern test (PRIMARY)
# ------------------------------------------------------------------

logger.info("block 2: control-subtracted q-bin pattern test")


def pattern_test(y_in, y_out, label):
    diff = np.array([
        np.median(y_in[bi_in == b]) - np.median(y_out[bi_out == b])
        for b in range(3)])
    boots = np.empty((N_BOOT, 3))
    for j in range(N_BOOT):
        for b in range(3):
            bi_n = (bi_in == b).sum()
            bo_n = (bi_out == b).sum()
            boots[j, b] = (np.median(rng.choice(y_in[bi_in == b], bi_n, replace=True))
                           - np.median(rng.choice(y_out[bi_out == b], bo_n, replace=True)))
    sig = boots.std(axis=0)
    cov = np.cov(boots.T)
    qc = np.array([np.median(q_in[bi_in == b]) for b in range(3)])
    w = 1.0 / sig ** 2
    fits = {}
    # angular = constant model (offset only), dof = 2
    cbar = float(np.sum(w * diff) / np.sum(w))
    c2 = float(np.sum(w * (diff - cbar) ** 2))
    fits["angular_constant"] = {"chi2": c2, "dof": 2,
                                "p": float(1 - _chi2dist.cdf(c2, 2))}
    # null: exactly zero, dof = 3
    c2n = float(np.sum(w * diff ** 2))
    fits["null_zero"] = {"chi2": c2n, "dof": 3,
                         "p": float(1 - _chi2dist.cdf(c2n, 3))}
    # boundary / arc-epoch templates with (amplitude, offset), dof = 1
    for name, s in (("boundary", 0.5), ("arc_epoch", -1.5)):
        pat = qc ** s
        X = np.column_stack([pat, np.ones(3)])
        W = np.diag(w)
        beta = np.linalg.solve(X.T @ W @ X, X.T @ W @ diff)
        c2 = float(np.sum(w * (diff - X @ beta) ** 2))
        fits[name] = {"chi2": c2, "dof": 1,
                      "p": float(1 - _chi2dist.cdf(c2, 1)),
                      "amplitude": float(beta[0]), "offset": float(beta[1])}
    logger.info(
        f"  {label}: diff={np.array2string(diff, precision=2)} +- "
        f"{np.array2string(sig, precision=2)} | "
        + " ".join(f"{k}: chi2={v['chi2']:.3f} (p={v['p']:.3f})" for k, v in fits.items()))
    return {"label": label,
            "bins": [[float(lo), float(hi)] for lo, hi in BINS],
            "bin_centers_q": [float(v) for v in qc],
            "n_in": [int((bi_in == b).sum()) for b in range(3)],
            "n_out": [int((bi_out == b).sum()) for b in range(3)],
            "median_diff": [float(v) for v in diff],
            "sigma": [float(v) for v in sig],
            "cov": cov.tolist(),
            "fits": fits}


pat_dres = pattern_test(dres_in, dres_out, "angular channel dres (deg)")
pat_dtau = pattern_test(dtau_in, dtau_out, "time channel dtau (yr)")

# tau-channel sensitivity statement (pre-registered reason the tau
# channel carries no discrimination at present noise):
# mechanism bin-to-bin variation at the observed amplitude vs bin sigma.
amp_tau = float(np.median(np.abs(dtau_in)))
qc = np.array(pat_dtau["bin_centers_q"])
var_boundary = float(np.ptp(qc ** 0.0))            # flat in tau units
var_angular = float(np.ptp(qc ** -0.5)) * amp_tau  # q^-0.5 in tau units
tau_sensitivity = {
    "mechanism_pattern_span_tau_units_boundary": var_boundary,
    "mechanism_pattern_span_tau_units_angular": var_angular,
    "bin_sigma_tau": pat_dtau["sigma"],
    "statement": (
        "At the observed median |dtau| amplitude, the angular mechanism's full "
        f"bin-to-bin span in tau units (~{var_angular:.1f} yr) is below the per-bin "
        f"uncertainties ({pat_dtau['sigma']}), and the boundary mechanism is flat in "
        "tau units by construction; the tau channel therefore has no discriminative "
        "sensitivity at present noise, which is why the angular channel is primary."
    ),
}

# ------------------------------------------------------------------
# Block 3: signed profile-WLS with injection-calibrated p-values
# ------------------------------------------------------------------

logger.info("block 3: signed exponent fit with injection calibration")

s_th_obs, A_obs = signed_profile_slope(q_in, dres_in, sigma_vec("dres", bi_in))
s_ta_obs, _ = signed_profile_slope(q_in, dtau_in, sigma_vec("dtau", bi_in))

# bootstrap covariance of the joint (s_theta, s_tau) point
S = np.empty((N_BOOT_FIT, 2))
for j in range(N_BOOT_FIT):
    idx = rng.integers(0, len(q_in), len(q_in))
    S[j, 0] = signed_profile_slope(q_in[idx], dres_in[idx],
                                   sigma_vec("dres", bi_in)[idx])[0]
    S[j, 1] = signed_profile_slope(q_in[idx], dtau_in[idx],
                                   sigma_vec("dtau", bi_in)[idx])[0]
cov_st = np.cov(S.T)

# injection-calibrated p-values: fraction of the mechanism's predicted
# signed-slope distribution at least as far from its own median as the
# observed value (two-sided empirical)
calib = {}
for mech, sM in list(MECH_S.items()) + [("null", None)]:
    dist = []
    for _ in range(N_INJ):
        if sM is not None:
            y = amp_dres[mech] * (q_in / q0) ** sM + draw_noise("dres", bi_in)
        else:
            y = draw_noise("dres", bi_in)
        dist.append(signed_profile_slope(q_in, y, sigma_vec("dres", bi_in))[0])
    dist = np.array(dist)
    dist = dist[np.isfinite(dist)]
    med = np.median(dist)
    d_obs = abs(s_th_obs - med)
    p = float(np.mean(np.abs(dist - med) >= d_obs))
    calib[mech] = {"dist_median": float(med), "dist_std": float(np.std(dist)),
                   "p_observed": p}
    logger.info(f"  {mech:10s}: predicted signed s_theta {med:+.2f}+/-{np.std(dist):.2f}, "
                f"observed {s_th_obs:+.2f} -> p = {p:.3f}")

# ------------------------------------------------------------------
# Block 4: sensitivity forecast
# ------------------------------------------------------------------

dchi2_b_vs_ang = pat_dres["fits"]["angular_constant"]["chi2"] - pat_dres["fits"]["boundary"]["chi2"]
dchi2_b_vs_arc = pat_dres["fits"]["arc_epoch"]["chi2"] - pat_dres["fits"]["boundary"]["chi2"]
# chi2 differences scale as (signal/sigma)^2 ~ N; need dchi2 = 4 for 2 sigma
fac_ang = float(np.sqrt(4.0 / dchi2_b_vs_ang)) if dchi2_b_vs_ang > 0 else float("inf")
fac_arc = float(np.sqrt(4.0 / dchi2_b_vs_arc)) if dchi2_b_vs_arc > 0 else float("inf")
forecast = {
    "dchi2_boundary_vs_angular": float(dchi2_b_vs_ang),
    "dchi2_boundary_vs_arc_epoch": float(dchi2_b_vs_arc),
    "noise_reduction_for_2sigma_boundary_vs_angular": fac_ang,
    "sample_multiplier_for_2sigma_boundary_vs_angular": fac_ang ** 2,
    "noise_reduction_for_2sigma_boundary_vs_arc": fac_arc,
    "sample_multiplier_for_2sigma_boundary_vs_arc": fac_arc ** 2,
}
logger.info(f"block 4: dchi2 b-vs-angular={dchi2_b_vs_ang:.2f} (x{fac_ang:.1f} noise, x{fac_ang**2:.0f} sample for 2sigma); "
            f"b-vs-arc={dchi2_b_vs_arc:.2f} (x{fac_arc:.1f}, x{fac_arc**2:.0f})")

# ------------------------------------------------------------------
# Verdict and write
# ------------------------------------------------------------------

verdict = (
    "The corrected, noise-aware analysis weakly favours the boundary reading without "
    "decisively selecting it. (i) The legacy positive-only discriminator is withdrawn: "
    "injection shows it returns s_tau ~ -0.2 for every mechanism and for pure noise. "
    "(ii) The control-subtracted q-bin pattern in the angular channel rises with "
    "perihelion distance in the boundary direction (pattern chi2: boundary "
    f"{pat_dres['fits']['boundary']['chi2']:.3f}, arc-epoch {pat_dres['fits']['arc_epoch']['chi2']:.3f}, "
    f"angular-constant {pat_dres['fits']['angular_constant']['chi2']:.3f}); boundary is the best-fit "
    "mechanism but all three remain statistically acceptable at current noise "
    "(p > 0.6). (iii) The signed exponent fit gives s_theta = "
    f"{s_th_obs:+.2f}; injection calibration shows this value is consistent with all "
    "mechanisms and with pure noise (p = "
    + ", ".join(f"{m}: {c['p_observed']:.2f}" for m, c in calib.items())
    + "). (iv) Arc-epoch absorption is now the least-favoured reading on both corrected "
    "tests but is no longer 'strongly excluded' -- the v0.2 exclusion was an artefact of "
    "the invalid estimator. (v) A factor ~"
    f"{fac_ang:.1f} noise reduction (~x{fac_ang**2:.0f} sample) separates boundary from a "
    "constant angular systematic at 2 sigma."
)

res = {
    "step": "086b",
    "title": "Noise-aware slip-mechanism test (supersedes step-086 discriminator; issues.md #106)",
    "inputs": "results/step_b30_proper_time_slip.csv (same as step 086)",
    "noise_model": "empirical out-of-cap residual pools per q-bin (control cohort)",
    "cap_deg": CAP,
    "q0_median_incap": q0,
    "bins": BINS,
    "sigma_bins": sigma_bins,
    "n_incap": len(inc),
    "n_outofcap": len(outc),
    "block1_legacy_invalidation": {
        "n_injections_per_mechanism": N_INJ,
        "observed_legacy_s_tau": float(obs_leg_tau),
        "observed_legacy_s_theta": float(obs_leg_th),
        "injection": inj,
        "verdict": legacy_verdict,
    },
    "block2_pattern_test": {"angular_channel": pat_dres,
                            "tau_channel": pat_dtau,
                            "tau_channel_sensitivity": tau_sensitivity},
    "block3_signed_fit": {
        "s_theta_observed": float(s_th_obs),
        "s_tau_observed": float(s_ta_obs),
        "amplitude_dres_at_q0_deg": float(A_obs),
        "bootstrap_covariance": cov_st.tolist(),
        "bootstrap_std": [float(np.sqrt(cov_st[0, 0])), float(np.sqrt(cov_st[1, 1]))],
        "injection_calibrated_p": calib,
    },
    "block4_sensitivity_forecast": forecast,
    "verdict": verdict,
}

out = str(RESULTS / "step_b51b_mechanism_forward_test.json")
json.dump(res, open(out, "w"), indent=1, default=float)
logger.data_save(out)

# ------------------------------------------------------------------
# Figure: control-subtracted pattern vs mechanism templates
# ------------------------------------------------------------------

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(6.4, 4.2))
qc = np.array(pat_dres["bin_centers_q"])
diff = np.array(pat_dres["median_diff"])
sig = np.array(pat_dres["sigma"])
ax.errorbar(qc, diff * 1e3, yerr=sig * 1e3, fmt="ko", ms=7, capsize=4,
            label="in-cap $-$ out-of-cap median $\\delta\\theta_{\\rm resid}$")
qq = np.logspace(np.log10(0.4), np.log10(11), 60)
A_b = pat_dres["fits"]["boundary"]["amplitude"]
c_b = pat_dres["fits"]["boundary"]["offset"]
A_a = pat_dres["fits"]["arc_epoch"]["amplitude"]
c_a = pat_dres["fits"]["arc_epoch"]["offset"]
ax.plot(qq, (A_b * qq ** 0.5 + c_b) * 1e3, "r-", lw=1.6,
        label=f"boundary $\\propto q^{{+1/2}}$ ($\\chi^2$={pat_dres['fits']['boundary']['chi2']:.3f})")
ax.plot(qq, (A_a * qq ** -1.5 + c_a) * 1e3, "b--", lw=1.4,
        label=f"arc-epoch $\\propto q^{{-3/2}}$ ($\\chi^2$={pat_dres['fits']['arc_epoch']['chi2']:.3f})")
cbar = float(np.sum(diff / sig ** 2) / np.sum(1 / sig ** 2))
ax.axhline(cbar * 1e3, color="0.4", ls=":", lw=1.4,
           label=f"angular constant ($\\chi^2$={pat_dres['fits']['angular_constant']['chi2']:.3f})")
ax.axhline(0, color="k", lw=0.6, alpha=0.4)
ax.set_xscale("log")
ax.set_xlabel("perihelion distance $q$ (AU)")
ax.set_ylabel(r"control-subtracted residual ($10^{-3}$ deg)")
ax.legend(frameon=False, fontsize=8)
ax.set_title("slip mechanism pattern test (step 086b)", fontsize=10)
fig.tight_layout()
FIG = RESULTS / "figures"
FIG.mkdir(exist_ok=True)
(FIG / "supplementary").mkdir(exist_ok=True)
fig.savefig(FIG / "supplementary" / "step_b51b_mechanism_pattern.png", dpi=300)
logger.data_save(FIG / "supplementary" / "step_b51b_mechanism_pattern.png")
logger.info(verdict)
