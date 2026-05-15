import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Sequence, Dict, Any, Tuple
from scipy.special import erfc
from scipy.optimize import least_squares
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.patheffects as pe

import os
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

# ---------------------------- USER CONFIG ----------------------------
# Provide profile files: either a list of CSVs or a glob pattern.


#PROFILE_FILES: Sequence[Path] = sorted(Path(".").glob("IHPV6_*_line*_probe.csv"))

# Or explicitly:
# PROFILE_FILES = [Path("IHPV12_2_line1.csv"), Path("IHPV12_2_line2.csv"), Path("IHPV12_4_line1.csv"),
#                   Path("IHPV12_c_big.csv")] #Path("IHPV12a_line1.csv"), Path("IHPV12a_line2.csv"),
PROFILE_FILES = [
    Path("IHPV14_a_line1.csv"), Path("IHPV14_a_line2.csv"),
    Path("IHPV12_2_line1.csv"), Path("IHPV12_2_line2.csv"),
    Path("IHPV12_4_line1.csv"), Path("IHPV12_c_big.csv"),
    Path("IHPV6_2a_line1.csv"), Path("IHPV6_6a_line1.csv"),
    Path("IHPV6_6a_line1_SIMS.csv"),
]
OUTDIR = Path("multi_profile_fits_all")
OUTDIR.mkdir(parents=True, exist_ok=True)

RESTRICT_TO_X_UM = None   # e.g., 125.0 to fit only x ≤ 125 µm; or None to use all
N_QUAD = 200           # Quadrature points for the integral (160–240 is usually plenty)
NMC = 1000             # Monte Carlo re-fits per profile (increase for tighter intervals)

# Priors common to all profiles (except Cs1 which will be set to each profile’s lowest S_ppm)
# ---------- group-specific configs ----------
GROUP_CFG = {
    "IHPV6":  dict(T_MAX=2750.0, C_INIT_MU=4000.0, C_INIT_SIG=300.0, CS0_MU=4000.0, CS0_SIG=300.0),
    "IHPV12": dict(T_MAX=6000.0, C_INIT_MU=4000.0, C_INIT_SIG=300.0, CS0_MU=4000.0, CS0_SIG=300.0),
    "IHPV14": dict(T_MAX=1100.0, C_INIT_MU=4000.0, C_INIT_SIG=300.0, CS0_MU=4000.0, CS0_SIG=300.0),
}
GROUP_COLORS = {"IHPV6": "tab:blue", "IHPV12": "tab:orange", "IHPV14": "tab:green"}

def detect_group(stem: str) -> str:
    s = stem.upper()
    for g in GROUP_CFG.keys():
        if s.startswith(g):
            return g
    return "UNKNOWN"

# ---------------------------- HELPERS ----------------------------
def pick(df: pd.DataFrame, *cands) -> Tuple[str, np.ndarray]:
    """Find first column in df matching cands (case-insensitive allowed)."""
    for c in cands:
        if c in df.columns:
            return c, df[c].to_numpy(dtype=float)
    norm = {c.lower().strip(): c for c in df.columns}
    for c in cands:
        key = c.lower().strip()
        if key in norm:
            col = norm[key]
            return col, df[col].to_numpy(dtype=float)
    raise KeyError(f"Could not find any of {cands}. Available: {list(df.columns)}")

def load_profile(csv_path: Path, restrict_to_x_um: float | None = None) -> Dict[str, Any]:
    df = pd.read_csv(csv_path)
    x_name, x_raw = pick(df, "distance","Distance","x","X","position_um","pos_um","um","microns","Position")
    _,       y    = pick(df, "S_ppm","S","S (ppm)","S_ppm_avg","S_ppm_mean","S_ppm_meas")
    try:
        _,   ysig = pick(df, "S_err","S_ppm_err","S (ppm) 1σ","S_1sig","S_sigma","S_std","S_ppm_std")
    except KeyError:
        ysig = np.maximum(0.05*np.abs(y), 1.0)  # fallback 5%

    # Units → microns by name or magnitude
    lab = str(x_name).lower()
    if ("um" in lab) or ("micron" in lab):
        scale_to_m, unit = 1e-6, "µm"
    else:
        span = float(np.nanmax(x_raw) - np.nanmin(x_raw))
        scale_to_m, unit = (1e-6, "µm (assumed)") if (0.1 < span < 1e5) else (1.0, "m (assumed)")

    x_m = x_raw * scale_to_m

    if restrict_to_x_um is not None and "µm" in unit:
        msel = x_raw <= restrict_to_x_um
        x_m, y, ysig = x_m[msel], y[msel], ysig[msel]

    m = np.isfinite(x_m) & np.isfinite(y) & np.isfinite(ysig)
    x_m, y, ysig = x_m[m], y[m], ysig[m]
    ordr = np.argsort(x_m)
    x_m, y, ysig = x_m[ordr], y[ordr], ysig[ordr]

    lowest_S = float(df["S_ppm"].min(skipna=True))
    return dict(
        df=df, x_m=x_m, y=y, ysig=ysig, unit=unit, lowest_S=lowest_S, csv_path=csv_path
    )

def C_profile_semiinf_linear(D, C_init, Cs0, Cs1, x0, x_eval_m, T, nquad=N_QUAD):
    """
    Semi-infinite solution at t = T for Cs(t) = Cs0 + (Cs1-Cs0)*t/T on 0<=t<=T.
    C(x,T) = C_init + (Cs0 - C_init) erfc(x/(2√(DT))) + ((Cs1 - Cs0)/T) ∫_0^T erfc(x/(2√(Du))) du
    """
    x = np.asarray(x_eval_m, dtype=float) - x0

    DT = max(D*T, 1e-300)
    term0 = (Cs0 - C_init) * erfc(x / (2.0*np.sqrt(DT)))

    # Gauss–Legendre quadrature for u ∈ [0, T]
    nodes, wts = np.polynomial.legendre.leggauss(nquad)
    u = 0.5*(nodes + 1.0) * T
    w = 0.5*T * wts

    arg = x[:, None] / (2.0*np.sqrt(D*(u[None, :] + 1e-300)))
    integral = np.sum(erfc(arg) * w[None, :], axis=1)
    term1 = ((Cs1 - Cs0) / T) * integral
    return C_init + term0 + term1

def fit_one_profile(profile: Dict[str, Any],
                    C_init_mu, C_init_sig,
                    Cs0_mu, Cs0_sig,
                    Cs1_sig,
                    t_max) -> Dict[str, Any]:
    x_m, y, ysig = profile["x_m"], profile["y"], profile["ysig"]
    # Per-profile Cs1 prior = lowest S (as requested)
    Cs1_mu = profile["lowest_S"]

    def residuals(theta):
        # theta = [log10D, log10T, x0, C_init, Cs0, Cs1]
        lD, lT, x0, Ci, C0, C1 = theta
        D, T = 10**lD, 10**lT
        ymod = C_profile_semiinf_linear(D, Ci, C0, C1, x0, x_m, T, nquad=N_QUAD-40)
        res  = (ymod - y)/np.maximum(ysig, 1.0)
        pri  = np.array([(Ci - C_init_mu)/C_init_sig,
                         (C0 - Cs0_mu)/Cs0_sig,
                         (C1 - Cs1_mu)/Cs1_sig])
        return np.concatenate([res, pri])

    log10T_max = np.log10(t_max)
    theta0 = np.array([-14.0, np.log10(min(600.0, t_max)), 0.0, C_init_mu, Cs0_mu, Cs1_mu], float)
    x0_min, x0_max = -10e-6, 10e-6

    bounds = (
        np.array([-20.0,  0.0,   x0_min, 2000.0, 2000.0,  500.0]),     # min
        np.array([ -8.0, log10T_max, x0_max, 5000.0, 5000.0, 5000.0])   # max (T ≤ T_MAX)
    )
    res = least_squares(residuals, theta0, bounds=bounds, method="trf", max_nfev=400)

    lD, lT, x0, Ci, C0, C1 = res.x
    D, T = 10**lD, 10**lT
    y_best = C_profile_semiinf_linear(D, Ci, C0, C1, x0, x_m, T, nquad=N_QUAD)

    nd = len(y) + 3
    k  = len(res.x)
    chi2 = float(np.sum(res.fun**2))
    dof  = max(nd - k, 1)
    chi2_red = chi2 / dof
    wRMSE = float(np.sqrt(np.mean(((y_best - y)/np.maximum(ysig,1.0))**2)))

    # --------- Monte Carlo re-fits ---------
    rng = np.random.default_rng(7)
    samples = []
    for _ in range(NMC):
        y_s   = rng.normal(y,  np.maximum(ysig, 1.0))
        Ci_s  = rng.normal(C_init_mu, C_init_sig)
        C0_s  = rng.normal(Cs0_mu, Cs0_sig)
        C1_s  = rng.normal(Cs1_mu, Cs1_sig)

        def res_mc(th):
            lD_, lT_, x0_, Ci_, C0_, C1_ = th
            D_, T_ = 10**lD_, 10**lT_
            ym = C_profile_semiinf_linear(D_, Ci_, C0_, C1_, x0_, x_m, T_, nquad=N_QUAD-80)
            rr = (ym - y_s) / np.maximum(ysig, 1.0)
            pri = np.array([(Ci_ - Ci_s)/C_init_sig, (C0_ - C0_s)/Cs0_sig, (C1_ - C1_s)/Cs1_sig])
            return np.concatenate([rr, pri])

        try:
            rmc = least_squares(res_mc, res.x, bounds=bounds, method="trf", max_nfev=250)
            samples.append(rmc.x)
        except Exception:
            pass

    samples = np.array(samples) if len(samples) else np.zeros((0, len(res.x)))
    # percentiles
    def pct(arr, p): return np.nanpercentile(arr, p, axis=0) if arr.size else np.full(len(res.x), np.nan)
    p16, p50, p84 = pct(samples, 16), pct(samples, 50), pct(samples, 84)

    return dict(
        res=res, theta=res.x, bounds=bounds,
        best=dict(log10D=lD, D=D, log10T=lT, T=T, x0=x0, C_init=Ci, Cs0=C0, Cs1=C1),
        y_best=y_best, chi2_red=chi2_red, wRMSE=wRMSE,
        samples=samples, p16=p16, p50=p50, p84=p84
    )

def make_per_profile_plots_and_tables(profile: Dict[str, Any], fit: Dict[str, Any], outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    name = profile["csv_path"].stem
    x_m, y, ysig = profile["x_m"], profile["y"], profile["ysig"]

    # --- Main fit curve plot
    x_plot = np.linspace(x_m.min(), x_m.max(), 400)
    b = fit["best"]
    y_plot = C_profile_semiinf_linear(b["D"], b["C_init"], b["Cs0"], b["Cs1"], b["x0"], x_plot, b["T"], nquad=N_QUAD)
    plt.figure(figsize=(7,5))
    plt.errorbar(x_m/1e-6, y, yerr=ysig, fmt='o', linestyle='none', color="k", label="data")
    plt.plot(x_plot/1e-6, y_plot, color="C1", lw=2.5, label=f'fit (log10D={b["log10D"]:.3f}, T≈{10**b["log10T"]:.0f} s)')
    plt.title(f"{name} | fit")
    plt.xlabel("Distance [µm]"); plt.ylabel("S (ppm)")
    plt.legend(frameon=False); plt.tight_layout()
    plt.savefig(outdir / f"{name}_fit.png", dpi=200)
    plt.show()

    # --- Spaghetti plot from MC
    S = fit["samples"]
    if S.size:
        idx = np.random.default_rng(0).choice(len(S), size=min(200, len(S)), replace=False)
        plt.figure(figsize=(7,5))
        for th in S[idx]:
            lD, lT, xx0, Ci, C0, C1 = th
            ym = C_profile_semiinf_linear(10**lD, Ci, C0, C1, xx0, x_plot, 10**lT, nquad=N_QUAD-80)
            plt.plot(x_plot/1e-6, ym, alpha=0.08, lw=1.0, color="C0")
        plt.plot(x_plot/1e-6, y_plot, color="C1", lw=2.5, label="best-fit")
        plt.errorbar(x_m/1e-6, y, yerr=ysig, fmt='o', linestyle='none', color="k", label="data")
        plt.title(f"{name} | MC ensemble")
        plt.xlabel("Distance [µm]"); plt.ylabel("S (ppm)")
        plt.legend(frameon=False); plt.tight_layout()
        plt.savefig(outdir / f"{name}_mc_spaghetti.png", dpi=200)
        plt.show()

        # Distributions
        log10D_arr = S[:,0]; D_arr = 10**log10D_arr
        T_arr = 10**S[:,1]
        fig, axes = plt.subplots(1, 2, figsize=(10,4))
        # log10D
        ax = axes[0]
        ax.hist(log10D_arr, bins=30, alpha=0.75, edgecolor="black")
        d16,d50,d84 = np.percentile(log10D_arr,[16,50,84])
        ax.axvline(d50, color="k", ls="--", label=f"median={d50:.3f}")
        ax.axvspan(d16, d84, color="k", alpha=0.15, label="16–84%")
        ax.axvline(b["log10D"], color="C1", ls="-", label=f"best={b['log10D']:.3f}")
        ax.set_xlabel("log10 D (m²/s)"); ax.set_ylabel("count"); ax.set_title("MC: log10 D"); ax.legend(frameon=False)
        # T
        ax = axes[1]
        bins_T = min(30, max(6, len(T_arr)//4))
        ax.hist(T_arr, bins=bins_T, alpha=0.75, edgecolor="black")
        t16,t50,t84 = np.percentile(T_arr,[16,50,84])
        ax.axvline(t50, color="k", ls="--", label=f"median={t50:.0f} s")
        ax.axvspan(t16, t84, color="k", alpha=0.15, label="16–84%")
        ax.axvline(10**b["log10T"], color="C1", ls="-", label=f"best={10**b['log10T']:.0f} s")
        ax.set_xlabel("T (s)"); ax.set_ylabel("count"); ax.set_title("MC: T"); ax.legend(frameon=False)
        plt.tight_layout()
        plt.savefig(outdir / f"{name}_mc_distributions.png", dpi=200)
        plt.show()

        # Save MC samples
        pd.DataFrame({
            "log10D": log10D_arr, "D_m2_s": D_arr,
            "log10T": S[:,1], "T_s": T_arr,
            "x0_m":   S[:,2],
            "C_init_ppm": S[:,3],
            "Cs0_ppm":    S[:,4],
            "Cs1_ppm":    S[:,5],
        }).to_csv(outdir / f"{name}_mc_samples.csv", index=False)

    # Per-profile summary row + CSV
    p16, p50, p84 = fit["p16"], fit["p50"], fit["p84"]
    summary = pd.DataFrame({
        "Parameter": ["log10D","D (m^2/s)","log10T","T (s)","x0 (m)","C_init (ppm)","Cs0 (ppm)","Cs1 (ppm)","chi2_red","wRMSE"],
        "Best":      [b["log10D"], b["D"], b["log10T"], b["T"], b["x0"], b["C_init"], b["Cs0"], b["Cs1"], fit["chi2_red"], fit["wRMSE"]],
        "p16":       [p16[0],      10**p16[0], p16[1],   10**p16[1], p16[2], p16[3], p16[4], p16[5], np.nan, np.nan],
        "p84":       [p84[0],      10**p84[0], p84[1],   10**p84[1], p84[2], p84[3], p84[4], p84[5], np.nan, np.nan],
    })
    summary.to_csv(outdir / f"{name}_summary.csv", index=False)

# ---------------------------- MAIN LOOP ----------------------------
all_rows = []
summaries = []   # collect for the multi-panel summary
for csv in PROFILE_FILES:
    group = detect_group(csv.stem)
    cfg = GROUP_CFG.get(group, GROUP_CFG["IHPV6"])  # default fallback if unknown

    # Load profile (your existing loader)
    prof = load_profile(csv, restrict_to_x_um=RESTRICT_TO_X_UM)

    # Fit with group-specific priors & T_MAX.
    fit  = fit_one_profile(
        prof,
        C_init_mu=cfg["C_INIT_MU"], C_init_sig=cfg["C_INIT_SIG"],
        Cs0_mu=cfg["CS0_MU"], Cs0_sig=cfg["CS0_SIG"],
        Cs1_sig=300.0,         # keep your Cs1 prior width; Cs1_mu comes from lowest_S per file
        t_max=cfg["T_MAX"]
    )
    summaries.append({
        "name": csv.stem,
        "group": group,
        "color": GROUP_COLORS.get(group, "gray"),
        "profile": prof,  # contains x_m, y, ysig, unit, etc.
        "fit": fit  # contains best params + MC samples
    })

    # Save plots and per-profile tables as before
    subdir = OUTDIR / csv.stem
    make_per_profile_plots_and_tables(prof, fit, subdir)

    # Add to comparison table
    b = fit["best"]; p16, p50, p84 = fit["p16"], fit["p50"], fit["p84"]
    all_rows.append({
        "profile": csv.stem,
        "group": group,
        "lowest_S_ppm": prof["lowest_S"],
        "log10D_best": b["log10D"], "log10D_p16": p16[0], "log10D_p84": p84[0],
        "D_best": b["D"], "D_p16": 10**p16[0], "D_p84": 10**p84[0],
        "T_best": b["T"], "T_p16": 10**p16[1], "T_p84": 10**p84[1],
        "x0_best_m": b["x0"], "chi2_red": fit["chi2_red"], "wRMSE": fit["wRMSE"]
    })


def make_multi_panel_summary(summaries, outpath: Path,
                             ncols: int = 3,
                             show_mc_ribbon: bool = True,
                             max_mc_curves: int = 150):
    """
    Build a grid of panels, one per profile:
      • black points with error bars = data
      • colored line = best-fit curve (group color)
      • optional faint ribbon = 16–84% band from MC samples
    Saves a high-DPI PNG to `outpath`.
    """
    if not summaries:
        return

    # ----- Layout
    N = len(summaries)
    ncols = max(1, ncols)
    nrows = (N + ncols - 1) // ncols

    # ----- Global axis ranges for consistent scales across panels
    all_x_um = []
    all_y    = []
    for s in summaries:
        x_m = s["profile"]["x_m"]
        y   = s["profile"]["y"]
        all_x_um.append(x_m/1e-6)
        all_y.append(y)
    x_min = float(np.nanmin([a.min() for a in all_x_um]))
    x_max = float(np.nanmax([a.max() for a in all_x_um]))
    y_min = float(np.nanmin([a.min() for a in all_y]))
    y_max = float(np.nanmax([a.max() for a in all_y]))

    # 5% padding
    xr = x_max - x_min
    yr = y_max - y_min
    xpad = 0.05 * xr if xr > 0 else 1.0
    ypad = 0.05 * yr if yr > 0 else 1.0
    xlim = (x_min - xpad, x_max + xpad)
    ylim = (max(0.0, y_min - ypad), y_max + ypad)

    # ----- Figure
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(4.2*ncols, 3.6*nrows),
        sharex=True, sharey=True
    )
    axes = np.atleast_1d(axes).ravel()

    # Panel labels: (a), (b), ...
    def panel_label(i):
        return f"({chr(ord('a') + i)})"

    # ----- Plot each profile
    for i, s in enumerate(summaries):
        ax = axes[i]
        prof = s["profile"]
        fit  = s["fit"]
        name = s["name"]
        color = s["color"]

        x_m  = prof["x_m"]
        y    = prof["y"]
        ysig = prof["ysig"]

        # Best-fit curve on a dense grid spanning this panel’s x-range
        x_plot = np.linspace(x_m.min(), x_m.max(), 400)
        b = fit["best"]
        y_plot = C_profile_semiinf_linear(
            b["D"], b["C_init"], b["Cs0"], b["Cs1"], b["x0"],
            x_plot, b["T"], nquad=N_QUAD
        )

        # Optional MC ribbon (16–84%)
        # Optional MC band + median curve + (optional) model-uncertainty error bars at data x
        if show_mc_ribbon and fit["samples"].size:
            S = fit["samples"]
            # Subsample so plotting stays fast
            if len(S) > max_mc_curves:
                sel = np.random.default_rng(0).choice(len(S), size=max_mc_curves, replace=False)
                S = S[sel]

            # Evaluate model for each sampled theta on a dense grid
            Ystack = []
            for th in S:
                lD, lT, xx0, Ci, C0, C1 = th
                ym = C_profile_semiinf_linear(10 ** lD, Ci, C0, C1, xx0, x_plot, 10 ** lT,
                                              nquad=max(40, N_QUAD - 100))
                Ystack.append(ym)
            Ystack = np.asarray(Ystack)  # shape: (nsamp, nx)

            # Percentile bands on the grid
            y16 = np.nanpercentile(Ystack, 16, axis=0)
            y50 = np.nanpercentile(Ystack, 50, axis=0)  # median curve
            y84 = np.nanpercentile(Ystack, 84, axis=0)

            # Shaded band + median curve
            ax.fill_between(x_plot / 1e-6, y16, y84, alpha=0.28, color=color, linewidth=0, zorder=1)
            ax.plot(x_plot / 1e-6, y50, color=color, lw=1.6, ls="--", zorder=2, label="median fit")

            # OPTIONAL: model-uncertainty error bars at the data x positions (not data errors)
            # Interpolate the 16/50/84% curves to x at data points
            try:
                from scipy.interpolate import interp1d
                f16 = interp1d(x_plot, y16, kind="linear", bounds_error=False, fill_value="extrapolate")
                f50 = interp1d(x_plot, y50, kind="linear", bounds_error=False, fill_value="extrapolate")
                f84 = interp1d(x_plot, y84, kind="linear", bounds_error=False, fill_value="extrapolate")

                y16_d = f16(x_m)
                y50_d = f50(x_m)
                y84_d = f84(x_m)

                # symmetric positive error components around median fit
                ylo = np.clip(y50_d - y16_d, 0, None)
                yhi = np.clip(y84_d - y50_d, 0, None)

                # Draw slender vertical bars for model CI at the data x (distinct from data errors)
                ax.errorbar(x_m / 1e-6, y50_d, yerr=[ylo, yhi],
                            fmt='none', elinewidth=1.2, ecolor=color, alpha=0.9, zorder=3,
                            capsize=0, label=None)
            except Exception:
                pass

        # Data + best fit
        ax.errorbar(x_m/1e-6, y, yerr=ysig, fmt='o', ms=4.5,
                    mfc='white', mec='black', mew=0.8, ecolor='black',
                    linestyle='none', color='black', label="data")
        ax.plot(x_plot/1e-6, y_plot, color=color, lw=2.2,
                label=f"fit, log10D={b['log10D']:.2f}, T≈{10**b['log10T']:.0f}s")

        # Title & small panel label
        GROUP_LABELS = {
            "IHPV14": "r = 0.25 MPa/s",
            "IHPV12": "r = 0.055 MPa/s",
            "IHPV6": "r = 0.1 MPa/s",
        }

        row = i // ncols
        rate_text = GROUP_LABELS.get(s["group"], s["group"])
        panel_text = f"{panel_label(i)} {name}\n{rate_text}"
        # or, if you also want the profile name:
        # panel_text = f"{panel_label(i)} {name}\n{GROUP_LABELS.get(s['group'], s['group'])}"

        if row < 2:
            ax.text(
                0.03, 0.97, panel_text,
                transform=ax.transAxes,
                ha="left", va="top",
                fontsize=10,
                fontweight="bold",
                linespacing=1.15
            )
        else:
            ax.text(
                0.03, 0.04, panel_text,
                transform=ax.transAxes,
                ha="left", va="bottom",
                fontsize=10,
                fontweight="bold",
                linespacing=1.15
            )
        ax.set_xlim(*xlim); ax.set_ylim(*ylim)
        ax.grid(False)

        # ---- Inset: distribution of log10 D from MC samples (bottom-right) ----
        # ---- Inset: distribution of log10 D from MC samples (nudged upward) ----
        if fit["samples"].size:
            S = fit["samples"]
            log10D_arr = S[:, 0]

            # Robust x-limits
            x1, x99 = np.nanpercentile(log10D_arr, [1, 99])
            if not np.isfinite(x1) or not np.isfinite(x99) or (x1 == x99):
                x1, x99 = np.nanmin(log10D_arr), np.nanmax(log10D_arr)

            bins = min(30, max(8, int(np.sqrt(len(log10D_arr)))))

            # Create inset axes slightly ABOVE the previous position
            # (shift ~8% of the axes height upward)
            axins = inset_axes(
                ax, width="36%", height="36%", loc="lower right", borderpad=0.8,
                bbox_to_anchor=(0.0, 0.08, 1.0, 1.0),  # << upward nudge
                bbox_transform=ax.transAxes
            )

            # Histogram
            axins.hist(log10D_arr, bins=bins, alpha=0.75, edgecolor="black")

            # Best-fit & median markers
            best_l10D = fit["best"]["log10D"]
            med_l10D = float(np.nanmedian(log10D_arr))
            p16, p84 = np.nanpercentile(log10D_arr, [16, 84])
            sigma_p = 0.5 * (p84 - p16)

            # 16–84% band
            axins.axvspan(p16, p84, alpha=0.20, color="0.75", zorder=1)

            # Median line: thinner and less dominant
            med_line = axins.axvline(
                med_l10D,
                linestyle="--",
                linewidth=1.8,
                color="crimson",
                alpha=0.9,
                zorder=5
            )
            med_line.set_path_effects([
                pe.Stroke(linewidth=3.0, foreground="white"),
                pe.Normal()
            ])

            # Best-fit line: thicker, darker, plotted on top
            best_line = axins.axvline(
                best_l10D,
                linestyle="-",
                linewidth=3.0,
                color="black",
                zorder=6
            )
            best_line.set_path_effects([
                pe.Stroke(linewidth=4.8, foreground="white"),
                pe.Normal()
            ])

            # Tidy inset + annotated title
            axins.set_xlim(x1, x99)
            axins.set_yticks([])
            axins.tick_params(axis="x", labelsize=7)
            axins.set_xlabel(r"$\log_{10} D$", fontsize=7, labelpad=2)
            axins.set_title(rf"median ± dev: {med_l10D:.2f}±{sigma_p:.2f}", fontsize=7, pad=2)

    # Hide any unused axes
    for j in range(N, len(axes)):
        axes[j].axis("off")

    # ---- Shared axis labels (no figure title) ----
    fig.supxlabel("Distance [µm]", fontsize=11)
    fig.supylabel("S (ppm)", fontsize=11)

    GROUP_LABELS = {
        "IHPV14": "r = 0.25 MPa/s",
        "IHPV12": "r = 0.055 MPa/s",
        "IHPV6": "r = 0.1 MPa/s",
    }
    #
    # proxies, labels = [], []
    #
    # # Data points handle
    # proxies.append(Line2D([0], [0], marker='o', mec='black', mfc='white',
    #                       color='black', lw=0, markersize=5))
    # labels.append("data (±obs)")
    #
    # # One colored line per group with rate label
    # for g, col in GROUP_COLORS.items():
    #     proxies.append(Line2D([0], [0], color=col, lw=2.2))
    #     labels.append(GROUP_LABELS.get(g, g))
    #
    # # MC 16–84% band handle
    # proxies.append(Patch(facecolor='0.6', alpha=0.28, edgecolor='none'))
    # labels.append("fit 16–84% band")
    #
    # # ! Place legend first, then tighten layout with room at top
    # lg = fig.legend(
    #     proxies, labels,
    #     ncol=min(len(labels), 5),  # avoid over-wide legend that gets clipped
    #     loc="upper center",
    #     bbox_to_anchor=(0.5, 1.015),  # just above the axes area
    #     frameon=False,
    #     columnspacing=1.1,
    #     handlelength=2.6,
    #     handletextpad=0.5,
    #     borderaxespad=0.2
    # )
    #
    # # Reserve vertical space for the legend; then render
    # # (increase the top margin more if your legend still clips)
    # plt.tight_layout(rect=[0.0, 0.02, 1.0, 0.92])
    plt.tight_layout(rect=[0.0, 0.02, 1.0, 1.0])
    outpath.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.show()
# ---------------------------- COMPARISON PLOTS ----------------------------
def pos_errs(best, lo, hi):
    """Return non-negative (lower, upper) errors; handle NaN/swapped bounds robustly."""
    try:
        best = float(best); lo = float(lo); hi = float(hi)
    except Exception:
        return 0.0, 0.0
    if not (np.isfinite(best) and np.isfinite(lo) and np.isfinite(hi)):
        return 0.0, 0.0
    if lo > hi:  # swap if inverted
        lo, hi = hi, lo
    return max(0.0, best - lo), max(0.0, hi - best)

if all_rows:
    comp = pd.DataFrame(all_rows).sort_values("profile").reset_index(drop=True)
    comp.to_csv(OUTDIR / "comparison_summary.csv", index=False)

    # Group-specific scaling for T (left panel)
    SCALE_BY_GROUP = {"IHPV6": 0.1, "IHPV12": 0.055, "IHPV14": 0.25}
    GROUP_MARKERS = {"IHPV6": "o", "IHPV12": "s", "IHPV14": "D"}
    RATE_LABELS = {
        "IHPV6": "r = 0.1 MPa/s",
        "IHPV12": "r = 0.055 MPa/s",
        "IHPV14": "r = 0.25 MPa/s",
    }
    RATE_ORDER = ["IHPV12", "IHPV6", "IHPV14"]
    legend_handles = [
        Line2D(
            [0], [0],
            marker=GROUP_MARKERS[g],
            color=GROUP_COLORS[g],
            linestyle="none",
            markersize=8,
            label=RATE_LABELS[g]
        )
        for g in RATE_ORDER
    ]

    fig8, (axL, axR) = plt.subplots(1, 2, figsize=(11, 5))

    # ===== LEFT PANEL (your scaled T vs D + Zhang band) =====
    handled = set()
    for g in RATE_ORDER:
        sub = comp[comp["group"] == g]
        color = GROUP_COLORS.get(g, "gray")
        marker = GROUP_MARKERS.get(g, "o")
        s = SCALE_BY_GROUP.get(g, 1.0)

        for _, r in sub.iterrows():
            # Scale T and compute x-errors on scaled values
            T_best_s = float(r["T_best"]) * s
            T_p16_s = float(r["T_p16"]) * s
            T_p84_s = float(r["T_p84"]) * s
            x_lo, x_hi = pos_errs(T_best_s, T_p16_s, T_p84_s)

            # y-errors from D percentiles (linear space)
            y_lo, y_hi = pos_errs(r["D_best"], r["D_p16"], r["D_p84"])

            kwargs = {}
            if (x_lo + x_hi) > 0:
                kwargs["xerr"] = np.array([[x_lo], [x_hi]], dtype=float)
            if (y_lo + y_hi) > 0:
                kwargs["yerr"] = np.array([[y_lo], [y_hi]], dtype=float)

            axL.errorbar(
                T_best_s, float(r["D_best"]),
                fmt=marker, color=color, alpha=0.9, markersize=8,
                **kwargs
            )
        handled.add(g)

    # Horizontal band for Zhang et al. (2007): log10 D in [-11.85, -11.05]
    logD_lo, logD_hi = -11.85, -11.05
    D_lo, D_hi = (10 ** logD_lo), (10 ** logD_hi)
    axL.axhspan(D_lo, D_hi, facecolor="0.85", alpha=0.5, edgecolor="none", zorder=0)
    y_mid = (D_lo * D_hi) ** 0.5
    axL.text(0.02, y_mid, "Zhang et al. (2007)", transform=axL.get_yaxis_transform(),
             va="center", ha="left", fontsize=9)

    axL.set_xlabel("Pressure (MPa)")
    axL.set_ylabel("D (m²/s)")
    # axL.set_title("Fitted D vs scaled T (16–84%)")
    axL.legend(handles=legend_handles, frameon=False, title="Decompression rate")

    # ===== RIGHT PANEL (lowest_S_ppm vs radius) =====
    radius = {
        "IHPV14_a_line1": 380,
        "IHPV14_a_line2": 380,
        "IHPV12_2_line1": 220,
        "IHPV12_2_line2": 120,
        "IHPV12_4_line1": 204,
        "IHPV12_c_big": 579,
        "IHPV6_2a_line1_probe": 92,
        "IHPV6_6a_line1_probe": 56,
        "IHPV6_6a_line1_SIMS": 217,
    }
    # Adjust the column name below if needed
    comp["radius"] = comp["profile"].map(radius)

    xerr_um = 15
    yerr_ppm = 100

    for _, r in comp.iterrows():
        g = r["group"]
        color = GROUP_COLORS.get(g, "gray")
        marker = GROUP_MARKERS.get(g, "o")

        if pd.isna(r["radius"]):
            continue  # skip profiles with no match

        axR.errorbar(
            r["radius"], r["lowest_S_ppm"],
            xerr=[[xerr_um], [xerr_um]],
            yerr=[[yerr_ppm], [yerr_ppm]],
            fmt=marker, color=color, markersize=8, alpha=0.9
        )
    axR.set_xlabel("bubble r (um)")
    axR.set_ylabel("S at the interface (ppm)")
    panel_labels = ["(a)", "(b)"]

    for ax, lab in zip([axL, axR], panel_labels):
        ax.annotate(
            lab,
            xy=(0.02, 0.98),
            xycoords="axes fraction",
            ha="left",
            va="top",
            fontsize=12,
            fontweight="bold"
        )
    plt.savefig(OUTDIR / "Diffusivityandradius.png", dpi=300)
    plt.savefig(OUTDIR / "Diffusivityandradius.eps", format="eps", dpi=300)

    # ---- Side-by-side histograms by group (best values)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # Left: best log10D
    for g in RATE_ORDER:
        sub = comp[comp["group"] == g]
        if sub.empty:
            continue
        axes[0].hist(
            sub["log10D_best"],
            bins=min(10, max(5, len(sub))),
            alpha=0.6,
            edgecolor="black",
            color=GROUP_COLORS.get(g, "gray"),
            label=RATE_LABELS[g]
        )

    axes[0].set_xlabel("log10 D (m²/s)")
    axes[0].set_ylabel("count")
    axes[0].set_title("Profiles: best log10 D")
    axes[0].legend(frameon=False, title="Decompression rate")

    # Right: best T
    for g in RATE_ORDER:
        sub = comp[comp["group"] == g]
        if sub.empty:
            continue
        axes[1].hist(
            sub["T_best"],
            bins=min(10, max(5, len(sub))),
            alpha=0.6,
            edgecolor="black",
            color=GROUP_COLORS.get(g, "gray"),
            label=RATE_LABELS[g]
        )

    axes[1].set_xlabel("T (s)")
    axes[1].set_ylabel("count")
    axes[1].set_title("Profiles: best T")
    axes[1].legend(frameon=False, title="Decompression rate")
else:
    print("No profiles found to process.")

make_multi_panel_summary(
    summaries,
    OUTDIR / "summary_multi_panel_fits.eps",
    ncols=3,                 # tweak: 2–4 depending on how big you want panels
    show_mc_ribbon=True,     # turn off if you want only best-fit lines
    max_mc_curves=120        # keep similar to NMC for speed/consistency
)