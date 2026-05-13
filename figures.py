import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

from run_experiment import load_results
from analysis import find_peak_kappa


matplotlib.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


BAND_COLORS = {"theta": "#3A86FF", "beta": "#FF6B35", "gamma": "#D62839"}
BAND_LABELS = {"theta": "Theta (6 Hz)", "beta": "Beta (20 Hz)", "gamma": "Gamma (50 Hz)"}
WI_COLORS = {0.15: "#FFADAD", 0.35: "#D62839", 0.55: "#6D0E14"}
WI_LABELS = {
    0.15: r"$w_I = 0.15$ (low inhibition)",
    0.35: r"$w_I = 0.35$ (balanced)",
    0.55: r"$w_I = 0.55$ (high inhibition)",
}


def _arrays(band_results, metric, kappa_values):
    means = np.array([band_results[float(k)][f"{metric}_mean"] for k in kappa_values])
    sems = np.array([band_results[float(k)].get(f"{metric}_sem", 0.0) for k in kappa_values])
    return means, sems


def _save(fig, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved → {path}")


def fig1_order_parameter(results, outdir):
    kv = results["kappa_values"]
    pilot_r = results.get("pilot_r", np.array([]))

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for band in ("theta", "beta", "gamma"):
        if band not in results["bands"]:
            continue
        m, s = _arrays(results["bands"][band], "r_mean", kv)
        ax.plot(kv, m, color=BAND_COLORS[band], lw=2, label=BAND_LABELS[band])
        ax.fill_between(kv, m - s, m + s, color=BAND_COLORS[band], alpha=0.18)

    ax.axvline(1.0, color="gray", lw=0.8, ls="--", alpha=0.6)
    ax.set_xlabel(r"Coupling coefficient $\kappa$")
    ax.set_ylabel(r"Mean order parameter $\bar{r}$")
    ax.set_title("Figure 1 — Synchronisation vs. coupling")
    ax.set_xlim(kv[0], kv[-1])
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper left")

    if len(pilot_r) > 0 and "gamma" in results["bands"]:
        axin = ax.inset_axes([0.58, 0.08, 0.38, 0.42])
        n1000_r, _ = _arrays(results["bands"]["gamma"], "r_mean", kv)
        n_p = min(len(pilot_r), len(kv))
        axin.plot(kv[:n_p], n1000_r[:n_p], color=BAND_COLORS["gamma"],
                  lw=1.6, label="N = 1000")
        axin.plot(kv[:n_p], pilot_r[:n_p], color=BAND_COLORS["gamma"],
                  lw=1.6, ls="--", alpha=0.7, label="N = 100")
        axin.set_xlim(0, kv[-1])
        axin.set_ylim(0, 1.05)
        axin.set_xlabel(r"$\kappa$", fontsize=8)
        axin.set_ylabel(r"$\bar{r}$", fontsize=8)
        axin.tick_params(labelsize=8)
        axin.legend(fontsize=8, loc="upper left")
        axin.set_title("N comparison (gamma)", fontsize=8)

    _save(fig, os.path.join(outdir, "fig1_order_parameter.png"))


def fig2_entropy(results, outdir):
    kv = results["kappa_values"]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for band in ("theta", "beta", "gamma"):
        if band not in results["bands"]:
            continue
        m, s = _arrays(results["bands"][band], "H", kv)
        ax.plot(kv, m, color=BAND_COLORS[band], lw=2, label=BAND_LABELS[band])
        ax.fill_between(kv, m - s, m + s, color=BAND_COLORS[band], alpha=0.18)

    ax.axvline(1.0, color="gray", lw=0.8, ls="--", alpha=0.6)
    ax.set_xlabel(r"Coupling coefficient $\kappa$")
    ax.set_ylabel("Shannon entropy  H  (bits)")
    ax.set_title("Figure 2 — Signal entropy decreases monotonically\n"
                 "(confirms non-circular IPEI prerequisite)")
    ax.set_xlim(kv[0], kv[-1])
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper right")
    _save(fig, os.path.join(outdir, "fig2_entropy.png"))


def fig3_ipei(results, outdir):
    kv = results["kappa_values"]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))

    for band in ("theta", "beta", "gamma"):
        if band not in results["bands"]:
            continue
        m, s = _arrays(results["bands"][band], "ipei", kv)
        ax.plot(kv, m, color=BAND_COLORS[band], lw=2, label=BAND_LABELS[band])
        ax.fill_between(kv, m - s, m + s, color=BAND_COLORS[band], alpha=0.18)
        kp, _ = find_peak_kappa(kv, m)
        ax.axvline(kp, color=BAND_COLORS[band], lw=0.9, ls=":", alpha=0.8)

    ax.axvline(1.0, color="gray", lw=0.8, ls="--", alpha=0.6)
    ax.set_xlabel(r"Coupling coefficient $\kappa$")
    ax.set_ylabel(r"IPEI  =  $H \times \bar{r}$")
    ax.set_title("Figure 3 — Information Processing Efficiency Index\n"
                 "(inverted-U is emergent, not imposed)")
    ax.set_xlim(kv[0], kv[-1])
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper right")

    if "gamma" in results["bands"]:
        dr_vals = np.array([
            results["bands"]["gamma"][float(k)].get("dyn_range", np.nan)
            for k in kv
        ])
        ipei_g, _ = _arrays(results["bands"]["gamma"], "ipei", kv)
        valid = np.isfinite(dr_vals) & (dr_vals > 0)
        if valid.sum() >= 4:
            axin = ax.inset_axes([0.07, 0.07, 0.36, 0.40])
            r_val, p_val = pearsonr(ipei_g[valid], dr_vals[valid])
            axin.scatter(ipei_g[valid], dr_vals[valid],
                         color=BAND_COLORS["gamma"], s=28, alpha=0.85, zorder=3)
            z = np.polyfit(ipei_g[valid], dr_vals[valid], 1)
            xl = np.linspace(ipei_g[valid].min(), ipei_g[valid].max(), 50)
            axin.plot(xl, np.polyval(z, xl), color="k", lw=1.2, ls="--", alpha=0.7)
            axin.set_xlabel("IPEI", fontsize=8)
            axin.set_ylabel("Dynamic range (dB)", fontsize=8)
            axin.tick_params(labelsize=8)
            p_str = "p < 0.001" if p_val < 0.001 else f"p = {p_val:.3f}"
            axin.set_title(f"r = {r_val:.2f},  {p_str}", fontsize=8)

    _save(fig, os.path.join(outdir, "fig3_ipei.png"))


def fig4_peak_scatter(results, outdir):
    kv = results["kappa_values"]
    fig, ax = plt.subplots(figsize=(5.6, 4.5))

    ax.axhspan(0.55, 0.65, color="gray", alpha=0.15,
               label=r"Theoretical $r^* = 0.60 \pm 0.05$")
    ax.axhline(0.60, color="gray", lw=1.0, ls="--", alpha=0.7)

    for band in ("theta", "beta", "gamma"):
        if band not in results["bands"]:
            continue
        ipei_means, _ = _arrays(results["bands"][band], "ipei", kv)
        r_means, _ = _arrays(results["bands"][band], "r_mean", kv)
        kp, _ = find_peak_kappa(kv, ipei_means)
        r_at_peak = float(np.interp(kp, kv, r_means))
        ax.scatter(kp, r_at_peak, color=BAND_COLORS[band], s=140, zorder=5,
                   edgecolor="white", linewidth=1.5,
                   label=f"{BAND_LABELS[band]}  (κ={kp:.2f}, r̄={r_at_peak:.2f})")

    ax.set_xlabel(r"$\kappa_{\rm peak}$")
    ax.set_ylabel(r"$\bar{r}$  at  $\kappa_{\rm peak}$")
    ax.set_title("Figure 4 — Peak IPEI coincides with\nsynchronisation phase transition")
    ax.set_xlim(0.3, 2.0)
    ax.set_ylim(0.2, 0.95)
    ax.legend(loc="upper left", fontsize=9)
    _save(fig, os.path.join(outdir, "fig4_peak_scatter.png"))


def fig5_ei_sweep(results, outdir):
    kv = results["kappa_values"]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))

    for w_i in sorted(results["ei_sweep"].keys()):
        wd = results["ei_sweep"][w_i]
        m = np.array([wd[float(k)]["ipei_mean"] for k in kv])
        s = np.array([wd[float(k)]["ipei_sem"] for k in kv])
        color = WI_COLORS.get(w_i, "gray")
        label = WI_LABELS.get(w_i, f"w_I = {w_i}")
        ls = "--" if w_i != 0.35 else "-"
        lw = 2.5 if w_i == 0.35 else 1.8
        ax.plot(kv, m, color=color, lw=lw, ls=ls, label=label)
        ax.fill_between(kv, m - s, m + s, color=color, alpha=0.15)
        kp, _ = find_peak_kappa(kv, m)
        ax.axvline(kp, color=color, lw=0.9, ls=":", alpha=0.8)

    ax.axvline(1.0, color="gray", lw=0.8, ls="--", alpha=0.6)
    ax.set_xlabel(r"Coupling coefficient $\kappa$")
    ax.set_ylabel(r"IPEI  =  $H \times \bar{r}$")
    ax.set_title("Figure 5 — E-I balance regulates efficiency peak\n(gamma band)")
    ax.set_xlim(kv[0], kv[-1])
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper right")
    _save(fig, os.path.join(outdir, "fig5_ei_sweep.png"))


def main(results_path, outdir):
    print(f"Loading {results_path}...")
    results = load_results(results_path)
    kv = results["kappa_values"]
    print(f"  κ range: {kv[0]:.1f} … {kv[-1]:.1f}  ({len(kv)} values)")

    fig1_order_parameter(results, outdir)
    fig2_entropy(results, outdir)
    fig3_ipei(results, outdir)
    fig4_peak_scatter(results, outdir)
    fig5_ei_sweep(results, outdir)
    print("\nDone.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results/results.npz")
    parser.add_argument("--outdir", default="figures")
    args = parser.parse_args()
    main(args.results, args.outdir)
