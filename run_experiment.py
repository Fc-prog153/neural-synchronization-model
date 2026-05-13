import argparse
import os
import time

import numpy as np

from simulation import (
    build_coupling_matrix, run_batch,
    FREQ_BANDS, KAPPA_VALUES, N_TRIALS, W_I, D_L,
)
from analysis import compute_ipei, measure_dynamic_range


def run_condition(kappa_values, omega0, gamma, C, n_trials,
                  seed_offset=0, compute_dr=False, label=""):
    condition = {}
    for ki, kappa in enumerate(kappa_values):
        seeds = np.arange(seed_offset + ki * n_trials,
                          seed_offset + (ki + 1) * n_trials)
        out = run_batch(kappa, omega0, gamma, C, seeds)

        ipei = np.array([
            compute_ipei(out["H"][b], out["r_mean"][b])
            for b in range(n_trials)
        ])

        entry = {
            "r_mean_mean": float(np.mean(out["r_mean"])),
            "r_mean_sem":  float(np.std(out["r_mean"]) / np.sqrt(n_trials)),
            "r_std_mean":  float(np.mean(out["r_std"])),
            "H_mean":      float(np.mean(out["H"])),
            "H_sem":       float(np.std(out["H"]) / np.sqrt(n_trials)),
            "ipei_mean":   float(np.mean(ipei)),
            "ipei_sem":    float(np.std(ipei) / np.sqrt(n_trials)),
            "dyn_range":   float("nan"),
        }

        if compute_dr:
            entry["dyn_range"] = float(measure_dynamic_range(
                kappa, omega0, gamma, C,
                n_trials=8, seed_base=seed_offset + ki * 7 + 99_999))

        condition[float(kappa)] = entry
        dr_str = f"  Δ={entry['dyn_range']:.2f} dB" if compute_dr else ""
        print(f"  {label}  κ={kappa:.1f}  r̄={entry['r_mean_mean']:.3f}  "
              f"H={entry['H_mean']:.3f}  IPEI={entry['ipei_mean']:.3f}{dr_str}")
    return condition


def run_experiment(fast=False):
    n_trials = 10 if fast else N_TRIALS
    kappa_values = KAPPA_VALUES[::2] if fast else KAPPA_VALUES

    results = {
        "bands": {},
        "ei_sweep": {},
        "kappa_values": kappa_values,
        "pilot_r": np.array([]),
    }

    C_default = build_coupling_matrix()

    for band_idx, (band, (omega0, gamma)) in enumerate(FREQ_BANDS.items()):
        print(f"\n--- {band} (ω₀={omega0}, Γ={gamma}) ---")
        t0 = time.time()
        results["bands"][band] = run_condition(
            kappa_values, omega0, gamma, C_default, n_trials,
            seed_offset=band_idx * 100_000,
            compute_dr=(band == "gamma") and not fast,
            label=f"[{band}]")
        print(f"  → {time.time() - t0:.1f} s")

    omega0_g, gamma_g = FREQ_BANDS["gamma"]
    print("\n--- E-I sweep ---")
    for wi_idx, w_i in enumerate([0.15, 0.35, 0.55]):
        print(f"\n  w_I = {w_i}")
        C_wi = build_coupling_matrix(w_i=w_i)
        results["ei_sweep"][float(w_i)] = run_condition(
            kappa_values, omega0_g, gamma_g, C_wi, n_trials,
            seed_offset=500_000 + wi_idx * 100_000,
            label=f"[w_I={w_i}]")

    if not fast:
        print("\n--- N=100 pilot ---")
        C100 = build_coupling_matrix(n_total=100, n_e=80, n_layers=3,
                                     w_i=W_I, d_l=D_L)
        pilot_r = []
        for ki, kappa in enumerate(kappa_values):
            seeds_p = np.arange(800_000 + ki * 10, 800_000 + (ki + 1) * 10)
            out_p = run_batch(kappa, omega0_g, gamma_g, C100, seeds_p)
            pilot_r.append(float(np.mean(out_p["r_mean"])))
            print(f"  κ={kappa:.1f}  r̄={pilot_r[-1]:.3f}")
        results["pilot_r"] = np.array(pilot_r)

    return results


def save_results(results, path="results/results.npz"):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    flat = {
        "kappa_values": results["kappa_values"],
        "pilot_r": results.get("pilot_r", np.array([])),
    }
    for band, bd in results["bands"].items():
        for kappa, entry in bd.items():
            for m, v in entry.items():
                flat[f"bands__{band}__{kappa}__{m}"] = np.array(float(v))
    for w_i, wd in results["ei_sweep"].items():
        for kappa, entry in wd.items():
            for m, v in entry.items():
                flat[f"ei__{w_i}__{kappa}__{m}"] = np.array(float(v))
    np.savez(path, **flat)
    print(f"\nResults saved → {path}")


def load_results(path="results/results.npz"):
    arch = np.load(path, allow_pickle=False)
    results = {
        "bands": {},
        "ei_sweep": {},
        "kappa_values": arch["kappa_values"],
        "pilot_r": arch["pilot_r"],
    }
    for key in arch.files:
        if key in ("kappa_values", "pilot_r"):
            continue
        parts = key.split("__")
        if parts[0] == "bands":
            _, band, kappa_str, m = parts
            kappa = float(kappa_str)
            results["bands"].setdefault(band, {}).setdefault(kappa, {})[m] = float(arch[key])
        elif parts[0] == "ei":
            _, wi_str, kappa_str, m = parts
            w_i = float(wi_str)
            kappa = float(kappa_str)
            results["ei_sweep"].setdefault(w_i, {}).setdefault(kappa, {})[m] = float(arch[key])
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--out", default="results/results.npz")
    args = parser.parse_args()

    print(f"Mode: {'fast' if args.fast else 'full'}")
    t0 = time.time()
    res = run_experiment(fast=args.fast)
    save_results(res, path=args.out)
    print(f"\nTotal: {(time.time() - t0) / 60:.1f} min")
