import numpy as np

from simulation import compute_drift, sample_lorentzian, DT, T_BURNIN, SIGMA


def compute_ipei(H, r_mean):
    return float(H * r_mean)


def measure_dynamic_range(kappa, omega0, gamma, C, n_trials=10,
                          seed_base=88888, drive_amps=None, drive_dur=2.0,
                          dt=DT, t_burnin=T_BURNIN, sigma=SIGMA):
    if drive_amps is None:
        drive_amps = np.array([0.01, 0.03, 0.10, 0.30, 1.0, 3.0, 10.0])

    N = C.shape[0]
    n_burnin = int(round(t_burnin / dt))
    n_drive = int(round(drive_dur / dt))
    seeds = np.arange(seed_base, seed_base + n_trials)

    init_rng = np.random.default_rng(seed_base)
    theta = init_rng.uniform(0.0, 2.0 * np.pi, size=(n_trials, N))
    omega = np.stack([
        sample_lorentzian(omega0, gamma, N, np.random.default_rng(int(s)))
        for s in seeds
    ])

    noise_rng = np.random.default_rng(seed_base + 1)
    sqrt_dt = np.sqrt(dt)

    # burn in
    for _ in range(n_burnin):
        noise = sigma * noise_rng.standard_normal((n_trials, N)) * sqrt_dt
        drift = compute_drift(theta, omega, kappa, C)
        theta = (theta + dt * drift + noise) % (2.0 * np.pi)

    theta_steady = theta.copy()
    F0 = float(np.mean(np.abs(compute_drift(theta_steady, omega, kappa, C))))

    delta_F = np.zeros(len(drive_amps))
    for ai, A in enumerate(drive_amps):
        theta_d = theta_steady.copy()
        drive_rng = np.random.default_rng(seed_base + 2 + ai)
        for _ in range(n_drive):
            noise = sigma * drive_rng.standard_normal((n_trials, N)) * sqrt_dt
            drift = compute_drift(theta_d, omega, kappa, C) + float(A)
            theta_d = (theta_d + dt * drift + noise) % (2.0 * np.pi)
        F_driven = float(np.mean(np.abs(compute_drift(theta_d, omega, kappa, C))))
        delta_F[ai] = abs(F_driven - F0)

    F_max = delta_F.max()
    if F_max <= 0:
        return 0.0
    dF_norm = delta_F / F_max
    if dF_norm[-1] < dF_norm[0]:
        return 0.0

    try:
        log_amps = np.log10(drive_amps.astype(float))
        A10 = 10.0 ** float(np.interp(0.10, dF_norm, log_amps))
        A90 = 10.0 ** float(np.interp(0.90, dF_norm, log_amps))
        if A90 > A10 > 0:
            return 10.0 * np.log10(A90 / A10)
    except Exception:
        pass
    return 0.0


def find_peak_kappa(kappa_vals, metric_vals, window_radius=0.30):
    idx_max = int(np.argmax(metric_vals))
    k_arg = float(kappa_vals[idx_max])
    v_arg = float(metric_vals[idx_max])

    mask = (kappa_vals >= k_arg - window_radius) & (kappa_vals <= k_arg + window_radius)
    x = kappa_vals[mask]
    y = metric_vals[mask]
    if len(x) < 3:
        return k_arg, v_arg
    try:
        a, b, c = np.polyfit(x, y, deg=2)
        if a >= 0:
            return k_arg, v_arg
        kp = -b / (2.0 * a)
        if kp < x.min() or kp > x.max():
            return k_arg, v_arg
        return float(kp), float(a * kp * kp + b * kp + c)
    except Exception:
        return k_arg, v_arg
