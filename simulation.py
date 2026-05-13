import numpy as np


N_TOTAL = 1000
N_E = 800
N_I = 200
N_LAYERS = 3

W_I = 0.35
D_L = 0.60
SIGMA = 0.04

DT = 0.1
T_TOTAL = 60.0
T_BURNIN = 20.0

FREQ_BANDS = {
    "theta": (0.0, 0.10),
    "beta":  (0.0, 0.16),
    "gamma": (0.0, 0.24),
}

KAPPA_VALUES = np.round(np.arange(0.0, 2.01, 0.1), 2)
N_TRIALS = 50
N_BINS = 50


def build_coupling_matrix(n_total=N_TOTAL, n_e=N_E, n_layers=N_LAYERS,
                          w_i=W_I, d_l=D_L):
    layer_ids = np.zeros(n_total, dtype=int)
    base = n_total // n_layers
    for k in range(n_layers - 1):
        layer_ids[k * base:(k + 1) * base] = k
    layer_ids[(n_layers - 1) * base:] = n_layers - 1

    exc_sign = np.ones(n_total)
    exc_sign[n_e:] = -w_i

    same_layer = layer_ids[:, None] == layer_ids[None, :]
    laminar = np.where(same_layer, 1.0, d_l)

    C = exc_sign[None, :] * laminar
    np.fill_diagonal(C, 0.0)
    return C


def sample_lorentzian(omega0, gamma, n, rng):
    u = rng.uniform(0.01, 0.99, size=n)
    return omega0 + gamma * np.tan(np.pi * (u - 0.5))


def compute_drift(theta, omega, kappa, C):
    # sin(a-b) = sin a cos b - cos a sin b, so the coupling sum factors into
    # two N×N matvecs instead of an N×N×N tensor
    N = C.shape[0]
    sin_t = np.sin(theta)
    cos_t = np.cos(theta)
    sum_sin = sin_t @ C.T
    sum_cos = cos_t @ C.T
    return omega + (kappa / N) * (cos_t * sum_sin - sin_t * sum_cos)


def run_batch(kappa, omega0, gamma, C, seeds, dt=DT, t_total=T_TOTAL,
              t_burnin=T_BURNIN, sigma=SIGMA):
    B = len(seeds)
    N = C.shape[0]
    n_total = int(round(t_total / dt))
    n_burnin = int(round(t_burnin / dt))
    n_anal = n_total - n_burnin

    init_rng = np.random.default_rng(int(seeds[0]) * 1_000_003 + 7)
    theta = init_rng.uniform(0.0, 2.0 * np.pi, size=(B, N))

    omega = np.stack([
        sample_lorentzian(omega0, gamma, N, np.random.default_rng(int(s)))
        for s in seeds
    ])

    v_scale = max(abs(omega0) + 4.0 * gamma, 1.0)
    bin_edges = np.linspace(-v_scale * 1.5, v_scale * 1.5, N_BINS + 1)

    r_series = np.zeros((B, n_anal))
    vel_hists = np.zeros((B, N_BINS))
    sqrt_dt = np.sqrt(dt)
    noise_rng = np.random.default_rng(int(seeds[-1]) * 999_983 + 3)

    for step in range(n_total):
        noise = sigma * noise_rng.standard_normal((B, N)) * sqrt_dt
        drift = compute_drift(theta, omega, kappa, C)
        theta = (theta + dt * drift + noise) % (2.0 * np.pi)

        if step >= n_burnin:
            idx = step - n_burnin
            z = np.mean(np.exp(1j * theta), axis=1)
            r_series[:, idx] = np.abs(z)

            if idx % 4 == 0:
                vel = compute_drift(theta, omega, kappa, C)
                for b in range(B):
                    counts, _ = np.histogram(vel[b], bins=bin_edges)
                    vel_hists[b] += counts

    r_mean = r_series.mean(axis=1)
    r_std = r_series.std(axis=1)

    H = np.zeros(B)
    for b in range(B):
        total = vel_hists[b].sum()
        if total > 0:
            p = vel_hists[b] / total
            mask = p > 0
            H[b] = -np.sum(p[mask] * np.log2(p[mask]))

    return {"r_mean": r_mean, "r_std": r_std, "H": H, "r_series": r_series}
