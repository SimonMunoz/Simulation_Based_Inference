"""
===========================================================================
Simulation-Based Inference (SBI) Tutorial for Computational Neuroscience
===========================================================================

This tutorial demonstrates SBI for fitting neural mass models to empirical
data (power spectral densities of LFP/EEG). Two models are implemented:

  EXAMPLE 1 — Jansen-Rit model (classical 3-population EEG model)
  EXAMPLE 2 — Larter-Breakspear 4D model with PV/SST inhibitory populations
              (exact equations from LarterBreakspearPVSST_Inhib_Fixed.py)

For each model we show:
  - Forward simulation (the simulator)
  - Summary statistics (log-PSD with optimal gain offset)
  - Grid search baseline (as in the tvbo-optim pipeline)
  - Single-round SBI (SNPE)
  - Multi-round sequential SBI (SNPE-C)
  - Posterior diagnostics and comparison

Requirements:
    pip install sbi torch numpy scipy matplotlib

References:
    - Cranmer, Brehmer, Louppe (2020). The frontier of SBI. PNAS.
    - Goncalves et al. (2020). Training deep neural density estimators
      to identify mechanistic models of neural dynamics. eLife.
    - Jansen & Rit (1995). Electroencephalogram and visual evoked potential
      generation in a mathematical model of coupled cortical columns. Biol Cybern.
    - Breakspear et al. (2003). Modulation of excitatory synaptic coupling.
      Network: Computation in Neural Systems.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch
from scipy.interpolate import interp1d
from scipy.stats import kurtosis as sp_kurtosis
import torch
import warnings
warnings.filterwarnings("ignore")

# Output directory
OUTDIR = "/Users/simonadrianomunozlagunas/Desktop/Projects/Simulation_Based_Inference"

# ============================================================================
# UTILITY: Log-PSD computation (shared by both models)
# ============================================================================

def compute_log_psd(signal, dt_ms, f_min=0.5, f_max=100.0, n_freq=100,
                    welch_win_sec=2.0):
    """
    Compute log10 power spectral density using Welch's method,
    interpolated onto a log-spaced frequency grid.

    This mirrors the approach in psd_fitting_lib.py:
    - Welch PSD with Hann window and segment averaging
    - Log-spaced frequency grid for uniform resolution in log-frequency
    - Log10 transformation (fitting in log-power space)

    Parameters
    ----------
    signal : 1D array
        Time series (e.g., pyramidal membrane potential V).
    dt_ms : float
        Time step in milliseconds.
    f_min, f_max : float
        Frequency band for the fit grid (Hz).
    n_freq : int
        Number of log-spaced frequency bins.
    welch_win_sec : float
        Welch segment length in seconds (as in fit_config.py: welch_win_sec_sim=2.0).

    Returns
    -------
    freq_grid : 1D array of log-spaced frequencies (Hz)
    log_psd   : 1D array of log10 PSD values (NOT peak-normalized here)
    """
    fs = 1000.0 / dt_ms  # Hz
    nperseg = int(welch_win_sec * fs)
    noverlap = nperseg // 2

    freqs, psd = welch(signal, fs=fs, nperseg=min(nperseg, len(signal)),
                       noverlap=min(noverlap, len(signal) // 2))

    freq_grid = np.logspace(np.log10(f_min), np.log10(f_max), n_freq)
    interp_fn = interp1d(freqs, psd, kind="linear", fill_value="extrapolate")
    psd_grid = np.maximum(interp_fn(freq_grid), 1e-30)
    log_psd = np.log10(psd_grid)

    return freq_grid, log_psd


def compute_loss_with_optimal_offset(log_sim, log_target):
    """
    MSE loss on log10 PSD with optimal global offset.

    As in psd_fitting_lib.py make_loss(): since model V and empirical LFP
    are in arbitrary units, we free one global amplitude DOF:
        c* = (1/n) * sum(log_target - log_sim)
        MSE = (1/n) * sum((log_sim + c* - log_target)^2)

    This focuses the fit on SPECTRAL SHAPE, not absolute power.
    """
    valid = np.isfinite(log_sim) & np.isfinite(log_target)
    n = np.sum(valid)
    if n == 0:
        return 1e6, log_sim
    c = np.mean(log_target[valid] - log_sim[valid])
    aligned = log_sim + c
    mse = np.mean((aligned[valid] - log_target[valid]) ** 2)
    return mse, aligned


def compute_dynamics_metrics(signal):
    """
    Compute per-signal dynamics metrics (as in fit_config.py METRIC_NAMES).
    Used for amplitude/regime screening in the grid search.

    Returns
    -------
    var_V : float — variance (oscillation amplitude)
    range98 : float — p99 - p01 (robust peak-to-trough)
    kurt : float — kurtosis (spikiness / heavy tails)
    """
    var_V = np.var(signal)
    range98 = np.percentile(signal, 99) - np.percentile(signal, 1)
    kurt = float(sp_kurtosis(signal, fisher=False))  # excess=False → raw kurtosis
    return var_V, range98, kurt


# ############################################################################
#
#     EXAMPLE 1: JANSEN-RIT MODEL
#     ============================
#     Classical 3-population cortical column model for EEG generation.
#
# ############################################################################

print("=" * 78)
print("  EXAMPLE 1: JANSEN-RIT MODEL")
print("  Classical 3-population cortical column model (Jansen & Rit, 1995)")
print("=" * 78)

# ============================================================================
# 1.1 The Jansen-Rit Simulator
# ============================================================================

def jansen_rit_sigmoid(v, e0=2.5, v0=6.0, r=0.56):
    """
    Sigmoid firing rate function S(v).
    S(v) = 2*e0 / (1 + exp(r*(v0 - v)))
    """
    return 2.0 * e0 / (1.0 + np.exp(r * (v0 - v)))


def jansen_rit_simulator(params, duration_ms=4000, dt=0.1, seed=None):
    """
    Simulate the Jansen-Rit neural mass model.

    The model has 3 populations:
      - Pyramidal cells (excitatory output = y1 - y2)
      - Excitatory interneurons (stellate cells)
      - Inhibitory interneurons (basket/PV-like cells)

    State variables (6 total, 3 populations x 2nd order):
      y0, y3 : excitatory PSP (from pyramidal -> excitatory interneurons)
      y1, y4 : excitatory PSP (from excitatory interneurons -> pyramidal)
      y2, y5 : inhibitory PSP (from inhibitory interneurons -> pyramidal)

    The EEG-like output is y1 - y2 (net PSP at pyramidal dendrites).

    Parameters
    ----------
    params : dict with keys:
        A    : max amplitude of excitatory PSP (mV), typically 3.25
        B    : max amplitude of inhibitory PSP (mV), typically 22
        a    : inverse time constant for excitatory (1/s), typically 100
        b    : inverse time constant for inhibitory (1/s), typically 50
        C    : connectivity constant (scales C1..C4), typically 135
        p    : mean external input firing rate (Hz), typically 220
    """
    rng = np.random.default_rng(seed)

    A = params["A"]
    B = params["B"]
    a = params["a"]
    b = params["b"]
    C_conn = params["C"]
    p_ext = params["p"]

    # Connectivity constants (Jansen & Rit 1995, Table 1)
    C1 = C_conn
    C2 = 0.8 * C_conn
    C3 = 0.25 * C_conn
    C4 = 0.25 * C_conn

    # Convert time step to seconds for the model
    dt_s = dt / 1000.0
    n_steps = int(duration_ms / dt)

    # State: [y0, y1, y2, y3, y4, y5]
    y = np.zeros((n_steps, 6))
    # Random initial conditions
    y[0] = rng.standard_normal(6) * 0.1

    sigma_noise = 22.0  # standard deviation of external input noise

    for i in range(n_steps - 1):
        y0, y1, y2, y3, y4, y5 = y[i]

        # Sigmoid of net PSP at pyramidal cells
        S_pyr = jansen_rit_sigmoid(y1 - y2)
        # Sigmoid of excitatory input to pyramidal
        S_exc = jansen_rit_sigmoid(C2 * y0)
        # Sigmoid of pyramidal output (to inhibitory)
        S_inh = jansen_rit_sigmoid(C4 * y0)

        # External input (Gaussian noise around mean p)
        noise = p_ext + sigma_noise * rng.standard_normal()

        # Derivatives (2nd order ODEs converted to 1st order)
        dy0 = y3
        dy1 = y4
        dy2 = y5
        dy3 = A * a * S_pyr - 2.0 * a * y3 - a**2 * y0
        dy4 = A * a * (noise + C2 * S_exc) - 2.0 * a * y4 - a**2 * y1
        dy5 = B * b * C4 * S_inh - 2.0 * b * y5 - b**2 * y2

        # Euler integration
        y[i + 1, 0] = y0 + dy0 * dt_s
        y[i + 1, 1] = y1 + dy1 * dt_s
        y[i + 1, 2] = y2 + dy2 * dt_s
        y[i + 1, 3] = y3 + dy3 * dt_s
        y[i + 1, 4] = y4 + dy4 * dt_s
        y[i + 1, 5] = y5 + dy5 * dt_s

    t = np.arange(n_steps) * dt
    eeg_output = y[:, 1] - y[:, 2]  # net PSP at pyramidal dendrites
    return t, eeg_output, y


# ============================================================================
# 1.2 Generate synthetic observed data (Jansen-Rit)
# ============================================================================

print("\n--- 1.2 Generating synthetic observed EEG (Jansen-Rit) ---")

JR_TRUE_PARAMS = {
    "A": 3.25,    # excitatory PSP amplitude (mV)
    "B": 22.0,    # inhibitory PSP amplitude (mV)
    "a": 100.0,   # excitatory time constant (1/s)
    "b": 50.0,    # inhibitory time constant (1/s)
    "C": 135.0,   # connectivity constant
    "p": 220.0,   # mean external input (Hz)
}

t_jr, eeg_jr, _ = jansen_rit_simulator(JR_TRUE_PARAMS, duration_ms=6000, seed=42)

# Discard transient (first 2000 ms, as in fit_config.py: transient_skip_ms=2000)
skip = int(2000 / 0.1)
eeg_jr_post = eeg_jr[skip:]

freq_jr, log_psd_jr = compute_log_psd(eeg_jr_post, dt_ms=0.1)
var_jr, rng98_jr, kurt_jr = compute_dynamics_metrics(eeg_jr_post)

print(f"  Dynamics metrics: var={var_jr:.4f}, range98={rng98_jr:.4f}, kurtosis={kurt_jr:.2f}")

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
axes[0].plot(t_jr[skip:skip+10000], eeg_jr[skip:skip+10000], "k", lw=0.4)
axes[0].set_xlabel("Time (ms)")
axes[0].set_ylabel("y1 - y2 (mV)")
axes[0].set_title("Jansen-Rit: Simulated EEG (pyramidal PSP)")

axes[1].plot(freq_jr, log_psd_jr, "k", lw=2)
axes[1].set_xscale("log")
axes[1].set_xlabel("Frequency (Hz)")
axes[1].set_ylabel("log10 Power")
axes[1].set_title("Jansen-Rit: Log-PSD of Observed EEG")
plt.tight_layout()
plt.savefig(f"{OUTDIR}/jr_observed.png", dpi=150)
plt.show()
print("  Saved: jr_observed.png")


# ============================================================================
# 1.3 Grid search for Jansen-Rit (2D: A and B)
# ============================================================================

print("\n--- 1.3 Grid Search over (A, B) ---")
print("  Analogous to tvbo-optim staged coordinate descent:")
print("  Stage 1: sweep regime knobs (here A, B)")

A_grid = np.linspace(2.5, 4.5, 20)
B_grid = np.linspace(15.0, 35.0, 20)

jr_loss_grid = np.full((len(A_grid), len(B_grid)), np.nan)

for i, A in enumerate(A_grid):
    for j, B in enumerate(B_grid):
        params = dict(JR_TRUE_PARAMS, A=A, B=B)
        try:
            _, eeg_sim, _ = jansen_rit_simulator(params, duration_ms=6000, seed=0)
            eeg_post = eeg_sim[skip:]
            _, log_psd_sim = compute_log_psd(eeg_post, dt_ms=0.1)
            mse, _ = compute_loss_with_optimal_offset(log_psd_sim, log_psd_jr)

            # Amplitude screening (as in fit_config.py: AMP_MIN=0.02)
            var_sim = np.var(eeg_post)
            if var_sim < 0.01:
                mse += 1e6
            jr_loss_grid[i, j] = mse
        except Exception:
            jr_loss_grid[i, j] = 1e6

best_ij = np.unravel_index(np.nanargmin(jr_loss_grid), jr_loss_grid.shape)
print(f"  Best: A={A_grid[best_ij[0]]:.3f}, B={B_grid[best_ij[1]]:.3f}")
print(f"  True: A={JR_TRUE_PARAMS['A']:.3f}, B={JR_TRUE_PARAMS['B']:.3f}")
print(f"  Loss: {jr_loss_grid[best_ij]:.6f}")

fig, ax = plt.subplots(figsize=(7, 5))
safe_grid = np.where(np.isfinite(jr_loss_grid), jr_loss_grid, 1e6)
im = ax.pcolormesh(B_grid, A_grid, np.log10(safe_grid + 1e-10), cmap="viridis")
ax.plot(JR_TRUE_PARAMS["B"], JR_TRUE_PARAMS["A"], "r*", ms=15, label="True")
ax.plot(B_grid[best_ij[1]], A_grid[best_ij[0]], "ws", ms=10, label="Grid best")
ax.set_xlabel("B (inhibitory PSP amplitude)")
ax.set_ylabel("A (excitatory PSP amplitude)")
ax.set_title("Jansen-Rit: Grid Search Loss (log10 MSE)")
plt.colorbar(im, label="log10(MSE)")
ax.legend()
plt.tight_layout()
plt.savefig(f"{OUTDIR}/jr_grid_search.png", dpi=150)
plt.show()
print("  Saved: jr_grid_search.png")


# ============================================================================
# 1.4 SBI for Jansen-Rit
# ============================================================================

print("\n--- 1.4 Simulation-Based Inference (Jansen-Rit) ---")

try:
    from sbi.inference import SNPE
    from sbi.utils import BoxUniform
    SBI_AVAILABLE = True
    print("  sbi package found.")
except ImportError:
    SBI_AVAILABLE = False
    print("  sbi not installed. Install with: pip install sbi torch")


def jr_simulator_for_sbi(theta):
    """
    SBI wrapper: theta -> summary statistics (log-PSD).
    theta = [A, B, C, p]
    """
    params = {
        "A": theta[0].item(),
        "B": theta[1].item(),
        "a": 100.0,
        "b": 50.0,
        "C": theta[2].item(),
        "p": theta[3].item(),
    }
    try:
        _, eeg_sim, _ = jansen_rit_simulator(params, duration_ms=6000, seed=None)
        eeg_post = eeg_sim[skip:]
        _, log_psd = compute_log_psd(eeg_post, dt_ms=0.1)
        return torch.tensor(log_psd, dtype=torch.float32)
    except Exception:
        return torch.zeros(100, dtype=torch.float32)


if SBI_AVAILABLE:
    # Prior (parameter bounds from literature + exploratory runs)
    jr_prior = BoxUniform(
        low=torch.tensor([2.0, 10.0, 80.0, 120.0]),
        high=torch.tensor([5.0, 40.0, 200.0, 350.0]),
        # [A, B, C, p]
    )
    jr_param_names = ["A", "B", "C", "p"]
    jr_true_vals = [JR_TRUE_PARAMS[k] for k in jr_param_names]

    # ---- Single-round SNPE ----
    print("  Training single-round SNPE (1500 simulations)...")
    inference_jr = SNPE(prior=jr_prior)
    N_SIM_JR = 1500

    theta_jr = jr_prior.sample((N_SIM_JR,))
    x_jr = torch.stack([jr_simulator_for_sbi(th) for th in theta_jr])

    inference_jr.append_simulations(theta_jr, x_jr)
    density_jr = inference_jr.train(show_train_summary=False)
    posterior_jr = inference_jr.build_posterior(density_jr)

    x_obs_jr = torch.tensor(log_psd_jr, dtype=torch.float32)
    samples_jr = posterior_jr.sample((5000,), x=x_obs_jr)

    print("\n  Single-Round Posterior (Jansen-Rit):")
    print(f"  {'Param':<8} {'True':>8} {'Mean':>8} {'Std':>8} {'Median':>8}")
    print("  " + "-" * 44)
    for k, name in enumerate(jr_param_names):
        s = samples_jr[:, k].numpy()
        print(f"  {name:<8} {jr_true_vals[k]:>8.2f} {s.mean():>8.2f} "
              f"{s.std():>8.2f} {np.median(s):>8.2f}")

    # ---- Multi-round Sequential SNPE ----
    print("\n  Training sequential SNPE (3 rounds x 500 sims)...")
    inference_jr_seq = SNPE(prior=jr_prior)
    for r in range(3):
        proposal = jr_prior if r == 0 else posterior_jr_seq.set_default_x(x_obs_jr)
        theta_r = proposal.sample((500,))
        x_r = torch.stack([jr_simulator_for_sbi(th) for th in theta_r])
        inference_jr_seq.append_simulations(theta_r, x_r, proposal=proposal)
        dens_r = inference_jr_seq.train(show_train_summary=False)
        posterior_jr_seq = inference_jr_seq.build_posterior(dens_r)

    samples_jr_seq = posterior_jr_seq.sample((5000,), x=x_obs_jr)

    print("\n  Sequential SNPE Posterior (3 rounds):")
    print(f"  {'Param':<8} {'True':>8} {'Mean':>8} {'Std':>8}")
    print("  " + "-" * 36)
    for k, name in enumerate(jr_param_names):
        s = samples_jr_seq[:, k].numpy()
        print(f"  {name:<8} {jr_true_vals[k]:>8.2f} {s.mean():>8.2f} {s.std():>8.2f}")

    # ---- Plots ----
    fig, axes = plt.subplots(2, 4, figsize=(18, 7))
    for k, (name, tv) in enumerate(zip(jr_param_names, jr_true_vals)):
        # Row 1: marginal posteriors
        s1 = samples_jr[:, k].numpy()
        s3 = samples_jr_seq[:, k].numpy()
        axes[0, k].hist(s1, bins=50, density=True, alpha=0.5, color="steelblue",
                        label="1 round")
        axes[0, k].hist(s3, bins=50, density=True, alpha=0.5, color="coral",
                        label="3 rounds")
        axes[0, k].axvline(tv, color="red", lw=2, ls="-", label=f"True={tv:.1f}")
        axes[0, k].set_xlabel(name)
        axes[0, k].set_ylabel("Density")
        axes[0, k].legend(fontsize=7)

    # Row 2: posterior predictive checks
    ax_ppc = axes[1, 0]
    ax_ppc.plot(freq_jr, log_psd_jr, "k", lw=2, label="Observed")
    for i in range(30):
        p = {
            "A": samples_jr_seq[i, 0].item(), "B": samples_jr_seq[i, 1].item(),
            "a": 100.0, "b": 50.0,
            "C": samples_jr_seq[i, 2].item(), "p": samples_jr_seq[i, 3].item(),
        }
        _, eeg_pp, _ = jansen_rit_simulator(p, duration_ms=6000, seed=i)
        _, lp = compute_log_psd(eeg_pp[skip:], dt_ms=0.1)
        _, lp_aligned = compute_loss_with_optimal_offset(lp, log_psd_jr)
        ax_ppc.plot(freq_jr, lp_aligned, color="coral", alpha=0.15, lw=0.5)
    ax_ppc.set_xscale("log")
    ax_ppc.set_xlabel("Frequency (Hz)")
    ax_ppc.set_ylabel("log10 Power")
    ax_ppc.set_title("Posterior Predictive (JR)")
    ax_ppc.legend()

    # Joint posteriors
    pairs = [(0, 1, "A", "B"), (2, 3, "C", "p")]
    for pi, (ix, iy, nx, ny) in enumerate(pairs):
        ax = axes[1, pi + 1]
        ax.scatter(samples_jr_seq[:, iy].numpy(), samples_jr_seq[:, ix].numpy(),
                   alpha=0.03, s=3, color="coral")
        ax.plot(jr_true_vals[iy], jr_true_vals[ix], "r*", ms=15)
        ax.set_xlabel(ny)
        ax.set_ylabel(nx)
        ax.set_title(f"Joint: {nx} vs {ny}")

    axes[1, 3].axis("off")
    axes[1, 3].text(0.1, 0.5, "Jansen-Rit SBI\n\n"
                    f"1-round: {N_SIM_JR} sims\n"
                    "3-round: 1500 sims\n\n"
                    "vs Grid: 400 evals\n(2D only, no uncertainty)",
                    fontsize=11, transform=axes[1, 3].transAxes, va="center",
                    bbox=dict(boxstyle="round", fc="lightyellow"))

    plt.suptitle("Jansen-Rit Model: SBI Results", fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig(f"{OUTDIR}/jr_sbi_results.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("  Saved: jr_sbi_results.png")
else:
    print("  Skipping SBI (not installed). Showing workflow conceptually.")


# ############################################################################
#
#     EXAMPLE 2: LARTER-BREAKSPEAR 4D MODEL (PV + SST)
#     =================================================
#     Exact equations from LarterBreakspearPVSST_Inhib_Fixed.py
#
# ############################################################################

print("\n\n" + "=" * 78)
print("  EXAMPLE 2: LARTER-BREAKSPEAR 4D MODEL (PV + SST)")
print("  4 state variables: V, W, Z_PV, Z_SST")
print("  From LarterBreakspearPVSST_Inhib_Fixed.py")
print("=" * 78)

# ============================================================================
# 2.1 The LB4D-PVST Simulator (exact equations from the research code)
# ============================================================================

def lb4d_pvst_simulator(params, duration_ms=8000, dt=0.1, seed=None,
                        transient_skip_ms=2000):
    """
    Simulate the 4-state Larter-Breakspear model with PV and SST interneurons.

    This is a standalone NumPy implementation of the exact equations from
    LarterBreakspearPVSST_Inhib_Fixed.py (which uses JAX/tvboptim for the
    HPC pipeline). Single-node version without network coupling.

    State variables:
        V     — Pyramidal cell membrane potential
        W     — Potassium (K+) channel gating variable
        Z_PV  — Parvalbumin (PV) inhibitory interneuron activity
        Z_SST — Somatostatin (SST) inhibitory interneuron activity

    Dynamical regimes (controlled by d_V):
        d_V < 0.55  : Fixed point dynamics
        0.55-0.59   : Limit cycle attractors
        d_V > 0.59  : Chaotic attractors (spiking)

    Parameters
    ----------
    params : dict with keys matching LarterBreakspearPVSST.DEFAULT_PARAMS
    """
    rng = np.random.default_rng(seed)

    # Unpack all parameters (exact names from DEFAULT_PARAMS)
    gCa = params.get("gCa", 1.1)
    gK = params.get("gK", 2.0)
    gL = params.get("gL", 0.5)
    gNa = params.get("gNa", 6.7)
    TCa = params.get("TCa", -0.01)
    TK = params.get("TK", 0.0)
    TNa = params.get("TNa", 0.3)
    d_Ca = params.get("d_Ca", 0.15)
    d_K = params.get("d_K", 0.3)
    d_Na = params.get("d_Na", 0.15)
    VCa = params.get("VCa", 1.0)
    VK = params.get("VK", -0.7)
    VL = params.get("VL", -0.5)
    VNa = params.get("VNa", 0.53)
    phi = params.get("phi", 0.7)
    tau_K = params.get("tau_K", 1.0)
    C = params.get("C", 0.05)
    Iext_Pyr = params.get("Iext_Pyr", 0.3)
    Iext_PV = params.get("Iext_PV", 0.312)
    Iext_SST = params.get("Iext_SST", 0.312)
    ane = params.get("ane", 1.0)
    ani = params.get("ani", 0.68)
    w_Pyr_Pyr = params.get("w_Pyr_Pyr", 0.562)
    w_Pyr_PV = params.get("w_Pyr_PV", 1.29)
    w_Pyr_SST = params.get("w_Pyr_SST", 1.84)
    w_PV_Pyr = params.get("w_PV_Pyr", 0.31)
    w_PV_PV = params.get("w_PV_PV", 0.385)
    w_PV_SST = params.get("w_PV_SST", 0.11)
    w_SST_Pyr = params.get("w_SST_Pyr", 0.42)
    w_SST_PV = params.get("w_SST_PV", 0.17)
    w_SST_SST = params.get("w_SST_SST", 0.2)
    rNMDA = params.get("rNMDA", 0.55)
    b_PV = params.get("b_PV", 0.5)
    b_SST = params.get("b_SST", 0.5)
    VT = params.get("VT", 0.0)
    d_V = params.get("d_V", 0.66)
    ZT_PV = params.get("ZT_PV", 0.0)
    d_Z_PV = params.get("d_Z_PV", 0.7)
    ZT_SST = params.get("ZT_SST", 0.0)
    d_Z_SST = params.get("d_Z_SST", 0.7)
    QV_max = params.get("QV_max", 1.0)
    QZ_max_PV = params.get("QZ_max_PV", 1.1)
    QZ_max_SST = params.get("QZ_max_SST", 0.8)
    t_scale = params.get("t_scale", 1.0)

    nsig = 1e-4  # noise amplitude (weak, as in fit_config: nsig=1e-5 for network)
    n_steps = int(duration_ms / dt)

    # Allocate state
    V = np.zeros(n_steps)
    W = np.zeros(n_steps)
    Z_PV_arr = np.zeros(n_steps)
    Z_SST_arr = np.zeros(n_steps)

    # Initial conditions (small random perturbation)
    V[0] = 0.1 + 0.01 * rng.standard_normal()
    W[0] = 0.1 + 0.01 * rng.standard_normal()
    Z_PV_arr[0] = 0.1 + 0.01 * rng.standard_normal()
    Z_SST_arr[0] = 0.1 + 0.01 * rng.standard_normal()

    sqrt_dt = np.sqrt(dt)

    for i in range(n_steps - 1):
        v = V[i]
        w = W[i]
        z_pv = Z_PV_arr[i]
        z_sst = Z_SST_arr[i]

        # ------ Channel activation functions (sigmoid gating) ------
        # Exact equations from LarterBreakspearPVSST lines 190-192
        m_Ca = 0.5 * (1.0 + np.tanh((v - TCa) / d_Ca))
        m_Na = 0.5 * (1.0 + np.tanh((v - TNa) / d_Na))
        m_K_val = 0.5 * (1.0 + np.tanh((v - TK) / d_K))

        # ------ Firing rate functions ------
        # Exact equations from lines 195-201
        QV = 0.5 * QV_max * (1.0 + np.tanh((v - VT) / d_V))
        QZ_PV = 0.5 * QZ_max_PV * (1.0 + np.tanh((z_pv - ZT_PV) / d_Z_PV))
        QZ_SST = 0.5 * QZ_max_SST * (1.0 + np.tanh((z_sst - ZT_SST) / d_Z_SST))

        # ------ Ionic currents (exact equations from lines 205-228) ------
        # For single-node (no network), c_glob = 0
        # Ca current: includes local recurrence only
        I_Ca = (gCa + (1.0 - C) * rNMDA * w_Pyr_Pyr * QV) * m_Ca * (v - VCa)

        # K current
        I_K = gK * w * (v - VK)

        # Leak current
        I_L = gL * (v - VL)

        # Na current with local recurrence
        I_Na = (gNa * m_Na + (1.0 - C) * w_Pyr_Pyr * QV) * (v - VNa)

        # Inhibitory currents from PV and SST (lines 225-228)
        I_inh_PV = w_PV_Pyr * z_pv * QZ_PV
        I_inh_SST = w_SST_Pyr * z_sst * QZ_SST

        # External input to pyramidal
        I_ext_pyr = ane * Iext_Pyr

        # ------ State equations (exact from lines 234-255) ------
        # dV/dt
        dV = t_scale * (-I_Ca - I_K - I_L - I_Na - I_inh_PV - I_inh_SST + I_ext_pyr)

        # dW/dt
        dW = t_scale * phi * (m_K_val - w) / tau_K

        # dZ_PV/dt (PV interneuron dynamics, line 242-247)
        dZ_PV = t_scale * b_PV * (
            ani * Iext_PV
            + w_Pyr_PV * v * QV
            - w_SST_PV * z_sst * QZ_SST
            - w_PV_PV * z_pv * QZ_PV
        )

        # dZ_SST/dt (SST interneuron dynamics, line 250-255)
        dZ_SST = t_scale * b_SST * (
            ani * Iext_SST
            + w_Pyr_SST * v * QV
            - w_PV_SST * z_pv * QZ_PV
            - w_SST_SST * z_sst * QZ_SST
        )

        # Euler-Maruyama integration (noise on V only, as in build_network)
        V[i + 1] = v + dV * dt + nsig * sqrt_dt * rng.standard_normal()
        W[i + 1] = w + dW * dt
        Z_PV_arr[i + 1] = z_pv + dZ_PV * dt
        Z_SST_arr[i + 1] = z_sst + dZ_SST * dt

    t = np.arange(n_steps) * dt
    skip_idx = int(transient_skip_ms / dt)
    return t, V, W, Z_PV_arr, Z_SST_arr, skip_idx


# ============================================================================
# 2.2 Generate synthetic observed data (LB4D)
# ============================================================================

print("\n--- 2.2 Generating synthetic LB4D data ---")

# Ground truth: parameters in the spiking regime
# Inspired by INITIAL_DEFAULTS and PARAM_REGISTRY from fit_config.py
LB4D_TRUE_PARAMS = {
    "d_V": 0.85,        # chaotic/spiking regime (> 0.59)
    "C": 0.10,          # coupling (as in INITIAL_DEFAULTS)
    "Iext_Pyr": 0.08,   # pyramidal drive
    "Iext_PV": 0.08,    # PV drive
    "Iext_SST": 0.08,   # SST drive
    "w_Pyr_Pyr": 0.50,  # local recurrence
    "t_scale": 0.6,     # time rescaling
    # All other params at DEFAULT_PARAMS values
}

t_lb, V_lb, W_lb, ZPV_lb, ZSST_lb, skip_lb = lb4d_pvst_simulator(
    LB4D_TRUE_PARAMS, duration_ms=8000, dt=0.1, seed=42
)

V_post = V_lb[skip_lb:]
freq_lb, log_psd_lb = compute_log_psd(V_post, dt_ms=0.1)
var_lb, rng98_lb, kurt_lb = compute_dynamics_metrics(V_post)

print(f"  Dynamics metrics: var={var_lb:.6f}, range98={rng98_lb:.4f}, kurtosis={kurt_lb:.2f}")
print(f"  Regime check: var>AMP_MIN(0.02)? {'YES' if var_lb > 0.02 else 'NO'}, "
      f"kurt>KURT_MIN(3.0)? {'YES' if kurt_lb > 3.0 else 'NO'}")

fig, axes = plt.subplots(2, 3, figsize=(16, 8))

# Time series
axes[0, 0].plot(t_lb[skip_lb:skip_lb+20000], V_lb[skip_lb:skip_lb+20000], "k", lw=0.3)
axes[0, 0].set_xlabel("Time (ms)")
axes[0, 0].set_ylabel("V")
axes[0, 0].set_title("V — Pyramidal membrane potential")

axes[0, 1].plot(t_lb[skip_lb:skip_lb+20000], W_lb[skip_lb:skip_lb+20000], "C0", lw=0.3)
axes[0, 1].set_xlabel("Time (ms)")
axes[0, 1].set_ylabel("W")
axes[0, 1].set_title("W — K+ gating variable")

axes[0, 2].plot(t_lb[skip_lb:skip_lb+20000], ZPV_lb[skip_lb:skip_lb+20000], "C1", lw=0.3,
                label="Z_PV")
axes[0, 2].plot(t_lb[skip_lb:skip_lb+20000], ZSST_lb[skip_lb:skip_lb+20000], "C2", lw=0.3,
                label="Z_SST")
axes[0, 2].set_xlabel("Time (ms)")
axes[0, 2].set_ylabel("Z")
axes[0, 2].set_title("PV and SST inhibitory populations")
axes[0, 2].legend()

# PSD
axes[1, 0].plot(freq_lb, log_psd_lb, "k", lw=2)
axes[1, 0].set_xscale("log")
axes[1, 0].set_xlabel("Frequency (Hz)")
axes[1, 0].set_ylabel("log10 Power")
axes[1, 0].set_title("Log-PSD of V (target for fitting)")

# Phase portrait V vs W
axes[1, 1].plot(V_lb[skip_lb:], W_lb[skip_lb:], "k", lw=0.1, alpha=0.3)
axes[1, 1].set_xlabel("V")
axes[1, 1].set_ylabel("W")
axes[1, 1].set_title("Phase portrait: V vs W")

# Phase portrait Z_PV vs Z_SST
axes[1, 2].plot(ZPV_lb[skip_lb:], ZSST_lb[skip_lb:], "k", lw=0.1, alpha=0.3)
axes[1, 2].set_xlabel("Z_PV")
axes[1, 2].set_ylabel("Z_SST")
axes[1, 2].set_title("Phase portrait: Z_PV vs Z_SST")

plt.suptitle("LB4D-PVST Model: Observed Data (ground truth parameters)", fontsize=14)
plt.tight_layout()
plt.savefig(f"{OUTDIR}/lb4d_observed.png", dpi=150, bbox_inches="tight")
plt.show()
print("  Saved: lb4d_observed.png")


# ============================================================================
# 2.3 Grid search over (d_V, w_Pyr_Pyr) — Stage 1 of the tvbo-optim pipeline
# ============================================================================

print("\n--- 2.3 Grid Search: Stage 1 (d_V, w_Pyr_Pyr) ---")
print("  Mimics SEQUENTIAL_STAGES[0] from fit_config.py")
print("  Bounds: d_V in [0.6, 1.1], w_Pyr_Pyr in [0.25, 0.9]")

dV_grid = np.linspace(0.6, 1.1, 15)
wPP_grid = np.linspace(0.25, 0.9, 15)

lb_loss_grid = np.full((len(dV_grid), len(wPP_grid)), np.nan)
lb_var_grid = np.full_like(lb_loss_grid, np.nan)
lb_kurt_grid = np.full_like(lb_loss_grid, np.nan)

print(f"  Evaluating {len(dV_grid)}x{len(wPP_grid)} = {len(dV_grid)*len(wPP_grid)} points...")

for i, dv in enumerate(dV_grid):
    for j, wpp in enumerate(wPP_grid):
        p = dict(LB4D_TRUE_PARAMS, d_V=dv, w_Pyr_Pyr=wpp)
        try:
            _, V_s, _, _, _, sk = lb4d_pvst_simulator(p, duration_ms=8000, dt=0.1, seed=0)
            V_s_post = V_s[sk:]
            _, lp_s = compute_log_psd(V_s_post, dt_ms=0.1)
            mse, _ = compute_loss_with_optimal_offset(lp_s, log_psd_lb)

            var_s, _, kurt_s = compute_dynamics_metrics(V_s_post)
            lb_var_grid[i, j] = var_s
            lb_kurt_grid[i, j] = kurt_s

            # Mixed-amplitude screening (fit_config.py AMP_MIN=0.02, KURT_MIN=3.0)
            if var_s < 0.02 or kurt_s < 3.0:
                mse += 1e6  # AMP_PENALTY

            lb_loss_grid[i, j] = mse
        except Exception:
            lb_loss_grid[i, j] = 1e6

best_lb = np.unravel_index(np.nanargmin(lb_loss_grid), lb_loss_grid.shape)
print(f"  Best: d_V={dV_grid[best_lb[0]]:.3f}, w_Pyr_Pyr={wPP_grid[best_lb[1]]:.3f}")
print(f"  True: d_V={LB4D_TRUE_PARAMS['d_V']:.3f}, w_Pyr_Pyr={LB4D_TRUE_PARAMS['w_Pyr_Pyr']:.3f}")
print(f"  Loss: {lb_loss_grid[best_lb]:.6f}")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
safe = np.where(np.isfinite(lb_loss_grid), lb_loss_grid, 1e6)
im0 = axes[0].pcolormesh(wPP_grid, dV_grid, np.log10(safe + 1e-10), cmap="viridis")
axes[0].plot(LB4D_TRUE_PARAMS["w_Pyr_Pyr"], LB4D_TRUE_PARAMS["d_V"], "r*", ms=15, label="True")
axes[0].plot(wPP_grid[best_lb[1]], dV_grid[best_lb[0]], "ws", ms=10, label="Grid best")
axes[0].set_xlabel("w_Pyr_Pyr")
axes[0].set_ylabel("d_V")
axes[0].set_title("Loss landscape (log10 MSE)")
plt.colorbar(im0, ax=axes[0])
axes[0].legend()

im1 = axes[1].pcolormesh(wPP_grid, dV_grid, np.log10(lb_var_grid + 1e-10), cmap="magma")
axes[1].axhline(0.59, color="w", ls="--", lw=1, label="d_V=0.59 (chaos onset)")
axes[1].set_xlabel("w_Pyr_Pyr")
axes[1].set_ylabel("d_V")
axes[1].set_title("Variance (amplitude metric)")
plt.colorbar(im1, ax=axes[1])
axes[1].legend()

im2 = axes[2].pcolormesh(wPP_grid, dV_grid, lb_kurt_grid, cmap="inferno")
axes[2].contour(wPP_grid, dV_grid, lb_kurt_grid, levels=[3.0], colors="w", linewidths=2)
axes[2].set_xlabel("w_Pyr_Pyr")
axes[2].set_ylabel("d_V")
axes[2].set_title("Kurtosis (spikiness metric, white=3.0)")
plt.colorbar(im2, ax=axes[2])

plt.suptitle("LB4D Stage 1: Grid over (d_V, w_Pyr_Pyr)", fontsize=14)
plt.tight_layout()
plt.savefig(f"{OUTDIR}/lb4d_grid_search.png", dpi=150, bbox_inches="tight")
plt.show()
print("  Saved: lb4d_grid_search.png")


# ============================================================================
# 2.4 SBI for LB4D-PVST
# ============================================================================

print("\n--- 2.4 SBI for the LB4D-PVST model ---")
print("  Inferring 6 parameters jointly (vs 3-stage grid of 2 params each)")

# Parameter names and bounds (from PARAM_REGISTRY in fit_config.py)
LB4D_SBI_PARAMS = ["d_V", "w_Pyr_Pyr", "C", "Iext_Pyr", "Iext_PV", "Iext_SST"]
LB4D_SBI_BOUNDS_LO = [0.5, 0.25, 0.04, 0.02, 0.01, 0.0]
LB4D_SBI_BOUNDS_HI = [1.1, 0.9, 0.2, 0.25, 0.25, 0.25]
LB4D_TRUE_VALS = [LB4D_TRUE_PARAMS[k] for k in LB4D_SBI_PARAMS]


def lb4d_simulator_for_sbi(theta):
    """
    SBI wrapper: theta -> log-PSD summary statistics.
    theta = [d_V, w_Pyr_Pyr, C, Iext_Pyr, Iext_PV, Iext_SST]
    """
    params = dict(LB4D_TRUE_PARAMS)  # start with defaults
    for k, name in enumerate(LB4D_SBI_PARAMS):
        params[name] = theta[k].item()
    try:
        _, V_s, _, _, _, sk = lb4d_pvst_simulator(
            params, duration_ms=8000, dt=0.1, seed=None)
        V_s_post = V_s[sk:]
        _, log_psd = compute_log_psd(V_s_post, dt_ms=0.1)

        # Append dynamics metrics as extra summary features
        var_s, rng_s, kurt_s = compute_dynamics_metrics(V_s_post)
        extra = np.array([np.log10(var_s + 1e-10), np.log10(rng_s + 1e-10), kurt_s])
        summary = np.concatenate([log_psd, extra])
        return torch.tensor(summary, dtype=torch.float32)
    except Exception:
        return torch.zeros(103, dtype=torch.float32)  # 100 freq + 3 metrics


if SBI_AVAILABLE:
    lb4d_prior = BoxUniform(
        low=torch.tensor(LB4D_SBI_BOUNDS_LO),
        high=torch.tensor(LB4D_SBI_BOUNDS_HI),
    )

    # ---- Generate observed summary ----
    obs_summary = lb4d_simulator_for_sbi(torch.tensor(LB4D_TRUE_VALS))
    print(f"  Summary statistic dim: {obs_summary.shape[0]} (100 freq + 3 metrics)")

    # ---- Single-round SNPE ----
    print("  Training single-round SNPE (2000 simulations)...")
    N_SIM_LB = 2000
    inference_lb = SNPE(prior=lb4d_prior)

    theta_lb = lb4d_prior.sample((N_SIM_LB,))
    x_lb = torch.stack([lb4d_simulator_for_sbi(th) for th in theta_lb])

    inference_lb.append_simulations(theta_lb, x_lb)
    density_lb = inference_lb.train(show_train_summary=False)
    posterior_lb = inference_lb.build_posterior(density_lb)

    samples_lb = posterior_lb.sample((5000,), x=obs_summary)

    print("\n  Single-Round Posterior (LB4D):")
    print(f"  {'Param':<12} {'True':>8} {'Mean':>8} {'Std':>8} {'Median':>8}")
    print("  " + "-" * 48)
    for k, name in enumerate(LB4D_SBI_PARAMS):
        s = samples_lb[:, k].numpy()
        print(f"  {name:<12} {LB4D_TRUE_VALS[k]:>8.3f} {s.mean():>8.3f} "
              f"{s.std():>8.3f} {np.median(s):>8.3f}")

    # ---- Sequential SNPE (3 rounds) ----
    print("\n  Training sequential SNPE (3 rounds x 800 sims)...")
    inference_lb_seq = SNPE(prior=lb4d_prior)
    for r in range(3):
        proposal = lb4d_prior if r == 0 else posterior_lb_seq.set_default_x(obs_summary)
        theta_r = proposal.sample((800,))
        x_r = torch.stack([lb4d_simulator_for_sbi(th) for th in theta_r])
        inference_lb_seq.append_simulations(theta_r, x_r, proposal=proposal)
        dens_r = inference_lb_seq.train(show_train_summary=False)
        posterior_lb_seq = inference_lb_seq.build_posterior(dens_r)

    samples_lb_seq = posterior_lb_seq.sample((5000,), x=obs_summary)

    print("\n  Sequential SNPE Posterior (3 rounds):")
    print(f"  {'Param':<12} {'True':>8} {'Mean':>8} {'Std':>8}")
    print("  " + "-" * 40)
    for k, name in enumerate(LB4D_SBI_PARAMS):
        s = samples_lb_seq[:, k].numpy()
        print(f"  {name:<12} {LB4D_TRUE_VALS[k]:>8.3f} {s.mean():>8.3f} {s.std():>8.3f}")

    # ---- Comprehensive plots ----
    fig, axes = plt.subplots(2, 6, figsize=(24, 8))
    for k, name in enumerate(LB4D_SBI_PARAMS):
        # Row 1: marginal posteriors (single vs sequential)
        s1 = samples_lb[:, k].numpy()
        s3 = samples_lb_seq[:, k].numpy()
        axes[0, k].hist(s1, bins=50, density=True, alpha=0.5, color="steelblue",
                        label="1 round")
        axes[0, k].hist(s3, bins=50, density=True, alpha=0.5, color="coral",
                        label="3 rounds")
        axes[0, k].axvline(LB4D_TRUE_VALS[k], color="red", lw=2,
                           label=f"True={LB4D_TRUE_VALS[k]:.3f}")
        axes[0, k].set_xlabel(name)
        if k == 0:
            axes[0, k].set_ylabel("Density")
        axes[0, k].legend(fontsize=6)

    # Row 2: pairwise joint posteriors (6 choose 2 is too many; show key pairs)
    joint_pairs = [
        (0, 1, "d_V", "w_Pyr_Pyr"),      # regime knobs (Stage 1)
        (3, 4, "Iext_Pyr", "Iext_PV"),    # drive (Stage 2 related)
        (4, 5, "Iext_PV", "Iext_SST"),    # inhibitory drives
        (2, 3, "C", "Iext_Pyr"),          # Stage 3
        (0, 2, "d_V", "C"),              # regime vs coupling
        (1, 3, "w_Pyr_Pyr", "Iext_Pyr"), # recurrence vs drive
    ]
    for pi, (ix, iy, nx, ny) in enumerate(joint_pairs):
        ax = axes[1, pi]
        ax.scatter(samples_lb_seq[:, iy].numpy(), samples_lb_seq[:, ix].numpy(),
                   alpha=0.03, s=2, color="coral")
        ax.plot(LB4D_TRUE_VALS[iy], LB4D_TRUE_VALS[ix], "r*", ms=12)
        ax.set_xlabel(ny, fontsize=8)
        ax.set_ylabel(nx, fontsize=8)
        ax.set_title(f"{nx} vs {ny}", fontsize=9)

    plt.suptitle("LB4D-PVST: SBI Posterior Results (6 parameters)", fontsize=14)
    plt.tight_layout()
    plt.savefig(f"{OUTDIR}/lb4d_sbi_posteriors.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("  Saved: lb4d_sbi_posteriors.png")

    # ---- Posterior predictive check ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # PSD posterior predictive
    axes[0].plot(freq_lb, log_psd_lb, "k", lw=2.5, label="Observed", zorder=10)
    for i in range(40):
        p = dict(LB4D_TRUE_PARAMS)
        for k, name in enumerate(LB4D_SBI_PARAMS):
            p[name] = samples_lb_seq[i, k].item()
        _, V_pp, _, _, _, sk_pp = lb4d_pvst_simulator(p, duration_ms=8000, dt=0.1, seed=i)
        _, lp_pp = compute_log_psd(V_pp[sk_pp:], dt_ms=0.1)
        _, lp_aligned = compute_loss_with_optimal_offset(lp_pp, log_psd_lb)
        axes[0].plot(freq_lb, lp_aligned, color="coral", alpha=0.12, lw=0.5)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Frequency (Hz)")
    axes[0].set_ylabel("log10 Power (aligned)")
    axes[0].set_title("Posterior Predictive: Log-PSD")
    axes[0].legend()

    # Time series examples
    for i in range(5):
        p = dict(LB4D_TRUE_PARAMS)
        for k, name in enumerate(LB4D_SBI_PARAMS):
            p[name] = samples_lb_seq[i, k].item()
        _, V_pp, _, _, _, sk_pp = lb4d_pvst_simulator(p, duration_ms=8000, dt=0.1, seed=i)
        axes[1].plot(np.arange(10000) * 0.1, V_pp[sk_pp:sk_pp+10000],
                     alpha=0.5, lw=0.3, label=f"Sample {i+1}")
    axes[1].plot(np.arange(10000) * 0.1, V_lb[skip_lb:skip_lb+10000],
                 "k", lw=0.5, label="Observed")
    axes[1].set_xlabel("Time (ms)")
    axes[1].set_ylabel("V")
    axes[1].set_title("Posterior Predictive: Time Series")
    axes[1].legend(fontsize=7)

    plt.suptitle("LB4D-PVST: Posterior Predictive Checks", fontsize=14)
    plt.tight_layout()
    plt.savefig(f"{OUTDIR}/lb4d_posterior_predictive.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("  Saved: lb4d_posterior_predictive.png")

else:
    print("  SBI not available. Install with: pip install sbi torch")
    print("""
  === Conceptual SBI workflow for LB4D ===

  1. DEFINE PRIOR (bounds from PARAM_REGISTRY):
     prior = BoxUniform(
         low=[0.5, 0.25, 0.04, 0.02, 0.01, 0.0],   # d_V, w_Pyr_Pyr, C, Iext_Pyr, PV, SST
         high=[1.1, 0.9, 0.2, 0.25, 0.25, 0.25]
     )

  2. SIMULATE: Run lb4d_pvst_simulator for each theta ~ prior
     Summary = [log-PSD(100 bins), log(var), log(range98), kurtosis]

  3. TRAIN: SNPE with normalizing flow (NSF/MAF)
     Loss: -sum log q_phi(theta | x)

  4. INFER: posterior.sample(x=x_observed)

  Advantages over the tvbo-optim grid search:
  - Joint 6D posterior (vs 3 x 2D staged descent)
  - Full uncertainty quantification
  - ~2000 sims vs ~150k (grid + SLURM)
  - Reveals parameter correlations (e.g., d_V-C tradeoff)
  """)


# ============================================================================
# PART 3: COMPREHENSIVE COMPARISON
# ============================================================================

print("\n\n" + "=" * 78)
print("  COMPARISON: Grid Search vs SBI")
print("=" * 78)

print("""
+------------------------+-------------------+-------------------+-------------------+
| Feature                | Grid Search       | Single-Round SBI  | Sequential SBI    |
|                        | (tvbo-optim)      | (SNPE)            | (SNPE-C)          |
+------------------------+-------------------+-------------------+-------------------+
| Simulations            | N^d exponential   | ~1k-5k fixed      | ~500/round x R    |
|                        | (LB4D: ~150k)     |                   |                   |
+------------------------+-------------------+-------------------+-------------------+
| Params jointly         | 2 at a time       | All at once       | All at once       |
|                        | (staged descent)  |                   |                   |
+------------------------+-------------------+-------------------+-------------------+
| Output                 | Point estimate    | Full posterior     | Sharper posterior  |
+------------------------+-------------------+-------------------+-------------------+
| Uncertainty            | None              | Yes               | Yes               |
+------------------------+-------------------+-------------------+-------------------+
| Correlations           | Not visible       | Revealed in       | Better resolved   |
|                        |                   | joint posterior    |                   |
+------------------------+-------------------+-------------------+-------------------+
| Amortized              | No                | Yes (any new obs) | No (obs-specific) |
+------------------------+-------------------+-------------------+-------------------+
| Regime screening       | Post-hoc penalty  | Can encode as     | Natural via       |
|                        | (AMP_MIN, KURT)   | summary features  | proposal focusing |
+------------------------+-------------------+-------------------+-------------------+
| Parallelism            | SLURM + GridAxis  | Embarrassingly    | Per-round batch   |
|                        | + ParallelExec    | parallel sims     |                   |
+------------------------+-------------------+-------------------+-------------------+
| Implementation         | tvbo-optim/JAX    | sbi + PyTorch     | sbi + PyTorch     |
+------------------------+-------------------+-------------------+-------------------+

For the LB4D-PVST model with 6-8 free parameters:
  Grid search (tvbo-optim pipeline):
    - 3 stages x 15^2 = 675 evals/job x 225 SLURM jobs = 151,875 total sims
    - Each sim: ~1-5 sec => total: 40-200 CPU-hours
    - Staged descent may miss global optima due to sequential freezing

  SBI (SNPE):
    - 2000 sims + training (~5 min) = ~2-3 CPU-hours
    - Full 6D posterior with correlations
    - Amortized: new patient/recording = one forward pass
""")


# ============================================================================
# PART 4: SBI DIAGNOSTICS AND VALIDATION
# ============================================================================

print("\n" + "=" * 78)
print("  PART 4: SBI Diagnostics")
print("=" * 78)

if SBI_AVAILABLE:
    print("\n--- 4.1 Simulation-Based Calibration (SBC) ---")
    print("  SBC checks if credible intervals are well-calibrated:")
    print("  For well-calibrated posteriors, the rank statistic should be uniform.")

    N_SBC = 100
    ranks = np.zeros((N_SBC, len(LB4D_SBI_PARAMS)))

    print(f"  Running {N_SBC} SBC iterations...")
    for sbc_i in range(N_SBC):
        # Draw theta from prior
        theta_true = lb4d_prior.sample((1,)).squeeze()
        # Simulate
        x_sim = lb4d_simulator_for_sbi(theta_true)
        # Get posterior samples
        post_samples = posterior_lb_seq.sample((200,), x=x_sim)
        # Compute ranks
        for k in range(len(LB4D_SBI_PARAMS)):
            ranks[sbc_i, k] = (post_samples[:, k] < theta_true[k]).float().mean().item()

    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for k, name in enumerate(LB4D_SBI_PARAMS):
        ax = axes[k // 3, k % 3]
        ax.hist(ranks[:, k], bins=20, density=True, alpha=0.7, color="steelblue",
                edgecolor="white")
        ax.axhline(1.0, color="red", ls="--", lw=1, label="Uniform")
        ax.set_xlabel("Rank")
        ax.set_ylabel("Density")
        ax.set_title(f"SBC: {name}")
        ax.legend()
    plt.suptitle("Simulation-Based Calibration (should be ~uniform)", fontsize=14)
    plt.tight_layout()
    plt.savefig(f"{OUTDIR}/lb4d_sbc.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("  Saved: lb4d_sbc.png")

    print("\n--- 4.2 Coverage Test ---")
    print("  Checking if X% credible intervals contain the true value X% of the time.")

    alphas = [0.5, 0.8, 0.9, 0.95]
    coverage = {a: np.zeros(len(LB4D_SBI_PARAMS)) for a in alphas}

    for sbc_i in range(N_SBC):
        theta_true = lb4d_prior.sample((1,)).squeeze()
        x_sim = lb4d_simulator_for_sbi(theta_true)
        post_samples = posterior_lb_seq.sample((500,), x=x_sim)

        for k in range(len(LB4D_SBI_PARAMS)):
            for alpha in alphas:
                lo_q = (1 - alpha) / 2
                hi_q = 1 - lo_q
                lo_val = torch.quantile(post_samples[:, k], lo_q).item()
                hi_val = torch.quantile(post_samples[:, k], hi_q).item()
                if lo_val <= theta_true[k].item() <= hi_val:
                    coverage[alpha][k] += 1

    print(f"\n  {'Param':<12}", end="")
    for a in alphas:
        print(f"  {100*a:.0f}% CI", end="")
    print()
    print("  " + "-" * 56)
    for k, name in enumerate(LB4D_SBI_PARAMS):
        print(f"  {name:<12}", end="")
        for a in alphas:
            cov = coverage[a][k] / N_SBC
            print(f"  {100*cov:>5.1f}%", end="")
        print()


# ============================================================================
# PART 5: ADVANCED TOPICS
# ============================================================================

print("\n\n" + "=" * 78)
print("  PART 5: Advanced Topics")
print("=" * 78)

print("""
5.1 EMBEDDING NETWORKS (learned summary statistics)
----------------------------------------------------
Instead of hand-crafted log-PSD, train a neural network to learn optimal
summary statistics from raw time series:

    embedding_net = torch.nn.Sequential(
        torch.nn.Conv1d(1, 32, kernel_size=50, stride=10),
        torch.nn.ReLU(),
        torch.nn.Conv1d(32, 64, kernel_size=20, stride=5),
        torch.nn.ReLU(),
        torch.nn.AdaptiveAvgPool1d(16),
        torch.nn.Flatten(),
        torch.nn.Linear(64 * 16, 64),
    )
    inference = SNPE(prior, density_estimator="nsf",
                     embedding_net=embedding_net)

The embedding network is trained jointly with the density estimator.
This can capture phase, waveform shape, and temporal structure beyond PSD.

5.2 MODEL COMPARISON
---------------------
Compare LB models with vs without SST interneurons:
  - Augment parameter vector with a discrete model index m in {0, 1}
  - Use NRE (Neural Ratio Estimation) for the Bayes factor:
    B_12 = p(x_obs | M1) / p(x_obs | M2)

5.3 INTEGRATION WITH tvbo-optim
---------------------------------
SBI can complement the tvbo-optim pipeline:
  1. Use grid search results to build an INFORMATIVE prior (not uniform)
  2. Run SBI with the informative prior for efficient posterior estimation
  3. Use the SBI posterior for uncertainty-aware DBS optimization
  4. Amortize across patients for clinical deployment

5.4 GPU-ACCELERATED SIMULATION
-------------------------------
For large-scale SBI (>10k simulations):
  - Port the LB4D model to JAX/JIT (already done in tvbo-optim!)
  - Batch simulations on GPU using jax.vmap
  - Use sbi's built-in GPU support for training
  - 10,000 sims on GPU: ~minutes vs ~hours on CPU
""")

print("\nTutorial complete!")
print(f"Output files saved to: {OUTDIR}/")
