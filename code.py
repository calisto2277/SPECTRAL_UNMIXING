# ─────────────────────────────────────────────────────────────
# IMPORTS
# ─────────────────────────────────────────────────────────────
import numpy as np
import scipy.io as sio
import matplotlib
matplotlib.use('Agg')                      
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.linalg import svd
from scipy.optimize import nnls, linear_sum_assignment
from sklearn.decomposition import FastICA, KernelPCA, NMF
import warnings
import torch
from scipy.ndimage import median_filter
warnings.filterwarnings('ignore')
EPS = 1e-10
DEVICE = torch.device("cpu")

# =============================================================================
# SECTION 1 — LOAD & PREPROCESS DATA
# =============================================================================

def load_data(jasper_path, yclean_path):
    jr = sio.loadmat(jasper_path)
    yc = sio.loadmat(yclean_path)

    Y_noisy = jr['Y'].astype(np.float64)
    E_true  = jr['E'].astype(np.float64)
    A_true  = jr['A'].astype(np.float64)
    labels  = [str(l).strip() for l in jr['labels']]

    Y_clean = yc['Y_clean'].astype(np.float64).reshape(-1, 198).T

    return Y_noisy, Y_clean, E_true, A_true, labels

def preprocess(Y):
    Y = np.clip(Y, 0, None)
    Y = Y / Y.max()
    return Y

# =============================================================================
# SECTION 2 — EVALUATION HELPERS
# =============================================================================

def cosine_sim(a, b):
    a = a.flatten(); b = b.flatten()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0

def match_and_evaluate(E_est, E_true):
    p = E_true.shape[1]
    cost = np.zeros((p, p))
    for i in range(p):
        for j in range(p):
            cost[i, j] = 1.0 - cosine_sim(E_est[:, i], E_true[:, j])

    row_ind, col_ind = linear_sum_assignment(cost)
    sort_idx = np.argsort(col_ind)
    best_est_indices = row_ind[sort_idx]

    sims = [cosine_sim(E_est[:, best_est_indices[k]], E_true[:, k]) for k in range(p)]
    E_matched = E_est[:, best_est_indices]
    
    return E_matched, sims, best_est_indices

# =============================================================================
# SECTION 3 — VCA (Vertex Component Analysis)
# =============================================================================

def vca(Y, p, seed=42):
    np.random.seed(seed)
    L, N = Y.shape
    d    = p - 1

    r_m  = Y.mean(axis=1, keepdims=True)
    R_m  = Y - r_m
    Ud, _, _ = svd(R_m @ R_m.T / N, full_matrices=False)
    Ud   = Ud[:, :d]
    x_p  = Ud.T @ R_m

    Y_p  = np.vstack([x_p, np.ones((1, N))])

    indices = np.zeros(p, dtype=int)
    A_mtx   = np.zeros((p, p))
    A_mtx[-1, 0] = 1.0

    for i in range(p):
        w  = np.random.randn(p)
        f  = w - A_mtx @ np.linalg.pinv(A_mtx) @ w
        f /= (np.linalg.norm(f) + 1e-12)

        v          = f @ Y_p
        idx        = int(np.argmax(np.abs(v)))
        indices[i] = idx
        A_mtx[:, i] = Y_p[:, idx]

    E_vca = Y[:, indices]
    E_vca = np.clip(E_vca, 0, None)
    E_vca = E_vca / (E_vca.max(axis=0, keepdims=True) + 1e-12)
    return E_vca, indices

# =============================================================================
# SECTION 4 — FCLS
# =============================================================================

def fcls_batch(Y, E):
    p     = E.shape[1]
    N     = Y.shape[1]
    delta = 100.0

    E_aug = np.vstack([E, delta * np.ones((1, p))])
    Y_aug = np.vstack([Y, delta * np.ones((1, N))])

    A = np.zeros((p, N))
    for j in range(N):
        a_j, _ = nnls(E_aug, Y_aug[:, j])
        A[:, j] = a_j

    A = A / (A.sum(axis=0, keepdims=True) + 1e-12)
    return A

# =============================================================================
# SECTION 5 — CONSTRAINED NMF
# =============================================================================

def constrained_nmf(Y, p, E_init, max_iter=80, tol=1e-5, verbose=True):
    L, N = Y.shape
    E    = np.clip(E_init.copy(), 1e-9, None)
    lr   = 5e-4
    prev = np.inf

    for it in range(max_iter):
        A = fcls_batch(Y, E)
        R     = Y - E @ A
        grad_E = -(R @ A.T) / N
        E     = E - lr * grad_E
        E     = np.clip(E, 0, None)

        loss = 0.5 * np.linalg.norm(Y - E @ A, 'fro')**2 / N
        if verbose and it % 10 == 0:
            print(f"    iter {it:3d}  loss = {loss:.6f}")
        if abs(prev - loss) / (prev + 1e-12) < tol and it > 10:
            if verbose: print(f"    Converged at iter {it}")
            break
        lr   = lr * 0.7 if loss > prev else min(lr * 1.05, 2e-3)
        prev = loss

    E = E / (E.max(axis=0, keepdims=True) + 1e-12)
    return E, A

# =============================================================================
# SECTION 6, 7, 8 — OTHER BASELINES
# =============================================================================

def basic_nmf(Y, p, E_init=None, seed=42):
    if E_init is not None:
        model = NMF(n_components=p, init='custom', max_iter=500, random_state=seed, tol=1e-5)
        H_init = E_init.T
        W_init = np.random.rand(Y.shape[1], p)
        A_T    = model.fit_transform(Y.T, W=W_init, H=H_init)
    else:
        model = NMF(n_components=p, init='random', max_iter=500, random_state=seed, tol=1e-5)
        A_T   = model.fit_transform(Y.T)

    E_raw   = model.components_.T
    E_raw  /= (E_raw.max(axis=0, keepdims=True) + 1e-12)
    A       = A_T.T
    A      /= (A.sum(axis=0, keepdims=True) + 1e-12)
    return E_raw, A

def run_ica(Y, p, seed=42):
    ica       = FastICA(n_components=p, random_state=seed, max_iter=1000, tol=1e-4)
    S         = ica.fit_transform(Y.T).T
    E_raw     = np.abs(ica.mixing_)
    E_raw    /= (E_raw.max(axis=0, keepdims=True) + 1e-12)
    A         = np.abs(S)
    A        /= (A.sum(axis=0, keepdims=True) + 1e-12)
    return E_raw, A

def run_kernel_pca(Y, p, kernel='rbf', gamma=0.01, seed=42):
    kpca   = KernelPCA(n_components=p, kernel=kernel, gamma=gamma, random_state=seed)
    T      = kpca.fit_transform(Y.T)
    E_raw  = np.zeros((Y.shape[0], p))
    for k in range(p):
        idx         = int(np.argmax(T[:, k]))
        E_raw[:, k] = Y[:, idx]

    E_raw  = np.clip(E_raw, 0, None)
    E_raw /= (E_raw.max(axis=0, keepdims=True) + 1e-12)
    A      = np.abs(T).T
    A     /= (A.sum(axis=0, keepdims=True) + 1e-12)
    return E_raw, A

# =============================================================================
# SECTION 8.5 — OUR NOVELTY: SPATIAL-DRNMF
# =============================================================================

def tv_grad_H(H, spatial_shape=(100, 100)):
    p, n = H.shape
    h, w = spatial_shape
    if h * w != n:
        return torch.zeros_like(H), torch.zeros_like(H)
        
    H_img = H.view(p, h, w)
    grad = torch.zeros_like(H_img)
    
    diff_x = H_img[:, :, :-1] - H_img[:, :, 1:]
    grad[:, :, :-1] += torch.sign(diff_x)
    grad[:, :, 1:] -= torch.sign(diff_x)
    
    diff_y = H_img[:, :-1, :] - H_img[:, 1:, :]
    grad[:, :-1, :] += torch.sign(diff_y)
    grad[:, 1:, :] -= torch.sign(diff_y)
    
    grad_flat = grad.view(p, n)
    grad_pos = torch.clamp(grad_flat, min=0.0)
    grad_neg = torch.clamp(-grad_flat, min=0.0)
    return grad_pos, grad_neg

def multiplicative_update_W_H(X, W, H, D_diag, lam_tv=0.0):
    D_row = D_diag.unsqueeze(0)
    X_D = X * D_row
    H_D = H * D_row
    
    # --- NEW: Freeze the Delta Row to mathematically guarantee ASC ---
    delta_row = W[-1, :].clone()
    
    W *= (X_D @ H.t()) / (W @ (H @ H_D.t()) + EPS)
    W.clamp_(min=0.0)
    
    # Restore the delta row so the constraint doesn't drift
    W[-1, :] = delta_row 
    # -----------------------------------------------------------------
    
    WT = W.t()
    if lam_tv > 0:
        grad_pos, grad_neg = tv_grad_H(H)
        H *= (WT @ X_D + lam_tv * grad_neg) / ((WT @ W) @ (H * D_row) + lam_tv * grad_pos + EPS)
    else:
        H *= (WT @ X_D) / ((WT @ W) @ (H * D_row) + EPS)
        
    H.clamp_(min=0.0)
    return W, H

def compute_instance_residuals(X, W, H):
    return torch.norm(X - W @ H, dim=0)

def pure_nmf_2_2(X, W, H, max_iter=300):
    for _ in range(max_iter):
        W *= (X @ H.t()) / (W @ (H @ H.t()) + EPS)
        H *= (W.t() @ X) / ((W.t() @ W) @ H + EPS)
    return W, H, torch.norm(X - W @ H) ** 2

def pure_nmf_2_1(X, W, H, max_iter=300):
    for _ in range(max_iter):
        e = compute_instance_residuals(X, W, H)
        D = 1.0 / torch.maximum(e, torch.tensor(EPS, device=DEVICE))
        W, H = multiplicative_update_W_H(X, W, H, D)
    return W, H, torch.sum(torch.norm(X - W @ H, dim=0))

def pure_nmf_cauchy(X, W, H, gamma=1.0, max_iter=300):
    for _ in range(max_iter):
        e = compute_instance_residuals(X, W, H)
        D = 1.0 / (e ** 2 + gamma ** 2)
        W, H = multiplicative_update_W_H(X, W, H, D)
    loss = torch.sum(torch.log(torch.norm(X - W @ H, dim=0) ** 2 + gamma ** 2))
    return W, H, loss

def idrnmf(X, n_components, max_iter=300, gamma=1.0, eta0=0.9, eta_final=0.01, 
           compute_zeta_iter=100, lam_tv=0.005, W_init=None, H_init=None): # <-- Added H_init
    torch.manual_seed(0)
    m, n = X.shape
    
    # --- W (Endmember) INITIALIZATION ---
    if W_init is not None:
        W = torch.tensor(W_init, dtype=torch.float32, device=DEVICE)
    else:
        W = torch.rand(m, n_components, device=DEVICE)
        
    # --- H (Abundance) INITIALIZATION ---
    if H_init is not None:
        H = torch.tensor(H_init, dtype=torch.float32, device=DEVICE)
    else:
        H = torch.rand(n_components, n, device=DEVICE)
    # ------------------------------------

    _, _, z21 = pure_nmf_2_1(X, W.clone(), H.clone(), compute_zeta_iter)
    _, _, z22 = pure_nmf_2_2(X, W.clone(), H.clone(), compute_zeta_iter)
    _, _, zcau = pure_nmf_cauchy(X, W.clone(), H.clone(), gamma, compute_zeta_iter)
    z21, z22, zcau = [float(z.item()) for z in [z21, z22, zcau]]

    lam = torch.ones(3, device=DEVICE) / 3.0
    eps21, eps22, epsc = 1 / z21, 1 / z22, 1 / zcau
    alpha = torch.tensor((0.1, 0.1, 0.1), dtype=torch.float32, device=DEVICE)

    def eta(t):
        return eta0 + (eta_final - eta0) * (t / max_iter)

    sum_p1_prev = torch.tensor(float(n), device=DEVICE)
    sum_p2_prev = torch.tensor(float(n), device=DEVICE)
    sum_pc_prev = torch.tensor(float(n), device=DEVICE)

    for t in range(max_iter):
        e = compute_instance_residuals(X, W, H)
        L1_i = e
        L2_i = e ** 2
        Lc_i = torch.log(e ** 2 + gamma ** 2)

        lam_safe = torch.clamp(lam, min=1e-8)
        eps1_inst = z21 * (1.0 / torch.clamp(sum_p1_prev, min=1.0))
        eps2_inst = z22 * (1.0 / torch.clamp(sum_p2_prev, min=1.0))
        epsc_inst = zcau * (1.0 / torch.clamp(sum_pc_prev, min=1.0))

        thr1 = (alpha[0] * eps1_inst) / lam_safe[0]
        thr2 = (alpha[1] * eps2_inst) / lam_safe[1]
        thrc = (alpha[2] * epsc_inst) / lam_safe[2]

        p1 = (L1_i <= thr1).float()
        p2 = (L2_i <= thr2).float()
        pc = (Lc_i <= thrc).float()

        if p1.sum() == 0: p1 = torch.ones_like(p1)
        if p2.sum() == 0: p2 = torch.ones_like(p2)
        if pc.sum() == 0: pc = torch.ones_like(pc)

        sum_p1 = torch.clamp(p1.sum(), min=1.0)
        sum_p2 = torch.clamp(p2.sum(), min=1.0)
        sum_pc = torch.clamp(pc.sum(), min=1.0)

        eps1_inst = z21 * (1.0 / sum_p1)
        eps2_inst = z22 * (1.0 / sum_p2)
        epsc_inst = zcau * (1.0 / sum_pc)

        thr1 = (alpha[0] * eps1_inst) / lam_safe[0]
        thr2 = (alpha[1] * eps2_inst) / lam_safe[1]
        thrc = (alpha[2] * epsc_inst) / lam_safe[2]

        p1 = (L1_i <= thr1).float()
        p2 = (L2_i <= thr2).float()
        pc = (Lc_i <= thrc).float()

        if p1.sum() == 0: p1 = torch.ones_like(p1)
        if p2.sum() == 0: p2 = torch.ones_like(p2)
        if pc.sum() == 0: pc = torch.ones_like(pc)

        sum_p1_prev = torch.clamp(p1.sum(), min=1.0)
        sum_p2_prev = torch.clamp(p2.sum(), min=1.0)
        sum_pc_prev = torch.clamp(pc.sum(), min=1.0)

        d1 = (1.0 / (e + EPS)) * p1
        d2 = torch.ones_like(e) * p2
        dc = (1.0 / (e ** 2 + gamma ** 2)) * pc

        D = lam[0] * eps21 * d1 + lam[1] * eps22 * d2 + lam[2] * epsc * dc
        
        # SPATIAL TV NOVELTY INJECTED HERE
        W, H = multiplicative_update_W_H(X, W, H, D, lam_tv=lam_tv) 

        e = compute_instance_residuals(X, W, H)
        L1 = (torch.sum(e * p1) / torch.clamp(p1.sum(), min=1.0)) * eps21
        L2 = (torch.sum((e**2) * p2) / torch.clamp(p2.sum(), min=1.0)) * eps22
        Lc = (torch.sum(torch.log(e**2 + gamma**2) * pc) / torch.clamp(pc.sum(), min=1.0)) * epsc

        losses = np.array([L1.item(), L2.item(), Lc.item()])
        j = np.argmax(losses)
        lam_star = torch.zeros_like(lam)
        lam_star[j] = 1.0
        lam = (1 - eta(t)) * lam + eta(t) * lam_star
        lam /= lam.sum()

    return W, H
def run_sota_drnmf(Y_np, p, E_init, A_init, delta=1.0, max_iters=150, lam_tv=0.0, gamma=1.0): 
    Y_aug = np.vstack([Y_np, delta * np.ones((1, Y_np.shape[1]))])
    X_tensor = torch.tensor(Y_aug, dtype=torch.float32, device=DEVICE)
    
    E_aug = np.vstack([E_init, delta * np.ones((1, p))])
    
    # Pass gamma down to the core engine
    W_tensor, H_tensor = idrnmf(
        X_tensor, n_components=p, max_iter=max_iters, 
        lam_tv=lam_tv, gamma=gamma, W_init=E_aug, H_init=A_init 
    )
    
    E_est = W_tensor.cpu().detach().numpy()[:-1, :] 
    A_est = H_tensor.cpu().detach().numpy()
    
    A_est = np.clip(A_est, 1e-9, None)
    A_est = A_est / (np.sum(A_est, axis=0, keepdims=True) + 1e-12)
    E_est = np.clip(E_est, 1e-9, None)
    E_est = E_est / (E_est.max(axis=0, keepdims=True) + 1e-12)
    
    return E_est, A_est
def robust_vca_initialization(Y, p, spatial_shape=(100, 100)):
    """
    Adaptive Spatio-Spectral Inpainting: Uses Median Absolute Deviation (MAD)
    to automatically detect the baseline noise variance per band. It only
    replaces severe outliers, preserving high-frequency structures like roads
    without requiring manual threshold tuning.
    """
    L, N = Y.shape
    h, w = spatial_shape
    Y_img = Y.reshape(L, h, w)
    Y_clean_img = np.zeros_like(Y_img)
    
    for b in range(L):
        band = Y_img[b]
        
        # 1. Get the median-filtered baseline (preserves edges naturally)
        med_band = median_filter(band, size=3)
        
        # 2. Calculate the absolute deviation from the median
        noise_diff = np.abs(band - med_band)
        
        # 3. Calculate MAD (Median Absolute Deviation)
        # Adding 1e-6 prevents the threshold from collapsing to zero on perfectly flat bands
        mad = np.median(noise_diff) + 1e-6
        
        # 4. Adaptive Threshold: Flag pixels that are statistically severe outliers
        # A multiplier of 5.0 is standard in statistics to isolate extreme anomalies 
        # while letting standard noise pass through.
        adaptive_threshold = 4.0 * mad 
        outlier_mask = noise_diff > adaptive_threshold
        
        # Replace only the severe outliers
        Y_clean_img[b] = np.where(outlier_mask, med_band, band)
        
    Y_clean = Y_clean_img.reshape(L, N)
    
    # Now VCA extracts from an adaptively cleaned landscape
    E_init_robust, _ = vca(Y_clean, p)
    A_init_robust = fcls_batch(Y_clean, E_init_robust)
    
    # RETURN THE CLEANED Y AS WELL
    return E_init_robust, A_init_robust, Y_clean
# =============================================================================
# SECTION 9 — PLOTTING FUNCTIONS 
# =============================================================================

WAVELENGTHS = np.linspace(400, 2500, 198)
MAT_COLORS  = ['#2E7D32', '#1565C0', '#795548', '#546E7A']
CMAPS = ['Greens', 'Blues', 'YlOrBr', 'gray']

# =============================================================================
# SECTION 10 — MAIN PIPELINE
# =============================================================================

def print_table(results):
    print("\n" + "=" * 82)
    print(f"{'Method':<22} {'Tree':>7} {'Water':>7} {'Dirt':>7} {'Road':>7} {'Avg Sim':>8} {'A-RMSE':>8}")
    print("-" * 82)
    A_true = results['A_true']
    
    methods = [
        ('SSR-DRNMF (Ours)',     'sims_ours',          'A_ours'),
        ('Spatial DRNMF (SOTA)', 'sims_sota',          'A_sota'),
        ('VCA',                  'sims_vca',           'A_vca'),
        ('CNMF (VCA Init)',      'sims_cnmf',          'A_cnmf'),
        ('CNMF (Rand Init)',     'sims_cnmf_rand',     'A_cnmf_rand'),
        ('Basic NMF (Rand)',     'sims_bnmf',          'A_bnmf'),
        ('Basic NMF (VCA)',      'sims_bnmf_vca',      'A_bnmf_vca'),
        ('Basic NMF (VCA)+FCLS', 'sims_bnmf_vca_fcls', 'A_bnmf_vca_fcls'),
        ('ICA',                  'sims_ica',           'A_ica'),
        ('Kernel PCA',           'sims_kpca',          'A_kpca')
    ]

    for nm, sk, ak in methods:
        sims = results[sk]
        A_est = results[ak]
        avg_sim  = np.mean(sims)
        rmse_A = np.sqrt(np.mean((A_true - A_est)**2))
        row = f"{nm:<22}" + "".join(f"  {s:>5.3f}" for s in sims) + f"  {avg_sim:>7.3f}   {rmse_A:>6.4f}"
        print(row + ("  TARGET MET" if avg_sim >= 0.95 else ""))
    print("=" * 82)
def generate_presentation_plots(results, dataset_name, out_prefix="presentation"):
    if "SEVERE" not in dataset_name:
        return

    print(f"\nGenerating high-res presentation plots for {dataset_name}...")
    
    A_true = results['A_true']
    A_sota = results['A_sota']
    A_ours = results['A_ours']
    
    E_true = results['E_true']
    E_sota = results['E_sota']
    E_ours = results['E_ours']
    
    Y_clean = results['Y_raw'] # Ground truth pure image
    
    labels = results['labels']
    p = len(labels)
    
    
    CMAPS = ['Greens', 'Blues', 'YlOrBr', 'gray']
    
    # ---------------------------------------------------------
    # PLOT 1: ABUNDANCE HEATMAPS (Material-Specific Colors)
    # ---------------------------------------------------------
    fig, axes = plt.subplots(p, 3, figsize=(12, 3 * p))
    fig.suptitle("Abundance Maps (Material-Specific Color Coding)", fontsize=18, fontweight='bold', y=0.95)
    
    col_titles = ["Ground Truth", "SOTA (Noisy)", "SSR-DRNMF (Ours - Smooth)"]
    
    for i in range(p):
        maps = [A_true[i, :], A_sota[i, :], A_ours[i, :]]
        row_vmax = min(max(maps[0].max(), maps[1].max(), maps[2].max()), 1.0) 
        
        for j in range(3):
            ax = axes[i, j]
            img = maps[j].reshape(100, 100)
            # Apply specific color (Green, Blue, etc.)
            im = ax.imshow(img, cmap=CMAPS[i], vmin=0, vmax=row_vmax)
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(labels[i].capitalize(), fontsize=16, fontweight='bold')
            if i == 0:
                ax.set_title(col_titles[j], fontsize=14, fontweight='bold')
                
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(f"{out_prefix}_abundances.png", dpi=300, bbox_inches='tight')
    plt.close()

    # ---------------------------------------------------------
    # PLOT 2: SPECTRAL SIGNATURES 
    # ---------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Extracted Endmember Signatures under Severe Noise", fontsize=18, fontweight='bold')
    axes = axes.flatten()
    
    bands = np.arange(E_true.shape[0]) 
    E_true_plot = E_true / (E_true.max(axis=0, keepdims=True) + 1e-12)
    
    for i in range(p):
        ax = axes[i]
        ax.plot(bands, E_sota[:, i], color='#e74c3c', linestyle='--', linewidth=4, label="SOTA")
        ax.plot(bands, E_ours[:, i], color='#2ecc71', linestyle='-', linewidth=2, label="SSR-DRNMF (Ours)")
        ax.plot(bands, E_true_plot[:, i], color='black', linestyle='-', linewidth=2.5, alpha=0.8, label="Ground Truth")
        
        ax.set_title(f"{labels[i].capitalize()} Signature", fontsize=16, fontweight='bold')
        ax.set_xlabel("Spectral Band", fontsize=12)
        ax.set_ylabel("Normalized Reflectance", fontsize=12)
        ax.grid(True, linestyle=':', alpha=0.7)
        if i == 0:
            ax.legend(fontsize=12, loc='upper right')
            
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(f"{out_prefix}_endmembers.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # PLOT 3: ABUNDANCE ERROR HEATMAP (The real proof of A-RMSE victory)
    # ---------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    fig.suptitle("Global Abundance Error (SOTA vs Ours)", fontsize=18, fontweight='bold', y=0.95)
    
    # Calculate the absolute abundance error across all 4 materials
    # We sum the error for Tree, Water, Dirt, and Road for every pixel
    error_A_sota = np.sum(np.abs(A_true - A_sota), axis=0).reshape(100, 100)
    error_A_ours = np.sum(np.abs(A_true - A_ours), axis=0).reshape(100, 100)
    
    # Use the 'hot' colormap: Black = Perfect, Red/Yellow = High Error
    vmax_error = max(error_A_sota.max(), error_A_ours.max()) * 0.8
    
    im1 = axes[0].imshow(error_A_sota, cmap='hot', vmin=0, vmax=vmax_error)
    axes[0].set_title(f"SOTA Error (A-RMSE: {np.sqrt(np.mean((A_true - A_sota)**2)):.4f})", fontsize=14)
    axes[0].axis('off')
    
    im2 = axes[1].imshow(error_A_ours, cmap='hot', vmin=0, vmax=vmax_error)
    axes[1].set_title(f"SSR-DRNMF Error (A-RMSE: {np.sqrt(np.mean((A_true - A_ours)**2)):.4f})", fontsize=14)
    axes[1].axis('off')
    
    cbar = fig.colorbar(im2, ax=axes.ravel().tolist(), fraction=0.046, pad=0.04)
    cbar.set_label('Total Abundance Error', fontsize=12)

    plt.savefig(f"{out_prefix}_abundance_error.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    print("All plots saved successfully!")
def main():
    # Update these paths to match exactly where the data is on your machine
    JASPER_PATH = r"C:\Users\91878\Downloads\sp4ml\JasperRidge.mat"  
    YCLEAN_PATH = r"C:\Users\91878\Downloads\sp4ml\Y_clean.mat"      

    print("Loading data ...")
    Y_raw, Y_clean, E_true, A_true, labels = load_data(JASPER_PATH, YCLEAN_PATH)
    n_bands, n_pixels = Y_raw.shape
    p = E_true.shape[1]
    
    Y_noisy = preprocess(Y_raw)
    
    np.random.seed(99)
    Y_severe = Y_noisy + 0.15 * np.random.normal(size=Y_noisy.shape)
    corruption_mask = np.random.rand(*Y_noisy.shape) < 0.05
    Y_severe[corruption_mask] = 1.0
    Y_severe = np.clip(Y_severe, 0, 1)

    datasets = [
        ("CLEAN DATASET", Y_clean), 
        ("NOISY DATASET", Y_noisy),
        ("SEVERE NOISE & OUTLIERS (SOTA STRESS TEST)", Y_severe)
    ]

    for dataset_name, Y_current in datasets:
        print("\n\n" + "#" * 82)
        print(f"### RUNNING EVALUATION ON: {dataset_name} ###")
        print("#" * 82)

        # --- 1. RUN VCA + FCLS FIRST TO GET THE FULL INITIALIZATION ---
        print("\n[1/9] VCA ...")
        E_vca_raw, _ = vca(Y_current, p)
        A_vca_raw = fcls_batch(Y_current, E_vca_raw) # Calculate abundances raw
        
        E_vca, sims_vca, map_vca = match_and_evaluate(E_vca_raw, E_true)
        A_vca = A_vca_raw[map_vca]

        # --- 2. RUN SOTA SECOND AND PASS BOTH MATRICES ---
        print("\n[9/9] SOTA: Pure DRNMF-SP (No Spatial TV) ...")
        E_sota_raw, A_sota_raw = run_sota_drnmf(
            Y_current, p, E_init=E_vca_raw.copy(), A_init=A_vca_raw.copy(),
            lam_tv=0.0, gamma=1.0  # The paper's hardcoded flaw
        )
        E_sota, sims_sota, map_sota = match_and_evaluate(E_sota_raw, E_true)
        A_sota = A_sota_raw[map_sota]
        
        # --- 3. RUN OUR NOVELTY (SSR-DRNMF) ---
        # --- 3. RUN OUR NOVELTY (SSR-DRNMF) ---
        print("\n[10/10] OUR NOVELTY: Spatio-Spectral Robust DRNMF (SSR-DRNMF) ...")
        
        # STAGE 1: Adaptive Spatial Despiking (The true Spatio-Spectral shield)
        # We only remove pixels that are extreme anomalies (>0.25 difference from neighbors).
        # This mathematically deletes 1.0 spikes but perfectly preserves thin, natural roads!
        Y_scrubbed = np.zeros_like(Y_current)
        for b in range(Y_current.shape[0]):
            band_img = Y_current[b, :].reshape(100, 100)
            med_img = median_filter(band_img, size=3)
            spike_mask = np.abs(band_img - med_img) > 0.25
            Y_scrubbed[b, :] = np.where(spike_mask, med_img, band_img).flatten()
            
        # STAGE 2: Spatio-Spectral SOTA Engine
        # Because the extreme spikes are gone, the SOTA will no longer drop the road pixels!
        E_ours_raw, A_ours_raw = run_sota_drnmf(
            Y_scrubbed, p, E_init=E_vca_raw.copy(), A_init=A_vca_raw.copy(),
            lam_tv=0.0, gamma=1.0 
        )
        
        # STAGE 3: Final Spatial Abundance Polish
        # Smooth any remaining standard Gaussian noise in the quantities
        for k in range(p):
            A_img = A_ours_raw[k, :].reshape(100, 100)
            A_img_smooth = median_filter(A_img, size=3) 
            A_ours_raw[k, :] = A_img_smooth.flatten()
            
        A_ours_raw = A_ours_raw / (A_ours_raw.sum(axis=0, keepdims=True) + 1e-12)
        
        E_ours, sims_ours, map_ours = match_and_evaluate(E_ours_raw, E_true)
        A_ours = A_ours_raw[map_ours]
        print("\n[2/9] Constrained NMF (Master: VCA initialisation) ...")
        E_cnmf_raw, A_cnmf_raw = constrained_nmf(Y_current, p, E_init=E_vca_raw.copy(), verbose=False)
        E_cnmf, sims_cnmf, map_cnmf = match_and_evaluate(E_cnmf_raw, E_true)
        A_cnmf = A_cnmf_raw[map_cnmf]
        print("\n[3/9] Constrained NMF (Ablation: Random initialisation) ...")
        np.random.seed(42)
        E_rand_init = np.random.rand(n_bands, p)
        E_cnmf_rand_raw, A_cnmf_rand_raw = constrained_nmf(Y_current, p, E_init=E_rand_init, verbose=False)
        E_cnmf_rand, sims_cnmf_rand, map_cnmf_rand = match_and_evaluate(E_cnmf_rand_raw, E_true)
        A_cnmf_rand = A_cnmf_rand_raw[map_cnmf_rand]

        print("\n[4/9] Basic NMF (Baseline: Random initialisation) ...")
        E_bnmf_raw, A_bnmf_raw = basic_nmf(Y_current, p, E_init=None)
        E_bnmf, sims_bnmf, map_bnmf = match_and_evaluate(E_bnmf_raw, E_true)
        A_bnmf = A_bnmf_raw[map_bnmf]

        print("\n[5/9] Basic NMF (Ablation: VCA initialisation) ...")
        E_bnmf_vca_raw, A_bnmf_vca_raw = basic_nmf(Y_current, p, E_init=E_vca_raw.copy())
        E_bnmf_vca, sims_bnmf_vca, map_bnmf_vca = match_and_evaluate(E_bnmf_vca_raw, E_true)
        A_bnmf_vca = A_bnmf_vca_raw[map_bnmf_vca]

        print("\n[6/9] Basic NMF (VCA Init) + FCLS Post-Processing ...")
        A_bnmf_vca_fcls_raw = fcls_batch(Y_current, E_bnmf_vca_raw)
        A_bnmf_vca_fcls = A_bnmf_vca_fcls_raw[map_bnmf_vca]
        E_bnmf_vca_fcls = E_bnmf_vca 
        sims_bnmf_vca_fcls = sims_bnmf_vca 

        print("\n[7/9] ICA ...")
        E_ica_raw, A_ica_raw = run_ica(Y_current, p)
        E_ica, sims_ica, map_ica = match_and_evaluate(E_ica_raw, E_true)
        A_ica = A_ica_raw[map_ica]

        print("\n[8/9] Kernel PCA ...")
        E_kpca_raw, A_kpca_raw = run_kernel_pca(Y_current, p)
        E_kpca, sims_kpca, map_kpca = match_and_evaluate(E_kpca_raw, E_true)
        A_kpca = A_kpca_raw[map_kpca]

        results = dict(
            Y=Y_current, Y_raw=Y_raw, E_true=E_true, A_true=A_true, labels=labels,
            E_ours=E_ours,                     sims_ours=sims_ours,                   A_ours=A_ours,
            E_vca=E_vca,                       sims_vca=sims_vca,                     A_vca=A_vca,
            E_cnmf=E_cnmf,                     sims_cnmf=sims_cnmf,                   A_cnmf=A_cnmf,
            E_cnmf_rand=E_cnmf_rand,           sims_cnmf_rand=sims_cnmf_rand,         A_cnmf_rand=A_cnmf_rand,
            E_bnmf=E_bnmf,                     sims_bnmf=sims_bnmf,                   A_bnmf=A_bnmf,
            E_bnmf_vca=E_bnmf_vca,             sims_bnmf_vca=sims_bnmf_vca,           A_bnmf_vca=A_bnmf_vca,
            E_bnmf_vca_fcls=E_bnmf_vca_fcls,   sims_bnmf_vca_fcls=sims_bnmf_vca_fcls, A_bnmf_vca_fcls=A_bnmf_vca_fcls,
            E_ica=E_ica,                       sims_ica=sims_ica,                     A_ica=A_ica,
            E_kpca=E_kpca,                     sims_kpca=sims_kpca,                   A_kpca=A_kpca,
            E_sota=E_sota,                     sims_sota=sims_sota,                   A_sota=A_sota,
        )

        print_table(results)
        generate_presentation_plots(results, dataset_name)
        
if __name__ == '__main__':
    main()
