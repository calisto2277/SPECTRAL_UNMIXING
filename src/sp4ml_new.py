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
warnings.filterwarnings('ignore')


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
# SECTION 4 — FCLS (Fully Constrained Least Squares)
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
# SECTION 5 — CONSTRAINED NMF (ASC + ANC, FCLS A-step)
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
# SECTION 6 — BASIC NMF (sklearn, no ASC)
# =============================================================================

def basic_nmf(Y, p, E_init=None, seed=42):
    """
    Standard NMF using sklearn.
    Uses 'random' initialization for the raw baseline, and 'custom' when testing VCA.
    """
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


# =============================================================================
# SECTION 7 — ICA (FastICA)
# =============================================================================

def run_ica(Y, p, seed=42):
    ica       = FastICA(n_components=p, random_state=seed, max_iter=1000, tol=1e-4)
    S         = ica.fit_transform(Y.T).T
    E_raw     = np.abs(ica.mixing_)
    E_raw    /= (E_raw.max(axis=0, keepdims=True) + 1e-12)
    A         = np.abs(S)
    A        /= (A.sum(axis=0, keepdims=True) + 1e-12)
    return E_raw, A


# =============================================================================
# SECTION 8 — KERNEL PCA
# =============================================================================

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
# SECTION 9 — PLOTTING FUNCTIONS 
# =============================================================================

WAVELENGTHS = np.linspace(400, 2500, 198)
MAT_COLORS  = ['#2E7D32', '#1565C0', '#795548', '#546E7A']
CMAPS = ['Greens', 'Blues', 'YlOrBr', 'gray']

METHOD_COLORS = {
    'CNMF (VCA)':        '#E65100',
    'CNMF (Rand)':       '#FF8F00',
    'VCA':               '#6A1B9A',
    'Basic (Rand)':      '#00838F',  
    'Basic (VCA)':       '#00BCD4',
    'Basic (VCA)+FCLS':  '#0097A7',  
    'ICA':               '#AD1457',
    'Kernel PCA':        '#F57F17',
}

def plot_spectra(results, save_path):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("Estimated vs True Endmember Spectra", fontsize=15, fontweight='bold')

    for i, (ax, lbl) in enumerate(zip(axes.flat, results['labels'])):
        
        e_true_norm = results['E_true'][:, i] / (results['E_true'][:, i].max() + 1e-12)
        ax.plot(WAVELENGTHS, e_true_norm, 'k', lw=2.5, label='True', zorder=5)

        
        for name, key, color, ls in [
            ('VCA',        'E_vca',  '#6A1B9A', '-'),
            ('CNMF(VCA)',  'E_cnmf', '#E65100', '--'), 
            ('Basic NMF',  'E_bnmf', '#00838F', '-.'),
            ('ICA',        'E_ica',  '#AD1457', ':'),
            ('Kernel PCA', 'E_kpca', '#F57F17', (0, (3,1,1,1))),
        ]:
            sim = results[f'sims_{key[2:]}'][i]
            ax.plot(WAVELENGTHS, results[key][:, i], color=color, lw=1.6, ls=ls, label=f'{name} ({sim:.3f})')

        ax.set_title(lbl.upper(), fontsize=13, fontweight='bold', color=MAT_COLORS[i])
        
        ax.set_xlabel("Wavelength (nm)", fontsize=10, fontweight='bold')
        ax.set_ylabel("Reflectance", fontsize=10, fontweight='bold')
        
        ax.set_xlim(400, 2500); ax.set_ylim(-0.02, 1.05)
        ax.grid(True, alpha=0.25)
        if i == 0: ax.legend(fontsize=8, loc='upper right')

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_abundance_maps(results, save_path):
    method_labels = ['True', 'CNMF(VCA)', 'VCA', 'Basic NMF', 'ICA', 'KPCA']
    method_A_keys = ['A_true', 'A_cnmf', 'A_vca', 'A_bnmf', 'A_ica', 'A_kpca']

    fig, axes = plt.subplots(4, 6, figsize=(18, 12)) 
    fig.suptitle("Abundance Maps — Baseline Comparison", fontsize=16, fontweight='bold')

    for row, lbl in enumerate(results['labels']):
        for col, (ml, ak) in enumerate(zip(method_labels, method_A_keys)):
            ax = axes[row, col]
            img = results[ak][row].reshape(100, 100)
            im = ax.imshow(img, cmap=CMAPS[row], vmin=0, vmax=1, aspect='equal')
            
            if row == 0: 
                ax.set_title(ml, fontsize=12, fontweight='bold')
            if col == 0:
                ax.set_ylabel(lbl.upper(), fontsize=11, fontweight='bold', color=MAT_COLORS[row])
            ax.set_xticks([]); ax.set_yticks([])
            
            
            cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            if col == 5: 
                cbar.set_label('Fractional Abundance', fontsize=9, fontweight='bold')

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_comparison_bars(results, save_path):
    names    = ['CNMF\n(VCA)', 'CNMF\n(Rand)', 'VCA', 'Basic\n(Rand)', 'Basic\n(VCA)', 'Basic\n+FCLS', 'ICA', 'Kernel\nPCA']
    sim_keys = ['sims_cnmf', 'sims_cnmf_rand', 'sims_vca', 'sims_bnmf', 'sims_bnmf_vca', 'sims_bnmf_vca_fcls', 'sims_ica', 'sims_kpca']
    all_sims = [results[k] for k in sim_keys]
    all_avgs = [np.mean(s) for s in all_sims]

    x, w = np.arange(len(names)), 0.10
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(18, 5))
    fig.suptitle("Cosine Similarity — Full Ablation Comparison", fontsize=14, fontweight='bold')

    for i, (lbl, mc) in enumerate(zip(results['labels'], MAT_COLORS)):
        vals = [s[i] for s in all_sims]
        ax_l.bar(x + i * w, vals, w, label=lbl.upper(), color=mc, alpha=0.85, edgecolor='white')
    ax_l.axhline(0.95, color='red', ls='--', lw=1.5)
    ax_l.set_xticks(x + w * 1.5); ax_l.set_xticklabels(names, fontsize=9)
    
    ax_l.set_xlabel("Unmixing Method", fontsize=11, fontweight='bold')
    ax_l.set_ylabel("Cosine Similarity", fontsize=11, fontweight='bold')
    ax_l.set_ylim(0, 1.1)
    ax_l.set_title("Per-material cosine similarity"); ax_l.legend(fontsize=8, loc='lower right')

    bcolors = ['#E65100' if a >= 0.95 else '#90A4AE' for a in all_avgs]
    bars    = ax_r.bar(names, all_avgs, color=bcolors, alpha=0.88, width=0.6)
    ax_r.axhline(0.95, color='red', ls='--', lw=1.5)
    for bar, avg in zip(bars, all_avgs):
        ax_r.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.004, f'{avg:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    ax_r.set_xlabel("Unmixing Method", fontsize=11, fontweight='bold')
    ax_r.set_ylabel("Average Cosine Similarity", fontsize=11, fontweight='bold')
    ax_r.set_ylim(0, 1.1); ax_r.set_title("Average per method")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_reconstruction_error(results, save_path):
    def err_map(Y, E, A):
        return np.linalg.norm(Y - E @ A, axis=0).reshape(100, 100)

    pairs  = [('CNMF (VCA)', 'E_cnmf', 'A_cnmf'),
              ('VCA',        'E_vca',  'A_vca'),
              ('Basic NMF',  'E_bnmf', 'A_bnmf'),
              ('ICA',        'E_ica',  'A_ica'),
              ('Kernel PCA', 'E_kpca', 'A_kpca')]
    
    errs   = [err_map(results['Y'], results[ek], results[ak]) for _, ek, ak in pairs]
    rmses  = [e.mean() for e in errs]
    vmax   = np.percentile(np.concatenate([e.flat for e in errs]), 97)

    fig, axes = plt.subplots(1, 5, figsize=(18, 4))
    fig.suptitle("Pixel-wise Reconstruction Error (lower = better)", fontsize=14, fontweight='bold')
    for ax, err, (title, _, _), rmse in zip(axes, errs, pairs, rmses):
        im = ax.imshow(err, cmap='hot_r', vmin=0, vmax=vmax)
        ax.set_title(f"{title}\nRMSE = {rmse:.4f}", fontsize=11, fontweight='bold')
        ax.axis('off')
        
       
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Absolute Error', fontsize=8, fontweight='bold')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

def plot_dashboard(results, save_path):
    fig  = plt.figure(figsize=(18, 8))
    fig.suptitle("Signal Separation Report — Final Dashboard", fontsize=16, fontweight='bold', y=0.99)
    gs = gridspec.GridSpec(2, 5, figure=fig, hspace=0.48, wspace=0.38)
    labels = results['labels']

    rgb = results['Y_raw'][[59, 29, 9], :].T.reshape(100, 100, 3)
    rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-12)
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(rgb); ax0.axis('off'); ax0.set_title("False colour\n(bands 60/30/10)", fontsize=10, fontweight='bold')

    for i, lbl in enumerate(labels):
        ax = fig.add_subplot(gs[0, i + 1])
        ax.imshow(results['A_cnmf'][i].reshape(100, 100), cmap=CMAPS[i], vmin=0, vmax=1)
        ax.set_title(f"Master CNMF: {lbl.upper()}\nsim = {results['sims_cnmf'][i]:.3f}", fontsize=10, fontweight='bold', color=MAT_COLORS[i])
        ax.axis('off')

    for i, lbl in enumerate(labels):
        ax = fig.add_subplot(gs[1, i])
        ax.plot(WAVELENGTHS, results['E_true'][:, i] / (results['E_true'][:, i].max() + 1e-12), 'k', lw=2, label='True')
        ax.plot(WAVELENGTHS, results['E_cnmf'][:, i], color=MAT_COLORS[i], lw=1.8, ls='--', label='CNMF')
        ax.set_title(lbl.upper(), fontsize=10, fontweight='bold', color=MAT_COLORS[i])
        
        # --- NEW LABELS ADDED HERE ---
        ax.set_xlabel("Wavelength (nm)", fontsize=8)
        ax.set_ylabel("Reflectance", fontsize=8)
        
        ax.set_ylim(-0.02, 1.05); ax.grid(True, alpha=0.25); 
        if i == 0: ax.legend(fontsize=8)

    ax_rmse = fig.add_subplot(gs[1, 4])
    rmse_vals = []
    keys = [('E_cnmf','A_cnmf'), ('E_cnmf_rand','A_cnmf_rand'), ('E_vca','A_vca'), ('E_bnmf','A_bnmf'), ('E_bnmf_vca','A_bnmf_vca'), ('E_bnmf_vca_fcls','A_bnmf_vca_fcls')]
    names = ['CNMF\n(VCA)','CNMF\n(Rand)', 'VCA', 'Basic\n(Rand)', 'Basic\n(VCA)', 'Basic\n+FCLS']
    for ek, ak in keys:
        rmse_vals.append(np.linalg.norm(results['Y'] - results[ek] @ results[ak], axis=0).mean())
    bars = ax_rmse.bar(range(6), rmse_vals, color=['#E65100','#FF8F00','#6A1B9A','#00838F','#00BCD4', '#0097A7'], alpha=0.85)
    ax_rmse.set_xticks(range(6)); ax_rmse.set_xticklabels(names, fontsize=8)
    
    # --- NEW LABELS ADDED HERE ---
    ax_rmse.set_ylabel("Mean RMSE", fontsize=9, fontweight='bold')
    
    ax_rmse.set_title("Mean recon. error (NMF variants)", fontsize=9, fontweight='bold')
    for b, v in zip(bars, rmse_vals):
        ax_rmse.text(b.get_x() + b.get_width()/2, b.get_height(), f'{v:.3f}', ha='center', va='bottom', fontsize=8)

    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

# =============================================================================
# SECTION 10 — MAIN PIPELINE
# =============================================================================

def print_table(results):
    print("\n" + "=" * 82)
    print(f"{'Method':<22} {'Tree':>7} {'Water':>7} {'Dirt':>7} {'Road':>7} {'Avg Sim':>8} {'A-RMSE':>8}")
    print("-" * 82)
    A_true = results['A_true']
    
    methods = [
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

def main():
    JASPER_PATH = '/Users/sarthak/Developer/sp4ml/spectral_unmixing/data/JasperRidge.mat'  # Kindly add the file of the path according to your system.
    YCLEAN_PATH = '/Users/sarthak/Developer/sp4ml/spectral_unmixing/data/Y_clean.mat'      # Kindly add the file of the path according to your system.

    print("Loading data ...")
    Y_raw, Y_clean, E_true, A_true, labels = load_data(JASPER_PATH, YCLEAN_PATH)
    n_bands, n_pixels = Y_raw.shape
    p = E_true.shape[1]
    
    Y_noisy = preprocess(Y_raw)
    datasets = [("CLEAN DATASET", Y_clean), ("NOISY DATASET", Y_noisy)]

    for dataset_name, Y_current in datasets:
        print("\n\n" + "#" * 82)
        print(f"### RUNNING EVALUATION ON: {dataset_name} ###")
        print("#" * 82)

        print("\n[1/8] VCA ...")
        E_vca_raw, _ = vca(Y_current, p)
        E_vca, sims_vca, _ = match_and_evaluate(E_vca_raw, E_true)
        A_vca = fcls_batch(Y_current, E_vca)

        print("\n[2/8] Constrained NMF (Master: VCA initialisation) ...")
        E_cnmf_raw, A_cnmf_raw = constrained_nmf(Y_current, p, E_init=E_vca_raw.copy(), verbose=False)
        E_cnmf, sims_cnmf, map_cnmf = match_and_evaluate(E_cnmf_raw, E_true)
        A_cnmf = A_cnmf_raw[map_cnmf]

        print("\n[3/8] Constrained NMF (Ablation: Random initialisation) ...")
        np.random.seed(42)
        E_rand_init = np.random.rand(n_bands, p)
        E_cnmf_rand_raw, A_cnmf_rand_raw = constrained_nmf(Y_current, p, E_init=E_rand_init, verbose=False)
        E_cnmf_rand, sims_cnmf_rand, map_cnmf_rand = match_and_evaluate(E_cnmf_rand_raw, E_true)
        A_cnmf_rand = A_cnmf_rand_raw[map_cnmf_rand]

        print("\n[4/8] Basic NMF (Baseline: Random initialisation) ...")
        E_bnmf_raw, A_bnmf_raw = basic_nmf(Y_current, p, E_init=None)
        E_bnmf, sims_bnmf, map_bnmf = match_and_evaluate(E_bnmf_raw, E_true)
        A_bnmf = A_bnmf_raw[map_bnmf]

        print("\n[5/8] Basic NMF (Ablation: VCA initialisation) ...")
        E_bnmf_vca_raw, A_bnmf_vca_raw = basic_nmf(Y_current, p, E_init=E_vca_raw.copy())
        E_bnmf_vca, sims_bnmf_vca, map_bnmf_vca = match_and_evaluate(E_bnmf_vca_raw, E_true)
        A_bnmf_vca = A_bnmf_vca_raw[map_bnmf_vca]

        print("\n[6/8] Basic NMF (VCA Init) + FCLS Post-Processing ...")
        A_bnmf_vca_fcls_raw = fcls_batch(Y_current, E_bnmf_vca_raw)
        A_bnmf_vca_fcls = A_bnmf_vca_fcls_raw[map_bnmf_vca]
        E_bnmf_vca_fcls = E_bnmf_vca 
        sims_bnmf_vca_fcls = sims_bnmf_vca 

        print("\n[7/8] ICA ...")
        E_ica_raw, A_ica_raw = run_ica(Y_current, p)
        E_ica, sims_ica, map_ica = match_and_evaluate(E_ica_raw, E_true)
        A_ica = A_ica_raw[map_ica]

        print("\n[8/8] Kernel PCA ...")
        E_kpca_raw, A_kpca_raw = run_kernel_pca(Y_current, p)
        E_kpca, sims_kpca, map_kpca = match_and_evaluate(E_kpca_raw, E_true)
        A_kpca = A_kpca_raw[map_kpca]

        results = dict(
            Y=Y_current, Y_raw=Y_raw, E_true=E_true, A_true=A_true, labels=labels,
            E_vca=E_vca,                       sims_vca=sims_vca,                     A_vca=A_vca,
            E_cnmf=E_cnmf,                     sims_cnmf=sims_cnmf,                   A_cnmf=A_cnmf,
            E_cnmf_rand=E_cnmf_rand,           sims_cnmf_rand=sims_cnmf_rand,         A_cnmf_rand=A_cnmf_rand,
            E_bnmf=E_bnmf,                     sims_bnmf=sims_bnmf,                   A_bnmf=A_bnmf,
            E_bnmf_vca=E_bnmf_vca,             sims_bnmf_vca=sims_bnmf_vca,           A_bnmf_vca=A_bnmf_vca,
            E_bnmf_vca_fcls=E_bnmf_vca_fcls,   sims_bnmf_vca_fcls=sims_bnmf_vca_fcls, A_bnmf_vca_fcls=A_bnmf_vca_fcls,
            E_ica=E_ica,                       sims_ica=sims_ica,                     A_ica=A_ica,
            E_kpca=E_kpca,                     sims_kpca=sims_kpca,                   A_kpca=A_kpca,
        )

        print_table(results)

        if dataset_name == "NOISY DATASET":
            print("\nGenerating report figures for NOISY data...")
            plot_spectra(results,             'fig1_spectra.png')
            plot_abundance_maps(results,      'fig2_abundance_maps.png')
            plot_comparison_bars(results,     'fig3_comparison_bars.png')
            plot_reconstruction_error(results,'fig4_reconstruction_error.png')
            plot_dashboard(results,           'fig5_dashboard.png')
            print("\nDone. All figures saved in the current directory.")

if __name__ == '__main__':
    main()