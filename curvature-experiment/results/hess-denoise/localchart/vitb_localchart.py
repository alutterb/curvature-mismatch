"""ViT-B d=16 alpha=100, local-PCA chart (16 PCs of each 2,048-neighbour cloud, anchor at the origin):
plain / analytic-corrected / cross-fit label Hessian norms, the exact SSE decomposition of local probe error,
and the empirical probe Hessian against the decoder's noise-free K. Partials with the multiscale controls,
32-block bootstrap from results/reliability blocks."""
import numpy as np, json, sys, time
sys.path.insert(0, 'src')
from sklearn.linear_model import Ridge
from scipy.stats import spearmanr
from curvyprobes.stats import partial_spearman
from curvyprobes.config import prereg_stats as PS
from curvyprobes.probes.ridge import oof_predictions_finite
from curvyprobes.probes.panels import local_r2_panel
from curvyprobes.experiments.review_robustness import cluster_bootstrap
S = '/path/to/scratch'  # the session's scratch directory (panel_vitb.npz, labels_vitb.npz); not published
STORE = '/path/to/store'  # the record store holding the ViT-B embedding entry (EFFDIM_CACHE_DIR)
t0 = time.time()
emb = np.load(f'{STORE}/physics_embeddings_ecb80982ad81fd93.npz'); X = np.asarray(emb[emb.files[0]], dtype=np.float64)
pan = np.load(f'{S}/panel_vitb.npz'); a, idx, logr, blocks = pan['anchor_idx'], pan['indices'], pan['logr'], pan['blocks']
lab = np.load(f'{S}/labels_vitb.npz')
d = 16; iu, ju = np.triu_indices(d); W = np.where(iu == ju, 1.0, 2.0); p = 1 + d + len(iu); q = slice(1 + d, None)
def design(u):
    quad = u[:, iu] * u[:, ju]; quad[:, iu == ju] *= 0.5
    return np.concatenate([np.ones((u.shape[0], 1)), u, quad], axis=1)
def fro2(c): return float((W * c * c).sum())
rng = np.random.default_rng(20260913)
NS = 4
SEL = np.arange(0, len(a), int(__import__("os").environ.get("STRIDE", "4")))   # STRIDE=4: 128 anchors; STRIDE=1: all 512
out_all = {}
for name in ['mag_r', 'photo_z', 'smooth_fraction', 'stellar_mass']:
    y = lab[name]; fin = np.isfinite(y)
    yhat = oof_predictions_finite(X, y, 100.0, PS.N_OOF_FOLDS, PS.OOF_FOLD_SEED)
    loc = local_r2_panel(y, yhat, idx, PS.MIN_FINITE_NEIGHBOURS)
    r2, lv, cnt = loc['r2'], loc['local_label_variance'], loc['local_evaluation_count']
    rel = np.load(f'results/reliability/reliability_{name}_arrays.npz')
    print(f"\n### {name}: OOF global R2 {1 - np.nansum((y-yhat)**2)/np.nansum((y-np.nanmean(y))**2):.4f}; local R2 vs stored max|diff| {np.nanmax(np.abs(r2 - rel['full_r2'])):.2e}; lv max|diff| {np.nanmax(np.abs(lv - rel['full_lv'])):.2e}", flush=True)
    w = Ridge(alpha=100.0).fit(X[fin], y[fin]).coef_.astype(np.float64)
    pr = X @ w
    rows = []
    for i in SEL:
        nb = idx[i]; dx = X[nb] - X[a[i]][None, :]
        m = np.isfinite(y[nb]) & np.isfinite(yhat[nb])
        c = dx[m] - dx[m].mean(0)
        ev, evec = np.linalg.eigh(c.T @ c); sv = np.sqrt(np.maximum(ev[::-1][:d], 0))
        V = evec[:, ::-1][:, :d]; u = dx[m] @ V                      # anchor at u = 0
        A = design(u); n_i = A.shape[0]
        G = np.linalg.inv(A.T @ A); H_lev = np.einsum('ij,jk,ik->i', A, G, A)
        tau = float(np.sum(W * np.diag(G[q, q])))
        def fitq(t):
            coef = G @ (A.T @ t); r = t - A @ coef
            s2 = float(r @ r) / (n_i - p)
            Aw = A * (r / (1 - H_lev))[:, None]; Sq = (G @ (Aw.T @ Aw) @ G)[q, q]
            Aw2 = A * (r / np.sqrt(1 - H_lev))[:, None]; Sq2 = (G @ (Aw2.T @ Aw2) @ G)[q, q]
            return coef, r, s2, float(np.sum(W * np.diag(Sq))), float(np.sum(W * np.diag(Sq2)))
        cy, ry, s2y, hc3y, hc2y = fitq(y[nb][m]); cp, rp, s2p, hc3p, hc2p = fitq(pr[nb][m]); ch, rh, s2h, hc3h, hc2h = fitq(yhat[nb][m])
        # cross-fit halvings
        xf = []
        for s in range(NS):
            perm = rng.permutation(n_i); h = n_i // 2
            cA, *_ = np.linalg.lstsq(A[perm[:h]], y[nb][m][perm[:h]], rcond=None)
            cB, *_ = np.linalg.lstsq(A[perm[h:]], y[nb][m][perm[h:]], rcond=None)
            xf.append(float((W * cA[q] * cB[q]).sum()))
        xf = np.array(xf)
        # exact SSE decomposition of the OOF probe error, blockwise Gram-Schmidt on [1 | u | quad]
        v = y[nb][m] - yhat[nb][m]; sst = float(((y[nb][m] - y[nb][m].mean()) ** 2).sum()); sse = float(v @ v)
        ey = ry; eh = rh
        Pv = A @ (G @ (A.T @ v))
        # sequential blocks: constant, linear|constant, quad|constant,linear
        A0 = A[:, :1]; A1 = A[:, 1:1 + d]; A2 = A[:, 1 + d:]
        def proj(B, t): return B @ np.linalg.lstsq(B, t, rcond=None)[0]
        v0 = proj(A0, v); A1r = A1 - proj(A0, A1); v1 = proj(A1r, v); A2r = A2 - proj(np.column_stack([A0, A1]), A2); v2 = proj(A2r, v)
        rows.append(dict(plain=fro2(cy[q]), ana=fro2(cy[q]) - s2y * tau, hc3=fro2(cy[q]) - hc3y, hc2=fro2(cy[q]) - hc2y, xfit1=xf[0], xfit4=xf.mean(),
                         tau=tau, s2q=s2y, ana_noise=s2y * tau, hc3_noise=hc3y, hc2_noise=hc2y,
                         pe_plain=fro2(cp[q]), pe_ana=fro2(cp[q]) - s2p * tau, pe_hc3=fro2(cp[q]) - hc3p, pe_hc2=fro2(cp[q]) - hc2p, pe_s2=s2p,
                         ph_plain=fro2(ch[q]), ph_hc3=fro2(ch[q]) - hc3h,
                         cross_emp=float((W * cy[q] * cp[q]).sum()),
                         sse=sse, sst=sst, n=n_i, t_ey=float(ey @ ey), t_eh=float(eh @ eh), t_cov=-2 * float(ey @ eh),
                         t_P=float(Pv @ Pv), t_P0=float(v0 @ v0), t_P1=float(v1 @ v1), t_P2=float(v2 @ v2),
                         cond=float((sv[0] / sv[d - 1]) ** 2), r2=r2[i], lv=lv[i], cnt=cnt[i],
                         Kdec=rel['full_pf_full'][i], Hdec=rel['full_hess_label'][i], pe_dec=rel['full_probe_emp'][i]))
        if i % 128 == 0: print(f"  anchor {i} {time.time() - t0:.0f}s", flush=True)
    R = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    r2, lv, cnt, logr_s, blocks_s = r2[SEL], lv[SEL], cnt[SEL], logr[SEL], blocks[SEL]
    Z = np.column_stack([logr_s, lv, cnt])
    print(f"subsample: {len(SEL)} anchors (stride {len(a)//len(SEL)} of 512), blocks represented {len(np.unique(blocks_s))}")
    np.savez(f'{S}/localchart2_{name}.npz', **R)
    ok = np.isfinite(R['r2'])
    print(f"anchors {ok.sum()}; chart condition number lambda1/lambda16 median {np.median(R['cond']):.1f} [p10 {np.percentile(R['cond'],10):.1f}, p90 {np.percentile(R['cond'],90):.1f}]")
    print(f"Spearman(plain ||H||^2 PCA chart, decoder-chart ||H||^2) {spearmanr(R['plain'][ok], R['Hdec'][ok]**2)[0]:+.3f}; noise share median ana {np.median(R['ana_noise']/R['plain']):.2f}, hc2 {np.median(R['hc2_noise']/R['plain']):.2f}, hc3 {np.median(R['hc3_noise']/R['plain']):.2f}, xfit4 {np.median(1 - R['xfit4']/R['plain']):.2f}")
    print(f"Spearman(ana, xfit4) {spearmanr(R['ana'][ok], R['xfit4'][ok])[0]:+.3f}; Spearman(hc3, xfit4) {spearmanr(R['hc3'][ok], R['xfit4'][ok])[0]:+.3f}; Spearman(hc2, xfit4) {spearmanr(R['hc2'][ok], R['xfit4'][ok])[0]:+.3f}; median hc2/xfit4 {np.median(R['hc2'][ok]/R['xfit4'][ok]):.3f}, ana/xfit4 {np.median(R['ana'][ok]/R['xfit4'][ok]):.3f}, hc3/xfit4 {np.median(R['hc3'][ok]/R['xfit4'][ok]):.3f}; Spearman(ana, hc3) {spearmanr(R['ana'][ok], R['hc3'][ok])[0]:+.3f}; Spearman(xfit1, xfit4) {spearmanr(R['xfit1'][ok], R['xfit4'][ok])[0]:+.3f}; negative: ana {np.mean(R['ana']<0):.3f} hc2 {np.mean(R['hc2']<0):.3f} hc3 {np.mean(R['hc3']<0):.3f} xfit4 {np.mean(R['xfit4']<0):.3f}")
    print(f"Spearman(ana noise energy, xfit4 noise energy) {spearmanr(R['ana_noise'][ok], (R['plain']-R['xfit4'])[ok])[0]:+.3f}; Spearman(s2q, tau) {spearmanr(R['s2q'][ok], R['tau'][ok])[0]:+.3f}; Spearman(tau, logr2048) {spearmanr(R['tau'][ok], logr_s[ok, -1])[0]:+.3f}")
    # SSE decomposition shares (medians of per-anchor shares of SSE)
    print("SSE decomposition of 1-R^2 (median share per anchor): " + ", ".join(f"{k} {np.median(R[k][ok]/R['sse'][ok]):+.3f}" for k in ['t_ey', 't_eh', 't_cov', 't_P', 't_P0', 't_P1', 't_P2']))
    print(f"check: sum of parts / sse median {np.median((R['t_ey']+R['t_eh']+R['t_cov']+R['t_P'])/R['sse']):.6f}; P0+P1+P2 vs P {np.max(np.abs(R['t_P0']+R['t_P1']+R['t_P2']-R['t_P'])/R['t_P']):.2e}")
    sq = R['t_ey'] / R['sst']; om = 1 - R['r2']
    print(f"inequality 1-R2 >= sigma_q^2 share: holds at {np.mean(om[ok] >= sq[ok]):.3f} of anchors; median (1-R2)/(SSE_quad/SST) {np.median(om[ok]/sq[ok]):.3f}; Spearman(1-R2, SSE_quad/SST) {spearmanr(om[ok], sq[ok])[0]:+.3f}")
    print("| column | partial (multiscale) | 32-block 95% interval | partial given also sigma_q^2 |")
    print("|---|---|---|---|")
    cols = {'plain ||H||^2': R['plain'], 'ana corrected': R['ana'], 'hc2 corrected': R['hc2'], 'hc3 corrected': R['hc3'], 'xfit1': R['xfit1'], 'xfit4': R['xfit4'],
            'noise energy (plain - xfit4)': R['plain'] - R['xfit4'], 'analytic noise s2q*tau': R['ana_noise'], 'sigma_q^2': R['s2q'], 'tau (design)': R['tau'],
            'SSE_quad/SST (=sigma_q share)': sq, 'probe off-quad share t_eh/SST': R['t_eh'] / R['sst'], 'cov term/SST': R['t_cov'] / R['sst'],
            'quad-mismatch share t_P2/SST': R['t_P2'] / R['sst'], 'lin-mismatch share t_P1/SST': R['t_P1'] / R['sst'], 'const share t_P0/SST': R['t_P0'] / R['sst'],
            'probe_emp plain': R['pe_plain'], 'probe_emp hc2': R['pe_hc2'], 'probe_emp hc3': R['pe_hc3'], 'cross_emp <H,P>': R['cross_emp'], 'chart cond': R['cond']}
    res = {}
    for k, x in cols.items():
        pm = partial_spearman(x[ok], r2[ok], Z[ok]); bs = cluster_bootstrap(x, r2, Z, blocks_s, 2000, 20260930)
        ps = partial_spearman(x[ok], r2[ok], np.column_stack([Z, R['s2q']])[ok]) if k != 'sigma_q^2' else float('nan')
        print(f"| {k} | {pm:+.3f}{'†' if bs['excludes_zero'] else ''} | [{bs['lo']:+.2f}, {bs['hi']:+.2f}] | {ps:+.3f} |")
        res[k] = dict(partial=pm, lo=bs['lo'], hi=bs['hi'], given_s2q=ps)
    print(f"probe Hessian vs decoder K (noise-free): Spearman(plain pe, ||K_dec||^2) {spearmanr(R['pe_plain'][ok], R['Kdec'][ok]**2)[0]:+.3f}, (hc3 pe, ||K_dec||^2) {spearmanr(R['pe_hc3'][ok], R['Kdec'][ok]**2)[0]:+.3f}, (ana pe) {spearmanr(R['pe_ana'][ok], R['Kdec'][ok]**2)[0]:+.3f}; (decoder-chart probe_emp, K_dec) {spearmanr(R['pe_dec'][ok], R['Kdec'][ok])[0]:+.3f}; median ratio sqrt(pe_plain)/K_dec {np.median(np.sqrt(R['pe_plain'][ok])/R['Kdec'][ok]):.2f}, sqrt(pe_hc2+)/K_dec {np.median(np.sqrt(np.maximum(R['pe_hc2'][ok],0))/R['Kdec'][ok]):.2f}, sqrt(pe_hc3+)/K_dec {np.median(np.sqrt(np.maximum(R['pe_hc3'][ok],0))/R['Kdec'][ok]):.2f}, sqrt(pe_ana+)/K_dec {np.median(np.sqrt(np.maximum(R['pe_ana'][ok],0))/R['Kdec'][ok]):.2f}; probe noise share median hc2 {np.median(1-R['pe_hc2']/R['pe_plain']):.2f}, hc3 {np.median(1-R['pe_hc3']/R['pe_plain']):.2f}")
    out_all[name] = res
json.dump(out_all, open(f'{S}/vitb_localchart2.json', 'w'), indent=1)
print('done', time.time() - t0)
