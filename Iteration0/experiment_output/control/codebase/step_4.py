# filename: codebase/step_4.py
import sys
import os
sys.path.insert(0, os.path.abspath("codebase"))
import numpy as np
import os
import glob
from datetime import datetime
import traceback

def timestamp_str():
    return datetime.now().strftime('%Y%m%d_%H%M%S')

def find_latest_feature_library(data_dir):
    pattern = os.path.join(data_dir, 'sindy_feature_library_subsampled_5_*.npz')
    files = glob.glob(pattern)
    if not files:
        raise FileNotFoundError('No feature library files found matching ' + pattern)
    files_sorted = sorted(files, key=lambda p: os.path.getmtime(p))
    return files_sorted[-1]

def load_npz_dict(filepath):
    try:
        data = np.load(filepath, allow_pickle=True)
        return dict(data.items())
    except Exception as e:
        print('Failed to load file: ' + filepath)
        traceback.print_exc()
        raise e

def build_augmented_gram(X_scaled, y):
    Xs = np.asarray(X_scaled, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64).ravel()
    n, p = Xs.shape
    gram_xx = Xs.T.dot(Xs)
    sum_x = Xs.sum(axis=0)
    sum_y = float(yv.sum())
    cross_xy = Xs.T.dot(yv)
    G = np.empty((p + 1, p + 1), dtype=np.float64)
    G[0, 0] = float(n)
    G[0, 1:] = sum_x
    G[1:, 0] = sum_x
    G[1:, 1:] = gram_xx
    g = np.empty(p + 1, dtype=np.float64)
    g[0] = sum_y
    g[1:] = cross_xy
    return G, g

def stlsq_ridge(G, g, alpha, threshold, max_iter=15, tol=1e-10):
    p_aug = G.shape[0]
    p = p_aug - 1
    pvec = np.ones(p_aug, dtype=np.float64) * float(alpha)
    pvec[0] = 0.0
    active = np.ones(p, dtype=bool)
    coef_prev = np.zeros(p_aug, dtype=np.float64)
    for it in range(max_iter):
        idx = np.concatenate(([0], np.where(active)[0] + 1))
        A = G[np.ix_(idx, idx)].copy()
        diag_add = np.diag(pvec[idx])
        A += diag_add
        b = g[idx]
        try:
            sol = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            sol = np.linalg.lstsq(A, b, rcond=None)[0]
        coef = np.zeros(p_aug, dtype=np.float64)
        coef[idx] = sol
        feat_coefs = coef[1:]
        new_active = np.abs(feat_coefs) > float(threshold)
        if np.all(new_active == active):
            if np.linalg.norm(coef - coef_prev) <= tol:
                return coef, new_active, it + 1
        active = new_active
        coef_prev = coef
    return coef, active, max_iter

def evaluate_model_on_scaled(X_scaled, y, coef_scaled):
    Xs = np.asarray(X_scaled, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64).ravel()
    n = int(Xs.shape[0])
    beta0 = float(coef_scaled[0])
    betas = coef_scaled[1:].astype(np.float64, copy=False)
    y_pred = beta0 + Xs.dot(betas)
    resid = yv - y_pred
    rss = float(np.dot(resid, resid))
    mse = rss / float(n)
    var_y = float(np.var(yv))
    if var_y == 0.0:
        r2 = 1.0 if rss == 0.0 else 0.0
    else:
        r2 = 1.0 - rss / float(n * var_y)
    k = int(np.count_nonzero(betas) + 1)
    if rss <= 0.0:
        rss = 1e-300
    aic = float(n) * np.log(rss / float(n)) + 2.0 * float(k)
    bic = float(n) * np.log(rss / float(n)) + float(k) * np.log(float(n))
    return {'n': n, 'k': k, 'rss': rss, 'mse': mse, 'r2': r2, 'aic': aic, 'bic': bic}

def unscale_coefficients(coef_scaled, means, stds):
    b = np.asarray(coef_scaled[1:], dtype=np.float64)
    c = float(coef_scaled[0])
    s = np.asarray(stds, dtype=np.float64)
    m = np.asarray(means, dtype=np.float64)
    inv_s = np.where(s != 0.0, 1.0 / s, 0.0)
    a = b * inv_s
    c0 = c - float(np.dot(b, m * inv_s))
    out = np.empty(b.shape[0] + 1, dtype=np.float64)
    out[0] = c0
    out[1:] = a
    return out

def sweep_and_select(X_scaled, y, means, stds, feature_names, thresholds, alphas, max_iter=15, tol=1e-10, selection_metric='bic'):
    Xs = np.asarray(X_scaled, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64).ravel()
    G, g = build_augmented_gram(Xs, yv)
    nt = len(thresholds)
    na = len(alphas)
    R2_grid = np.empty((nt, na), dtype=np.float64)
    MSE_grid = np.empty((nt, na), dtype=np.float64)
    AIC_grid = np.empty((nt, na), dtype=np.float64)
    BIC_grid = np.empty((nt, na), dtype=np.float64)
    K_grid = np.empty((nt, na), dtype=np.int64)
    best_score = None
    best = None
    for i in range(nt):
        thr = float(thresholds[i])
        for j in range(na):
            al = float(alphas[j])
            coef_scaled, active_mask, _ = stlsq_ridge(G, g, alpha=al, threshold=thr, max_iter=max_iter, tol=tol)
            metrics = evaluate_model_on_scaled(Xs, yv, coef_scaled)
            R2_grid[i, j] = metrics['r2']
            MSE_grid[i, j] = metrics['mse']
            AIC_grid[i, j] = metrics['aic']
            BIC_grid[i, j] = metrics['bic']
            K_grid[i, j] = metrics['k']
            score = None
            if selection_metric == 'bic':
                score = metrics['bic']
            elif selection_metric == 'aic':
                score = metrics['aic']
            elif selection_metric == 'mse':
                score = metrics['mse']
            elif selection_metric == 'r2':
                score = -metrics['r2']
            else:
                score = metrics['bic']
            if best_score is None or score < best_score:
                best_score = score
                best = {'coef_scaled': coef_scaled.copy(), 'active_mask': active_mask.copy(), 'threshold': thr, 'alpha': al, 'metrics': metrics}
    coef_unscaled = unscale_coefficients(best['coef_scaled'], means, stds)
    result = {'best_coef_scaled': best['coef_scaled'], 'best_coef_unscaled': coef_unscaled, 'best_active_mask': best['active_mask'], 'best_threshold': best['threshold'], 'best_alpha': best['alpha'], 'best_metrics': best['metrics'], 'R2_grid': R2_grid, 'MSE_grid': MSE_grid, 'AIC_grid': AIC_grid, 'BIC_grid': BIC_grid, 'K_grid': K_grid, 'thresholds': np.array(thresholds, dtype=np.float64), 'alphas': np.array(alphas, dtype=np.float64), 'feature_names': feature_names}
    return result

def build_equation_string(var_name, coef_unscaled, feature_names, active_mask, intercept_tol=1e-12):
    names = list(feature_names)
    c0 = float(coef_unscaled[0])
    betas = coef_unscaled[1:]
    terms = []
    for i in range(len(names)):
        if active_mask[i]:
            terms.append((names[i], float(betas[i])))
    terms_sorted = sorted(terms, key=lambda t: abs(t[1]), reverse=True)
    rhs_parts = []
    for name, coef in terms_sorted:
        coef_str = str(coef)
        rhs_parts.append(coef_str + ' * ' + name)
    if abs(c0) > float(intercept_tol):
        rhs_parts.append(str(c0))
    if len(rhs_parts) == 0:
        rhs_full = '0.0'
    else:
        rhs_full = ' + '.join(rhs_parts)
    lhs = 'd_' + var_name + '_dt'
    eqn = lhs + ' = ' + rhs_full
    return eqn, terms_sorted

def print_model_summary(var_name, result, feature_names):
    eqn, terms_sorted = build_equation_string(var_name, result['best_coef_unscaled'], feature_names, result['best_active_mask'])
    metrics = result['best_metrics']
    print('==============================================')
    print('Discovered equation for ' + var_name + ':')
    print(eqn)
    print('Number of active terms (excluding intercept): ' + str(int(np.count_nonzero(result['best_active_mask']))))
    print('Selected hyperparameters -> threshold: ' + str(result['best_threshold']) + ', alpha: ' + str(result['best_alpha']))
    print('Metrics -> R2: ' + str(metrics['r2']) + ', MSE: ' + str(metrics['mse']) + ', AIC: ' + str(metrics['aic']) + ', BIC: ' + str(metrics['bic']))
    if len(terms_sorted) > 0:
        print('Active terms with coefficients (sorted by absolute magnitude):')
        for name, coef in terms_sorted:
            print(name + ': ' + str(coef))
    else:
        print('No active terms selected; model reduces to intercept-only.')
    print('==============================================')

def save_models(filepath, models_payload):
    try:
        np.savez_compressed(filepath, **models_payload)
    except Exception as e:
        print('Error saving models to ' + filepath)
        traceback.print_exc()
        raise e
    return filepath

if __name__ == '__main__':
    data_dir = 'data'
    try:
        lib_path = find_latest_feature_library(data_dir)
    except Exception as e:
        print('Failed to locate the subsampled feature library from Step 3.')
        traceback.print_exc()
        raise e
    lib = load_npz_dict(lib_path)
    X_scaled = np.asarray(lib['Theta_scaled']).astype(np.float32, copy=False)
    feature_means = np.asarray(lib['feature_means']).astype(np.float64, copy=False)
    feature_stds = np.asarray(lib['feature_stds']).astype(np.float64, copy=False)
    feature_names = np.asarray(lib['feature_names'])
    y_rho = np.asarray(lib['y_d_rho_dt']).astype(np.float32, copy=False)
    y_vx = np.asarray(lib['y_d_vx_dt']).astype(np.float32, copy=False)
    y_vy = np.asarray(lib['y_d_vy_dt']).astype(np.float32, copy=False)
    y_vz = np.asarray(lib['y_d_vz_dt']).astype(np.float32, copy=False)
    n_samples, n_features = X_scaled.shape
    print('Loaded feature library: ' + lib_path)
    print('Feature matrix shape: ' + str((n_samples, n_features)))
    print('Number of features: ' + str(n_features))
    thresholds = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
    alphas = [0.0, 1e-6, 1e-4, 1e-2, 1e-1]
    results = {}
    res_rho = sweep_and_select(X_scaled, y_rho, feature_means, feature_stds, feature_names, thresholds, alphas, max_iter=20, tol=1e-12, selection_metric='bic')
    results['rho'] = res_rho
    print_model_summary('rho', res_rho, feature_names)
    res_vx = sweep_and_select(X_scaled, y_vx, feature_means, feature_stds, feature_names, thresholds, alphas, max_iter=20, tol=1e-12, selection_metric='bic')
    results['vx'] = res_vx
    print_model_summary('vx', res_vx, feature_names)
    res_vy = sweep_and_select(X_scaled, y_vy, feature_means, feature_stds, feature_names, thresholds, alphas, max_iter=20, tol=1e-12, selection_metric='bic')
    results['vy'] = res_vy
    print_model_summary('vy', res_vy, feature_names)
    res_vz = sweep_and_select(X_scaled, y_vz, feature_means, feature_stds, feature_names, thresholds, alphas, max_iter=20, tol=1e-12, selection_metric='bic')
    results['vz'] = res_vz
    print_model_summary('vz', res_vz, feature_names)
    ts = timestamp_str()
    out_path = os.path.join(data_dir, 'sindy_models_6_' + ts + '.npz')
    payload = {}
    payload['feature_names'] = feature_names
    payload['feature_means'] = feature_means
    payload['feature_stds'] = feature_stds
    for key in ['rho', 'vx', 'vy', 'vz']:
        r = results[key]
        prefix = key + '_'
        payload[prefix + 'best_coef_scaled'] = r['best_coef_scaled']
        payload[prefix + 'best_coef_unscaled'] = r['best_coef_unscaled']
        payload[prefix + 'best_active_mask'] = r['best_active_mask']
        payload[prefix + 'best_threshold'] = np.array([r['best_threshold']], dtype=np.float64)
        payload[prefix + 'best_alpha'] = np.array([r['best_alpha']], dtype=np.float64)
        payload[prefix + 'best_metrics_r2'] = np.array([r['best_metrics']['r2']], dtype=np.float64)
        payload[prefix + 'best_metrics_mse'] = np.array([r['best_metrics']['mse']], dtype=np.float64)
        payload[prefix + 'best_metrics_aic'] = np.array([r['best_metrics']['aic']], dtype=np.float64)
        payload[prefix + 'best_metrics_bic'] = np.array([r['best_metrics']['bic']], dtype=np.float64)
        payload[prefix + 'R2_grid'] = r['R2_grid']
        payload[prefix + 'MSE_grid'] = r['MSE_grid']
        payload[prefix + 'AIC_grid'] = r['AIC_grid']
        payload[prefix + 'BIC_grid'] = r['BIC_grid']
        payload[prefix + 'K_grid'] = r['K_grid']
    payload['thresholds'] = results['rho']['thresholds']
    payload['alphas'] = results['rho']['alphas']
    saved_path = save_models(out_path, payload)
    print('Discovered models and metrics saved to ' + saved_path)