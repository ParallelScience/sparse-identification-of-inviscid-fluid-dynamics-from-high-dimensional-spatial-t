# filename: codebase/step_7.py
import sys
import os
sys.path.insert(0, os.path.abspath("codebase"))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import glob
from datetime import datetime

def timestamp_str():
    return datetime.now().strftime('%Y%m%d_%H%M%S')

def find_latest_file(pattern):
    files = glob.glob(pattern)
    if not files:
        raise FileNotFoundError('No files found matching pattern ' + pattern)
    files_sorted = sorted(files, key=lambda p: os.path.getmtime(p))
    return files_sorted[-1]

def load_npz_dict(filepath):
    data = np.load(filepath, allow_pickle=True)
    return dict(data.items())

def compute_mse(true_arr, pred_arr):
    t = np.asarray(true_arr, dtype=np.float64)
    p = np.asarray(pred_arr, dtype=np.float64)
    diff = t - p
    return float(np.mean(diff * diff))

def robust_sym_vlim(a_list, lower=1.0, upper=99.0):
    concat = np.concatenate([arr.ravel() for arr in a_list])
    p_low = np.nanpercentile(concat, lower)
    p_high = np.nanpercentile(concat, upper)
    vabs = float(max(abs(p_low), abs(p_high)))
    if not np.isfinite(vabs) or vabs == 0.0:
        vabs = float(np.nanmax(np.abs(concat))) if np.isfinite(np.nanmax(np.abs(concat))) else 1.0
        if vabs == 0.0 or not np.isfinite(vabs):
            vabs = 1.0
    return -vabs, vabs

def robust_vlim(a_list, lower=0.5, upper=99.5):
    concat = np.concatenate([arr.ravel() for arr in a_list])
    vmin = float(np.nanpercentile(concat, lower))
    vmax = float(np.nanpercentile(concat, upper))
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        vmin = float(np.nanmin(concat)) if np.isfinite(np.nanmin(concat)) else 0.0
        vmax = float(np.nanmax(concat)) if np.isfinite(np.nanmax(concat)) else 1.0
        if vmax <= vmin:
            vmax = vmin + 1.0
    return vmin, vmax

def plot_comparison_slices(true_fields, pred_fields, extent, save_path, units_map):
    plt.rcParams['text.usetex'] = False
    var_order = ['rho', 'vx', 'vy', 'vz']
    nrows = len(var_order)
    ncols = 3
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 16), constrained_layout=False)
    if nrows == 1:
        axes = np.array([axes])
    sym_vars = set(['vx', 'vy', 'vz'])
    for i, var in enumerate(var_order):
        t2d = np.asarray(true_fields[var])
        p2d = np.asarray(pred_fields[var])
        e2d = np.abs(t2d - p2d)
        if var in sym_vars:
            vmin_tp, vmax_tp = robust_sym_vlim([t2d, p2d], lower=1.0, upper=99.0)
        else:
            vmin_tp, vmax_tp = robust_vlim([t2d, p2d], lower=0.5, upper=99.5)
        vmin_e, vmax_e = robust_vlim([e2d], lower=0.5, upper=99.5)
        ax_t = axes[i, 0]
        im_t = ax_t.imshow(t2d.T, origin='lower', extent=extent, cmap='viridis' if var == 'rho' else 'RdBu_r', vmin=vmin_tp, vmax=vmax_tp, aspect='equal', interpolation='nearest')
        ax_t.set_title(var + ' True')
        ax_t.set_xlabel('x (length)')
        ax_t.set_ylabel('y (length)')
        cbt = fig.colorbar(im_t, ax=ax_t)
        cbt.ax.set_ylabel(var + ' (' + units_map.get(var, 'units') + ')')
        ax_p = axes[i, 1]
        im_p = ax_p.imshow(p2d.T, origin='lower', extent=extent, cmap='viridis' if var == 'rho' else 'RdBu_r', vmin=vmin_tp, vmax=vmax_tp, aspect='equal', interpolation='nearest')
        ax_p.set_title(var + ' Pred')
        ax_p.set_xlabel('x (length)')
        ax_p.set_ylabel('y (length)')
        cbp = fig.colorbar(im_p, ax=ax_p)
        cbp.ax.set_ylabel(var + ' (' + units_map.get(var, 'units') + ')')
        ax_e = axes[i, 2]
        im_e = ax_e.imshow(e2d.T, origin='lower', extent=extent, cmap='magma', vmin=vmin_e, vmax=vmax_e, aspect='equal', interpolation='nearest')
        ax_e.set_title(var + ' |Error|')
        ax_e.set_xlabel('x (length)')
        ax_e.set_ylabel('y (length)')
        cbe = fig.colorbar(im_e, ax=ax_e)
        cbe.ax.set_ylabel('|error| (' + units_map.get(var, 'units') + ')')
    plt.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    return save_path

if __name__ == '__main__':
    data_dir = 'data'
    pred_pattern = os.path.join(data_dir, 'forward_prediction_fields_6_*.npz')
    latest_pred_path = find_latest_file(pred_pattern)
    pred = load_npz_dict(latest_pred_path)
    pred_rho = np.asarray(pred['pred_rho']).astype(np.float32, copy=False)
    pred_vx = np.asarray(pred['pred_vx']).astype(np.float32, copy=False)
    pred_vy = np.asarray(pred['pred_vy']).astype(np.float32, copy=False)
    pred_vz = np.asarray(pred['pred_vz']).astype(np.float32, copy=False)
    t_target = int(np.asarray(pred['t_target'])[0])
    dx = float(pred['dx'])
    dy = float(pred['dy'])
    dz = float(pred['dz'])
    input_path = '/Users/fvillaescusa/Library/CloudStorage/Dropbox/Denario/UW/data/system.npy'
    raw = np.load(input_path)
    data = np.asarray(raw).astype(np.float32, copy=False)
    true_vx = data[t_target, 0]
    true_vy = data[t_target, 1]
    true_vz = data[t_target, 2]
    true_rho = data[t_target, 3]
    mse_rho = compute_mse(true_rho, pred_rho)
    mse_vx = compute_mse(true_vx, pred_vx)
    mse_vy = compute_mse(true_vy, pred_vy)
    mse_vz = compute_mse(true_vz, pred_vz)
    print('Prediction MSE at time index ' + str(t_target) + ' (full 3D volumes):')
    print('rho MSE: ' + str(mse_rho))
    print('vx MSE: ' + str(mse_vx))
    print('vy MSE: ' + str(mse_vy))
    print('vz MSE: ' + str(mse_vz))
    Nz = int(true_rho.shape[2])
    mid_k = Nz // 2
    extent = [0.0, true_rho.shape[0] * dx, 0.0, true_rho.shape[1] * dy]
    true_slices = {'rho': true_rho[:, :, mid_k], 'vx': true_vx[:, :, mid_k], 'vy': true_vy[:, :, mid_k], 'vz': true_vz[:, :, mid_k]}
    pred_slices = {'rho': pred_rho[:, :, mid_k], 'vx': pred_vx[:, :, mid_k], 'vy': pred_vy[:, :, mid_k], 'vz': pred_vz[:, :, mid_k]}
    units_map = {'rho': 'density (arb.)', 'vx': 'velocity (arb.)', 'vy': 'velocity (arb.)', 'vz': 'velocity (arb.)'}
    ts = timestamp_str()
    save_path = os.path.join(data_dir, 'forward_prediction_comparison_7_' + ts + '.png')
    out_path = plot_comparison_slices(true_slices, pred_slices, extent, save_path, units_map)
    print(out_path)