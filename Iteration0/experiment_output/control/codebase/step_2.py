# filename: codebase/step_2.py
import sys
import os
sys.path.insert(0, os.path.abspath("codebase"))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime
import os
import traceback

def load_npz(filepath):
    try:
        data = np.load(filepath, allow_pickle=True)
        return dict(data.items())
    except Exception as e:
        print('Failed to load file: ' + filepath)
        traceback.print_exc()
        raise e

def timestamp_str():
    return datetime.now().strftime('%Y%m%d_%H%M%S')

def robust_sym_vlim(arr2d, lower=1.0, upper=99.0):
    p_low = np.nanpercentile(arr2d, lower)
    p_high = np.nanpercentile(arr2d, upper)
    vabs = float(max(abs(p_low), abs(p_high)))
    if vabs == 0.0 or not np.isfinite(vabs):
        vabs = float(np.nanmax(np.abs(arr2d))) if np.isfinite(np.nanmax(np.abs(arr2d))) else 1.0
    return -vabs, vabs

def robust_vlim(arr2d, lower=0.5, upper=99.5):
    vmin = float(np.nanpercentile(arr2d, lower))
    vmax = float(np.nanpercentile(arr2d, upper))
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        vmin = float(np.nanmin(arr2d)) if np.isfinite(np.nanmin(arr2d)) else -1.0
        vmax = float(np.nanmax(arr2d)) if np.isfinite(np.nanmax(arr2d)) else 1.0
        if vmax <= vmin:
            vmax = vmin + 1.0
    return vmin, vmax

def plot_variable_slices(fields_dict, extent, suptitle, cmap_dict, use_sym_for, save_path):
    plt.rcParams['text.usetex'] = False
    n = len(fields_dict)
    fig, axes = plt.subplots(1, n, figsize=(4.0 * n, 4.5), constrained_layout=False)
    if n == 1:
        axes = [axes]
    names = list(fields_dict.keys())
    for i in range(n):
        name = names[i]
        arr2d = fields_dict[name]
        ax = axes[i]
        if name in use_sym_for:
            vmin, vmax = robust_sym_vlim(arr2d, lower=1.0, upper=99.0)
        else:
            vmin, vmax = robust_vlim(arr2d, lower=0.5, upper=99.5)
        im = ax.imshow(arr2d.T, origin='lower', extent=extent, cmap=cmap_dict.get(name, 'viridis'), vmin=vmin, vmax=vmax, aspect='equal', interpolation='nearest')
        ax.set_title(name)
        ax.set_xlabel('x (length)')
        ax.set_ylabel('y (length)')
        cbar = fig.colorbar(im, ax=ax)
        cbar.ax.set_ylabel(name + ' (units)')
    fig.suptitle(suptitle)
    plt.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    return save_path

def plot_histograms(field_arrays, field_names, deriv_arrays, deriv_names, save_path):
    plt.rcParams['text.usetex'] = False
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), constrained_layout=False)
    for idx in range(4):
        data = np.asarray(field_arrays[idx]).ravel()
        ax = axes[0, idx]
        ax.hist(data, bins=100, color='tab:blue', alpha=0.7)
        ax.set_yscale('log')
        ax.set_title('Hist ' + field_names[idx])
        ax.set_xlabel(field_names[idx] + ' (units)')
        ax.set_ylabel('Count')
        ax.grid(True, alpha=0.3)
    for idx in range(4):
        data = np.asarray(deriv_arrays[idx]).ravel()
        ax = axes[1, idx]
        ax.hist(data, bins=100, color='tab:orange', alpha=0.7)
        ax.set_yscale('log')
        ax.set_title('Hist ' + deriv_names[idx])
        ax.set_xlabel(deriv_names[idx] + ' (units/time)')
        ax.set_ylabel('Count')
        ax.grid(True, alpha=0.3)
    fig.suptitle('Distributions of Variables and Temporal Derivatives')
    plt.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    return save_path

def plot_spatial_mean_timeseries(time_indices_internal, means_fields, names_fields, means_derivs, names_derivs, save_path):
    plt.rcParams['text.usetex'] = False
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True, constrained_layout=False)
    ax0 = axes[0]
    colors = ['tab:green', 'tab:blue', 'tab:red', 'tab:purple']
    for i in range(len(means_fields)):
        ax0.plot(time_indices_internal, means_fields[i], label=names_fields[i], color=colors[i], linewidth=1.5)
    ax0.set_title('Spatial Means of Variables Over Time')
    ax0.set_ylabel('Mean value (units)')
    ax0.grid(True, alpha=0.3)
    ax0.legend(loc='best')
    ax1 = axes[1]
    for i in range(len(means_derivs)):
        ax1.plot(time_indices_internal, means_derivs[i], label=names_derivs[i], color=colors[i], linewidth=1.5)
    ax1.set_title('Spatial Means of Temporal Derivatives Over Time')
    ax1.set_xlabel('Time index (dt = 1 time unit)')
    ax1.set_ylabel('Mean value (units/time)')
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='best')
    plt.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    return save_path

def array_stats(arr):
    return {'min': float(np.min(arr)), 'max': float(np.max(arr)), 'mean': float(np.mean(arr)), 'std': float(np.std(arr))}

def print_global_stats(name, stats_dict):
    print(name + ' stats -> min: ' + str(stats_dict['min']) + ', max: ' + str(stats_dict['max']) + ', mean: ' + str(stats_dict['mean']) + ', std: ' + str(stats_dict['std']))

def compute_spatial_means_over_time(arr4d):
    return np.mean(arr4d, axis=(1, 2, 3))

if __name__ == '__main__':
    data_dir = 'data'
    trunc_vars_path = os.path.join(data_dir, 'system_truncated_vars.npz')
    temporal_derivs_path = os.path.join(data_dir, 'system_temporal_derivs.npz')
    trunc = load_npz(trunc_vars_path)
    temp = load_npz(temporal_derivs_path)
    vx = np.asarray(trunc['vx'])
    vy = np.asarray(trunc['vy'])
    vz = np.asarray(trunc['vz'])
    rho = np.asarray(trunc['rho'])
    d_vx_dt = np.asarray(temp['d_vx_dt'])
    d_vy_dt = np.asarray(temp['d_vy_dt'])
    d_vz_dt = np.asarray(temp['d_vz_dt'])
    d_rho_dt = np.asarray(temp['d_rho_dt'])
    dx = float(trunc['dx'])
    dy = float(trunc['dy'])
    dz = float(trunc['dz'])
    dt = float(trunc['dt'])
    time_indices_internal = np.asarray(trunc['time_indices'])
    T, Nx, Ny, Nz = rho.shape[0], rho.shape[1], rho.shape[2], rho.shape[3]
    mid_k = Nz // 2
    extent = [0.0, Nx * dx, 0.0, Ny * dy]
    t0 = 0
    fields_slice = {'rho': rho[t0, :, :, mid_k], 'vx': vx[t0, :, :, mid_k], 'vy': vy[t0, :, :, mid_k], 'vz': vz[t0, :, :, mid_k]}
    derivs_slice = {'d_rho_dt': d_rho_dt[t0, :, :, mid_k], 'd_vx_dt': d_vx_dt[t0, :, :, mid_k], 'd_vy_dt': d_vy_dt[t0, :, :, mid_k], 'd_vz_dt': d_vz_dt[t0, :, :, mid_k]}
    cmap_fields = {'rho': 'viridis', 'vx': 'RdBu_r', 'vy': 'RdBu_r', 'vz': 'RdBu_r'}
    cmap_derivs = {'d_rho_dt': 'RdBu_r', 'd_vx_dt': 'RdBu_r', 'd_vy_dt': 'RdBu_r', 'd_vz_dt': 'RdBu_r'}
    ts = timestamp_str()
    slice_title_fields = '2D slices at z=L/2, time index ' + str(int(time_indices_internal[t0])) + ' (dt=1)'
    slice_title_derivs = 'Temporal derivative slices at z=L/2, time index ' + str(int(time_indices_internal[t0])) + ' (dt=1)'
    fields_save_path = os.path.join(data_dir, 'field_slices_1_' + ts + '.png')
    derivs_save_path = os.path.join(data_dir, 'temporal_derivative_slices_2_' + ts + '.png')
    saved_fields_path = plot_variable_slices(fields_slice, extent, slice_title_fields, cmap_fields, {'vx', 'vy', 'vz'}, fields_save_path)
    saved_derivs_path = plot_variable_slices(derivs_slice, extent, slice_title_derivs, cmap_derivs, {'d_rho_dt', 'd_vx_dt', 'd_vy_dt', 'd_vz_dt'}, derivs_save_path)
    print(saved_fields_path)
    print(saved_derivs_path)
    hist_save_path = os.path.join(data_dir, 'histograms_3_' + ts + '.png')
    saved_hist_path = plot_histograms([rho, vx, vy, vz], ['rho', 'vx', 'vy', 'vz'], [d_rho_dt, d_vx_dt, d_vy_dt, d_vz_dt], ['d_rho_dt', 'd_vx_dt', 'd_vy_dt', 'd_vz_dt'], hist_save_path)
    print(saved_hist_path)
    mean_rho_t = compute_spatial_means_over_time(rho)
    mean_vx_t = compute_spatial_means_over_time(vx)
    mean_vy_t = compute_spatial_means_over_time(vy)
    mean_vz_t = compute_spatial_means_over_time(vz)
    mean_drho_dt_t = compute_spatial_means_over_time(d_rho_dt)
    mean_dvx_dt_t = compute_spatial_means_over_time(d_vx_dt)
    mean_dvy_dt_t = compute_spatial_means_over_time(d_vy_dt)
    mean_dvz_dt_t = compute_spatial_means_over_time(d_vz_dt)
    ts_save_path = os.path.join(data_dir, 'spatial_means_timeseries_4_' + ts + '.png')
    saved_ts_path = plot_spatial_mean_timeseries(time_indices_internal, [mean_rho_t, mean_vx_t, mean_vy_t, mean_vz_t], ['rho', 'vx', 'vy', 'vz'], [mean_drho_dt_t, mean_dvx_dt_t, mean_dvy_dt_t, mean_dvz_dt_t], ['d_rho_dt', 'd_vx_dt', 'd_vy_dt', 'd_vz_dt'], ts_save_path)
    print(saved_ts_path)
    stats = {'rho': array_stats(rho), 'vx': array_stats(vx), 'vy': array_stats(vy), 'vz': array_stats(vz), 'd_rho_dt': array_stats(d_rho_dt), 'd_vx_dt': array_stats(d_vx_dt), 'd_vy_dt': array_stats(d_vy_dt), 'd_vz_dt': array_stats(d_vz_dt)}
    print('Global statistics across truncated time and space:')
    print_global_stats('rho', stats['rho'])
    print_global_stats('vx', stats['vx'])
    print_global_stats('vy', stats['vy'])
    print_global_stats('vz', stats['vz'])
    print_global_stats('d_rho_dt', stats['d_rho_dt'])
    print_global_stats('d_vx_dt', stats['d_vx_dt'])
    print_global_stats('d_vy_dt', stats['d_vy_dt'])
    print_global_stats('d_vz_dt', stats['d_vz_dt'])
    print('Spatial means per time index (internal indices):')
    for i in range(T):
        ti = int(time_indices_internal[i])
        print('t=' + str(ti) + ' mean(rho)=' + str(mean_rho_t[i]) + ', mean(vx)=' + str(mean_vx_t[i]) + ', mean(vy)=' + str(mean_vy_t[i]) + ', mean(vz)=' + str(mean_vz_t[i]))
    print('Spatial means of temporal derivatives per time index (internal indices):')
    for i in range(T):
        ti = int(time_indices_internal[i])
        print('t=' + str(ti) + ' mean(d_rho_dt)=' + str(mean_drho_dt_t[i]) + ', mean(d_vx_dt)=' + str(mean_dvx_dt_t[i]) + ', mean(d_vy_dt)=' + str(mean_dvy_dt_t[i]) + ', mean(d_vz_dt)=' + str(mean_dvz_dt_t[i]))