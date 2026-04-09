# filename: codebase/step_6.py
import sys
import os
sys.path.insert(0, os.path.abspath("codebase"))
import numpy as np
import os
import glob
from datetime import datetime
from step_1 import central_diff_first, central_diff_second, central_diff_mixed_second

def timestamp_str():
    return datetime.now().strftime('%Y%m%d_%H%M%S')

def find_latest_file(pattern):
    files = glob.glob(pattern)
    if not files:
        raise FileNotFoundError("No files found matching pattern " + pattern)
    files_sorted = sorted(files, key=lambda p: os.path.getmtime(p))
    return files_sorted[-1]

def load_npz_dict(filepath):
    data = np.load(filepath, allow_pickle=True)
    return dict(data.items())

def axis_name_to_index(ax_name):
    if ax_name == 'dx':
        return 0
    if ax_name == 'dy':
        return 1
    if ax_name == 'dz':
        return 2
    raise ValueError("Unknown axis suffix " + ax_name)

def ensure_first_derivative(cache, var_name, var_arr, axis_name, dx, dy, dz):
    key = 'd_' + var_name + '_' + axis_name
    if key in cache:
        return cache[key]
    axis = axis_name_to_index(axis_name)
    step = dx if axis == 0 else (dy if axis == 1 else dz)
    darr = central_diff_first(var_arr, axis=axis, dx=step).astype(np.float32, copy=False)
    cache[key] = darr
    return darr

def ensure_second_derivative(cache, var_name, var_arr, axis_name, dx, dy, dz):
    key = 'd2_' + var_name + '_' + axis_name + '2'
    if key in cache:
        return cache[key]
    axis = axis_name_to_index(axis_name)
    step = dx if axis == 0 else (dy if axis == 1 else dz)
    d2arr = central_diff_second(var_arr, axis=axis, dx=step).astype(np.float32, copy=False)
    cache[key] = d2arr
    return d2arr

def ensure_mixed_second(cache, var_name, var_arr, pair_axes, dx, dy, dz):
    a1, a2 = pair_axes
    key = 'd2_' + var_name + '_' + a1 + a2
    if key in cache:
        return cache[key]
    axis1 = axis_name_to_index(a1)
    axis2 = axis_name_to_index(a2)
    step1 = dx if axis1 == 0 else (dy if axis1 == 1 else dz)
    step2 = dx if axis2 == 0 else (dy if axis2 == 1 else dz)
    d2mix = central_diff_mixed_second(var_arr, axis1=axis1, axis2=axis2, dx1=step1, dx2=step2).astype(np.float32, copy=False)
    cache[key] = d2mix
    return d2mix

def ensure_laplacian(cache, var_name, var_arr, dx, dy, dz):
    key = 'lap_' + var_name
    if key in cache:
        return cache[key]
    d2x = ensure_second_derivative(cache, var_name, var_arr, 'dx', dx, dy, dz)
    d2y = ensure_second_derivative(cache, var_name, var_arr, 'dy', dx, dy, dz)
    d2z = ensure_second_derivative(cache, var_name, var_arr, 'dz', dx, dy, dz)
    lap = (d2x + d2y + d2z).astype(np.float32, copy=False)
    cache[key] = lap
    return lap

def ensure_divergence(cache, vx, vy, vz, dx, dy, dz):
    key = 'div_v'
    if key in cache:
        return cache[key]
    dvx_dx = ensure_first_derivative(cache, 'vx', vx, 'dx', dx, dy, dz)
    dvy_dy = ensure_first_derivative(cache, 'vy', vy, 'dy', dx, dy, dz)
    dvz_dz = ensure_first_derivative(cache, 'vz', vz, 'dz', dx, dy, dz)
    divv = (dvx_dx + dvy_dy + dvz_dz).astype(np.float32, copy=False)
    cache[key] = divv
    return divv

def compute_feature_array(name, base_fields, cache, dx, dy, dz):
    if name in cache:
        return cache[name]
    if name in base_fields:
        cache[name] = base_fields[name]
        return base_fields[name]
    if name == 'div_v':
        arr = ensure_divergence(cache, base_fields['vx'], base_fields['vy'], base_fields['vz'], dx, dy, dz)
        cache[name] = arr
        return arr
    if name.startswith('lap_'):
        var = name.split('lap_')[1]
        if var not in base_fields:
            raise ValueError("Unknown variable in Laplacian: " + var)
        arr = ensure_laplacian(cache, var, base_fields[var], dx, dy, dz)
        cache[name] = arr
        return arr
    if name.startswith('d2_'):
        parts = name.split('_')
        if len(parts) != 3:
            raise ValueError("Unexpected second derivative feature name " + name)
        var = parts[1]
        axes = parts[2]
        if axes in ['dx2', 'dy2', 'dz2']:
            ax = axes[:2]
            arr = ensure_second_derivative(cache, var, base_fields[var], ax, dx, dy, dz)
            cache[name] = arr
            return arr
        if axes in ['dxdy', 'dxdz', 'dydz']:
            a1 = axes[:2]
            a2 = axes[2:]
            arr = ensure_mixed_second(cache, var, base_fields[var], (a1, a2), dx, dy, dz)
            cache[name] = arr
            return arr
        raise ValueError("Unknown second derivative axes in " + name)
    if name.startswith('d_'):
        parts = name.split('_')
        if len(parts) != 3:
            raise ValueError("Unexpected first derivative feature name " + name)
        var = parts[1]
        ax = parts[2]
        arr = ensure_first_derivative(cache, var, base_fields[var], ax, dx, dy, dz)
        cache[name] = arr
        return arr
    if '^' in name:
        pieces = name.split('^')
        base = pieces[0]
        power = int(pieces[1])
        base_arr = compute_feature_array(base, base_fields, cache, dx, dy, dz)
        if power == 2:
            out = (base_arr * base_arr).astype(np.float32, copy=False)
            cache[name] = out
            return out
        raise ValueError("Unsupported power in feature " + name)
    if '*' in name:
        a, b = name.split('*')
        a_arr = compute_feature_array(a, base_fields, cache, dx, dy, dz)
        b_arr = compute_feature_array(b, base_fields, cache, dx, dy, dz)
        out = (a_arr * b_arr).astype(np.float32, copy=False)
        cache[name] = out
        return out
    raise ValueError("Unknown feature name " + name)

def build_rhs_for_variable(var_key, coef_unscaled, active_mask, feature_names, base_fields, dx, dy, dz, cache):
    intercept = float(coef_unscaled[0])
    rhs = np.zeros_like(base_fields[var_key], dtype=np.float64)
    if intercept != 0.0:
        rhs += intercept
    betas = np.asarray(coef_unscaled[1:], dtype=np.float64)
    names = list(feature_names)
    for i in range(len(names)):
        if not bool(active_mask[i]):
            continue
        fname = str(names[i])
        coef = float(betas[i])
        if coef == 0.0:
            continue
        farr = compute_feature_array(fname, base_fields, cache, dx, dy, dz)
        rhs += coef * farr.astype(np.float64, copy=False)
    return rhs

def array_stats(arr):
    a = np.asarray(arr)
    return {
        "min": float(np.nanmin(a)),
        "max": float(np.nanmax(a)),
        "mean": float(np.nanmean(a)),
        "std": float(np.nanstd(a)),
        "nan_count": int(np.isnan(a).sum()),
        "inf_count": int(np.isinf(a).sum())
    }

def print_stats(prefix, stats):
    print(prefix + " -> min: " + str(stats["min"]) + ", max: " + str(stats["max"]) + ", mean: " + str(stats["mean"]) + ", std: " + str(stats["std"]) + ", NaNs: " + str(stats["nan_count"]) + ", Infs: " + str(stats["inf_count"]))

if __name__ == '__main__':
    data_dir = "data"
    input_path = "/Users/fvillaescusa/Library/CloudStorage/Dropbox/Denario/UW/data/system.npy"
    models_pattern = os.path.join(data_dir, "sindy_models_6_*.npz")
    models_path = find_latest_file(models_pattern)
    models = load_npz_dict(models_path)
    feature_names = np.asarray(models["feature_names"])
    coef_rho = np.asarray(models["rho_best_coef_unscaled"], dtype=np.float64)
    coef_vx = np.asarray(models["vx_best_coef_unscaled"], dtype=np.float64)
    coef_vy = np.asarray(models["vy_best_coef_unscaled"], dtype=np.float64)
    coef_vz = np.asarray(models["vz_best_coef_unscaled"], dtype=np.float64)
    mask_rho = np.asarray(models["rho_best_active_mask"], dtype=bool)
    mask_vx = np.asarray(models["vx_best_active_mask"], dtype=bool)
    mask_vy = np.asarray(models["vy_best_active_mask"], dtype=bool)
    mask_vz = np.asarray(models["vz_best_active_mask"], dtype=bool)
    try:
        raw = np.load(input_path)
    except Exception as e:
        print("Error loading original data from " + input_path)
        raise
    data = np.asarray(raw).astype(np.float32, copy=False)
    dx = 1.0 / 128.0
    dy = 1.0 / 128.0
    dz = 1.0 / 128.0
    dt = 1.0
    t_init = 1
    t_target = t_init + 1
    vx0 = data[t_init, 0]
    vy0 = data[t_init, 1]
    vz0 = data[t_init, 2]
    rho0 = data[t_init, 3]
    base_fields = {"vx": vx0, "vy": vy0, "vz": vz0, "rho": rho0}
    cache = {}
    rhs_rho = build_rhs_for_variable("rho", coef_rho, mask_rho, feature_names, base_fields, dx, dy, dz, cache)
    rhs_vx = build_rhs_for_variable("vx", coef_vx, mask_vx, feature_names, base_fields, dx, dy, dz, cache)
    rhs_vy = build_rhs_for_variable("vy", coef_vy, mask_vy, feature_names, base_fields, dx, dy, dz, cache)
    rhs_vz = build_rhs_for_variable("vz", coef_vz, mask_vz, feature_names, base_fields, dx, dy, dz, cache)
    pred_rho = (rho0.astype(np.float64, copy=False) + dt * rhs_rho).astype(np.float32, copy=False)
    pred_vx = (vx0.astype(np.float64, copy=False) + dt * rhs_vx).astype(np.float32, copy=False)
    pred_vy = (vy0.astype(np.float64, copy=False) + dt * rhs_vy).astype(np.float32, copy=False)
    pred_vz = (vz0.astype(np.float64, copy=False) + dt * rhs_vz).astype(np.float32, copy=False)
    stats_rhs_rho = array_stats(rhs_rho)
    stats_rhs_vx = array_stats(rhs_vx)
    stats_rhs_vy = array_stats(rhs_vy)
    stats_rhs_vz = array_stats(rhs_vz)
    stats_pred_rho = array_stats(pred_rho)
    stats_pred_vx = array_stats(pred_vx)
    stats_pred_vy = array_stats(pred_vy)
    stats_pred_vz = array_stats(pred_vz)
    print("Models file used: " + models_path)
    print("Initial time index: " + str(t_init) + ", target time index: " + str(t_target) + ", dt: " + str(dt))
    print_stats("RHS d_rho_dt stats (units/time)", stats_rhs_rho)
    print_stats("RHS d_vx_dt stats (units/time)", stats_rhs_vx)
    print_stats("RHS d_vy_dt stats (units/time)", stats_rhs_vy)
    print_stats("RHS d_vz_dt stats (units/time)", stats_rhs_vz)
    print_stats("Predicted rho(t+dt) stats (units)", stats_pred_rho)
    print_stats("Predicted vx(t+dt) stats (units)", stats_pred_vx)
    print_stats("Predicted vy(t+dt) stats (units)", stats_pred_vy)
    print_stats("Predicted vz(t+dt) stats (units)", stats_pred_vz)
    ts = timestamp_str()
    save_path = os.path.join(data_dir, "forward_prediction_fields_6_" + ts + ".npz")
    payload = {
        "pred_rho": pred_rho,
        "pred_vx": pred_vx,
        "pred_vy": pred_vy,
        "pred_vz": pred_vz,
        "rhs_rho": rhs_rho.astype(np.float32, copy=False),
        "rhs_vx": rhs_vx.astype(np.float32, copy=False),
        "rhs_vy": rhs_vy.astype(np.float32, copy=False),
        "rhs_vz": rhs_vz.astype(np.float32, copy=False),
        "dx": dx,
        "dy": dy,
        "dz": dz,
        "dt": dt,
        "t_init": np.array([t_init], dtype=np.int64),
        "t_target": np.array([t_target], dtype=np.int64),
        "models_path": np.array([models_path]),
        "feature_names": models["feature_names"]
    }
    np.savez_compressed(save_path, **payload)
    print("Predicted fields saved to " + save_path)