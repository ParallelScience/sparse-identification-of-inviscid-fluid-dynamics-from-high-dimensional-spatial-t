# filename: codebase/step_3.py
import sys
import os
sys.path.insert(0, os.path.abspath("codebase"))
import numpy as np
import traceback
from datetime import datetime
import os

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

def compute_global_indices_mapping(indices, T, Nx, Ny, Nz):
    total_spatial = Nx * Ny * Nz
    t_idx = indices // total_spatial
    rem = indices % total_spatial
    x_idx = rem // (Ny * Nz)
    rem2 = rem % (Ny * Nz)
    y_idx = rem2 // Nz
    z_idx = rem2 % Nz
    return t_idx.astype(np.int64), x_idx.astype(np.int64), y_idx.astype(np.int64), z_idx.astype(np.int64)

def gather_values(arr4d, t_idx, x_idx, y_idx, z_idx):
    return arr4d[t_idx, x_idx, y_idx, z_idx]

def standardize_columns(X):
    means = np.mean(X, axis=0, dtype=np.float64)
    stds = np.std(X, axis=0, dtype=np.float64)
    eps = 1e-12
    stds_safe = np.where(stds < eps, 1.0, stds)
    Xs = (X - means) / stds_safe
    return Xs.astype(np.float32, copy=False), means.astype(np.float64, copy=False), stds_safe.astype(np.float64, copy=False)

def build_feature_library_subsample(data_dir, n_samples, random_seed=42):
    trunc_path = os.path.join(data_dir, 'system_truncated_vars.npz')
    temp_path = os.path.join(data_dir, 'system_temporal_derivs.npz')
    first_vx_path = os.path.join(data_dir, 'system_first_derivs_vx.npz')
    first_vy_path = os.path.join(data_dir, 'system_first_derivs_vy.npz')
    first_vz_path = os.path.join(data_dir, 'system_first_derivs_vz.npz')
    first_rho_path = os.path.join(data_dir, 'system_first_derivs_rho.npz')
    second_vx_path = os.path.join(data_dir, 'system_second_derivs_vx.npz')
    second_vy_path = os.path.join(data_dir, 'system_second_derivs_vy.npz')
    second_vz_path = os.path.join(data_dir, 'system_second_derivs_vz.npz')
    second_rho_path = os.path.join(data_dir, 'system_second_derivs_rho.npz')
    lap_vx_path = os.path.join(data_dir, 'system_laplacian_vx.npz')
    lap_vy_path = os.path.join(data_dir, 'system_laplacian_vy.npz')
    lap_vz_path = os.path.join(data_dir, 'system_laplacian_vz.npz')
    lap_rho_path = os.path.join(data_dir, 'system_laplacian_rho.npz')
    ops_vel_path = os.path.join(data_dir, 'system_operators_velocity.npz')
    trunc = load_npz(trunc_path)
    temp = load_npz(temp_path)
    first_vx = load_npz(first_vx_path)
    first_vy = load_npz(first_vy_path)
    first_vz = load_npz(first_vz_path)
    first_rho = load_npz(first_rho_path)
    second_vx = load_npz(second_vx_path)
    second_vy = load_npz(second_vy_path)
    second_vz = load_npz(second_vz_path)
    second_rho = load_npz(second_rho_path)
    lap_vx = load_npz(lap_vx_path)
    lap_vy = load_npz(lap_vy_path)
    lap_vz = load_npz(lap_vz_path)
    lap_rho = load_npz(lap_rho_path)
    ops_vel = load_npz(ops_vel_path)
    vx = np.asarray(trunc['vx']).astype(np.float32, copy=False)
    vy = np.asarray(trunc['vy']).astype(np.float32, copy=False)
    vz = np.asarray(trunc['vz']).astype(np.float32, copy=False)
    rho = np.asarray(trunc['rho']).astype(np.float32, copy=False)
    d_vx_dt = np.asarray(temp['d_vx_dt']).astype(np.float32, copy=False)
    d_vy_dt = np.asarray(temp['d_vy_dt']).astype(np.float32, copy=False)
    d_vz_dt = np.asarray(temp['d_vz_dt']).astype(np.float32, copy=False)
    d_rho_dt = np.asarray(temp['d_rho_dt']).astype(np.float32, copy=False)
    d_vx_dx = np.asarray(first_vx['d_vx_dx']).astype(np.float32, copy=False)
    d_vx_dy = np.asarray(first_vx['d_vx_dy']).astype(np.float32, copy=False)
    d_vx_dz = np.asarray(first_vx['d_vx_dz']).astype(np.float32, copy=False)
    d_vy_dx = np.asarray(first_vy['d_vy_dx']).astype(np.float32, copy=False)
    d_vy_dy = np.asarray(first_vy['d_vy_dy']).astype(np.float32, copy=False)
    d_vy_dz = np.asarray(first_vy['d_vy_dz']).astype(np.float32, copy=False)
    d_vz_dx = np.asarray(first_vz['d_vz_dx']).astype(np.float32, copy=False)
    d_vz_dy = np.asarray(first_vz['d_vz_dy']).astype(np.float32, copy=False)
    d_vz_dz = np.asarray(first_vz['d_vz_dz']).astype(np.float32, copy=False)
    d_rho_dx = np.asarray(first_rho['d_rho_dx']).astype(np.float32, copy=False)
    d_rho_dy = np.asarray(first_rho['d_rho_dy']).astype(np.float32, copy=False)
    d_rho_dz = np.asarray(first_rho['d_rho_dz']).astype(np.float32, copy=False)
    d2_vx_dx2 = np.asarray(second_vx['d2_vx_dx2']).astype(np.float32, copy=False)
    d2_vx_dy2 = np.asarray(second_vx['d2_vx_dy2']).astype(np.float32, copy=False)
    d2_vx_dz2 = np.asarray(second_vx['d2_vx_dz2']).astype(np.float32, copy=False)
    d2_vx_dxdy = np.asarray(second_vx['d2_vx_dxdy']).astype(np.float32, copy=False)
    d2_vx_dxdz = np.asarray(second_vx['d2_vx_dxdz']).astype(np.float32, copy=False)
    d2_vx_dydz = np.asarray(second_vx['d2_vx_dydz']).astype(np.float32, copy=False)
    d2_vy_dx2 = np.asarray(second_vy['d2_vy_dx2']).astype(np.float32, copy=False)
    d2_vy_dy2 = np.asarray(second_vy['d2_vy_dy2']).astype(np.float32, copy=False)
    d2_vy_dz2 = np.asarray(second_vy['d2_vy_dz2']).astype(np.float32, copy=False)
    d2_vy_dxdy = np.asarray(second_vy['d2_vy_dxdy']).astype(np.float32, copy=False)
    d2_vy_dxdz = np.asarray(second_vy['d2_vy_dxdz']).astype(np.float32, copy=False)
    d2_vy_dydz = np.asarray(second_vy['d2_vy_dydz']).astype(np.float32, copy=False)
    d2_vz_dx2 = np.asarray(second_vz['d2_vz_dx2']).astype(np.float32, copy=False)
    d2_vz_dy2 = np.asarray(second_vz['d2_vz_dy2']).astype(np.float32, copy=False)
    d2_vz_dz2 = np.asarray(second_vz['d2_vz_dz2']).astype(np.float32, copy=False)
    d2_vz_dxdy = np.asarray(second_vz['d2_vz_dxdy']).astype(np.float32, copy=False)
    d2_vz_dxdz = np.asarray(second_vz['d2_vz_dxdz']).astype(np.float32, copy=False)
    d2_vz_dydz = np.asarray(second_vz['d2_vz_dydz']).astype(np.float32, copy=False)
    d2_rho_dx2 = np.asarray(second_rho['d2_rho_dx2']).astype(np.float32, copy=False)
    d2_rho_dy2 = np.asarray(second_rho['d2_rho_dy2']).astype(np.float32, copy=False)
    d2_rho_dz2 = np.asarray(second_rho['d2_rho_dz2']).astype(np.float32, copy=False)
    d2_rho_dxdy = np.asarray(second_rho['d2_rho_dxdy']).astype(np.float32, copy=False)
    d2_rho_dxdz = np.asarray(second_rho['d2_rho_dxdz']).astype(np.float32, copy=False)
    d2_rho_dydz = np.asarray(second_rho['d2_rho_dydz']).astype(np.float32, copy=False)
    lap_vx_arr = np.asarray(lap_vx['lap_vx']).astype(np.float32, copy=False)
    lap_vy_arr = np.asarray(lap_vy['lap_vy']).astype(np.float32, copy=False)
    lap_vz_arr = np.asarray(lap_vz['lap_vz']).astype(np.float32, copy=False)
    lap_rho_arr = np.asarray(lap_rho['lap_rho']).astype(np.float32, copy=False)
    div_v = np.asarray(ops_vel['div_v']).astype(np.float32, copy=False)
    T = int(rho.shape[0])
    Nx = int(rho.shape[1])
    Ny = int(rho.shape[2])
    Nz = int(rho.shape[3])
    total = T * Nx * Ny * Nz
    ns = int(min(n_samples, total))
    rng = np.random.RandomState(random_seed)
    sample_indices = rng.choice(total, size=ns, replace=False).astype(np.int64)
    t_idx, x_idx, y_idx, z_idx = compute_global_indices_mapping(sample_indices, T, Nx, Ny, Nz)
    rho_s = gather_values(rho, t_idx, x_idx, y_idx, z_idx)
    vx_s = gather_values(vx, t_idx, x_idx, y_idx, z_idx)
    vy_s = gather_values(vy, t_idx, x_idx, y_idx, z_idx)
    vz_s = gather_values(vz, t_idx, x_idx, y_idx, z_idx)
    d_rho_dx_s = gather_values(d_rho_dx, t_idx, x_idx, y_idx, z_idx)
    d_rho_dy_s = gather_values(d_rho_dy, t_idx, x_idx, y_idx, z_idx)
    d_rho_dz_s = gather_values(d_rho_dz, t_idx, x_idx, y_idx, z_idx)
    d_vx_dx_s = gather_values(d_vx_dx, t_idx, x_idx, y_idx, z_idx)
    d_vx_dy_s = gather_values(d_vx_dy, t_idx, x_idx, y_idx, z_idx)
    d_vx_dz_s = gather_values(d_vx_dz, t_idx, x_idx, y_idx, z_idx)
    d_vy_dx_s = gather_values(d_vy_dx, t_idx, x_idx, y_idx, z_idx)
    d_vy_dy_s = gather_values(d_vy_dy, t_idx, x_idx, y_idx, z_idx)
    d_vy_dz_s = gather_values(d_vy_dz, t_idx, x_idx, y_idx, z_idx)
    d_vz_dx_s = gather_values(d_vz_dx, t_idx, x_idx, y_idx, z_idx)
    d_vz_dy_s = gather_values(d_vz_dy, t_idx, x_idx, y_idx, z_idx)
    d_vz_dz_s = gather_values(d_vz_dz, t_idx, x_idx, y_idx, z_idx)
    d2_rho_dx2_s = gather_values(d2_rho_dx2, t_idx, x_idx, y_idx, z_idx)
    d2_rho_dy2_s = gather_values(d2_rho_dy2, t_idx, x_idx, y_idx, z_idx)
    d2_rho_dz2_s = gather_values(d2_rho_dz2, t_idx, x_idx, y_idx, z_idx)
    d2_rho_dxdy_s = gather_values(d2_rho_dxdy, t_idx, x_idx, y_idx, z_idx)
    d2_rho_dxdz_s = gather_values(d2_rho_dxdz, t_idx, x_idx, y_idx, z_idx)
    d2_rho_dydz_s = gather_values(d2_rho_dydz, t_idx, x_idx, y_idx, z_idx)
    d2_vx_dx2_s = gather_values(d2_vx_dx2, t_idx, x_idx, y_idx, z_idx)
    d2_vx_dy2_s = gather_values(d2_vx_dy2, t_idx, x_idx, y_idx, z_idx)
    d2_vx_dz2_s = gather_values(d2_vx_dz2, t_idx, x_idx, y_idx, z_idx)
    d2_vx_dxdy_s = gather_values(d2_vx_dxdy, t_idx, x_idx, y_idx, z_idx)
    d2_vx_dxdz_s = gather_values(d2_vx_dxdz, t_idx, x_idx, y_idx, z_idx)
    d2_vx_dydz_s = gather_values(d2_vx_dydz, t_idx, x_idx, y_idx, z_idx)
    d2_vy_dx2_s = gather_values(d2_vy_dx2, t_idx, x_idx, y_idx, z_idx)
    d2_vy_dy2_s = gather_values(d2_vy_dy2, t_idx, x_idx, y_idx, z_idx)
    d2_vy_dz2_s = gather_values(d2_vy_dz2, t_idx, x_idx, y_idx, z_idx)
    d2_vy_dxdy_s = gather_values(d2_vy_dxdy, t_idx, x_idx, y_idx, z_idx)
    d2_vy_dxdz_s = gather_values(d2_vy_dxdz, t_idx, x_idx, y_idx, z_idx)
    d2_vy_dydz_s = gather_values(d2_vy_dydz, t_idx, x_idx, y_idx, z_idx)
    d2_vz_dx2_s = gather_values(d2_vz_dx2, t_idx, x_idx, y_idx, z_idx)
    d2_vz_dy2_s = gather_values(d2_vz_dy2, t_idx, x_idx, y_idx, z_idx)
    d2_vz_dz2_s = gather_values(d2_vz_dz2, t_idx, x_idx, y_idx, z_idx)
    d2_vz_dxdy_s = gather_values(d2_vz_dxdy, t_idx, x_idx, y_idx, z_idx)
    d2_vz_dxdz_s = gather_values(d2_vz_dxdz, t_idx, x_idx, y_idx, z_idx)
    d2_vz_dydz_s = gather_values(d2_vz_dydz, t_idx, x_idx, y_idx, z_idx)
    lap_rho_s = gather_values(lap_rho_arr, t_idx, x_idx, y_idx, z_idx)
    lap_vx_s = gather_values(lap_vx_arr, t_idx, x_idx, y_idx, z_idx)
    lap_vy_s = gather_values(lap_vy_arr, t_idx, x_idx, y_idx, z_idx)
    lap_vz_s = gather_values(lap_vz_arr, t_idx, x_idx, y_idx, z_idx)
    div_v_s = gather_values(div_v, t_idx, x_idx, y_idx, z_idx)
    rho2 = rho_s * rho_s
    vx2 = vx_s * vx_s
    vy2 = vy_s * vy_s
    vz2 = vz_s * vz_s
    vx_vy = vx_s * vy_s
    vx_vz = vx_s * vz_s
    vy_vz = vy_s * vz_s
    rho_vx = rho_s * vx_s
    rho_vy = rho_s * vy_s
    rho_vz = rho_s * vz_s
    adv_rho_x = vx_s * d_rho_dx_s
    adv_rho_y = vy_s * d_rho_dy_s
    adv_rho_z = vz_s * d_rho_dz_s
    adv_vx_x = vx_s * d_vx_dx_s
    adv_vx_y = vy_s * d_vx_dy_s
    adv_vx_z = vz_s * d_vx_dz_s
    adv_vy_x = vx_s * d_vy_dx_s
    adv_vy_y = vy_s * d_vy_dy_s
    adv_vy_z = vz_s * d_vy_dz_s
    adv_vz_x = vx_s * d_vz_dx_s
    adv_vz_y = vy_s * d_vz_dy_s
    adv_vz_z = vz_s * d_vz_dz_s
    rho_divv = rho_s * div_v_s
    vx_divv = vx_s * div_v_s
    vy_divv = vy_s * div_v_s
    vz_divv = vz_s * div_v_s
    rho_lap = rho_s * lap_rho_s
    vx_lap = vx_s * lap_vx_s
    vy_lap = vy_s * lap_vy_s
    vz_lap = vz_s * lap_vz_s
    features = []
    names = []
    base_vars = [rho_s, vx_s, vy_s, vz_s]
    base_names = ['rho', 'vx', 'vy', 'vz']
    for i in range(len(base_vars)):
        features.append(base_vars[i])
        names.append(base_names[i])
    first_list = [d_rho_dx_s, d_rho_dy_s, d_rho_dz_s, d_vx_dx_s, d_vx_dy_s, d_vx_dz_s, d_vy_dx_s, d_vy_dy_s, d_vy_dz_s, d_vz_dx_s, d_vz_dy_s, d_vz_dz_s]
    first_names = ['d_rho_dx', 'd_rho_dy', 'd_rho_dz', 'd_vx_dx', 'd_vx_dy', 'd_vx_dz', 'd_vy_dx', 'd_vy_dy', 'd_vy_dz', 'd_vz_dx', 'd_vz_dy', 'd_vz_dz']
    for i in range(len(first_list)):
        features.append(first_list[i])
        names.append(first_names[i])
    second_list = [d2_rho_dx2_s, d2_rho_dy2_s, d2_rho_dz2_s, d2_rho_dxdy_s, d2_rho_dxdz_s, d2_rho_dydz_s, d2_vx_dx2_s, d2_vx_dy2_s, d2_vx_dz2_s, d2_vx_dxdy_s, d2_vx_dxdz_s, d2_vx_dydz_s, d2_vy_dx2_s, d2_vy_dy2_s, d2_vy_dz2_s, d2_vy_dxdy_s, d2_vy_dxdz_s, d2_vy_dydz_s, d2_vz_dx2_s, d2_vz_dy2_s, d2_vz_dz2_s, d2_vz_dxdy_s, d2_vz_dxdz_s, d2_vz_dydz_s]
    second_names = ['d2_rho_dx2', 'd2_rho_dy2', 'd2_rho_dz2', 'd2_rho_dxdy', 'd2_rho_dxdz', 'd2_rho_dydz', 'd2_vx_dx2', 'd2_vx_dy2', 'd2_vx_dz2', 'd2_vx_dxdy', 'd2_vx_dxdz', 'd2_vx_dydz', 'd2_vy_dx2', 'd2_vy_dy2', 'd2_vy_dz2', 'd2_vy_dxdy', 'd2_vy_dxdz', 'd2_vy_dydz', 'd2_vz_dx2', 'd2_vz_dy2', 'd2_vz_dz2', 'd2_vz_dxdy', 'd2_vz_dxdz', 'd2_vz_dydz']
    for i in range(len(second_list)):
        features.append(second_list[i])
        names.append(second_names[i])
    lap_list = [lap_rho_s, lap_vx_s, lap_vy_s, lap_vz_s]
    lap_names = ['lap_rho', 'lap_vx', 'lap_vy', 'lap_vz']
    for i in range(len(lap_list)):
        features.append(lap_list[i])
        names.append(lap_names[i])
    features.append(div_v_s)
    names.append('div_v')
    poly_list = [rho2, vx2, vy2, vz2, vx_vy, vx_vz, vy_vz, rho_vx, rho_vy, rho_vz]
    poly_names = ['rho^2', 'vx^2', 'vy^2', 'vz^2', 'vx*vy', 'vx*vz', 'vy*vz', 'rho*vx', 'rho*vy', 'rho*vz']
    for i in range(len(poly_list)):
        features.append(poly_list[i])
        names.append(poly_names[i])
    adv_list = [adv_rho_x, adv_rho_y, adv_rho_z, adv_vx_x, adv_vx_y, adv_vx_z, adv_vy_x, adv_vy_y, adv_vy_z, adv_vz_x, adv_vz_y, adv_vz_z]
    adv_names = ['vx*d_rho_dx', 'vy*d_rho_dy', 'vz*d_rho_dz', 'vx*d_vx_dx', 'vy*d_vx_dy', 'vz*d_vx_dz', 'vx*d_vy_dx', 'vy*d_vy_dy', 'vz*d_vy_dz', 'vx*d_vz_dx', 'vy*d_vz_dy', 'vz*d_vz_dz']
    for i in range(len(adv_list)):
        features.append(adv_list[i])
        names.append(adv_names[i])
    div_coupling_list = [rho_divv, vx_divv, vy_divv, vz_divv]
    div_coupling_names = ['rho*div_v', 'vx*div_v', 'vy*div_v', 'vz*div_v']
    for i in range(len(div_coupling_list)):
        features.append(div_coupling_list[i])
        names.append(div_coupling_names[i])
    lap_coupling_list = [rho_lap, vx_lap, vy_lap, vz_lap]
    lap_coupling_names = ['rho*lap_rho', 'vx*lap_vx', 'vy*lap_vy', 'vz*lap_vz']
    for i in range(len(lap_coupling_list)):
        features.append(lap_coupling_list[i])
        names.append(lap_coupling_names[i])
    Theta_unscaled = np.column_stack(features).astype(np.float32, copy=False)
    Theta_scaled, means, stds = standardize_columns(Theta_unscaled)
    y_rho = gather_values(d_rho_dt, t_idx, x_idx, y_idx, z_idx)
    y_vx = gather_values(d_vx_dt, t_idx, x_idx, y_idx, z_idx)
    y_vy = gather_values(d_vy_dt, t_idx, x_idx, y_idx, z_idx)
    y_vz = gather_values(d_vz_dt, t_idx, x_idx, y_idx, z_idx)
    verify = {}
    rho_flat = rho.ravel(order='C')
    temp_flat = d_rho_dt.ravel(order='C')
    test_sel = min(50, ns)
    test_idx = rng.choice(ns, size=test_sel, replace=False)
    gsel = sample_indices[test_idx]
    rho_from_flat = rho_flat[gsel]
    rho_from_samples = rho_s[test_idx]
    max_abs_diff_rho = float(np.max(np.abs(rho_from_flat - rho_from_samples)))
    verify['rho_mapping_ok'] = bool(max_abs_diff_rho == 0.0)
    verify['rho_mapping_max_abs_diff'] = max_abs_diff_rho
    drho_from_flat = temp_flat[gsel]
    drho_from_samples = y_rho[test_idx]
    max_abs_diff_drho = float(np.max(np.abs(drho_from_flat - drho_from_samples)))
    verify['drho_mapping_ok'] = bool(max_abs_diff_drho == 0.0)
    verify['drho_mapping_max_abs_diff'] = max_abs_diff_drho
    out = {'Theta_scaled': Theta_scaled, 'feature_means': means, 'feature_stds': stds, 'feature_names': np.array(names, dtype=object), 'sample_indices': sample_indices, 't_idx': t_idx, 'x_idx': x_idx, 'y_idx': y_idx, 'z_idx': z_idx, 'targets': {'d_rho_dt': y_rho.astype(np.float32, copy=False), 'd_vx_dt': y_vx.astype(np.float32, copy=False), 'd_vy_dt': y_vy.astype(np.float32, copy=False), 'd_vz_dt': y_vz.astype(np.float32, copy=False)}, 'dims': {'T': T, 'Nx': Nx, 'Ny': Ny, 'Nz': Nz}, 'verification': verify}
    return out

def save_feature_library(save_path, payload):
    data = {}
    data['Theta_scaled'] = payload['Theta_scaled']
    data['feature_means'] = payload['feature_means']
    data['feature_stds'] = payload['feature_stds']
    data['feature_names'] = payload['feature_names']
    data['sample_indices'] = payload['sample_indices']
    data['t_idx'] = payload['t_idx']
    data['x_idx'] = payload['x_idx']
    data['y_idx'] = payload['y_idx']
    data['z_idx'] = payload['z_idx']
    data['y_d_rho_dt'] = payload['targets']['d_rho_dt']
    data['y_d_vx_dt'] = payload['targets']['d_vx_dt']
    data['y_d_vy_dt'] = payload['targets']['d_vy_dt']
    data['y_d_vz_dt'] = payload['targets']['d_vz_dt']
    data['T'] = np.array([payload['dims']['T']], dtype=np.int64)
    data['Nx'] = np.array([payload['dims']['Nx']], dtype=np.int64)
    data['Ny'] = np.array([payload['dims']['Ny']], dtype=np.int64)
    data['Nz'] = np.array([payload['dims']['Nz']], dtype=np.int64)
    data['rho_mapping_ok'] = np.array([payload['verification']['rho_mapping_ok']])
    data['rho_mapping_max_abs_diff'] = np.array([payload['verification']['rho_mapping_max_abs_diff']], dtype=np.float64)
    data['drho_mapping_ok'] = np.array([payload['verification']['drho_mapping_ok']])
    data['drho_mapping_max_abs_diff'] = np.array([payload['verification']['drho_mapping_max_abs_diff']], dtype=np.float64)
    try:
        np.savez_compressed(save_path, **data)
    except Exception as e:
        print('Error saving feature library to ' + save_path)
        traceback.print_exc()
        raise e
    return save_path

def print_summary(payload, n_samples_requested):
    Theta_scaled = payload['Theta_scaled']
    feature_names = payload['feature_names']
    dims = payload['dims']
    verify = payload['verification']
    ns_actual = Theta_scaled.shape[0]
    nf = Theta_scaled.shape[1]
    print('Constructed standardized feature matrix with shape: ' + str(Theta_scaled.shape))
    print('Requested subsamples: ' + str(n_samples_requested) + ', actual subsamples: ' + str(ns_actual))
    print('Number of features: ' + str(nf))
    print('Feature names in column order:')
    for i in range(nf):
        print(str(i) + ': ' + str(feature_names[i]))
    print('Truncated data dimensions -> T: ' + str(dims['T']) + ', Nx: ' + str(dims['Nx']) + ', Ny: ' + str(dims['Ny']) + ', Nz: ' + str(dims['Nz']))
    print('Mapping verification:')
    print('rho mapping OK: ' + str(verify['rho_mapping_ok']) + ', max abs diff: ' + str(verify['rho_mapping_max_abs_diff']))
    print('d_rho_dt mapping OK: ' + str(verify['drho_mapping_ok']) + ', max abs diff: ' + str(verify['drho_mapping_max_abs_diff']))

if __name__ == '__main__':
    data_dir = 'data'
    n_subsamples = 200000
    try:
        payload = build_feature_library_subsample(data_dir=data_dir, n_samples=n_subsamples, random_seed=42)
    except Exception as e:
        print('Failed to build feature library and subsample.')
        traceback.print_exc()
        raise e
    print_summary(payload, n_subsamples)
    ts = timestamp_str()
    save_path = os.path.join(data_dir, 'sindy_feature_library_subsampled_5_' + ts + '.npz')
    try:
        out_path = save_feature_library(save_path, payload)
    except Exception as e:
        print('Failed to save the subsampled feature library.')
        traceback.print_exc()
        raise e
    print('Subsampled standardized feature library saved to ' + out_path)