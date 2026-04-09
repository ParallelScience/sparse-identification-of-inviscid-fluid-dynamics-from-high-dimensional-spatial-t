# filename: codebase/step_1.py
import sys
import os
sys.path.insert(0, os.path.abspath("codebase"))
import numpy as np
import os
import traceback

def central_diff_first(arr, axis, dx):
    forward = np.roll(arr, -1, axis=axis)
    backward = np.roll(arr, 1, axis=axis)
    d_arr = (forward - backward) / (2.0 * dx)
    return d_arr.astype(np.float32, copy=False)

def central_diff_second(arr, axis, dx):
    forward = np.roll(arr, -1, axis=axis)
    backward = np.roll(arr, 1, axis=axis)
    d2_arr = (forward - 2.0 * arr + backward) / (dx * dx)
    return d2_arr.astype(np.float32, copy=False)

def central_diff_mixed_second(arr, axis1, axis2, dx1, dx2):
    d_axis2 = central_diff_first(arr, axis2, dx2)
    d2_arr = central_diff_first(d_axis2, axis1, dx1)
    return d2_arr.astype(np.float32, copy=False)

def central_diff_time(arr, dt):
    d_arr_dt = (arr[2:] - arr[:-2]) / (2.0 * dt)
    return d_arr_dt.astype(np.float32, copy=False)

def array_stats(arr):
    return {"min": float(np.min(arr)), "max": float(np.max(arr)), "mean": float(np.mean(arr)), "std": float(np.std(arr))}

def save_npz_compressed(filepath, data_dict):
    try:
        np.savez_compressed(filepath, **data_dict)
    except Exception as e:
        print("Error saving file to " + filepath)
        traceback.print_exc()
        raise e

def validate_data(arr, expected_shape):
    shape_ok = tuple(arr.shape) == tuple(expected_shape)
    nan_count = int(np.isnan(arr).sum())
    inf_count = int(np.isinf(arr).sum())
    finite_all = nan_count == 0 and inf_count == 0
    return {"shape_ok": bool(shape_ok), "nan_count": nan_count, "inf_count": inf_count, "finite_all": bool(finite_all)}

def compute_and_save_derivatives_per_variable(var_name, var_data_fulltime, dx, dy, dz, time_indices, data_dir):
    d_var_dx = central_diff_first(var_data_fulltime, axis=1, dx=dx)
    d_var_dy = central_diff_first(var_data_fulltime, axis=2, dx=dy)
    d_var_dz = central_diff_first(var_data_fulltime, axis=3, dx=dz)
    d2_var_dx2 = central_diff_second(var_data_fulltime, axis=1, dx=dx)
    d2_var_dy2 = central_diff_second(var_data_fulltime, axis=2, dx=dy)
    d2_var_dz2 = central_diff_second(var_data_fulltime, axis=3, dx=dz)
    d2_var_dxdy = central_diff_mixed_second(var_data_fulltime, axis1=1, axis2=2, dx1=dx, dx2=dy)
    d2_var_dxdz = central_diff_mixed_second(var_data_fulltime, axis1=1, axis2=3, dx1=dx, dx2=dz)
    d2_var_dydz = central_diff_mixed_second(var_data_fulltime, axis1=2, axis2=3, dx1=dy, dx2=dz)
    first_trunc = {"d_" + var_name + "_dx": d_var_dx[time_indices], "d_" + var_name + "_dy": d_var_dy[time_indices], "d_" + var_name + "_dz": d_var_dz[time_indices]}
    second_trunc = {"d2_" + var_name + "_dx2": d2_var_dx2[time_indices], "d2_" + var_name + "_dy2": d2_var_dy2[time_indices], "d2_" + var_name + "_dz2": d2_var_dz2[time_indices], "d2_" + var_name + "_dxdy": d2_var_dxdy[time_indices], "d2_" + var_name + "_dxdz": d2_var_dxdz[time_indices], "d2_" + var_name + "_dydz": d2_var_dydz[time_indices]}
    laplacian_trunc = (d2_var_dx2 + d2_var_dy2 + d2_var_dz2)[time_indices]
    first_path = os.path.join(data_dir, "system_first_derivs_" + var_name + ".npz")
    second_path = os.path.join(data_dir, "system_second_derivs_" + var_name + ".npz")
    lap_path = os.path.join(data_dir, "system_laplacian_" + var_name + ".npz")
    first_payload = {}
    first_payload.update(first_trunc)
    first_payload.update({"dx": dx, "dy": dy, "dz": dz, "description": "First-order spatial derivatives of " + var_name + " with periodic boundary conditions", "time_indices": time_indices})
    second_payload = {}
    second_payload.update(second_trunc)
    second_payload.update({"dx": dx, "dy": dy, "dz": dz, "description": "Second-order spatial derivatives (including mixed) of " + var_name + " with periodic boundary conditions", "time_indices": time_indices})
    lap_payload = {"lap_" + var_name: laplacian_trunc, "dx": dx, "dy": dy, "dz": dz, "description": "Laplacian of " + var_name + " computed as sum of second derivatives along x,y,z", "time_indices": time_indices}
    save_npz_compressed(first_path, first_payload)
    save_npz_compressed(second_path, second_payload)
    save_npz_compressed(lap_path, lap_payload)
    return {"first_derivs_trunc": first_trunc, "second_derivs_trunc": second_trunc, "laplacian_trunc": laplacian_trunc, "first_path": first_path, "second_path": second_path, "lap_path": lap_path}

if __name__ == '__main__':
    data_dir = "data"
    input_path = "/Users/fvillaescusa/Library/CloudStorage/Dropbox/Denario/UW/data/system.npy"
    expected_shape = (10, 4, 128, 128, 128)
    dx = 1.0 / 128.0
    dy = 1.0 / 128.0
    dz = 1.0 / 128.0
    dt = 1.0
    print("Loading data from " + input_path)
    try:
        raw = np.load(input_path)
    except Exception as e:
        print("Error loading the input data file.")
        traceback.print_exc()
        raise e
    data = np.asarray(raw).astype(np.float32, copy=False)
    validation = validate_data(data, expected_shape)
    print("Data shape OK: " + str(validation["shape_ok"]))
    print("NaN count: " + str(validation["nan_count"]) + ", Inf count: " + str(validation["inf_count"]) + ", All finite: " + str(validation["finite_all"]))
    if not validation["shape_ok"] or not validation["finite_all"]:
        print("Data validation failed. Aborting derivative computations.")
        raise SystemExit(1)
    print("Grid spacings: dx=dy=dz=" + str(dx) + " (length units), dt=" + str(dt) + " (time units)")
    vx_full = data[:, 0, :, :, :]
    vy_full = data[:, 1, :, :, :]
    vz_full = data[:, 2, :, :, :]
    rho_full = data[:, 3, :, :, :]
    time_indices = np.arange(1, data.shape[0] - 1, dtype=np.int64)
    d_vx_dt = central_diff_time(vx_full, dt)
    d_vy_dt = central_diff_time(vy_full, dt)
    d_vz_dt = central_diff_time(vz_full, dt)
    d_rho_dt = central_diff_time(rho_full, dt)
    vx_trunc = vx_full[time_indices]
    vy_trunc = vy_full[time_indices]
    vz_trunc = vz_full[time_indices]
    rho_trunc = rho_full[time_indices]
    stats_vx = array_stats(vx_trunc)
    stats_vy = array_stats(vy_trunc)
    stats_vz = array_stats(vz_trunc)
    stats_rho = array_stats(rho_trunc)
    stats_dvxdt = array_stats(d_vx_dt)
    stats_dvydt = array_stats(d_vy_dt)
    stats_dvzdt = array_stats(d_vz_dt)
    stats_drhodt = array_stats(d_rho_dt)
    print("Truncated time indices (internal): " + str(time_indices.tolist()))
    print("Variables (truncated) stats:")
    print("vx: min=" + str(stats_vx["min"]) + ", max=" + str(stats_vx["max"]) + ", mean=" + str(stats_vx["mean"]) + ", std=" + str(stats_vx["std"]))
    print("vy: min=" + str(stats_vy["min"]) + ", max=" + str(stats_vy["max"]) + ", mean=" + str(stats_vy["mean"]) + ", std=" + str(stats_vy["std"]))
    print("vz: min=" + str(stats_vz["min"]) + ", max=" + str(stats_vz["max"]) + ", mean=" + str(stats_vz["mean"]) + ", std=" + str(stats_vz["std"]))
    print("rho: min=" + str(stats_rho["min"]) + ", max=" + str(stats_rho["max"]) + ", mean=" + str(stats_rho["mean"]) + ", std=" + str(stats_rho["std"]))
    print("Temporal derivatives stats:")
    print("d_vx_dt: min=" + str(stats_dvxdt["min"]) + ", max=" + str(stats_dvxdt["max"]) + ", mean=" + str(stats_dvxdt["mean"]) + ", std=" + str(stats_dvxdt["std"]))
    print("d_vy_dt: min=" + str(stats_dvydt["min"]) + ", max=" + str(stats_dvydt["max"]) + ", mean=" + str(stats_dvydt["mean"]) + ", std=" + str(stats_dvydt["std"]))
    print("d_vz_dt: min=" + str(stats_dvzdt["min"]) + ", max=" + str(stats_dvzdt["max"]) + ", mean=" + str(stats_dvzdt["mean"]) + ", std=" + str(stats_dvzdt["std"]))
    print("d_rho_dt: min=" + str(stats_drhodt["min"]) + ", max=" + str(stats_drhodt["max"]) + ", mean=" + str(stats_drhodt["mean"]) + ", std=" + str(stats_drhodt["std"]))
    trunc_save_path = os.path.join(data_dir, "system_truncated_vars.npz")
    temporal_save_path = os.path.join(data_dir, "system_temporal_derivs.npz")
    trunc_payload = {"vx": vx_trunc, "vy": vy_trunc, "vz": vz_trunc, "rho": rho_trunc, "dx": dx, "dy": dy, "dz": dz, "dt": dt, "description": "Truncated variables to internal time indices for alignment with temporal derivatives", "time_indices": time_indices}
    temporal_payload = {"d_vx_dt": d_vx_dt, "d_vy_dt": d_vy_dt, "d_vz_dt": d_vz_dt, "d_rho_dt": d_rho_dt, "dx": dx, "dy": dy, "dz": dz, "dt": dt, "description": "Temporal derivatives computed with 2nd-order central differences", "time_indices": time_indices}
    save_npz_compressed(trunc_save_path, trunc_payload)
    save_npz_compressed(temporal_save_path, temporal_payload)
    print("Saved truncated variables to " + trunc_save_path)
    print("Saved temporal derivatives to " + temporal_save_path)
    res_vx = compute_and_save_derivatives_per_variable("vx", vx_full, dx, dy, dz, time_indices, data_dir)
    res_vy = compute_and_save_derivatives_per_variable("vy", vy_full, dx, dy, dz, time_indices, data_dir)
    res_vz = compute_and_save_derivatives_per_variable("vz", vz_full, dx, dy, dz, time_indices, data_dir)
    res_rho = compute_and_save_derivatives_per_variable("rho", rho_full, dx, dy, dz, time_indices, data_dir)
    print("Saved first, second derivatives and Laplacian for vx to:")
    print(res_vx["first_path"])
    print(res_vx["second_path"])
    print(res_vx["lap_path"])
    print("Saved first, second derivatives and Laplacian for vy to:")
    print(res_vy["first_path"])
    print(res_vy["second_path"])
    print(res_vy["lap_path"])
    print("Saved first, second derivatives and Laplacian for vz to:")
    print(res_vz["first_path"])
    print(res_vz["second_path"])
    print(res_vz["lap_path"])
    print("Saved first, second derivatives and Laplacian for rho to:")
    print(res_rho["first_path"])
    print(res_rho["second_path"])
    print(res_rho["lap_path"])
    d_vx_dx_trunc = res_vx["first_derivs_trunc"]["d_vx_dx"]
    d_vy_dy_trunc = res_vy["first_derivs_trunc"]["d_vy_dy"]
    d_vz_dz_trunc = res_vz["first_derivs_trunc"]["d_vz_dz"]
    div_v_trunc = (d_vx_dx_trunc + d_vy_dy_trunc + d_vz_dz_trunc).astype(np.float32, copy=False)
    operators_path = os.path.join(data_dir, "system_operators_velocity.npz")
    operators_payload = {"div_v": div_v_trunc, "dx": dx, "dy": dy, "dz": dz, "description": "Divergence of velocity computed from first spatial derivatives", "time_indices": time_indices}
    save_npz_compressed(operators_path, operators_payload)
    print("Saved derived operator (divergence of velocity) to " + operators_path)
    print("Step 1 completed: Data validation, temporal derivatives, spatial derivatives, and operators saved with metadata.")