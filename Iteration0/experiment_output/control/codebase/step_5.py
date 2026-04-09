# filename: codebase/step_5.py
import sys
import os
sys.path.insert(0, os.path.abspath("codebase"))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import glob
import json
from datetime import datetime

def timestamp_str():
    return datetime.now().strftime('%Y%m%d_%H%M%S')

def load_npz_dict(filepath):
    data = np.load(filepath, allow_pickle=True)
    return dict(data.items())

def find_latest_file(pattern):
    files = glob.glob(pattern)
    if not files:
        raise FileNotFoundError("No files found matching pattern " + pattern)
    files_sorted = sorted(files, key=lambda p: os.path.getmtime(p))
    return files_sorted[-1]

def evaluate_model_on_scaled(X_scaled, y, coef_scaled):
    Xs = np.asarray(X_scaled, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64).ravel()
    beta0 = float(coef_scaled[0])
    betas = np.asarray(coef_scaled[1:], dtype=np.float64)
    y_pred = beta0 + Xs.dot(betas)
    resid = yv - y_pred
    n = int(Xs.shape[0])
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
    return {"y_pred": y_pred, "residuals": resid, "metrics": {"n": n, "k": k, "rss": rss, "mse": mse, "r2": r2, "aic": aic, "bic": bic}}

def residual_statistics(residuals):
    r = np.asarray(residuals, dtype=np.float64)
    stats = {}
    stats["min"] = float(np.min(r))
    stats["max"] = float(np.max(r))
    stats["mean"] = float(np.mean(r))
    stats["std"] = float(np.std(r))
    stats["p1"] = float(np.percentile(r, 1.0))
    stats["p5"] = float(np.percentile(r, 5.0))
    stats["p50"] = float(np.percentile(r, 50.0))
    stats["p95"] = float(np.percentile(r, 95.0))
    stats["p99"] = float(np.percentile(r, 99.0))
    stats["mae"] = float(np.mean(np.abs(r)))
    return stats

def build_active_terms_summary(feature_names, coef_unscaled, active_mask):
    names = list(feature_names)
    betas = np.asarray(coef_unscaled[1:], dtype=np.float64)
    mask = np.asarray(active_mask, dtype=bool)
    items = []
    for i in range(len(names)):
        if mask[i]:
            items.append({"name": str(names[i]), "coef": float(betas[i])})
    items_sorted = sorted(items, key=lambda d: abs(d["coef"]), reverse=True)
    return items_sorted

def plot_pred_vs_actual_and_residual_hist(y_true_dict, y_pred_dict, resid_dict, save_path):
    plt.rcParams["text.usetex"] = False
    var_order = ["rho", "vx", "vy", "vz"]
    fig, axes = plt.subplots(4, 2, figsize=(14, 16), constrained_layout=False)
    rng = np.random.RandomState(0)
    for i in range(4):
        var = var_order[i]
        y_true = np.asarray(y_true_dict[var]).ravel()
        y_pred = np.asarray(y_pred_dict[var]).ravel()
        resid = np.asarray(resid_dict[var]).ravel()
        n = y_true.shape[0]
        max_points = 60000
        if n > max_points:
            idx = rng.choice(n, size=max_points, replace=False)
        else:
            idx = np.arange(n, dtype=np.int64)
        ax_scatter = axes[i, 0]
        ax_scatter.scatter(y_true[idx], y_pred[idx], s=2, alpha=0.3, color="tab:blue", edgecolors="none")
        ax_scatter.grid(True, alpha=0.3)
        ax_scatter.set_title("Predicted vs Actual " + var)
        ax_scatter.set_xlabel("Actual d_" + var + "_dt (units/time)")
        ax_scatter.set_ylabel("Predicted d_" + var + "_dt (units/time)")
        ymin = float(np.percentile(y_true[idx], 0.5))
        ymax = float(np.percentile(y_true[idx], 99.5))
        ypred_min = float(np.percentile(y_pred[idx], 0.5))
        ypred_max = float(np.percentile(y_pred[idx], 99.5))
        vmin = min(ymin, ypred_min)
        vmax = max(ymax, ypred_max)
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
            vmin = float(np.nanmin(y_true[idx])) if np.isfinite(np.nanmin(y_true[idx])) else -1.0
            vmax = float(np.nanmax(y_true[idx])) if np.isfinite(np.nanmax(y_true[idx])) else 1.0
            if vmax <= vmin:
                vmax = vmin + 1.0
        ax_scatter.set_xlim(vmin, vmax)
        ax_scatter.set_ylim(vmin, vmax)
        ax_hist = axes[i, 1]
        ax_hist.hist(resid, bins=120, color="tab:orange", alpha=0.8)
        ax_hist.set_yscale("log")
        ax_hist.grid(True, alpha=0.3)
        ax_hist.set_title("Residuals " + var)
        ax_hist.set_xlabel("Residual (units/time)")
        ax_hist.set_ylabel("Count")
    plt.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    return save_path

if __name__ == "__main__":
    data_dir = "data"
    feature_pattern = os.path.join(data_dir, "sindy_feature_library_subsampled_5_*.npz")
    models_pattern = os.path.join(data_dir, "sindy_models_6_*.npz")
    lib_path = find_latest_file(feature_pattern)
    models_path = find_latest_file(models_pattern)
    lib = load_npz_dict(lib_path)
    models = load_npz_dict(models_path)
    X_scaled = np.asarray(lib["Theta_scaled"]).astype(np.float32, copy=False)
    feature_names = np.asarray(models["feature_names"])
    y_dict = {}
    y_dict["rho"] = np.asarray(lib["y_d_rho_dt"]).astype(np.float32, copy=False)
    y_dict["vx"] = np.asarray(lib["y_d_vx_dt"]).astype(np.float32, copy=False)
    y_dict["vy"] = np.asarray(lib["y_d_vy_dt"]).astype(np.float32, copy=False)
    y_dict["vz"] = np.asarray(lib["y_d_vz_dt"]).astype(np.float32, copy=False)
    results = {}
    var_keys = ["rho", "vx", "vy", "vz"]
    y_pred_dict = {}
    resid_dict = {}
    eval_metrics = {}
    for var in var_keys:
        coef_scaled = np.asarray(models[var + "_best_coef_scaled"], dtype=np.float64)
        coef_unscaled = np.asarray(models[var + "_best_coef_unscaled"], dtype=np.float64)
        active_mask = np.asarray(models[var + "_best_active_mask"])
        thr = float(np.asarray(models[var + "_best_threshold"])[0])
        alpha = float(np.asarray(models[var + "_best_alpha"])[0])
        eval_out = evaluate_model_on_scaled(X_scaled, y_dict[var], coef_scaled)
        y_pred_dict[var] = eval_out["y_pred"]
        resid_dict[var] = eval_out["residuals"]
        metrics = eval_out["metrics"]
        resid_stats = residual_statistics(eval_out["residuals"])
        active_terms = build_active_terms_summary(feature_names, coef_unscaled, active_mask)
        eval_metrics[var] = {
            "n": int(metrics["n"]),
            "k": int(metrics["k"]),
            "rss": float(metrics["rss"]),
            "mse": float(metrics["mse"]),
            "r2": float(metrics["r2"]),
            "aic": float(metrics["aic"]),
            "bic": float(metrics["bic"]),
            "threshold": thr,
            "alpha": alpha,
            "intercept_unscaled": float(coef_unscaled[0]),
            "num_active_terms": int(np.count_nonzero(active_mask)),
            "active_terms": active_terms,
            "residual_stats": resid_stats
        }
    print("Loaded feature library: " + lib_path)
    print("Loaded models file: " + models_path)
    for var in var_keys:
        em = eval_metrics[var]
        print("==============================================")
        print("Evaluation metrics for " + var + ":")
        print("Samples (n): " + str(em["n"]) + ", Active terms (k, excl. intercept): " + str(em["num_active_terms"]))
        print("R2: " + str(em["r2"]) + ", MSE: " + str(em["mse"]) + ", RSS: " + str(em["rss"]))
        print("AIC: " + str(em["aic"]) + ", BIC: " + str(em["bic"]))
        print("Selected hyperparameters -> threshold: " + str(em["threshold"]) + ", alpha: " + str(em["alpha"]))
        rs = em["residual_stats"]
        print("Residuals summary -> min: " + str(rs["min"]) + ", max: " + str(rs["max"]) + ", mean: " + str(rs["mean"]) + ", std: " + str(rs["std"]) + ", mae: " + str(rs["mae"]))
        print("Residuals percentiles -> p1: " + str(rs["p1"]) + ", p5: " + str(rs["p5"]) + ", p50: " + str(rs["p50"]) + ", p95: " + str(rs["p95"]) + ", p99: " + str(rs["p99"]))
    ts = timestamp_str()
    save_plot_path = os.path.join(data_dir, "model_eval_plots_1_" + ts + ".png")
    saved_fig = plot_pred_vs_actual_and_residual_hist(y_dict, y_pred_dict, resid_dict, save_plot_path)
    print(saved_fig)
    metrics_path = os.path.join(data_dir, "model_eval_metrics_2_" + ts + ".json")
    with open(metrics_path, "w") as f:
        json.dump(eval_metrics, f, indent=2)
    print("Evaluation metrics JSON saved to " + metrics_path)