#!/usr/bin/env python3
"""
sim_forecast 命令行演示脚本
============================
展示如何在不启动 GUI 的情况下，通过纯 Python API 使用通用仿真预测模块。

场景: 多自由度弹簧-质量-阻尼仿真
  6 个质量块 × 3 个预测变量（位移、速度、合力）
  + 动态数值协变量（激励力、环境温度）
  + 静态协变量（弹簧常数、固有频率、阻尼类型）

运行:
  python demo.py                      # 基础预测（无协变量）
  python demo.py --cov                # 启用协变量增强
  python demo.py --csv path/to/data   # 从 CSV 加载（需手动写 Schema）
"""

import sys, os, time, argparse
from pathlib import Path

# ── 路径设置 ─────────────────────────────────────────────────────────
_PKG_DIR = Path(__file__).resolve().parent        # sim_forecast
sys.path.insert(0, str(_PKG_DIR))
sys.path.insert(0, str(_PKG_DIR / "timesfm" / "src"))

os.environ.setdefault("OMP_NUM_THREADS",        "1")
os.environ.setdefault("MKL_NUM_THREADS",        "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS",   "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS",    "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd

from core.schema   import SimDataSchema, SimDataset
from core.adapter  import SimDataAdapter
from core.predictor import SimForecastPredictor
from core.result   import SimForecastResult


# ─────────────────────────────────────────────────────────────────────
# 示例数据生成（与 GUI 内置示例相同）
# ─────────────────────────────────────────────────────────────────────

def generate_spring_mass_dataset(n_entities: int = 6, T: int = 512,
                                  seed: int = 2025) -> SimDataset:
    """
    生成多自由度弹簧-质量-阻尼仿真数据集。

    Parameters
    ----------
    n_entities : 质量块数量
    T          : 时间步数
    seed       : 随机种子

    Returns
    -------
    SimDataset（含 3 个目标变量 + 2 动态数值协变量 + 3 静态协变量）
    """
    np.random.seed(seed)
    dt = 0.02   # 20 ms/步

    # 随机生成各实体参数
    masses  = np.random.uniform(0.5, 3.0, n_entities)
    springs = np.random.uniform(5.0, 50.0, n_entities)
    dampings = np.random.uniform(0.3, 8.0, n_entities)
    # 阻尼类型: 0=欠阻尼, 1=临界, 2=过阻尼
    damp_types = np.zeros(n_entities, dtype=np.int32)
    for i in range(n_entities):
        zeta = dampings[i] / (2 * np.sqrt(springs[i] * masses[i]))
        damp_types[i] = 0 if zeta < 0.9 else (1 if zeta < 1.1 else 2)

    entity_ids = [f"mass_{i}" for i in range(n_entities)]

    disp    = np.zeros((n_entities, T), dtype=np.float32)
    vel     = np.zeros((n_entities, T), dtype=np.float32)
    force_o = np.zeros((n_entities, T), dtype=np.float32)
    exc_force = np.zeros((n_entities, T), dtype=np.float32)
    temp_env  = np.zeros((n_entities, T), dtype=np.float32)

    t_arr = np.arange(T, dtype=np.float32) * dt

    for ei in range(n_entities):
        m, k, c = masses[ei], springs[ei], dampings[ei]

        # 激励力（多频正弦 + 白噪声）
        f1, f2 = np.random.uniform(0.3, 1.5), np.random.uniform(1.5, 4.0)
        F = (10 * np.sin(2 * np.pi * f1 * t_arr)
             + 5  * np.sin(2 * np.pi * f2 * t_arr)
             + np.random.normal(0, 0.5, T)).astype(np.float32)
        exc_force[ei] = F

        # 环境温度（低频漂移 + 噪声）
        temp_env[ei] = (20
                        + 5 * np.sin(2 * np.pi * 0.05 * t_arr)
                        + np.random.normal(0, 0.3, T)).astype(np.float32)

        # 数值积分（欧拉-克罗默格式）
        x, v = np.random.uniform(-0.5, 0.5), 0.0
        for i in range(T):
            acc = float((F[i] - c * v - k * x) / m)
            v  += acc * dt
            x  += v   * dt
            disp[ei, i]    = x
            vel[ei, i]     = v
            force_o[ei, i] = -k * x

        disp[ei]    += np.random.normal(0, 0.02, T).astype(np.float32)
        vel[ei]     += np.random.normal(0, 0.05, T).astype(np.float32)
        force_o[ei] += np.random.normal(0, 0.10, T).astype(np.float32)

    schema = SimDataSchema(
        target_cols      = ["disp_mm", "vel_mms", "force_N"],
        entity_col       = None,
        dynamic_num_cols = ["excitation_N", "temp_C"],
        static_num_cols  = ["spring_k", "nat_freq_hz"],
        static_cat_cols  = ["damp_type"],
        time_unit        = "步 (20ms)",
    )

    return SimDataAdapter.from_numpy_dict(
        targets = {
            "disp_mm":  disp,
            "vel_mms":  vel,
            "force_N":  force_o,
        },
        schema       = schema,
        entity_ids   = entity_ids,
        dynamic_numerical = {
            "excitation_N": exc_force,
            "temp_C":       temp_env,
        },
        static_numerical = {
            "spring_k":    springs.astype(np.float32),
            "nat_freq_hz": (np.sqrt(springs / masses) / (2 * np.pi)).astype(np.float32),
        },
        static_categorical = {
            "damp_type": damp_types,
        },
    )


# ─────────────────────────────────────────────────────────────────────
# 结果打印
# ─────────────────────────────────────────────────────────────────────

def print_results(results: dict, gt: dict | None = None):
    print("\n" + "═" * 72)
    print("  通用仿真预测结果 (TimesFM 2.5 — sim_forecast)")
    print("═" * 72)

    for var_name, res in results.items():
        print(f"\n  ▶ 变量: {var_name}  [模式: {res.mode}]")
        print(f"    {'实体':<20} {'点预测均值':>12} {'q10':>10} {'q90':>10} "
              f"{'异常分数':>10} {'状态':>6}")
        print("    " + "─" * 72)
        for ei, eid in enumerate(res.entity_ids):
            pf    = res.point_forecast[ei].mean()
            q10   = res.lower_80[ei].mean()
            q90   = res.upper_80[ei].mean()
            score = float(res.anomaly_scores[ei]) if res.anomaly_scores is not None else 0.0
            flag  = bool(res.anomaly_flags[ei])   if res.anomaly_flags  is not None else False
            status = "⚠ 异常" if flag else "正常"

            line = (f"    {str(eid):<20} {pf:>12.4f} {q10:>10.4f} {q90:>10.4f} "
                    f"{score:>10.3f} {status:>6}")

            if gt and var_name in gt and gt[var_name].shape[1] > 0:
                gt_arr = gt[var_name][ei]
                mae  = res.mae(gt[var_name])[ei]
                rmse = res.rmse(gt[var_name])[ei]
                cov  = res.coverage(gt[var_name])[ei]
                line += f"  | MAE={mae:.4f}  RMSE={rmse:.4f}  Cov={cov:.1%}"

            print(line)

    print("\n" + "═" * 72)


# ─────────────────────────────────────────────────────────────────────
# 保存结果 CSV
# ─────────────────────────────────────────────────────────────────────

def save_results_csv(results: dict, path: str = "sim_forecast_results.csv"):
    rows = []
    for vname, res in results.items():
        for ei, eid in enumerate(res.entity_ids):
            for t_step in range(res.horizon):
                rows.append({
                    "variable":      vname,
                    "entity":        eid,
                    "forecast_step": t_step + 1,
                    "point":         float(res.point_forecast[ei, t_step]),
                    "q10":           float(res.quantile_forecast[ei, t_step, 1]),
                    "q50":           float(res.quantile_forecast[ei, t_step, 5]),
                    "q90":           float(res.quantile_forecast[ei, t_step, 9]),
                })
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"\n  💾 已保存 {len(df):,} 行预测结果 → {path}")
    return df


# ─────────────────────────────────────────────────────────────────────
# 演示：从任意 CSV 加载（示例用法）
# ─────────────────────────────────────────────────────────────────────

def demo_from_csv(csv_path: str):
    """
    演示从任意 CSV 加载数据并预测。

    CSV 必须是宽表格式，每行为一条时序数据点。
    此函数使用自动推断 Schema（所有数值列视为目标变量）。
    更复杂的 Schema 请通过 GUI 或手动构建 SimDataSchema。
    """
    print(f"\n[demo] 从 CSV 加载: {csv_path}")
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    print(f"[demo] 数据形状: {df.shape}")
    print(f"[demo] 列名: {list(df.columns)}")

    # 自动推断 Schema（所有 float 列 → 目标变量）
    schema = SimDataAdapter.auto_detect_schema(df)
    print(f"\n[demo] 自动推断 Schema:\n{schema.summary()}")

    dataset = SimDataAdapter.from_dataframe(df, schema)
    print(f"\n[demo] 数据集概要: {dataset.summary()}")

    ctx_len = min(256, dataset.n_timesteps - 128)
    ctx_len = max(128, ctx_len - ctx_len % 32)   # 对齐 32

    predictor = SimForecastPredictor(
        context_len = ctx_len,
        horizon     = 128,
        verbose     = True,
    )

    t0 = time.time()
    results = predictor.forecast_dataset(dataset, use_covariates=False)
    print(f"\n[demo] 预测完成  耗时 {time.time()-t0:.1f}s")
    print_results(results)

    out = csv_path.replace(".csv", "_forecast.csv")
    save_results_csv(results, out)


# ─────────────────────────────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="sim_forecast 命令行演示")
    parser.add_argument("--cov",  action="store_true",
                        help="启用协变量增强预测")
    parser.add_argument("--csv",  type=str, default=None,
                        help="从指定 CSV 文件加载数据（自动推断 Schema）")
    parser.add_argument("--ctx",  type=int, default=256,
                        help="上下文步长（默认 256，需是 32 的倍数）")
    parser.add_argument("--horizon", type=int, default=128,
                        help="预测步长（默认 128，需是 128 的倍数）")
    parser.add_argument("--entities", type=int, default=6,
                        help="示例数据实体数量（默认 6）")
    parser.add_argument("--steps", type=int, default=512,
                        help="示例数据时间步数（默认 512）")
    args = parser.parse_args()

    if args.csv:
        demo_from_csv(args.csv)
        return

    # ── 内置示例 ──────────────────────────────────────────────────────
    print("=" * 72)
    print("  sim_forecast — 通用仿真时序预测演示")
    print("  场景: 多自由度弹簧-质量-阻尼系统")
    print("=" * 72)

    # 1. 生成数据
    print(f"\n[1/4] 生成仿真数据  ({args.entities} 实体 × {args.steps} 步)...")
    t0 = time.time()
    dataset = generate_spring_mass_dataset(
        n_entities=args.entities, T=args.steps
    )
    print(f"      完成 ({time.time()-t0:.2f}s)")
    print(f"      {dataset.summary()}")
    print(f"\n      Schema:\n")
    for line in dataset.schema.summary().splitlines():
        print(f"        {line}")

    # 2. 初始化预测器
    ctx_len = min(args.ctx, args.steps - args.horizon)
    ctx_len = max(128, ctx_len - ctx_len % 32)
    print(f"\n[2/4] 初始化 SimForecastPredictor "
          f"(ctx={ctx_len}, horizon={args.horizon})...")
    predictor = SimForecastPredictor(
        context_len = ctx_len,
        horizon     = args.horizon,
        verbose     = True,
    )

    # 3. 准备 ground truth
    gt = {
        var: data[:, ctx_len:ctx_len + args.horizon]
        for var, data in dataset.targets.items()
    }

    # 4a. 基础预测
    print(f"\n[3/4] 基础预测（无协变量）...")
    t0 = time.time()
    basic_results = predictor.forecast_dataset(dataset, use_covariates=False)
    print(f"      完成 ({time.time()-t0:.1f}s)")
    print_results(basic_results, gt)

    # 4b. 协变量增强预测（可选）
    cov_results = None
    if args.cov:
        print(f"\n[4/4] 协变量增强预测（xreg + timesfm）...")
        t0 = time.time()
        try:
            cov_results = predictor.forecast_dataset(dataset, use_covariates=True)
            print(f"      完成 ({time.time()-t0:.1f}s)")
            print("\n  ── 协变量增强结果 ──")
            print_results(cov_results, gt)
        except Exception as e:
            print(f"      协变量预测失败 (跳过): {e}")
    else:
        print("\n[4/4] 提示: 使用 --cov 参数可启用协变量增强预测")

    # 5. 保存结果
    print("\n[5] 保存结果...")
    save_results_csv(basic_results, "sim_forecast_results.csv")

    print("\n" + "=" * 72)
    print("  演示完成！启动 GUI 请运行: python ui/app.py")
    print("=" * 72)


if __name__ == "__main__":
    main()
