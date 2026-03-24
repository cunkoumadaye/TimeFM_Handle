#!/usr/bin/env python3
"""
通用仿真预测工作进程
===================
在 Qt 主进程之外独立运行，子进程崩溃不影响 UI。

用法（由 app.py 自动调用，不需手动运行）:
    python _worker.py <input.pkl> <output.pkl>

输入  input.pkl : dict
    params      : 模型参数字典
    targets     : {var: (n_entities, ctx_len)} float32
    entity_ids  : 实体 ID 列表
    covariates  : None 或协变量字典
    xreg_mode   : str
    ridge       : float
    time_unit   : str

输出  output.pkl : dict
    ok           : bool
    results      : {var: SimForecastResult} 或 None
    cov_results  : {var: SimForecastResult} 或 None
    error        : str (仅 ok=False 时)
"""

# ── 必须在所有 import 之前设置线程数 ─────────────────────────────────
import os
os.environ.setdefault("OMP_NUM_THREADS",        "1")
os.environ.setdefault("MKL_NUM_THREADS",        "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS",   "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS",    "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import sys, pickle, traceback, time, threading
from pathlib import Path

# ── 路径设置 ─────────────────────────────────────────────────────────
_PKG_DIR = Path(__file__).resolve().parent.parent       # sim_forecast
sys.path.insert(0, str(_PKG_DIR))
sys.path.insert(0, str(_PKG_DIR / "timesfm" / "src"))

# TimesFM 2.5 以 128 步为输出 patch，horizon=256 需要 2 次自回归 pass。
# 第 2 次 pass 调用栈叠加在第 1 次之上，超出系统默认栈 → STATUS_STACK_BUFFER_OVERRUN。
# 解决：在 64 MB 大栈线程内执行全部重计算。
_STACK_SIZE = 64 * 1024 * 1024   # 64 MB


# ─────────────────────────────────────────────────────────────────────
# 预测逻辑（在大栈线程中运行）
# ─────────────────────────────────────────────────────────────────────

def _run_prediction(task: dict, output_path: str):
    """
    完整预测流程：模型初始化 → 基础预测 → 协变量预测 → 写出结果。
    运行在 64 MB 大栈线程中。
    """

    def write_error(msg: str):
        try:
            with open(output_path, "wb") as f:
                pickle.dump({"ok": False, "error": msg}, f)
        except Exception:
            pass

    p = task["params"]

    # ── 配置 torch ────────────────────────────────────────────────────
    try:
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        print(f"[worker] torch {torch.__version__}  threads=1", flush=True)
    except Exception as e:
        print(f"[worker] torch 配置跳过: {e}", flush=True)

    # ── 初始化预测器 ──────────────────────────────────────────────────
    try:
        from core.predictor import SimForecastPredictor
        print(f"[worker] 初始化 SimForecastPredictor  "
              f"model={p['model_id']}  ctx={p['ctx_len']}  horizon={p['horizon']}",
              flush=True)
        t0 = time.time()
        predictor = SimForecastPredictor(
            model_id                 = p["model_id"],
            context_len              = p["ctx_len"],
            horizon                  = p["horizon"],
            normalize_inputs         = p["normalize"],
            use_continuous_quantile  = p["use_cq"],
            force_flip_invariance    = p["flip"],
            infer_is_positive        = p["nonneg"],
            fix_quantile_crossing    = p["fix_q"],
            verbose                  = True,
        )
        print(f"[worker] 模型加载完成  耗时 {time.time()-t0:.1f}s", flush=True)
    except Exception as e:
        write_error(f"模型初始化失败: {e}\n{traceback.format_exc()}")
        return

    targets     = task["targets"]       # {var: (n_entities, ctx_len)}
    entity_ids  = task["entity_ids"]
    time_unit   = task.get("time_unit", "步")

    # ── 基础预测（无协变量）──────────────────────────────────────────
    try:
        print("[worker] 基础预测中...", flush=True)
        t0 = time.time()
        basic_results = {}
        for var_name, data_2d in targets.items():
            basic_results[var_name] = predictor.forecast_variable(
                variable_name = var_name,
                data_2d       = data_2d,
                entity_ids    = entity_ids,
                covariates    = None,
                time_unit     = time_unit,
            )
        print(f"[worker] 基础预测完成  耗时 {time.time()-t0:.1f}s", flush=True)
    except Exception as e:
        write_error(f"基础预测失败: {e}\n{traceback.format_exc()}")
        return

    # ── 协变量增强预测 ─────────────────────────────────────────────────
    cov_results = None
    if p.get("use_cov") and task.get("covariates"):
        try:
            print(f"[worker] 协变量预测中  mode={p['xreg_mode']}...", flush=True)
            t0 = time.time()
            cov_results = {}
            for var_name, data_2d in targets.items():
                cov_results[var_name] = predictor.forecast_variable(
                    variable_name = var_name,
                    data_2d       = data_2d,
                    entity_ids    = entity_ids,
                    covariates    = task["covariates"],
                    xreg_mode     = p["xreg_mode"],
                    ridge         = p["ridge"],
                    time_unit     = time_unit,
                )
            print(f"[worker] 协变量预测完成  耗时 {time.time()-t0:.1f}s", flush=True)
        except Exception as e:
            print(f"[worker] 协变量预测失败 (跳过): {e}", flush=True)
            cov_results = None

    # ── 写出结果 ───────────────────────────────────────────────────────
    try:
        with open(output_path, "wb") as f:
            pickle.dump({
                "ok":           True,
                "basic_results": basic_results,
                "cov_results":   cov_results,
            }, f)
        print("[worker] 结果已写出，退出。", flush=True)
    except Exception as e:
        write_error(f"写出结果失败: {e}\n{traceback.format_exc()}")


# ─────────────────────────────────────────────────────────────────────
# 主入口
# ─────────────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) < 3:
        print("[worker] 用法: python _worker.py <input.pkl> <output.pkl>",
              file=sys.stderr, flush=True)
        sys.exit(2)

    input_path  = sys.argv[1]
    output_path = sys.argv[2]

    # ── 读取输入 ──────────────────────────────────────────────────────
    try:
        with open(input_path, "rb") as f:
            task = pickle.load(f)
    except Exception as e:
        try:
            with open(output_path, "wb") as f:
                pickle.dump({"ok": False,
                             "error": f"读取输入失败: {e}\n{traceback.format_exc()}"}, f)
        except Exception:
            pass
        sys.exit(1)

    horizon = task["params"].get("horizon", 128)
    print(f"[worker] 启动 64 MB 大栈预测线程  horizon={horizon}", flush=True)

    # ── 在大栈线程中执行，防止 256+ 步时第 2 个 patch 栈溢出 ──────────
    old_stack = 0
    try:
        old_stack = threading.stack_size()
        threading.stack_size(_STACK_SIZE)
    except Exception as e:
        print(f"[worker] 栈大小设置跳过: {e}", flush=True)

    t = threading.Thread(
        target=_run_prediction,
        args=(task, output_path),
        daemon=True,
    )

    try:
        threading.stack_size(old_stack)
    except Exception:
        pass

    t.start()
    t.join()   # 等待完成后再退出，保证 output.pkl 已写出
    sys.exit(0)


if __name__ == "__main__":
    main()
