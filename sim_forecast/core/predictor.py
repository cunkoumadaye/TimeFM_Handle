"""
SimForecastPredictor — 基于 TimesFM 2.5 的通用仿真预测引擎

特性:
  - 输入/输出使用 SimDataset / SimForecastResult（无硬编码字段）
  - 支持任意数量的目标变量和实体
  - 批量预测接口 forecast_dataset() 一键预测所有目标变量
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from .schema import SimDataset
from .result import SimForecastResult


class SimForecastPredictor:
    """
    通用仿真预测器（基于 TimesFM 2.5）。

    使用方法
    --------
    >>> predictor = SimForecastPredictor(context_len=256, horizon=128)
    >>> results = predictor.forecast_dataset(dataset)   # {var: SimForecastResult}
    >>> result  = predictor.forecast_variable("temp", data_2d, entity_ids)

    参数说明
    --------
    context_len : 历史上下文步数，必须是 32 的整数倍，最大 16384
    horizon     : 预测步数，必须是 128 的整数倍，最大 1024
    """

    QUANTILE_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    def __init__(
        self,
        model_id:                str   = "google/timesfm-2.5-200m-pytorch",
        context_len:             int   = 384,
        horizon:                 int   = 128,
        normalize_inputs:        bool  = True,
        use_continuous_quantile: bool  = True,
        force_flip_invariance:   bool  = True,
        infer_is_positive:       bool  = True,
        fix_quantile_crossing:   bool  = True,
        per_core_batch_size:     int   = 1,
        anomaly_zscore_threshold: float = 2.0,
        verbose:                 bool  = True,
    ):
        if context_len % 32 != 0:
            raise ValueError(f"context_len={context_len} 必须是 32 的整数倍")
        if horizon % 128 != 0:
            raise ValueError(f"horizon={horizon} 必须是 128 的整数倍")
        if context_len > 16384:
            raise ValueError(f"context_len={context_len} 超过最大值 16384")
        if horizon > 1024:
            raise ValueError(f"horizon={horizon} 超过最大值 1024")

        self.model_id                = model_id
        self.context_len             = context_len
        self.horizon                 = horizon
        self.normalize_inputs        = normalize_inputs
        self.use_continuous_quantile = use_continuous_quantile
        self.force_flip_invariance   = force_flip_invariance
        self.infer_is_positive       = infer_is_positive
        self.fix_quantile_crossing   = fix_quantile_crossing
        self.per_core_batch_size     = per_core_batch_size
        self.anomaly_zscore_threshold = anomaly_zscore_threshold
        self.verbose                 = verbose

        self._model         = None
        self._compiled_mode = None   # "basic" | "covariate"

    # ── 模型加载 & 编译 ────────────────────────────────────────────

    def _load_model(self):
        if self._model is not None:
            return
        import timesfm
        if self.verbose:
            print(f"[SimPredictor] 加载模型: {self.model_id}", flush=True)
        self._model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(self.model_id)
        if self.verbose:
            print("[SimPredictor] 模型加载完成 ✓", flush=True)

    def _compile_basic(self):
        if self._compiled_mode == "basic":
            return
        import timesfm
        if self.verbose:
            print("[SimPredictor] 编译基础预测模式...", flush=True)
        self._model.compile(timesfm.ForecastConfig(
            max_context             = self.context_len,
            max_horizon             = self.horizon,
            normalize_inputs        = self.normalize_inputs,
            use_continuous_quantile_head = self.use_continuous_quantile,
            force_flip_invariance   = self.force_flip_invariance,
            infer_is_positive       = self.infer_is_positive,
            fix_quantile_crossing   = self.fix_quantile_crossing,
            per_core_batch_size     = self.per_core_batch_size,
            return_backcast         = False,
        ))
        self._compiled_mode = "basic"
        if self.verbose:
            print("[SimPredictor] 基础预测模式就绪 ✓", flush=True)

    def _compile_covariate(self):
        if self._compiled_mode == "covariate":
            return
        import timesfm
        if self.verbose:
            print("[SimPredictor] 编译协变量预测模式...", flush=True)
        self._model.compile(timesfm.ForecastConfig(
            max_context             = self.context_len,
            max_horizon             = self.horizon,
            normalize_inputs        = self.normalize_inputs,
            use_continuous_quantile_head = self.use_continuous_quantile,
            force_flip_invariance   = self.force_flip_invariance,
            infer_is_positive       = False,   # 残差可为负
            fix_quantile_crossing   = self.fix_quantile_crossing,
            per_core_batch_size     = self.per_core_batch_size,
            return_backcast         = True,    # XReg 必须
        ))
        self._compiled_mode = "covariate"
        if self.verbose:
            print("[SimPredictor] 协变量预测模式就绪 ✓", flush=True)

    # ── 内部辅助 ───────────────────────────────────────────────────

    def _extract_context(self, data_2d: np.ndarray) -> List[np.ndarray]:
        """(n_entities, T) → List[array(min(T,context_len),)]"""
        return [
            data_2d[i, -self.context_len:].astype(np.float32)
            for i in range(data_2d.shape[0])
        ]

    def _detect_anomalies(
        self,
        point_fc: np.ndarray,
        quantile_fc: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        基于预测不确定性的跨实体异常检测。
        策略: 若某实体的相对预测区间宽度的 z-score > threshold，标记为异常。
        """
        lower = quantile_fc[:, :, 1]   # q10
        upper = quantile_fc[:, :, 9]   # q90
        width = upper - lower

        denom       = np.abs(point_fc).mean(axis=1, keepdims=True) + 1e-6
        rel_uncert  = width.mean(axis=1) / denom.squeeze()   # (n_entities,)

        mu, std = rel_uncert.mean(), rel_uncert.std() + 1e-8
        scores  = (rel_uncert - mu) / std
        flags   = scores > self.anomaly_zscore_threshold
        return flags.astype(bool), scores.astype(np.float32)

    @staticmethod
    def _prepare_dynamic_cov(
        arr: np.ndarray,     # (n_entities, full_T)
        context_len: int,
        horizon: int,
        as_int: bool = False,
    ) -> List:
        """
        将 (n_entities, full_T) 的动态协变量切片/补齐至 (context_len+horizon,)。
        若 full_T < needed，首端零填充。
        """
        needed = context_len + horizon
        result = []
        for i in range(arr.shape[0]):
            v = arr[i]
            if len(v) >= needed:
                seg = v[-needed:]
            else:
                pad_val = v[0] if len(v) > 0 else 0
                pad = np.full(needed - len(v), pad_val, dtype=v.dtype)
                seg = np.concatenate([pad, v])
            result.append(seg.tolist() if as_int else seg.astype(np.float32))
        return result

    # ── 公共预测 API ───────────────────────────────────────────────

    def forecast_variable(
        self,
        variable_name: str,
        data_2d: np.ndarray,
        entity_ids: List[Any],
        covariates: Optional[Dict] = None,
        xreg_mode: str = "xreg + timesfm",
        ridge: float = 0.01,
        time_unit: str = "步",
    ) -> SimForecastResult:
        """
        预测单个变量的未来 horizon 步。

        Parameters
        ----------
        variable_name : 变量名（仅用于结果标注）
        data_2d       : (n_entities, n_timesteps)，取最后 context_len 步
        entity_ids    : 实体 ID 列表
        covariates    : 协变量字典，格式:
                        {
                          "dynamic_numerical":   {name: (n_entities, T)},
                          "dynamic_categorical": {name: (n_entities, T)},
                          "static_numerical":    {name: (n_entities,)},
                          "static_categorical":  {name: (n_entities,)},
                        }
        xreg_mode     : "xreg + timesfm" 或 "timesfm + xreg"
        ridge         : XReg 岭正则化系数
        time_unit     : 时间单位（来自 Schema）
        """
        self._load_model()
        contexts = self._extract_context(data_2d)

        if covariates and any(
            bool(v) for v in covariates.values() if isinstance(v, dict)
        ):
            self._compile_covariate()

            dyn_num = {
                k: self._prepare_dynamic_cov(v, self.context_len, self.horizon, as_int=False)
                for k, v in (covariates.get("dynamic_numerical") or {}).items()
            } or None

            dyn_cat = {
                k: self._prepare_dynamic_cov(v, self.context_len, self.horizon, as_int=True)
                for k, v in (covariates.get("dynamic_categorical") or {}).items()
            } or None

            stat_num = {
                k: v.tolist()
                for k, v in (covariates.get("static_numerical") or {}).items()
            } or None

            stat_cat = {
                k: [int(x) for x in v]
                for k, v in (covariates.get("static_categorical") or {}).items()
            } or None

            if self.verbose:
                print(f"[SimPredictor] 协变量预测: {variable_name}  mode={xreg_mode}",
                      flush=True)

            pt_out, q_out = self._model.forecast_with_covariates(
                inputs                         = contexts,
                dynamic_numerical_covariates   = dyn_num,
                dynamic_categorical_covariates = dyn_cat,
                static_numerical_covariates    = stat_num,
                static_categorical_covariates  = stat_cat,
                xreg_mode                      = xreg_mode,
                normalize_xreg_target_per_input= True,
                ridge                          = ridge,
                max_rows_per_col               = 0,
                force_on_cpu                   = False,
            )
            point_fc    = np.stack([np.asarray(p) for p in pt_out],  axis=0)
            quantile_fc = np.stack([np.asarray(q) for q in q_out],  axis=0)
            mode = xreg_mode

        else:
            self._compile_basic()
            if self.verbose:
                print(f"[SimPredictor] 基础预测: {variable_name}", flush=True)
            point_fc, quantile_fc = self._model.forecast(
                horizon=self.horizon,
                inputs=contexts,
            )
            mode = "basic"

        anomaly_flags, anomaly_scores = self._detect_anomalies(point_fc, quantile_fc)

        return SimForecastResult(
            variable_name     = variable_name,
            entity_ids        = entity_ids,
            context_data      = data_2d[:, -self.context_len:],
            point_forecast    = point_fc,
            quantile_forecast = quantile_fc,
            horizon           = self.horizon,
            context_len       = self.context_len,
            mode              = mode,
            anomaly_flags     = anomaly_flags,
            anomaly_scores    = anomaly_scores,
            time_unit         = time_unit,
        )

    def forecast_dataset(
        self,
        dataset: SimDataset,
        use_covariates: bool = True,
        xreg_mode: str = "xreg + timesfm",
        ridge: float = 0.01,
    ) -> Dict[str, SimForecastResult]:
        """
        批量预测 SimDataset 中所有目标变量。

        Parameters
        ----------
        dataset        : 已加载的通用仿真数据集
        use_covariates : 是否使用协变量（True 且数据集含协变量时启用）
        xreg_mode      : 协变量集成模式
        ridge          : XReg 岭正则化系数

        Returns
        -------
        {variable_name: SimForecastResult}
        """
        covariates = dataset.covariate_dict() if use_covariates else None

        results: Dict[str, SimForecastResult] = {}
        for var_name, data_2d in dataset.targets.items():
            results[var_name] = self.forecast_variable(
                variable_name = var_name,
                data_2d       = data_2d,
                entity_ids    = dataset.entity_ids,
                covariates    = covariates,
                xreg_mode     = xreg_mode,
                ridge         = ridge,
                time_unit     = dataset.schema.time_unit,
            )
        return results

    def get_config(self) -> Dict:
        """返回当前预测器配置摘要。"""
        return {
            "model_id":              self.model_id,
            "context_len":           self.context_len,
            "horizon":               self.horizon,
            "normalize_inputs":      self.normalize_inputs,
            "use_continuous_quantile": self.use_continuous_quantile,
            "force_flip_invariance": self.force_flip_invariance,
            "infer_is_positive":     self.infer_is_positive,
            "fix_quantile_crossing": self.fix_quantile_crossing,
        }
