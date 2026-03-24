"""
SimForecastResult — 通用预测结果容器

形状约定:
  point_forecast    : (n_entities, horizon)
  quantile_forecast : (n_entities, horizon, 10)
                      index 0 = 模型均值，index 1..9 = q10..q90
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any, List, Optional
import numpy as np


@dataclass
class SimForecastResult:
    """
    通用仿真预测结果容器。

    Attributes
    ----------
    variable_name     : 预测变量名
    entity_ids        : 实体 ID 列表
    context_data      : 历史上下文 (n_entities, context_len)
    point_forecast    : 点预测     (n_entities, horizon)
    quantile_forecast : 分位数     (n_entities, horizon, 10)
    horizon           : 预测步长
    context_len       : 历史上下文步长
    mode              : 预测模式 "basic" / "xreg + timesfm" / "timesfm + xreg"
    anomaly_flags     : (n_entities,) bool
    anomaly_scores    : (n_entities,) float，z-score
    time_unit         : x 轴时间单位（来自 Schema）
    """

    variable_name:     str
    entity_ids:        List[Any]
    context_data:      np.ndarray     # (n_entities, context_len)
    point_forecast:    np.ndarray     # (n_entities, horizon)
    quantile_forecast: np.ndarray     # (n_entities, horizon, 10)
    horizon:           int
    context_len:       int
    mode:              str            = "basic"
    anomaly_flags:     Optional[np.ndarray] = None   # (n_entities,) bool
    anomaly_scores:    Optional[np.ndarray] = None   # (n_entities,) float
    time_unit:         str            = "步"

    QUANTILE_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    # ── 便捷属性 ────────────────────────────────────────────────────

    @property
    def n_entities(self) -> int:
        return len(self.entity_ids)

    @property
    def mean_forecast(self) -> np.ndarray:
        """模型均值 (index 0)。"""
        return self.quantile_forecast[:, :, 0]

    @property
    def median_forecast(self) -> np.ndarray:
        """中位数 q50 (index 5)。"""
        return self.quantile_forecast[:, :, 5]

    @property
    def lower_80(self) -> np.ndarray:
        """80% 区间下界 q10 (index 1)。"""
        return self.quantile_forecast[:, :, 1]

    @property
    def upper_80(self) -> np.ndarray:
        """80% 区间上界 q90 (index 9)。"""
        return self.quantile_forecast[:, :, 9]

    @property
    def lower_60(self) -> np.ndarray:
        return self.quantile_forecast[:, :, 2]

    @property
    def upper_60(self) -> np.ndarray:
        return self.quantile_forecast[:, :, 8]

    # ── 评估指标 ────────────────────────────────────────────────────

    def mae(self, gt: np.ndarray) -> np.ndarray:
        """
        MAE (n_entities,)。
        gt: (n_entities, ≤horizon)，自动截断至 min(horizon, gt.shape[1])
        """
        n = min(self.horizon, gt.shape[1])
        return np.mean(np.abs(self.point_forecast[:, :n] - gt[:, :n]), axis=1)

    def rmse(self, gt: np.ndarray) -> np.ndarray:
        """RMSE (n_entities,)。"""
        n = min(self.horizon, gt.shape[1])
        return np.sqrt(np.mean((self.point_forecast[:, :n] - gt[:, :n]) ** 2, axis=1))

    def coverage(self, gt: np.ndarray, q_lo: int = 1, q_hi: int = 9) -> np.ndarray:
        """
        分位数区间覆盖率 (n_entities,)。
        q_lo/q_hi: 1..9 对应 q10..q90。
        """
        n  = min(self.horizon, gt.shape[1])
        lo = self.quantile_forecast[:, :n, q_lo]
        hi = self.quantile_forecast[:, :n, q_hi]
        return np.mean((gt[:, :n] >= lo) & (gt[:, :n] <= hi), axis=1)

    def interval_width(self, q_lo: int = 1, q_hi: int = 9) -> np.ndarray:
        """平均区间宽度 (n_entities,)。"""
        lo = self.quantile_forecast[:, :, q_lo]
        hi = self.quantile_forecast[:, :, q_hi]
        return np.mean(hi - lo, axis=1)
