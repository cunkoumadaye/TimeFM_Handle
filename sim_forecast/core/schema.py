"""
SimDataSchema / SimDataset — 通用仿真数据模型

SimDataSchema: 描述 "哪些列扮演什么角色"（用户配置，零硬编码）
SimDataset:    内部统一格式，所有时序均为 (n_entities, n_timesteps) numpy 数组
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import numpy as np


# ─────────────────────────────────────────────────────────────────────
# Schema（用户配置）
# ─────────────────────────────────────────────────────────────────────

@dataclass
class SimDataSchema:
    """
    描述仿真数据结构的通用 Schema。

    Parameters
    ----------
    target_cols : 要预测的变量列名（必填，至少 1 个）
    entity_col  : 实体/场景分组列名（可选）
                  None → 整个数据视为单一实体
    time_col    : 时间戳/时间索引列名（可选，仅用于 x 轴标注）
    dynamic_num_cols  : 动态数值协变量列名（float，随时间变化）
    dynamic_cat_cols  : 动态类别协变量列名（int 编码，随时间变化）
    static_num_cols   : 静态数值协变量列名（float，实体级别固定值）
    static_cat_cols   : 静态类别协变量列名（int 编码，实体级别固定值）
    time_unit   : x 轴时间单位标注（如 "步"、"ms"、"s"、"小时"）
    """

    target_cols:          List[str]

    entity_col:           Optional[str]   = None
    time_col:             Optional[str]   = None

    dynamic_num_cols:     List[str]       = field(default_factory=list)
    dynamic_cat_cols:     List[str]       = field(default_factory=list)
    static_num_cols:      List[str]       = field(default_factory=list)
    static_cat_cols:      List[str]       = field(default_factory=list)

    time_unit:            str             = "步"

    # ── 便捷属性 ────────────────────────────────────────────────────

    @property
    def n_targets(self) -> int:
        return len(self.target_cols)

    @property
    def has_covariates(self) -> bool:
        return bool(
            self.dynamic_num_cols or self.dynamic_cat_cols
            or self.static_num_cols or self.static_cat_cols
        )

    @property
    def all_dynamic_cols(self) -> List[str]:
        return self.dynamic_num_cols + self.dynamic_cat_cols

    def summary(self) -> str:
        lines = [
            f"目标变量:      {self.target_cols}",
            f"实体列:        {self.entity_col or '(无，单实体)'}",
            f"时间列:        {self.time_col   or '(无，整数索引)'}",
            f"动态数值协变量: {self.dynamic_num_cols or '[]'}",
            f"动态类别协变量: {self.dynamic_cat_cols or '[]'}",
            f"静态数值协变量: {self.static_num_cols  or '[]'}",
            f"静态类别协变量: {self.static_cat_cols  or '[]'}",
            f"时间单位:      {self.time_unit}",
        ]
        return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────
# Dataset（内部统一格式）
# ─────────────────────────────────────────────────────────────────────

@dataclass
class SimDataset:
    """
    通用仿真数据集容器（内部格式，所有数组已转换为 numpy）。

    所有时序数组形状:
        (n_entities, n_timesteps)     — targets / dynamic covariates
        (n_entities,)                 — static covariates
    """

    schema:       SimDataSchema
    entity_ids:   List[Any]                         # 实体 ID 列表，长度 = n_entities
    n_timesteps:  int

    targets:               Dict[str, np.ndarray]   # {col: (n_entities, T)} float32
    dynamic_numerical:     Dict[str, np.ndarray]   # {col: (n_entities, T)} float32
    dynamic_categorical:   Dict[str, np.ndarray]   # {col: (n_entities, T)} int32
    static_numerical:      Dict[str, np.ndarray]   # {col: (n_entities,)}   float32
    static_categorical:    Dict[str, np.ndarray]   # {col: (n_entities,)}   int32

    # ── 便捷属性 ────────────────────────────────────────────────────

    @property
    def n_entities(self) -> int:
        return len(self.entity_ids)

    @property
    def n_targets(self) -> int:
        return len(self.targets)

    @property
    def has_covariates(self) -> bool:
        return bool(
            self.dynamic_numerical or self.dynamic_categorical
            or self.static_numerical or self.static_categorical
        )

    def covariate_dict(self) -> Dict:
        """返回标准协变量字典（传给预测器用）。"""
        cov = {}
        if self.dynamic_numerical:
            cov["dynamic_numerical"] = self.dynamic_numerical
        if self.dynamic_categorical:
            cov["dynamic_categorical"] = self.dynamic_categorical
        if self.static_numerical:
            cov["static_numerical"] = self.static_numerical
        if self.static_categorical:
            cov["static_categorical"] = self.static_categorical
        return cov

    def summary(self) -> str:
        cov_parts = []
        if self.dynamic_numerical:
            cov_parts.append(f"动态数值×{len(self.dynamic_numerical)}")
        if self.dynamic_categorical:
            cov_parts.append(f"动态类别×{len(self.dynamic_categorical)}")
        if self.static_numerical:
            cov_parts.append(f"静态数值×{len(self.static_numerical)}")
        if self.static_categorical:
            cov_parts.append(f"静态类别×{len(self.static_categorical)}")
        cov_str = "、".join(cov_parts) if cov_parts else "无"

        return (
            f"实体数: {self.n_entities}  |  时间步: {self.n_timesteps}  |  "
            f"目标变量: {list(self.targets.keys())}  |  协变量: {cov_str}"
        )
