"""
SimDataAdapter — 万能数据接入层

支持的输入格式:
  ① CSV / Excel 文件（宽表 + 可选实体列）
  ② pandas DataFrame（同上）
  ③ numpy 字典 {col: ndarray (n_entities, T) 或 (T,)}
  ④ 单一 numpy 数组 (T,) 或 (n_entities, T)（自动命名为 var_0, var_1, ...）

典型 CSV 格式（宽表 + 实体列）:
    entity_id, time, temp, pressure, flow, op_mode, rated_power
    M0, 0, 85.1, 12.3, 100.5, 1, 500
    M0, 1, 85.3, 12.4, 100.8, 1, 500
    ...
    M1, 0, 91.2, 13.1, 105.0, 2, 800
    ...

或无实体列（单实体）:
    time, temp, pressure, flow
    0, 85.1, 12.3, 100.5
    1, 85.3, 12.4, 100.8
"""

from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import numpy as np
import pandas as pd

from .schema import SimDataSchema, SimDataset


class SimDataAdapter:
    """
    静态工厂类：将各种外部格式转换为 SimDataset 内部格式。

    所有方法均为 @classmethod 或 @staticmethod，无需实例化。
    """

    # ── 主入口：CSV / Excel ────────────────────────────────────────

    @classmethod
    def from_csv(
        cls,
        path: Union[str, Path],
        schema: SimDataSchema,
        sep: str = ",",
        encoding: str = "utf-8-sig",
    ) -> SimDataset:
        """
        从 CSV 文件加载数据。

        CSV 宽表格式（每行 = 一个实体的一个时间步）：
            entity_col?, time_col?, target_col1, ..., cov_col1, ...

        Parameters
        ----------
        path     : CSV 文件路径
        schema   : 用户定义的列角色 Schema
        sep      : 分隔符（默认逗号）
        encoding : 文件编码（默认 utf-8-sig，兼容 Excel 带 BOM 的 CSV）
        """
        df = pd.read_csv(path, sep=sep, encoding=encoding)
        return cls.from_dataframe(df, schema)

    @classmethod
    def from_excel(
        cls,
        path: Union[str, Path],
        schema: SimDataSchema,
        sheet_name: Union[str, int] = 0,
    ) -> SimDataset:
        """从 Excel 文件加载数据（.xlsx / .xls）。"""
        df = pd.read_excel(path, sheet_name=sheet_name)
        return cls.from_dataframe(df, schema)

    # ── 主入口：DataFrame ────────────────────────────────────────────

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        schema: SimDataSchema,
    ) -> SimDataset:
        """
        从 pandas DataFrame 加载数据（宽表格式）。

        支持有 entity_col（多实体）和无 entity_col（单实体）两种情况。
        若有实体列，则按实体分组后各取前 min(group_len) 行（保证等长）。
        """
        # ── 按实体分组 ──────────────────────────────────────────────
        if schema.entity_col and schema.entity_col in df.columns:
            entity_ids = sorted(df[schema.entity_col].unique().tolist(),
                                key=str)
            groups: Dict[Any, pd.DataFrame] = {
                eid: df[df[schema.entity_col] == eid].reset_index(drop=True)
                for eid in entity_ids
            }
            T = min(len(g) for g in groups.values())
        else:
            entity_ids = [0]
            groups = {0: df.reset_index(drop=True)}
            T = len(df)

        n = len(entity_ids)

        # ── 内部辅助函数 ─────────────────────────────────────────────

        def _stack_float(col: str) -> np.ndarray:
            """(n_entities, T) float32"""
            return np.stack([
                groups[eid][col].values[:T].astype(np.float32)
                for eid in entity_ids
            ])

        def _stack_int(col: str) -> np.ndarray:
            """(n_entities, T) int32"""
            return np.stack([
                groups[eid][col].values[:T].astype(np.int32)
                for eid in entity_ids
            ])

        def _static_float(col: str) -> np.ndarray:
            """(n_entities,) float32 — 取每实体第 1 行"""
            return np.array(
                [float(groups[eid][col].values[0]) for eid in entity_ids],
                dtype=np.float32,
            )

        def _static_int(col: str) -> np.ndarray:
            """(n_entities,) int32"""
            return np.array(
                [int(groups[eid][col].values[0]) for eid in entity_ids],
                dtype=np.int32,
            )

        # ── 构建 SimDataset ───────────────────────────────────────────
        return SimDataset(
            schema      = schema,
            entity_ids  = entity_ids,
            n_timesteps = T,
            targets             = {c: _stack_float(c) for c in schema.target_cols},
            dynamic_numerical   = {c: _stack_float(c) for c in schema.dynamic_num_cols},
            dynamic_categorical = {c: _stack_int(c)   for c in schema.dynamic_cat_cols},
            static_numerical    = {c: _static_float(c) for c in schema.static_num_cols},
            static_categorical  = {c: _static_int(c)   for c in schema.static_cat_cols},
        )

    # ── 主入口：numpy dict ────────────────────────────────────────────

    @classmethod
    def from_numpy_dict(
        cls,
        targets: Dict[str, np.ndarray],
        schema: SimDataSchema,
        entity_ids: Optional[List[Any]] = None,
        dynamic_numerical:   Optional[Dict[str, np.ndarray]] = None,
        dynamic_categorical: Optional[Dict[str, np.ndarray]] = None,
        static_numerical:    Optional[Dict[str, np.ndarray]] = None,
        static_categorical:  Optional[Dict[str, np.ndarray]] = None,
    ) -> SimDataset:
        """
        直接从 numpy 数组字典构建 SimDataset。

        targets 中每个数组形状为 (n_entities, T) 或 (T,)（自动广播为单实体）。
        协变量数组同理。
        """

        def _to_2d_float(arr: np.ndarray) -> np.ndarray:
            a = np.asarray(arr)
            return (a.reshape(1, -1) if a.ndim == 1 else a).astype(np.float32)

        def _to_2d_int(arr: np.ndarray) -> np.ndarray:
            a = np.asarray(arr)
            return (a.reshape(1, -1) if a.ndim == 1 else a).astype(np.int32)

        def _to_1d_float(arr: np.ndarray) -> np.ndarray:
            return np.asarray(arr, dtype=np.float32).ravel()

        def _to_1d_int(arr: np.ndarray) -> np.ndarray:
            return np.asarray(arr, dtype=np.int32).ravel()

        tgt_2d     = {k: _to_2d_float(v) for k, v in targets.items()}
        n_entities = next(iter(tgt_2d.values())).shape[0]
        T          = next(iter(tgt_2d.values())).shape[1]

        if entity_ids is None:
            entity_ids = list(range(n_entities))

        return SimDataset(
            schema      = schema,
            entity_ids  = entity_ids,
            n_timesteps = T,
            targets             = tgt_2d,
            dynamic_numerical   = {k: _to_2d_float(v) for k, v in (dynamic_numerical   or {}).items()},
            dynamic_categorical = {k: _to_2d_int(v)   for k, v in (dynamic_categorical or {}).items()},
            static_numerical    = {k: _to_1d_float(v) for k, v in (static_numerical    or {}).items()},
            static_categorical  = {k: _to_1d_int(v)   for k, v in (static_categorical  or {}).items()},
        )

    @classmethod
    def from_numpy_array(
        cls,
        arr: np.ndarray,
        schema: Optional[SimDataSchema] = None,
        entity_ids: Optional[List[Any]] = None,
    ) -> SimDataset:
        """
        从单个 numpy 数组构建 SimDataset。

        arr 形状: (T,) → 单实体单变量 var_0
                 (n_entities, T) → 多实体单变量 var_0
                 (T, n_vars) → 单实体多变量 var_0..var_{n-1}
        """
        a = np.asarray(arr, dtype=np.float32)

        if a.ndim == 1:
            # (T,) → 单实体
            targets = {"var_0": a.reshape(1, -1)}
        elif a.ndim == 2:
            r, c = a.shape
            if r < c:
                # (n_entities, T) — 实体少于时间步
                targets = {"var_0": a}
            else:
                # (T, n_vars) — 时间步多于变量
                targets = {f"var_{i}": a[:, i].reshape(1, -1) for i in range(c)}
        else:
            raise ValueError(f"不支持 {a.ndim} 维数组，请使用 1D 或 2D。")

        if schema is None:
            schema = SimDataSchema(target_cols=list(targets.keys()))

        n_entities = next(iter(targets.values())).shape[0]
        T          = next(iter(targets.values())).shape[1]
        if entity_ids is None:
            entity_ids = list(range(n_entities))

        return SimDataset(
            schema      = schema,
            entity_ids  = entity_ids,
            n_timesteps = T,
            targets             = targets,
            dynamic_numerical   = {},
            dynamic_categorical = {},
            static_numerical    = {},
            static_categorical  = {},
        )

    # ── Schema 自动推断 ───────────────────────────────────────────────

    @staticmethod
    def auto_detect_schema(df: pd.DataFrame) -> SimDataSchema:
        """
        从 DataFrame 自动推断 Schema（简单策略）：
          - 所有 float 列 → 目标变量
          - 其余列忽略
        """
        float_cols = df.select_dtypes(include=[np.floating, float]).columns.tolist()
        return SimDataSchema(target_cols=float_cols or list(df.columns[:1]))

    @staticmethod
    def infer_column_types(df: pd.DataFrame) -> Dict[str, str]:
        """
        推断每列的语义类型，供 SchemaEditorDialog 自动建议角色。

        返回: {col_name: "float" | "integer" | "text" | "datetime"}
        """
        result: Dict[str, str] = {}
        for col in df.columns:
            dtype = df[col].dtype
            if pd.api.types.is_datetime64_any_dtype(dtype):
                result[col] = "datetime"
            elif pd.api.types.is_bool_dtype(dtype):
                result[col] = "integer"
            elif pd.api.types.is_integer_dtype(dtype):
                result[col] = "integer"
            elif pd.api.types.is_float_dtype(dtype):
                result[col] = "float"
            else:
                # 尝试转换为数字
                try:
                    pd.to_numeric(df[col])
                    result[col] = "float"
                except (ValueError, TypeError):
                    result[col] = "text"
        return result
