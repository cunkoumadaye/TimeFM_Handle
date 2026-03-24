"""
sim_forecast — 通用仿真时序预测模块
=====================================
基于 TimesFM 2.5，可接入任意仿真工程场景的数据。

核心特性:
  - 零硬编码: 不预设传感器名、实体数量、变量类型
  - 万能数据接入: CSV / Excel / pandas DataFrame / numpy dict
  - Schema 驱动: 用户通过 UI 对话框指定各列角色
  - 动态可视化: 图表随变量/实体数量自动生成
  - 子进程隔离: 64 MB 大栈线程防止栈溢出崩溃

快速使用 (命令行):
  python demo.py                     # 加载内置弹簧-质量仿真示例
  python ui/app.py                   # 启动完整 GUI

快速使用 (代码):
  from sim_forecast.core.adapter import SimDataAdapter
  from sim_forecast.core.schema import SimDataSchema
  from sim_forecast.core.predictor import SimForecastPredictor

  schema = SimDataSchema(target_cols=["temp", "pressure"],
                         entity_col="sensor_id",
                         dynamic_num_cols=["flow_rate"])
  dataset = SimDataAdapter.from_csv("my_data.csv", schema)
  predictor = SimForecastPredictor(context_len=256, horizon=128)
  results = predictor.forecast_dataset(dataset)
"""

from core.schema    import SimDataSchema, SimDataset
from core.adapter   import SimDataAdapter
from core.predictor import SimForecastPredictor
from core.result    import SimForecastResult

__all__ = [
    "SimDataSchema",
    "SimDataset",
    "SimDataAdapter",
    "SimForecastPredictor",
    "SimForecastResult",
]
