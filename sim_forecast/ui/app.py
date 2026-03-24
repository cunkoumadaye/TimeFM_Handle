#!/usr/bin/env python3
"""
通用仿真时序预测系统 — 桌面图形界面
=====================================
基于 TimesFM 2.5 + PyQt5 + matplotlib

特性:
  零硬编码  —  不预设传感器名、实体类型、变量数量
  万能接入  —  CSV / Excel / numpy / pandas 均可
  Schema 编辑器  —  通过 UI 对话框指定每列角色
  动态图表  —  图表随变量/实体数量自动生成
  子进程隔离  —  64 MB 大栈线程防止栈溢出

运行: python app.py
"""

from __future__ import annotations

# ── 必须在所有 import 之前设置 ───────────────────────────────────────
import os
os.environ.setdefault("OMP_NUM_THREADS",        "1")
os.environ.setdefault("MKL_NUM_THREADS",        "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS",   "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS",    "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import sys, time, traceback, pickle, tempfile, queue as _queue, threading
from pathlib import Path

# ── 路径 ─────────────────────────────────────────────────────────────
_UI_DIR  = Path(__file__).resolve().parent          # sim_forecast/ui
_PKG_DIR = _UI_DIR.parent                           # sim_forecast
sys.path.insert(0, str(_PKG_DIR))
sys.path.insert(0, str(_PKG_DIR / "timesfm" / "src"))

# ── Matplotlib（必须在 PyQt5 之前设置 backend）───────────────────────
import matplotlib
matplotlib.use("Qt5Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
import numpy as np

# ── PyQt5 ────────────────────────────────────────────────────────────
from PyQt5.QtCore import Qt, QTimer, QProcess
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QSplitter, QTabWidget,
    QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QCheckBox, QRadioButton,
    QComboBox, QLineEdit, QSlider, QGroupBox, QScrollArea, QProgressBar,
    QMessageBox, QFileDialog, QButtonGroup, QFrame, QDialog,
    QDialogButtonBox, QTableWidget, QTableWidgetItem, QHeaderView,
)
from PyQt5.QtGui import QFont

# ── 本地模块 ─────────────────────────────────────────────────────────
from core.schema   import SimDataSchema, SimDataset
from core.adapter  import SimDataAdapter
from core.result   import SimForecastResult
from ui.charts import (
    empty_fig,
    chart_data_preview,
    chart_covariate_preview,
    chart_variable_forecast,
    chart_quantile_fan,
    chart_batch_entity,
    chart_anomaly_heatmap,
)

# ── 样式常量 ─────────────────────────────────────────────────────────
BG      = "#F0F4F8"
PANEL   = "#FFFFFF"
ACCENT  = "#1565C0"
HEADER  = "#0D47A1"
SUCCESS = "#2E7D32"
ERR     = "#C62828"

# 中文字体
for _fn in ["Microsoft YaHei", "SimHei", "SimSun"]:
    try:
        plt.rcParams["font.family"] = _fn
        plt.rcParams["axes.unicode_minus"] = False
        break
    except Exception:
        pass


# ═════════════════════════════════════════════════════════════════════
# Schema 编辑器对话框
# ═════════════════════════════════════════════════════════════════════

class SchemaEditorDialog(QDialog):
    """
    列角色配置对话框。

    展示 DataFrame 的每一列，用户为每列选择角色:
      目标变量 / 动态数值协变量 / 动态类别协变量 /
      静态数值协变量 / 静态类别协变量 / 实体列 / 时间列 / 忽略
    """

    ROLES = [
        "目标变量",
        "动态数值协变量",
        "动态类别协变量",
        "静态数值协变量",
        "静态类别协变量",
        "实体列",
        "时间列",
        "忽略",
    ]

    def __init__(self, df, parent=None):
        super().__init__(parent)
        import pandas as pd
        self._df = df
        self._role_combos = {}   # {col_name: QComboBox}

        self.setWindowTitle("Schema 配置 — 为每列指定预测角色")
        self.resize(780, min(80 + 32 * len(df.columns), 600))
        self.setModal(True)
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(8)

        # ── 说明 ──────────────────────────────────────────────────────
        desc = QLabel(
            "请为每列指定角色。\n"
            "  • 目标变量: 需要预测的时序变量（可多选）\n"
            "  • 动态协变量: 随时间变化、辅助提升预测精度的已知量\n"
            "  • 静态协变量: 每个实体固定不变的属性值\n"
            "  • 实体列: 标识不同仿真场景/机器/节点的分组列\n"
            "  • 时间列: 时间戳（仅用于 x 轴标注，不参与计算）"
        )
        desc.setFont(QFont("Microsoft YaHei", 8))
        desc.setStyleSheet("color: #555;")
        desc.setWordWrap(True)
        layout.addWidget(desc)

        # ── 列角色表格 ────────────────────────────────────────────────
        self._table = QTableWidget(len(self._df.columns), 4)
        self._table.setHorizontalHeaderLabels(["列名", "类型", "角色", "前3行样本"])
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self._table.horizontalHeader().setStretchLastSection(True)
        self._table.setEditTriggers(QTableWidget.NoEditTriggers)
        self._table.setAlternatingRowColors(True)
        self._table.verticalHeader().setVisible(False)

        col_types = SimDataAdapter.infer_column_types(self._df)

        for row, col in enumerate(self._df.columns):
            # 列名
            self._table.setItem(row, 0, QTableWidgetItem(col))
            # 类型
            dtype_str = f"{self._df[col].dtype}  [{col_types.get(col, '?')}]"
            self._table.setItem(row, 1, QTableWidgetItem(dtype_str))
            # 角色 combo
            combo = QComboBox()
            combo.addItems(self.ROLES)
            combo.setCurrentText(self._suggest_role(col, col_types.get(col, "text")))
            self._role_combos[col] = combo
            self._table.setCellWidget(row, 2, combo)
            # 样本值
            sample = str(self._df[col].dropna().iloc[:3].tolist())[:60]
            self._table.setItem(row, 3, QTableWidgetItem(sample))

        layout.addWidget(self._table, 1)

        # ── 时间单位 ──────────────────────────────────────────────────
        row_tu = QHBoxLayout()
        row_tu.addWidget(QLabel("时间步单位（x 轴标注）:"))
        self._edit_time_unit = QLineEdit("步")
        self._edit_time_unit.setMaximumWidth(80)
        row_tu.addWidget(self._edit_time_unit)
        row_tu.addStretch()
        layout.addLayout(row_tu)

        # ── 按钮栏 ────────────────────────────────────────────────────
        btn_row = QHBoxLayout()

        btn_auto = QPushButton("⚡ 自动推断角色")
        btn_auto.clicked.connect(self._auto_detect)
        btn_auto.setStyleSheet(
            "QPushButton { background:#1565C0; color:white; border-radius:3px; padding:4px 10px; }"
            "QPushButton:hover { background:#1976D2; }"
        )
        btn_row.addWidget(btn_auto)
        btn_row.addStretch()

        ok_cancel = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        ok_cancel.accepted.connect(self._validate_and_accept)
        ok_cancel.rejected.connect(self.reject)
        btn_row.addWidget(ok_cancel)
        layout.addLayout(btn_row)

    def _suggest_role(self, col: str, col_type: str) -> str:
        """根据列名和类型给出角色建议。"""
        col_lower = col.lower()
        if col_type == "datetime":
            return "时间列"
        if col_type == "text":
            return "实体列"
        if any(kw in col_lower for kw in ["id", "entity", "machine", "unit",
                                            "sensor", "node", "agent", "scenario"]):
            return "实体列"
        if any(kw in col_lower for kw in ["time", "timestamp", "date", "t", "index"]):
            return "时间列"
        if col_type == "integer" and self._df[col].nunique() <= 20:
            return "动态类别协变量"
        return "目标变量"

    def _auto_detect(self):
        """重新自动推断所有列角色。"""
        col_types = SimDataAdapter.infer_column_types(self._df)
        for col, combo in self._role_combos.items():
            combo.setCurrentText(self._suggest_role(col, col_types.get(col, "text")))

    def _validate_and_accept(self):
        """检查至少选了一个目标变量后再 accept。"""
        targets = [
            col for col, combo in self._role_combos.items()
            if combo.currentText() == "目标变量"
        ]
        if not targets:
            QMessageBox.warning(self, "配置不完整",
                                "请至少将一列设置为「目标变量」。")
            return
        self.accept()

    def get_schema(self) -> SimDataSchema:
        """从当前对话框选择构建 SimDataSchema。"""
        roles = {col: combo.currentText()
                 for col, combo in self._role_combos.items()}

        return SimDataSchema(
            target_cols        = [c for c, r in roles.items() if r == "目标变量"],
            entity_col         = next((c for c, r in roles.items() if r == "实体列"), None),
            time_col           = next((c for c, r in roles.items() if r == "时间列"), None),
            dynamic_num_cols   = [c for c, r in roles.items() if r == "动态数值协变量"],
            dynamic_cat_cols   = [c for c, r in roles.items() if r == "动态类别协变量"],
            static_num_cols    = [c for c, r in roles.items() if r == "静态数值协变量"],
            static_cat_cols    = [c for c, r in roles.items() if r == "静态类别协变量"],
            time_unit          = self._edit_time_unit.text().strip() or "步",
        )


# ═════════════════════════════════════════════════════════════════════
# 主应用窗口
# ═════════════════════════════════════════════════════════════════════

class SimForecastApp(QMainWindow):
    """通用仿真时序预测系统桌面应用（PyQt5）。"""

    def __init__(self):
        super().__init__()
        # ── 业务状态 ──────────────────────────────────────────────────
        self._raw_df:        object | None = None   # pandas DataFrame
        self._schema:        SimDataSchema | None = None
        self._dataset:       SimDataset | None = None
        self._basic_results: dict | None = None
        self._cov_results:   dict | None = None
        self._gt:            dict | None = None     # {var: (n_entities, ≤horizon)}

        # ── 后台队列（数据生成线程）─────────────────────────────────
        self._task_queue: _queue.Queue = _queue.Queue()

        # ── 预测子进程状态 ────────────────────────────────────────────
        self._pred_process:     QProcess | None = None
        self._pred_tmpdir:      tempfile.TemporaryDirectory | None = None
        self._pred_output_file: str | None = None
        self._pred_start_time:  float = 0.0

        # ── Tab 容器 & 图形缓存 ───────────────────────────────────────
        self._tab_containers: dict[str, QWidget] = {}
        self._figs:           dict[str, Figure]  = {}

        self._build_window()
        self._build_ui()

        self._poll_timer = QTimer(self)
        self._poll_timer.timeout.connect(self._poll_queue)
        self._poll_timer.start(200)

    # ── 窗口设置 ──────────────────────────────────────────────────────

    def _build_window(self):
        self.setWindowTitle("通用仿真时序预测系统  |  TimesFM 2.5")
        self.resize(1500, 880)
        self.setMinimumSize(1100, 650)

    # ── 顶部标题栏 ────────────────────────────────────────────────────

    def _build_header(self) -> QWidget:
        bar = QWidget()
        bar.setFixedHeight(46)
        bar.setStyleSheet(f"background-color: {HEADER};")
        ly = QHBoxLayout(bar)
        ly.setContentsMargins(16, 0, 16, 0)

        t = QLabel("通用仿真时序预测系统")
        t.setFont(QFont("Microsoft YaHei", 15, QFont.Bold))
        t.setStyleSheet("color: white; background: transparent;")

        s = QLabel("TimesFM 2.5  |  任意场景  |  CSV/Excel/numpy  |  Schema 驱动  |  动态可视化")
        s.setFont(QFont("Microsoft YaHei", 9))
        s.setStyleSheet("color: #BBDEFB; background: transparent;")

        ly.addWidget(t)
        ly.addSpacing(12)
        ly.addWidget(s)
        ly.addStretch()
        return bar

    # ── 左侧控制面板 ──────────────────────────────────────────────────

    def _build_left_panel(self) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(340)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setStyleSheet(
            f"QScrollArea {{ background:{PANEL}; border:none; border-right:1px solid #CCC; }}"
        )

        content = QWidget()
        content.setStyleSheet(f"background:{PANEL};")
        ly = QVBoxLayout(content)
        ly.setContentsMargins(10, 8, 10, 12)
        ly.setSpacing(6)

        hdr = QLabel("⚙  配置面板")
        hdr.setFont(QFont("Microsoft YaHei", 11, QFont.Bold))
        hdr.setStyleSheet(f"color:{HEADER};")
        ly.addWidget(hdr)

        # ── 数据加载 ───────────────────────────────────────────────
        grp = self._make_group("① 数据加载")
        gl  = grp.layout()

        self.btn_csv     = QPushButton("📂 打开 CSV / Excel")
        self.btn_sample  = QPushButton("🎲 加载内置示例数据")
        self.btn_schema  = QPushButton("✏  编辑列角色 Schema")
        self.lbl_data    = QLabel("尚未加载数据")
        self.lbl_data.setWordWrap(True)
        self.lbl_data.setStyleSheet("color:#666; font-size:8pt;")

        self.btn_csv.setStyleSheet(self._btn_style(ACCENT))
        self.btn_sample.setStyleSheet(self._btn_style("#546E7A"))
        self.btn_schema.setStyleSheet(self._btn_style("#6A1B9A"))
        self.btn_schema.setEnabled(False)

        self.btn_csv.clicked.connect(self._on_open_file)
        self.btn_sample.clicked.connect(self._on_load_sample)
        self.btn_schema.clicked.connect(self._on_edit_schema)

        for w in [self.btn_csv, self.btn_sample, self.btn_schema, self.lbl_data]:
            gl.addWidget(w)
        ly.addWidget(grp)

        # ── 模型配置 ───────────────────────────────────────────────
        grp2 = self._make_group("② 模型配置")
        gl2  = grp2.layout()

        note = QLabel("模型 ID（首次运行自动下载 ~800 MB）:")
        note.setWordWrap(True)
        note.setStyleSheet("color:#666; font-size:8pt;")
        gl2.addWidget(note)

        self.edit_model = QLineEdit("google/timesfm-2.5-200m-pytorch")
        self.edit_model.setFont(QFont("Consolas", 8))
        gl2.addWidget(self.edit_model)

        r_ctx = QHBoxLayout()
        r_ctx.addWidget(QLabel("上下文长度:"))
        self.combo_ctx = QComboBox()
        self.combo_ctx.addItems(["128", "256", "384", "512", "768", "1024"])
        self.combo_ctx.setCurrentText("384")
        r_ctx.addWidget(self.combo_ctx)
        r_ctx.addWidget(QLabel("步"))
        gl2.addLayout(r_ctx)

        r_hz = QHBoxLayout()
        r_hz.addWidget(QLabel("预测步长:"))
        self.combo_horizon = QComboBox()
        self.combo_horizon.addItems(["128", "256"])
        self.combo_horizon.setCurrentText("128")
        r_hz.addWidget(self.combo_horizon)
        r_hz.addWidget(QLabel("步"))
        gl2.addLayout(r_hz)
        ly.addWidget(grp2)

        # ── TimesFM 2.5 特性 ────────────────────────────────────────
        grp3 = self._make_group("③ TimesFM 2.5 特性")
        gl3  = grp3.layout()

        self.chk_normalize = QCheckBox("输入归一化 (ReVIN)")
        self.chk_normalize.setChecked(True)
        self.chk_cq    = QCheckBox("连续分位数头 (30M 参数)")
        self.chk_cq.setChecked(True)
        self.chk_flip  = QCheckBox("翻转不变性（含负值扩展）")
        self.chk_flip.setChecked(True)
        self.chk_nonneg = QCheckBox("非负输出约束（自动检测）")
        self.chk_nonneg.setChecked(True)
        self.chk_fix_q  = QCheckBox("分位数交叉修正")
        self.chk_fix_q.setChecked(True)
        for chk in [self.chk_normalize, self.chk_cq, self.chk_flip,
                    self.chk_nonneg, self.chk_fix_q]:
            gl3.addWidget(chk)
        ly.addWidget(grp3)

        # ── 协变量配置 ──────────────────────────────────────────────
        grp4 = self._make_group("④ 协变量配置")
        gl4  = grp4.layout()

        self.chk_use_cov = QCheckBox("启用工况协变量（Schema 中已定义时生效）")
        self.chk_use_cov.setChecked(True)
        gl4.addWidget(self.chk_use_cov)

        gl4.addWidget(QLabel("XReg 模式:"))
        self._xreg_grp = QButtonGroup(self)
        self.radio_xreg1 = QRadioButton("xreg+TimesFM（协变量拟合趋势）")
        self.radio_xreg2 = QRadioButton("TimesFM+xreg（TimesFM 先预测）")
        self.radio_xreg1.setChecked(True)
        self._xreg_grp.addButton(self.radio_xreg1, 0)
        self._xreg_grp.addButton(self.radio_xreg2, 1)
        gl4.addWidget(self.radio_xreg1)
        gl4.addWidget(self.radio_xreg2)

        ridge_row = QHBoxLayout()
        ridge_row.addWidget(QLabel("Ridge:"))
        self.slider_ridge = QSlider(Qt.Horizontal)
        self.slider_ridge.setRange(0, 50)
        self.slider_ridge.setValue(1)
        self.slider_ridge.setFixedWidth(100)
        self.lbl_ridge = QLabel("0.010")
        self.lbl_ridge.setFont(QFont("Consolas", 8))
        self.slider_ridge.valueChanged.connect(
            lambda v: self.lbl_ridge.setText(f"{v/100:.3f}")
        )
        ridge_row.addWidget(self.slider_ridge)
        ridge_row.addWidget(self.lbl_ridge)
        gl4.addLayout(ridge_row)
        ly.addWidget(grp4)

        # ── 显示配置 ────────────────────────────────────────────────
        grp5 = self._make_group("⑤ 显示配置")
        gl5  = grp5.layout()

        gl5.addWidget(QLabel("当前变量:"))
        self.combo_variable = QComboBox()
        self.combo_variable.currentIndexChanged.connect(self._on_display_change)
        gl5.addWidget(self.combo_variable)

        gl5.addWidget(QLabel("当前实体:"))
        self.combo_entity = QComboBox()
        self.combo_entity.currentIndexChanged.connect(self._on_display_change)
        gl5.addWidget(self.combo_entity)
        ly.addWidget(grp5)

        # ── 操作按钮 ────────────────────────────────────────────────
        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("color:#CCC;")
        ly.addWidget(sep)

        self.btn_predict = QPushButton("▶  运行预测")
        self.btn_predict.setStyleSheet(self._btn_style(SUCCESS, bold=True, padding=6))
        self.btn_predict.clicked.connect(self._on_predict)
        self.btn_predict.setEnabled(False)
        ly.addWidget(self.btn_predict)

        btn_export = QPushButton("💾 导出预测结果 CSV")
        btn_export.setStyleSheet(self._btn_style("#455A64"))
        btn_export.clicked.connect(self._on_export)
        ly.addWidget(btn_export)

        ly.addStretch()
        scroll.setWidget(content)
        return scroll

    # ── 右侧标签页 ────────────────────────────────────────────────────

    def _build_right_panel(self) -> QTabWidget:
        self._notebook = QTabWidget()
        self._notebook.setStyleSheet("""
            QTabBar::tab {
                padding: 6px 14px;
                font-family: 'Microsoft YaHei'; font-size: 9pt;
            }
            QTabBar::tab:selected {
                background: #1565C0; color: white;
                border-radius: 3px 3px 0 0;
            }
        """)

        tab_defs = [
            ("数据预览",   "tab_overview"),
            ("协变量",     "tab_cov"),
            ("变量预测",   "tab_forecast"),
            ("分位数扇形", "tab_qfan"),
            ("批量预测",   "tab_batch"),
            ("异常检测",   "tab_anomaly"),
        ]

        for tab_text, tab_key in tab_defs:
            container = QWidget()
            v = QVBoxLayout(container)
            v.setContentsMargins(4, 4, 4, 4)
            v.setSpacing(2)

            fig     = empty_fig()
            canvas  = FigureCanvasQTAgg(fig)
            toolbar = NavigationToolbar2QT(canvas, container)
            v.addWidget(canvas, 1)
            v.addWidget(toolbar)

            self._tab_containers[tab_key] = container
            self._figs[tab_key]           = fig
            self._notebook.addTab(container, tab_text)

        return self._notebook

    # ── 全局布局 ──────────────────────────────────────────────────────

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addWidget(self._build_header())

        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(self._build_left_panel())
        splitter.addWidget(self._build_right_panel())
        splitter.setSizes([340, 1160])
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        root.addWidget(splitter, 1)

        self._build_statusbar()

    def _build_statusbar(self):
        sb = self.statusBar()
        sb.setStyleSheet("background:#E8EAF6; color:#333;")

        self._lbl_status = QLabel("就绪 — 请点击「打开 CSV」或「加载示例数据」")
        self._lbl_status.setFont(QFont("Microsoft YaHei", 8))
        sb.addWidget(self._lbl_status, 1)

        self._lbl_elapsed = QLabel("")
        self._lbl_elapsed.setFont(QFont("Consolas", 8))
        sb.addPermanentWidget(self._lbl_elapsed)

        self._progress = QProgressBar()
        self._progress.setRange(0, 1)
        self._progress.setValue(1)
        self._progress.setFixedWidth(160)
        self._progress.setFixedHeight(16)
        self._progress.setTextVisible(False)
        sb.addPermanentWidget(self._progress)

    # ── 辅助方法 ──────────────────────────────────────────────────────

    def _make_group(self, title: str) -> QGroupBox:
        grp = QGroupBox(title)
        grp.setStyleSheet(f"""
            QGroupBox {{
                font-family:'Microsoft YaHei'; font-size:9pt; font-weight:bold;
                color:{ACCENT}; border:1px solid #CCC; border-radius:4px;
                margin-top:8px; padding-top:6px;
            }}
            QGroupBox::title {{ subcontrol-origin:margin; left:8px; top:-1px; }}
        """)
        vl = QVBoxLayout(grp)
        vl.setSpacing(4)
        vl.setContentsMargins(8, 8, 8, 8)
        return grp

    @staticmethod
    def _btn_style(color: str, bold: bool = False, padding: int = 5) -> str:
        w = "bold" if bold else "normal"
        return (f"QPushButton {{ background:{color}; color:white; border-radius:4px; "
                f"padding:{padding}px; font-family:'Microsoft YaHei'; "
                f"font-size:10pt; font-weight:{w}; }}"
                "QPushButton:disabled { background:#BDBDBD; color:#EEE; }")

    def _set_status(self, msg: str, color: str = "#333"):
        self._lbl_status.setText(msg)
        self._lbl_status.setStyleSheet(f"color:{color};")

    def _set_buttons_state(self, enabled: bool):
        for btn in [self.btn_csv, self.btn_sample, self.btn_schema,
                    self.btn_predict]:
            if btn.isEnabled() != enabled:
                btn.setEnabled(enabled)
        self.btn_schema.setEnabled(enabled and self._raw_df is not None)
        self.btn_predict.setEnabled(enabled and self._dataset is not None)

    def _set_tab_fig(self, tab_key: str, new_fig: Figure):
        """清除旧 Canvas，用新 Figure 重建。"""
        container = self._tab_containers[tab_key]
        layout    = container.layout()

        while layout.count():
            item = layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()

        old_fig = self._figs.get(tab_key)
        if old_fig is not None:
            try:
                plt.close(old_fig)
            except Exception:
                pass

        canvas  = FigureCanvasQTAgg(new_fig)
        toolbar = NavigationToolbar2QT(canvas, container)
        layout.addWidget(canvas, 1)
        layout.addWidget(toolbar)
        canvas.draw()
        self._figs[tab_key] = new_fig

    def _populate_display_combos(self):
        """根据当前 dataset 更新变量/实体下拉框。"""
        self.combo_variable.blockSignals(True)
        self.combo_entity.blockSignals(True)

        self.combo_variable.clear()
        self.combo_entity.clear()

        if self._dataset is not None:
            self.combo_variable.addItems(list(self._dataset.targets.keys()))
            self.combo_entity.addItems([str(eid) for eid in self._dataset.entity_ids])

        self.combo_variable.blockSignals(False)
        self.combo_entity.blockSignals(False)

    def _current_var(self) -> str:
        return self.combo_variable.currentText()

    def _current_entity_idx(self) -> int:
        return max(self.combo_entity.currentIndex(), 0)

    # ── 图表刷新 ──────────────────────────────────────────────────────

    def _refresh_all_charts(self):
        var = self._current_var()
        ei  = self._current_entity_idx()

        self._set_tab_fig("tab_overview",  chart_data_preview(self._dataset))
        self._set_tab_fig("tab_cov",       chart_covariate_preview(self._dataset, ei))
        self._set_tab_fig("tab_forecast",  chart_variable_forecast(var, self._basic_results, self._gt))
        self._set_tab_fig("tab_qfan",      chart_quantile_fan(var, ei, self._basic_results))
        self._set_tab_fig("tab_batch",     chart_batch_entity(ei, self._basic_results, self._gt))
        self._set_tab_fig("tab_anomaly",   chart_anomaly_heatmap(self._basic_results))

    def _refresh_display_charts(self):
        """变量/实体选择改变时只刷新相关图表。"""
        var = self._current_var()
        ei  = self._current_entity_idx()

        self._set_tab_fig("tab_cov",      chart_covariate_preview(self._dataset, ei))
        self._set_tab_fig("tab_forecast", chart_variable_forecast(var, self._basic_results, self._gt))
        self._set_tab_fig("tab_qfan",     chart_quantile_fan(var, ei, self._basic_results))
        self._set_tab_fig("tab_batch",    chart_batch_entity(ei, self._basic_results, self._gt))

    # ── 后台线程调度 ──────────────────────────────────────────────────

    def _run_in_thread(self, fn, *args):
        q = self._task_queue

        def _wrapper():
            try:
                import torch
                torch.set_num_threads(1)
                torch.set_num_interop_threads(1)
            except Exception:
                pass
            t0 = time.time()
            try:
                result = fn(*args)
                q.put(("ok", result[0], result[1], time.time() - t0))
            except Exception as e:
                q.put(("err", str(e) + "\n" + traceback.format_exc(), None, 0))

        old_stack = 0
        try:
            old_stack = threading.stack_size()
            threading.stack_size(32 * 1024 * 1024)
        except Exception:
            pass

        t = threading.Thread(target=_wrapper, daemon=True)

        try:
            threading.stack_size(old_stack)
        except Exception:
            pass

        t.start()

    def _poll_queue(self):
        try:
            while True:
                status, label, fn_update, elapsed = self._task_queue.get_nowait()
                if status == "ok":
                    self._progress.setRange(0, 1)
                    self._progress.setValue(1)
                    self._set_buttons_state(True)
                    fn_update()
                    self._set_status(label, SUCCESS)
                    self._lbl_elapsed.setText(f"耗时: {elapsed:.1f}s")
                else:
                    self._progress.setRange(0, 1)
                    self._progress.setValue(0)
                    self._set_buttons_state(True)
                    first_line = label.splitlines()[0] if label else "未知错误"
                    self._set_status(f"错误: {first_line}", ERR)
                    QMessageBox.critical(self, "执行错误", label[:800])
        except _queue.Empty:
            pass

    # ── 事件处理 ──────────────────────────────────────────────────────

    def _on_open_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "打开数据文件",
            "", "数据文件 (*.csv *.tsv *.xlsx *.xls);;所有文件 (*.*)"
        )
        if not path:
            return

        self._set_status("正在加载文件...")
        self._progress.setRange(0, 0)
        self._set_buttons_state(False)
        self._run_in_thread(self._task_load_file, path)

    def _task_load_file(self, path: str):
        """后台：加载 CSV/Excel 文件（不应用 Schema，等用户编辑）。"""
        import pandas as pd
        p = Path(path)
        if p.suffix.lower() in (".xlsx", ".xls"):
            df = pd.read_excel(path)
        else:
            df = pd.read_csv(path, encoding="utf-8-sig")

        self._raw_df = df

        def update():
            self.btn_schema.setEnabled(True)
            rows, cols = df.shape
            self.lbl_data.setText(
                f"已加载: {p.name}\n{rows:,} 行 × {cols} 列\n"
                "请点击「编辑列角色 Schema」配置后运行预测。"
            )
            # 自动弹出 Schema 编辑器
            self._on_edit_schema()

        label = f"文件加载完成: {p.name}  ({len(df):,} 行 × {len(df.columns)} 列)"
        return label, update

    def _on_load_sample(self):
        """加载内置弹簧-质量仿真示例数据。"""
        self._set_status("正在生成示例数据...")
        self._progress.setRange(0, 0)
        self._set_buttons_state(False)
        self._run_in_thread(self._task_load_sample)

    def _task_load_sample(self):
        """后台：生成示例数据并直接建立 SimDataset（跳过 Schema 编辑器）。"""
        dataset, df_repr = _generate_sample_dataset()
        self._dataset = dataset
        self._raw_df  = df_repr   # 供后续查看/导出
        self._schema  = dataset.schema
        self._basic_results = None
        self._cov_results   = None
        self._gt = None

        def update():
            self._populate_display_combos()
            self.btn_schema.setEnabled(True)
            self.btn_predict.setEnabled(True)
            self.lbl_data.setText(
                f"示例数据: 弹簧-质量仿真\n{dataset.summary()}"
            )
            self._set_tab_fig("tab_overview", chart_data_preview(dataset))
            self._set_tab_fig("tab_cov",
                              chart_covariate_preview(dataset, 0))

        label = f"示例数据加载完成  |  {dataset.summary()}"
        return label, update

    def _on_edit_schema(self):
        """打开 Schema 编辑器对话框。"""
        if self._raw_df is None:
            return

        dlg = SchemaEditorDialog(self._raw_df, parent=self)
        if dlg.exec_() != QDialog.Accepted:
            return

        schema = dlg.get_schema()
        if not schema.target_cols:
            QMessageBox.warning(self, "配置错误", "请至少指定一个目标变量。")
            return

        try:
            dataset = SimDataAdapter.from_dataframe(self._raw_df, schema)
        except Exception as e:
            QMessageBox.critical(self, "数据转换失败", str(e))
            return

        self._schema  = schema
        self._dataset = dataset
        self._basic_results = None
        self._cov_results   = None
        self._gt = None

        self._populate_display_combos()
        self.btn_predict.setEnabled(True)
        self.lbl_data.setText(
            f"Schema 已应用\n{dataset.summary()}"
        )
        self._set_tab_fig("tab_overview", chart_data_preview(dataset))
        self._set_tab_fig("tab_cov",
                          chart_covariate_preview(dataset, 0))
        self._set_status("Schema 配置完成，可运行预测", SUCCESS)

    def _on_display_change(self, *_):
        if self._dataset is None:
            return
        self._refresh_display_charts()

    def _on_predict(self):
        if self._dataset is None:
            QMessageBox.warning(self, "提示", "请先加载数据并配置 Schema！")
            return

        ctx_len = int(self.combo_ctx.currentText())
        horizon = int(self.combo_horizon.currentText())
        use_cov = self.chk_use_cov.isChecked() and self._dataset.has_covariates

        # ── 校验上下文长度 ───────────────────────────────────────────
        if self._dataset.n_timesteps < ctx_len:
            QMessageBox.warning(
                self, "数据不足",
                f"数据仅有 {self._dataset.n_timesteps} 步，"
                f"但上下文长度设为 {ctx_len}，请减小上下文长度。"
            )
            return

        params = dict(
            model_id  = self.edit_model.text(),
            ctx_len   = ctx_len,
            horizon   = horizon,
            normalize = self.chk_normalize.isChecked(),
            use_cq    = self.chk_cq.isChecked(),
            flip      = self.chk_flip.isChecked(),
            nonneg    = self.chk_nonneg.isChecked(),
            fix_q     = self.chk_fix_q.isChecked(),
            use_cov   = use_cov,
            xreg_mode = ("xreg + timesfm" if self.radio_xreg1.isChecked()
                         else "timesfm + xreg"),
            ridge     = self.slider_ridge.value() / 100.0,
        )

        # ── 构造传给 worker 的 targets（截取 ctx_len 步）────────────
        targets = {
            var: data[:, -ctx_len:]
            for var, data in self._dataset.targets.items()
        }

        # ── 协变量（截取 ctx_len + horizon 步，可能需要补齐）────────
        covariates = None
        if use_cov:
            end = ctx_len + horizon
            cov = self._dataset.covariate_dict()
            covariates = {}
            if "dynamic_numerical" in cov:
                covariates["dynamic_numerical"] = {
                    k: v[:, :end] for k, v in cov["dynamic_numerical"].items()
                }
            if "dynamic_categorical" in cov:
                covariates["dynamic_categorical"] = {
                    k: v[:, :end] for k, v in cov["dynamic_categorical"].items()
                }
            if "static_numerical" in cov:
                covariates["static_numerical"] = cov["static_numerical"]
            if "static_categorical" in cov:
                covariates["static_categorical"] = cov["static_categorical"]

        # ── Ground truth（ctx_len 之后的真实数据，最多 horizon 步）──
        self._gt = {
            var: data[:, ctx_len:ctx_len + horizon]
            for var, data in self._dataset.targets.items()
        }

        task = {
            "params":     params,
            "targets":    targets,
            "entity_ids": self._dataset.entity_ids,
            "covariates": covariates,
            "time_unit":  self._dataset.schema.time_unit,
        }

        # ── 写 pickle → 启动子进程 ───────────────────────────────────
        try:
            self._pred_tmpdir = tempfile.TemporaryDirectory(prefix="simfm_")
            input_file  = os.path.join(self._pred_tmpdir.name, "input.pkl")
            output_file = os.path.join(self._pred_tmpdir.name, "output.pkl")
            with open(input_file, "wb") as f:
                pickle.dump(task, f)
            self._pred_output_file = output_file
        except Exception as e:
            QMessageBox.critical(self, "错误", f"无法创建临时文件: {e}")
            return

        self._set_status("正在启动预测子进程（首次加载模型约需 2-5 分钟）...")
        self._progress.setRange(0, 0)
        self._set_buttons_state(False)
        self._pred_start_time = time.time()

        worker_script = str(_UI_DIR / "_worker.py")
        self._pred_process = QProcess(self)
        self._pred_process.setProcessChannelMode(QProcess.MergedChannels)
        self._pred_process.readyReadStandardOutput.connect(self._on_pred_output)
        self._pred_process.finished.connect(self._on_pred_finished)
        self._pred_process.start(sys.executable, [worker_script, input_file, output_file])

    def _on_pred_output(self):
        if self._pred_process is None:
            return
        raw  = bytes(self._pred_process.readAllStandardOutput())
        text = raw.decode("utf-8", errors="replace").strip()
        if text:
            self._set_status(text.splitlines()[-1][:140])

    def _on_pred_finished(self, exit_code: int, _exit_status):
        elapsed = time.time() - self._pred_start_time
        self._progress.setRange(0, 1)
        self._progress.setValue(1)
        self._set_buttons_state(True)

        output_file = self._pred_output_file or ""

        if not os.path.exists(output_file):
            msg = (f"预测子进程崩溃退出 (code={exit_code})。\n\n"
                   "可能原因:\n"
                   "  • PyTorch 与环境不兼容\n"
                   "  • 内存不足（至少需要 4 GB）\n"
                   "  • 请尝试减小上下文长度或预测步长\n\n"
                   "运行 python demo.py 查看详细日志。")
            self._set_status(f"子进程崩溃 (exit={exit_code})", ERR)
            QMessageBox.critical(self, "预测失败", msg)
            self._cleanup_pred_tmp()
            return

        try:
            with open(output_file, "rb") as f:
                result = pickle.load(f)
        except Exception as e:
            self._set_status(f"读取结果失败: {e}", ERR)
            QMessageBox.critical(self, "读取失败", str(e))
            self._cleanup_pred_tmp()
            return
        finally:
            self._cleanup_pred_tmp()

        if not result.get("ok"):
            err = result.get("error", "未知错误")
            self._set_status(f"预测错误: {err.splitlines()[0]}", ERR)
            QMessageBox.critical(self, "预测错误", err[:800])
            return

        self._basic_results = result["basic_results"]
        self._cov_results   = result["cov_results"]

        self._refresh_all_charts()

        n_vars = len(self._basic_results) if self._basic_results else 0
        suffix = "  + 协变量增强" if self._cov_results else ""
        self._set_status(
            f"预测完成  ({n_vars} 变量){suffix}  |  "
            f"{self._dataset.n_entities} 实体  |  "
            f"horizon={self.combo_horizon.currentText()} 步",
            SUCCESS,
        )
        self._lbl_elapsed.setText(f"耗时: {elapsed:.1f}s")

    def _cleanup_pred_tmp(self):
        if self._pred_tmpdir is not None:
            try:
                self._pred_tmpdir.cleanup()
            except Exception:
                pass
            self._pred_tmpdir = None

    def _on_export(self):
        if self._basic_results is None:
            QMessageBox.warning(self, "提示", "请先运行预测！")
            return

        path, _ = QFileDialog.getSaveFileName(
            self, "保存预测结果",
            "sim_forecast_results.csv",
            "CSV 文件 (*.csv);;所有文件 (*.*)",
        )
        if not path:
            return

        try:
            import csv as _csv
            rows = []
            for vname, res in self._basic_results.items():
                for ei, eid in enumerate(res.entity_ids):
                    for t_step in range(res.horizon):
                        row = {
                            "variable":       vname,
                            "entity":         eid,
                            "forecast_step":  t_step + 1,
                            "point_forecast": round(float(res.point_forecast[ei, t_step]), 4),
                            "q10": round(float(res.quantile_forecast[ei, t_step, 1]), 4),
                            "q50": round(float(res.quantile_forecast[ei, t_step, 5]), 4),
                            "q90": round(float(res.quantile_forecast[ei, t_step, 9]), 4),
                            "anomaly_score": (round(float(res.anomaly_scores[ei]), 4)
                                              if res.anomaly_scores is not None else ""),
                            "anomaly_flag":  (bool(res.anomaly_flags[ei])
                                              if res.anomaly_flags is not None else ""),
                        }
                        rows.append(row)

            import pandas as pd
            pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
            QMessageBox.information(self, "导出成功",
                                    f"已保存 {len(rows):,} 行预测结果\n→ {path}")
        except Exception as e:
            QMessageBox.critical(self, "导出失败", str(e))


# ═════════════════════════════════════════════════════════════════════
# 内置示例数据生成器（弹簧-质量-阻尼仿真）
# ═════════════════════════════════════════════════════════════════════

def _generate_sample_dataset():
    """
    生成多自由度弹簧-质量-阻尼仿真数据（作为内置示例）。

    仿真场景:
      6 个质量块，各有不同的弹簧常数和阻尼比
      输出变量: displacement (位移mm), velocity (速度mm/s), force_output (合力N)
      动态数值协变量: excitation_force (激励力, N), temperature (环境温度°C)
      静态数值协变量: spring_constant (弹簧常数 N/mm), natural_freq (固有频率 Hz)
      静态类别协变量: damping_type (0=欠阻尼, 1=临界阻尼, 2=过阻尼)
      时间步数: 512
    """
    import numpy as np
    import pandas as pd

    np.random.seed(2025)
    n_entities = 6
    T = 512
    dt = 0.02   # 20 ms 步长

    # 各实体参数（弹簧常数、阻尼比、自然频率）
    params = [
        {"m": 1.0, "k": 10.0,  "c": 0.5,  "damp_type": 0, "name": "S0-欠阻尼"},
        {"m": 2.0, "k": 20.0,  "c": 4.0,  "damp_type": 0, "name": "S1-欠阻尼"},
        {"m": 1.5, "k": 15.0,  "c": 9.5,  "damp_type": 1, "name": "S2-临界阻尼"},
        {"m": 0.8, "k": 8.0,   "c": 6.0,  "damp_type": 2, "name": "S3-过阻尼"},
        {"m": 3.0, "k": 5.0,   "c": 0.8,  "damp_type": 0, "name": "S4-重质量"},
        {"m": 0.5, "k": 50.0,  "c": 2.0,  "damp_type": 0, "name": "S5-高刚度"},
    ]
    entity_ids = [p["name"] for p in params]

    disp    = np.zeros((n_entities, T))
    vel     = np.zeros((n_entities, T))
    force_o = np.zeros((n_entities, T))

    exc_force = np.zeros((n_entities, T))
    temp_env  = np.zeros((n_entities, T))

    for ei, par in enumerate(params):
        m, k, c = par["m"], par["k"], par["c"]

        # 激励力：随机切换的正弦叠加
        freq1 = np.random.uniform(0.3, 1.5)
        freq2 = np.random.uniform(1.5, 4.0)
        t_arr = np.arange(T) * dt
        F = (10 * np.sin(2 * np.pi * freq1 * t_arr)
             + 5 * np.sin(2 * np.pi * freq2 * t_arr)
             + np.random.normal(0, 0.5, T))
        exc_force[ei] = F

        # 环境温度：低频漂移 + 高频噪声
        temp_env[ei] = (20
                        + 5 * np.sin(2 * np.pi * 0.05 * t_arr)
                        + np.random.normal(0, 0.3, T))

        # 数值积分（Verlet 格式）
        x, v = np.random.uniform(-1, 1), 0.0
        for i in range(T):
            acc = (F[i] - c * v - k * x) / m
            v  += acc * dt
            x  += v   * dt
            disp[ei, i]    = x
            vel[ei, i]     = v
            force_o[ei, i] = -k * x  # 弹簧复原力

        # 加少量白噪声
        disp[ei]    += np.random.normal(0, 0.02, T)
        vel[ei]     += np.random.normal(0, 0.05, T)
        force_o[ei] += np.random.normal(0, 0.1,  T)

    # 静态协变量
    spring_k   = np.array([p["k"] for p in params], dtype=np.float32)
    nat_freq   = np.array([np.sqrt(p["k"] / p["m"]) / (2 * np.pi)
                           for p in params], dtype=np.float32)
    damp_type  = np.array([p["damp_type"] for p in params], dtype=np.int32)

    schema = SimDataSchema(
        target_cols        = ["位移_mm", "速度_mm/s", "合力_N"],
        entity_col         = None,
        dynamic_num_cols   = ["激励力_N", "环境温度_C"],
        static_num_cols    = ["弹簧常数_N/mm", "固有频率_Hz"],
        static_cat_cols    = ["阻尼类型"],
        time_unit          = "步 (20ms)",
    )

    dataset = SimDataset(
        schema     = schema,
        entity_ids = entity_ids,
        n_timesteps = T,
        targets = {
            "位移_mm":    disp.astype(np.float32),
            "速度_mm/s":  vel.astype(np.float32),
            "合力_N":     force_o.astype(np.float32),
        },
        dynamic_numerical = {
            "激励力_N":    exc_force.astype(np.float32),
            "环境温度_C":  temp_env.astype(np.float32),
        },
        dynamic_categorical = {},
        static_numerical = {
            "弹簧常数_N/mm": spring_k,
            "固有频率_Hz":   nat_freq,
        },
        static_categorical = {
            "阻尼类型": damp_type,
        },
    )

    # 构造供 Schema 编辑器查看的 DataFrame 表示（取第一个实体的数据）
    df_repr = pd.DataFrame({
        "entity":    [entity_ids[0]] * T,
        "时间步":    np.arange(T),
        "位移_mm":   disp[0],
        "速度_mm/s": vel[0],
        "合力_N":    force_o[0],
        "激励力_N":  exc_force[0],
        "环境温度_C": temp_env[0],
        "弹簧常数_N/mm": [spring_k[0]] * T,
        "固有频率_Hz":   [nat_freq[0]] * T,
        "阻尼类型":      [int(damp_type[0])] * T,
    })

    return dataset, df_repr


# ═════════════════════════════════════════════════════════════════════
# 入口
# ═════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = SimForecastApp()
    win.show()
    sys.exit(app.exec_())
