"""Finalize the training-run file index and the machine-readable feature dictionary.

This module does not open a manuscript page.  It verifies run-local completion
manifests, hashes run-local artifacts, and describes their actual CSV schemas.
Unknown definitions are marked for review rather than given an invented meaning.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import sys
from typing import Iterable

from .profile_common import HOLDOUT, git_state


VERSION = "1.0"
EXPERIMENTS = (
    "exp01_qc", "exp02_geometry", "exp03_fourier", "exp04_spectrum",
    "exp05_topology", "exp06_curvature", "exp07_orientation",
    "exp08_bending", "exp09_width", "exp10_curves", "exp11_layout",
    "exp12_fusion", "exp14_profile",
)
OWNER_MODULES = {
    "baseline": ("frozen_analysis.py",),
    "exp01_qc": ("profile_qc.py", "profile_common.py"),
    "exp02_geometry": ("profile_geometry.py", "profile_common.py"),
    "exp03_fourier": ("profile_fourier.py", "profile_contour.py"),
    "exp04_spectrum": ("profile_fourier.py", "profile_contour.py"),
    "exp05_topology": ("profile_spatial.py", "profile_topology.py"),
    "exp06_curvature": ("profile_local.py", "profile_curves.py"),
    "exp07_orientation": ("profile_local.py", "profile_curves.py"),
    "exp08_bending": ("profile_local.py", "profile_curves.py"),
    "exp09_width": ("profile_local.py", "profile_curves.py"),
    "exp10_curves": ("profile_curve_families.py", "profile_curves.py"),
    "exp11_layout": ("profile_spatial.py", "profile_topology.py"),
    "exp12_fusion": ("profile_repeatability.py",),
    "exp14_profile": ("profile_profile.py", "profile_repeatability.py"),
}
REQUIRED = {
    "exp01_qc": (
        "tables/samples.csv", "tables/label_page.csv", "tables/review_ids.csv",
        "tables/sensitivity.csv", "figures/mask_audit.png", "figures/perturbations.png"),
    "exp02_geometry": (
        "tables/geometry.csv", "tables/moments.csv", "tables/axis_quality.csv",
        "figures/centroids.png", "figures/axes.png", "figures/cross_page.png"),
    "exp03_fourier": (
        "tables/rings.csv", "tables/reconstruction_errors.csv", "tables/raster_iou.csv",
        "tables/array_index.csv", "figures/reconstruction.png", "figures/error_by_order.png"),
    "exp04_spectrum": (
        "tables/ring_energy.csv", "tables/sample_spectra.csv", "tables/label_page.csv",
        "tables/decay_fits.csv", "figures/spectrum_heatmap.png", "figures/error_bands.png"),
    "exp05_topology": (
        "tables/topology.csv", "tables/nodes.csv", "tables/edges.csv",
        "tables/branches.csv", "tables/pruning.csv",
        "figures/skeleton_overlay.png", "figures/pruning.png"),
    "exp06_curvature": (
        "tables/branch_metrics.csv", "tables/smoothing.csv", "tables/scale_comparison.csv",
        "tables/array_index.csv", "noise_floor.json", "figures/curvature_map.png",
        "figures/frenet.png", "figures/curvature_scales.png"),
    "exp07_orientation": (
        "tables/orientation.csv", "tables/histograms.csv", "tables/label_page.csv",
        "tables/angle_sensitivity.csv", "tables/sample_orientation.csv",
        "figures/rose.png", "figures/direction_heatmap.png", "figures/page_offsets.png"),
    "exp08_bending": (
        "tables/segments.csv", "tables/branch_energy.csv", "tables/scale_errors.csv",
        "figures/energy.png", "figures/turn_concentration.png"),
    "exp09_width": (
        "tables/width.csv", "tables/branch_width.csv", "tables/strip_bias.csv",
        "tables/width_curvature.csv", "figures/width_map.png", "figures/width_curvature.png"),
    "exp10_curves": (
        "tables/selection.csv", "tables/transforms.csv", "tables/bezier.csv",
        "tables/clusters.csv", "tables/stability.csv", "tables/representatives.csv",
        "arrays/aligned.npz", "arrays/dtw_paths.npz", "arrays/control_covariance.npz",
        "figures/families.png", "figures/bands.png", "figures/counterexamples.png"),
    "exp11_layout": (
        "tables/layout.csv", "tables/layout_distances.csv", "arrays/projections.npz",
        "arrays/density.npz", "figures/density.png", "figures/dispersion.png",
        "figures/examples.png"),
    "exp12_fusion": (
        "tables/sample_features.csv", "tables/eligibility.csv", "tables/label_page.csv",
        "tables/folds.csv", "tables/predictions.csv", "tables/distances.csv",
        "tables/variance_components.csv", "tables/fit_diagnostics.csv",
        "tables/bootstrap_intervals.csv", "tables/leave_page_out.csv",
        "tables/fdr.csv", "tables/feature_evidence.csv", "tables/ablation.csv",
        "tables/clipping.csv", "tables/missingness.csv", "arrays/bootstrap.npz",
        "figures/coverage.png", "figures/prediction_errors.png", "figures/intervals.png",
        "figures/ablation.png", "figures/loadings.png", "figures/stability.png"),
    "exp14_profile": (
        "report.md", "claims.json", "schema.json", "normalization.json",
        "arrays/vectors.npz", "arrays/missing_mask.npz", "tables/sample_index.csv",
        "tables/ring_index.csv", "tables/branch_index.csv", "figures/profile.png"),
}
COMMON_OUTPUTS = (
    "settings.json", "report.md", "checks.json", "tables/failed.csv", "tables/exceptions.csv")
VALIDATION_FILES = ("validation/validation_plan.json", "validation/locked_files.csv", "validation/lock.json")
MUTABLE_ROOTS = {"tmp", "logs"}
MUTABLE_FILES = {"progress.json", "index.json"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".tif", ".tiff", ".webp"}
META = {
    "sample_id", "page_id", "label", "character_label", "character_type", "split",
    "bounding_box", "bbox", "bbox_xyxy", "ledger_sha256", "reviewer",
    "sample_id_index", "row_index",
}
FIELD_REQUIREMENTS = (
    "mathematical_definition", "unit", "scale", "range", "aggregation",
    "valid_condition", "missing_reason", "algorithm_version",
)
EXACT = {
    "sample_id": ("训练白名单中的样本主键，用于连接样本、环和分支表，不作为数值特征。", "标识", "离散字符串", "元数据"),
    "page_id": ("原始训练页标识，页面划分以冻结元数据为准。", "标识", "离散字符串", "元数据"),
    "label": ("字符标签；统计时先按标签和页面分组。", "标识", "离散字符串", "元数据"),
    "character_label": ("已确认的字符标签，只用于分组，不推断书写者身份。", "标识", "离散字符串", "元数据"),
    "character_type": ("字符大类，用于分层抽样、类型中心和配对比较。", "标识", "离散字符串", "元数据"),
    "split": ("数据划分标记，本运行只允许 train。", "标识", "train", "元数据"),
    "bounding_box": ("原页半开区间框 [x_min,y_min,x_max,y_max)，原点在左上角。", "px", "原图坐标", "元数据"),
    "bbox_xyxy": ("归一化或局部掩膜坐标下的边界框，具体坐标原点随表说明。", "px 或归一化", "见表坐标约定", "元数据"),
    "area": ("A=ΣI，I 为冻结二值掩膜的前景指示，A 按像素中心计数。", "px²", "非负实数", "整体几何"),
    "width": ("紧外接框宽度 W，或由列所在宽度表明确指定的局部宽度。", "px", "非负实数", "几何或宽度"),
    "height": ("紧外接框高度 H。", "px", "非负实数", "整体几何"),
    "aspect": ("宽高比 W/H，保留字形伸长方向和页面倾角，不做各向异性归一化。", "无量纲", "正实数", "整体几何"),
    "occupancy": ("占墨率 A/(WH)，衡量紧框内前景像素占比。", "无量纲", "[0,1]", "整体几何"),
    "hull_fill": ("凸包填充率 A/A_convex，凸包与面积采用一致栅格口径。", "无量纲", "[0,1]", "整体几何"),
    "outer_perimeter_px": ("仅最外层规定轮廓的闭合折线周长。", "px", "非负实数", "整体轮廓"),
    "total_perimeter_px": ("外边界与全部孔洞边界按统一像素中心口径计算的周长和 P。", "px", "非负实数", "整体轮廓"),
    "complexity": ("轮廓复杂度 P²/(4πA)，P 为含孔总周长，A 为前景面积。", "无量纲", "非负实数", "整体轮廓"),
    "components": ("前景 8 邻域、背景 4 邻域且外围补背景时的连通组件数。", "count", "非负整数", "拓扑"),
    "holes": ("由前景与背景邻域定义及轮廓树交叉核验的孔洞数。", "count", "非负整数", "拓扑"),
    "euler": ("Euler 示性数 χ=C−H，C 为前景组件数，H 为孔洞数。", "count", "整数", "拓扑"),
    "contour_euler": ("由 RETR_TREE 轮廓树独立得到的 Euler 示性数，用于交叉核验。", "count", "整数", "拓扑"),
    "euler_consistent": ("图模型与轮廓树的 Euler 示性数是否一致。", "布尔", "{false,true}", "质检"),
    "cx": ("前景像素横坐标的算术均值 x̄=ΣxI/A。", "px", "掩膜局部坐标", "整体几何"),
    "cy": ("前景像素纵坐标的算术均值 ȳ=ΣyI/A。", "px", "掩膜局部坐标", "整体几何"),
    "normalized_cx": ("归一化横重心 ((x̄+0.5)/W)。", "无量纲", "实数，通常接近[0,1]", "整体几何"),
    "normalized_cy": ("归一化纵重心 ((ȳ+0.5)/H)。", "无量纲", "实数，通常接近[0,1]", "整体几何"),
    "axis_rad": ("二阶中心矩主轴方向 θ=atan2(2Cxy,Cxx−Cyy)/2。", "rad", "圆量，按模π解释", "整体方向"),
    "axis_reliability": ("主轴可靠度 (λ₁−λ₂)/(λ₁+λ₂)，近等轴时可信度低。", "无量纲", "[0,1]", "整体方向"),
    "axis_quality": ("依据主轴特征值及零方差标记给出的方向质量等级。", "等级", "离散等级", "质检"),
    "vertical_slant_deg": ("局部竖向切线统计得到的字形斜度，仅作独立描述。", "degree", "圆量，按模180°解释", "整体方向"),
    "vertical_weight": ("竖向切线斜度估计的有效弧长或权重。", "px 或权重", "非负实数", "整体方向"),
    "lambda_major": ("二阶中心矩矩阵较大特征值 λ₁。", "px²", "非负实数", "整体几何"),
    "lambda_minor": ("二阶中心矩矩阵较小特征值 λ₂。", "px²", "非负实数", "整体几何"),
    "eigenvector_major_x": ("主特征向量的 x 分量，方向符号不具书写意义。", "无量纲", "实数", "整体方向"),
    "eigenvector_major_y": ("主特征向量的 y 分量，方向符号不具书写意义。", "无量纲", "实数", "整体方向"),
    "hu1": ("由归一化中心矩组合得到的第1个 Hu 不变矩。", "无量纲", "保留有符号原值", "几何矩"),
    "hu2": ("由归一化中心矩组合得到的第2个 Hu 不变矩。", "无量纲", "保留有符号原值", "几何矩"),
    "hu3": ("由归一化中心矩组合得到的第3个 Hu 不变矩。", "无量纲", "保留有符号原值", "几何矩"),
    "hu4": ("由归一化中心矩组合得到的第4个 Hu 不变矩。", "无量纲", "保留有符号原值", "几何矩"),
    "hu5": ("由归一化中心矩组合得到的第5个 Hu 不变矩。", "无量纲", "保留有符号原值", "几何矩"),
    "hu6": ("由归一化中心矩组合得到的第6个 Hu 不变矩。", "无量纲", "保留有符号原值", "几何矩"),
    "hu7": ("由归一化中心矩组合得到的第7个 Hu 不变矩。", "无量纲", "保留有符号原值", "几何矩"),
    "scale": ("Fourier 归一化尺度 R，R²=mean|z−mean z|²，逐环独立计算。", "px", "正实数，零尺度退化", "整体轮廓"),
    "center_x": ("逐环去均值中心的 x 坐标，各环不回填到同一中心。", "px", "原图或掩膜坐标", "整体轮廓"),
    "center_y": ("逐环去均值中心的 y 坐标，各环不回填到同一中心。", "px", "原图或掩膜坐标", "整体轮廓"),
    "perimeter": ("闭合轮廓等弧长采样前的折线周长。", "px", "非负实数", "整体轮廓"),
    "source_vertex_count": ("去相邻重复点后用于闭合轮廓的原始顶点数。", "count", "非负整数", "整体轮廓"),
    "relative_rmse": ("重构点与原始归一化轮廓的相对均方根距离，平方等于遗漏能量比。", "无量纲", "非负实数", "整体轮廓"),
    "omitted_energy": ("截断重构未保留的 Fourier 能量占该环总能量的比例。", "无量纲", "[0,1]", "整体轮廓"),
    "projection_identity_error": ("重构恒等式两侧的绝对数值误差，用于算法校验。", "无量纲", "非负实数", "质检"),
    "parseval_error": ("Parseval 能量恒等式的绝对数值误差，用于算法校验。", "无量纲", "非负实数", "质检"),
    "identity_error": ("重构系数与归一化点列之间的恒等式误差。", "无量纲", "非负实数", "质检"),
    "pixel_rmse": ("恢复环中心和尺度后，以原图像素计的重构均方根距离。", "px", "非负实数", "整体轮廓"),
    "iou": "Intersection over Union，交集像素数除以并集像素数。",
    "low_1_4": ("1–4阶配对频率能量 eₙ=(|cₙ|²+|c₋ₙ|²)/Σₖ≠₀|cₖ|² 之和。", "无量纲", "[0,1]", "整体轮廓"),
    "mid_5_12": ("5–12阶配对频率能量之和，Nyquist 项按采样特例处理。", "无量纲", "[0,1]", "整体轮廓"),
    "high_above_12": ("高于12阶的配对频率能量之和。", "无量纲", "[0,1]", "整体轮廓"),
    "energy_total": ("去掉零频后保留的 Fourier 能量，归一化尺度下应接近1。", "无量纲", "非负实数", "整体轮廓"),
    "spectral_entropy_nats": ("以配对频率能量为分布计算的 Shannon 熵，使用自然对数。", "nats", "非负实数", "整体轮廓"),
    "spectral_entropy": ("频谱熵或其归一化版本，具体归一化分母由阶数范围确定。", "nats 或无量纲", "非负实数", "整体轮廓"),
    "order_at_90": ("累计能量首次达到90%的最低正频率阶。", "count", "正整数", "整体轮廓"),
    "order_at_95": ("累计能量首次达到95%的最低正频率阶。", "count", "正整数", "整体轮廓"),
    "order_at_99": ("累计能量首次达到99%的最低正频率阶。", "count", "正整数", "整体轮廓"),
    "largest_outer_perimeter_share": ("最大外环周长占全部外环周长之和的比例。", "无量纲", "[0,1]", "整体轮廓"),
    "power_slope": ("log能量对log阶数在线性区间的最小二乘斜率，零能量不参与对数拟合。", "无量纲", "实数", "频谱拟合"),
    "power_slope_ci_low": ("幂律斜率置信区间下界，区间不可用时不作幂律解释。", "无量纲", "实数", "频谱拟合"),
    "power_slope_ci_high": ("幂律斜率置信区间上界。", "无量纲", "实数", "频谱拟合"),
    "power_r_squared": ("幂律线性区间拟合的决定系数。", "无量纲", "通常[0,1]", "频谱拟合"),
    "exponential_slope": ("log能量对阶数的指数衰减对照斜率。", "1/order", "实数", "频谱拟合"),
    "delta_aic": ("幂律与指数模型的 AIC 差值，正负方向由列名定义。", "AIC", "实数", "频谱拟合"),
    "foreground_components": ("前景 8 邻域组件数。", "count", "非负整数", "拓扑"),
    "junction_pixels": ("骨架中邻接分叉像素的数目，交叉簇不拆成虚构连笔。", "count", "非负整数", "拓扑"),
    "junction_nodes": ("由相邻分叉像素聚合而成的图节点数。", "count", "非负整数", "拓扑"),
    "isolated_nodes": ("度为0的孤立骨架节点数。", "count", "非负整数", "拓扑"),
    "cycle_virtual_nodes": ("为描述纯闭环而显式加入的虚拟节点数。", "count", "非负整数", "拓扑"),
    "raw_edge_count": ("未修剪原始骨架图的边数 E。", "count", "非负整数", "拓扑"),
    "effective_edge_count": ("短叶边仅从有效指标中排除后的边数，原始路径仍保留。", "count", "非负整数", "拓扑"),
    "effective_node_count": ("有效图中的节点数 V。", "count", "非负整数", "拓扑"),
    "raw_graph_component_count": ("原始骨架图的连通分量数 C_graph。", "count", "正整数", "拓扑"),
    "effective_graph_component_count": ("有效骨架图的连通分量数。", "count", "正整数", "拓扑"),
    "raw_cycle_rank": ("原始图环路秩 E−V+C_graph。", "count", "非负整数", "拓扑"),
    "effective_cycle_rank": ("有效图环路秩 E−V+C_graph。", "count", "非负整数", "拓扑"),
    "raw_longest_component_length_share": ("原始图最长连通分量骨架长度占总长度比例。", "无量纲", "[0,1]", "拓扑"),
    "effective_longest_component_length_share": ("有效图最长连通分量长度占总长度比例。", "无量纲", "[0,1]", "拓扑"),
    "pruned_edge_count": ("仅从有效图排除、但仍保留原始坐标的短叶边数。", "count", "非负整数", "拓扑"),
    "length_px": ("骨架相邻像素按正交1、对角√2计长的分支长度。", "px", "非负实数", "局部曲线"),
    "local_width_px": ("分支像素上 2D 距离变换宽度的中位数。", "px", "非负实数", "局部宽度"),
    "length_over_width": ("分支长度与局部宽度之比，用于短叶边修剪判断。", "无量纲", "非负实数", "拓扑"),
    "closed": ("分支是否为无端点的闭环，只作图结构标记，不推断真实书写顺序。", "布尔", "{false,true}", "元数据"),
    "point_count": ("分支或轮廓路径中的点数。", "count", "非负整数", "元数据"),
    "sigma": ("高斯平滑尺度，以重采样后的点距为单位。", "sample", "非负实数", "局部曲率"),
    "kappa": ("有符号曲率 κ=(x′y″−y′x″)/v³，符号随遍历方向改变。", "1/px", "实数", "局部曲率"),
    "abs_kappa_median": ("|κ| 在有效弧段上的弧长加权中位数。", "1/px", "非负实数", "局部曲率"),
    "abs_kappa_p90": ("|κ| 在有效弧段上的弧长加权90分位数。", "1/px", "非负实数", "局部曲率"),
    "kappa_rms": ("κ 在有效弧段上的均方根值 sqrt(∫κ²ds/L)。", "1/px", "非负实数", "局部曲率"),
    "kappa_length_rms": ("无量纲曲率指标 κRMS·L，L 为当前有效弧长。", "无量纲", "非负实数", "局部曲率"),
    "kappa_width_rms": ("无量纲曲率指标 κRMS·w，w 为分支局部宽度中位数。", "无量纲", "非负实数", "局部曲率"),
    "peak_density": ("经死区和最小间距过滤的曲率峰值数除以有效弧长。", "1/px", "非负实数", "局部曲率"),
    "sign_changes": ("有效弧段内曲率越过正负死区的符号变化次数。", "count", "非负整数", "局部曲率"),
    "valid_length": ("去除速度不足、端部和无效区间后的有效弧段长度。", "px", "非负实数", "局部曲率"),
    "tangent_norm_max_error": ("切向量范数偏离1的最大数值误差。", "无量纲", "非负实数", "质检"),
    "normal_norm_max_error": ("法向量范数偏离1的最大数值误差。", "无量纲", "非负实数", "质检"),
    "normal_perpendicular_max_error": ("切向量与法向量点积绝对值的最大误差。", "无量纲", "非负实数", "质检"),
    "resultant_2": ("|M₂|，M₂=ΣΔs·exp(2iθ)/ΣΔs，θ 为模π无向切线角。", "无量纲", "[0,1]", "局部方向"),
    "resultant_4": ("四阶方向合向量 |M₄|。", "无量纲", "[0,1]", "局部方向"),
    "resultant_6": ("六阶方向合向量 |M₆|。", "无量纲", "[0,1]", "局部方向"),
    "dominant_direction": ("主方向 arg(M₂)/2，合向量弱于阈值时留空。", "rad", "[0,π)", "局部方向"),
    "direction_entropy": ("无向切线角分布的 Shannon 熵。", "nats", "非负实数", "局部方向"),
    "normalized_direction_entropy": ("方向熵除以 log(箱数)，用于不同箱数对照。", "无量纲", "[0,1]", "局部方向"),
    "horizontal_coverage": ("水平方向 ±20° 窗口内的有效弧长比例。", "无量纲", "[0,1]", "局部方向"),
    "vertical_coverage": ("竖直方向 ±20° 窗口内的有效弧长比例。", "无量纲", "[0,1]", "局部方向"),
    "outside_window_coverage": ("横竖预设窗口之外的有效弧长比例。", "无量纲", "[0,1]", "局部方向"),
    "total_absolute_curvature": ("连续有效弧段上的总绝对曲率 K=∫|κ|ds。", "rad 或无量纲", "非负实数", "局部弯曲"),
    "bending_energy": ("连续有效弧段上的弯曲能量 B=L∫κ²ds。", "无量纲", "非负实数", "局部弯曲"),
    "jerk_energy": ("连续有效弧段上的 J=L³∫(dκ/ds)²ds，对噪声敏感。", "无量纲", "非负实数", "局部弯曲"),
    "arc_chord_ratio": ("开放有效弧段弧长 L 除以端点弦长，近闭合时留空。", "无量纲", "不小于1", "局部弯曲"),
    "turn_concentration_top_10pct": ("弯曲贡献最高的10%弧段占总绝对弯曲量的比例。", "无量纲", "[0,1]", "局部弯曲"),
    "width_median": ("有效骨架样本上距离变换宽度 w≈2D 的中位数。", "px", "非负实数", "局部宽度"),
    "width_iqr": ("有效宽度样本的75分位与25分位之差。", "px", "非负实数", "局部宽度"),
    "width_mad": ("有效宽度样本相对其中位数的绝对偏差中位数。", "px", "非负实数", "局部宽度"),
    "width_relative_mad": ("宽度 MAD 除以宽度中位数，中位数为正时才有定义。", "无量纲", "非负实数", "局部宽度"),
    "width_over_box_diagonal": ("宽度中位数除以紧框对角线 D_box。", "无量纲", "非负实数", "局部宽度"),
    "curvature_width_spearman": ("分支内 |κ| 与宽度的 Spearman 秩相关，恒定量留空。", "无量纲", "[-1,1]", "局部宽度"),
    "width_sample_count": ("参与宽度统计的有效样本数。", "count", "非负整数", "局部宽度"),
    "top_ratio": ("紧框归一化后上部区域的前景质量占比。", "无量纲", "[0,1]", "内部结构"),
    "center_ratio": ("紧框归一化后中部区域的前景质量占比。", "无量纲", "[0,1]", "内部结构"),
    "bottom_ratio": ("紧框归一化后下部区域的前景质量占比。", "无量纲", "[0,1]", "内部结构"),
    "left_ratio": ("紧框归一化后左部区域的前景质量占比。", "无量纲", "[0,1]", "内部结构"),
    "middle_ratio": ("紧框归一化后中间区域的前景质量占比。", "无量纲", "[0,1]", "内部结构"),
    "right_ratio": ("紧框归一化后右部区域的前景质量占比。", "无量纲", "[0,1]", "内部结构"),
    "center_cell_emptiness": ("九宫格中心格留白指标，由中心格质量派生，越大表示中心留白越多。", "无量纲", "按上游定义", "内部结构"),
    "hole_area": ("孔洞面积，由规定孔洞区域像素计数得到。", "px²", "非负实数", "内部结构"),
    "hole_area_fraction": ("孔洞面积占规定前景与孔洞总面积的比例。", "无量纲", "[0,1]", "内部结构"),
    "component_count": ("空间结构使用的8邻域前景组件数，组件不等于偏旁。", "count", "非负整数", "内部结构"),
    "major_component_count": ("达到主要组件面积条件的组件数。", "count", "非负整数", "内部结构"),
    "max_major_component_distance": ("主要组件质心之间的最大归一化距离。", "无量纲", "非负实数", "内部结构"),
    "projection_sum_error": ("行或列投影与单位质量之间的绝对误差。", "无量纲", "非负实数", "质检"),
    "grid_sum_error": ("九宫格质量与单位质量之间的绝对误差。", "无量纲", "非负实数", "质检"),
    "actual": ("被预测样本的原始测量值 x。", "同原特征", "同原特征", "跨页统计"),
    "label_center": ("折内训练页按页等权得到的同标签中心 c_label。", "同原特征", "同原特征", "跨页统计"),
    "type_center": ("折内训练页按页等权得到的字符类型中心。", "同原特征", "同原特征", "跨页统计"),
    "label_scale": ("折内训练页同标签稳健尺度 s_label，MAD为零时采用预设IQR回退并标记。", "同原特征", "非负实数", "跨页统计"),
    "type_scale": ("折内训练页字符类型稳健尺度。", "同原特征", "非负实数", "跨页统计"),
    "abs_error": ("圆量取最短角差，其余量取 |x−c_label|。", "同原特征", "非负实数", "跨页统计"),
    "scaled_abs_error": ("绝对误差除以折内同标签尺度，尺度为零或不可用则留空。", "无量纲", "非负实数", "跨页统计"),
    "type_scaled_abs_error": ("绝对误差除以折内字符类型尺度。", "无量纲", "非负实数", "跨页统计"),
    "label_prediction_coverage": ("有可用的折内同标签中心的样本比例。", "无量纲", "[0,1]", "跨页统计"),
    "label_partial_r2": ("控制页面后标签效应对嵌套模型的 partial R²，不是个人辨识度。", "无量纲", "实数", "方差分解"),
    "page_partial_r2": ("控制标签后页面效应对嵌套模型的 partial R²。", "无量纲", "实数", "方差分解"),
    "mad_of_label_centres": ("各标签中心离散度的中位绝对偏差，用于特征稳定性描述。", "同原特征", "非负实数", "跨页统计"),
    "mad_of_label_centres_ci_low": ("标签中心 MAD 的页块 bootstrap 分位区间下界。", "同原特征", "实数", "区间估计"),
    "mad_of_label_centres_ci_high": ("标签中心 MAD 的页块 bootstrap 分位区间上界。", "同原特征", "实数", "区间估计"),
    "center": ("当前折训练页估计的标签或类型中心，连续量使用页中位数的中位数，圆量使用圆均值。", "同原特征", "同原特征", "跨页统计"),
    "same_label_cross_page_median_abs": ("同标签不同页样本配对绝对差值的中位数。", "同原特征", "非负实数", "跨页统计"),
    "different_label_same_page_median_abs": ("同页不同标签样本配对绝对差值的中位数。", "同原特征", "非负实数", "跨页统计"),
    "same_sample_perturbation_median_scaled": ("同样本处理扰动绝对变化除以同标签典型尺度的中位数，只表示测量敏感性。", "无量纲", "非负实数", "测量敏感性"),
}
EXACT = {key: (value if isinstance(value, tuple) else
               (value, "无量纲", "[0,1]", "整体轮廓"))
         for key, value in EXACT.items()}
for _index in range(1, 8):
    EXACT[f"hu{_index}_signed_log10"] = (
        f"第{_index}个 Hu 矩的符号对数 sign(h)·log10(1+|h|)，保留量级并避免符号丢失。",
        "无量纲对数", "实数", "几何矩")
    EXACT[f"hu{_index}_zero"] = (
        f"第{_index}个 Hu 矩是否为数值零，与原值及符号对数版同时保留。",
        "布尔", "{0,1}", "几何矩")
for _name, _definition in {
    "eta02": "二阶归一化中心矩 η02。",
    "eta11": "二阶归一化中心矩 η11。",
    "eta20": "二阶归一化中心矩 η20。",
    "eta03": "三阶归一化中心矩 η03。",
    "eta12": "三阶归一化中心矩 η12。",
    "eta21": "三阶归一化中心矩 η21。",
    "eta30": "三阶归一化中心矩 η30。",
}.items():
    EXACT[_name] = (_definition, "归一化矩", "实数", "几何矩")
EXACT.update({
    "perimeter": ("旧版基线轮廓周长，与 EXP02 的含孔总周长分列，不能未核口径直接合并。", "px", "非负实数", "整体轮廓"),
    "low": ("旧版 N=128 口径的1–4阶配对频率能量。", "无量纲", "[0,1]", "整体轮廓"),
    "mid": ("旧版 N=128 口径的5–12阶配对频率能量。", "无量纲", "[0,1]", "整体轮廓"),
    "high": ("旧版 N=128 口径的高于12阶配对频率能量。", "无量纲", "[0,1]", "整体轮廓"),
    "ring": ("样本内的轮廓环序号，与 sample_id 组成环外键。", "标识", "非负整数", "元数据"),
    "ring_id": ("画像接口中的轮廓环标识，与 EXP03 的原始 ring 序号对应。", "标识", "非负整数", "元数据"),
    "branch_id": ("样本内的骨架分支标识，与 edge_id 对应，不表示笔顺。", "标识", "非负整数", "元数据"),
    "edge_id": ("原始骨架图的边标识，修剪前后均保留。", "标识", "非负整数", "元数据"),
    "node_id": ("骨架图节点标识，交叉簇与虚拟节点均有明确类型。", "标识", "非负整数", "元数据"),
    "parent": ("RETR_TREE 中的父环序号，顶层外轮廓使用−1。", "标识", "整数或−1", "元数据"),
    "depth": ("轮廓树深度，偶数为外轮廓，奇数为孔。", "count", "非负整数", "整体轮廓"),
    "order": ("Fourier 截断保留的最大绝对阶数 K，满足 |n|≤K。", "count", "正整数", "整体轮廓"),
    "n": ("等弧长采样点数 N 或由表明确指定的计数支持。", "count", "正整数", "元数据"),
    "figure": ("图表文件名，用于连接 review_ids 与实际图件。", "标识", "字符串", "元数据"),
    "reviewer": ("人工或视觉复核来源标记，算法输出与人工判断分别记录。", "标识", "字符串", "元数据"),
    "ledger_sha256": ("来源账本摘要，用于追溯样本审计链，不作为字形特征。", "SHA-256", "十六进制字符串", "元数据"),
    "endpoints": ("骨架中度为1的端点数。", "count", "非负整数", "拓扑"),
    "branches": ("骨架图当前口径下的分支数，原始与有效值分列。", "count", "非负整数", "拓扑"),
    "isolated": ("孤立骨架节点或孤立样本标记，按所在表区分计数与布尔。", "count或布尔", "非负整数或布尔", "拓扑"),
    "usable": ("旧版分支或轮廓是否可进入对应特征计算的质量标记。", "布尔", "{0,1,false,true}", "质检"),
    "median_abs_k": ("旧版可用分支上 |κ| 的汇总中位数，保留作历史对照。", "1/px", "非负实数", "局部曲率"),
    "min_k": ("旧版分支曲率序列的最小有符号值 κ，受遍历方向影响。", "1/px", "实数", "局部曲率"),
    "max_k": ("旧版分支曲率序列的最大有符号值 κ，受遍历方向影响。", "1/px", "实数", "局部曲率"),
    "valid": ("当前样本或记录是否满足对应算法的有效条件。", "布尔", "{0,1,false,true}", "质检"),
    "pruned": ("短叶边是否仅从有效图排除，原始边和路径仍保留。", "布尔", "{0,1,false,true}", "拓扑"),
    "prunable": ("边是否满足可修剪的短叶边及局部宽度条件。", "布尔", "{0,1,false,true}", "拓扑"),
    "included_raw": ("分支是否包含在未修剪原始图中。", "布尔", "{0,1,false,true}", "拓扑"),
    "included_effective": ("分支是否包含在修剪后的有效图中。", "布尔", "{0,1,false,true}", "拓扑"),
    "contour_tree_source": ("轮廓树来源标记，区分 EXP03 交叉核验与独立回退计算。", "标识", "字符串", "元数据"),
    "contour_tree_matches": ("图拓扑与轮廓树的组件和孔数是否一致。", "布尔", "{false,true,None}", "质检"),
    "contour_ring_count": ("由 EXP03 轮廓树得到的该样本总环数。", "count", "非负整数", "整体轮廓"),
    "topology_euler_checked": ("空间结构计算独立核验的 Euler 示性数。", "count", "整数", "拓扑"),
})

PREFIXES = (
    "legacy_", "curvature_", "orientation_", "bending_", "stroke_",
    "spectrum_", "topology_", "fourier_", "branch_width_",
)
RULES = tuple((re.compile(pattern), spec) for pattern, spec in (
    (r"(^|_)(rmse|relative_rmse)", ("截断 Fourier 重构相对均方根误差，按采样点数 N 和保留阶数 K 区分。", "无量纲", "非负实数", "整体轮廓")),
    (r"(low_1_4|mid_5_12|high_above_12|spectral_entropy|order_at_)", ("由配对频率能量 eₙ 计算的频带能量、熵或累计能量阶。", "无量纲或nats", "非负实数", "整体轮廓")),
    (r"(hu[1-7]|eta[0-9]{2})", ("由归一化中心矩得到的 Hu 不变量或中心矩分量，原值与变换版分列。", "无量纲或归一化矩", "实数", "几何矩")),
    (r"(perimeter|length|raw_length)", ("规定路径或轮廓的累积折线弧长，保留原图像素尺度。", "px", "非负实数", "几何或局部曲线")),
    (r"(area)", ("以前景像素计数 A=ΣI 为基础的面积量，面积比另由列名约束。", "px²或无量纲", "非负实数", "整体几何")),
    (r"(width|stroke)", ("精确掩膜距离变换或其沿弧长汇总得到的宽度近似 w≈2D，不表示真实笔压。", "px", "非负实数", "局部宽度")),
    (r"(height|diagonal|radius|center_[xy]|translation_[xy])", ("原图或明确归一化坐标下的长度、中心和平移量。", "px或归一化", "实数", "几何或对齐")),
    (r"(kappa|curv|bend|jerk|arc_chord|frenet)", ("在无歧义骨架分支的连续有效弧段上由 κ=(x′y″−y′x″)/v³ 派生的曲率或积分量。", "1/px或无量纲", "实数", "局部曲率")),
    (r"(resultant|moment_[246]_|direction|angle|axis_rad|slant|rotation|phase)", ("由切线、主轴或对齐变换得到的圆量，按模π或模2π及具体列定义解释。", "rad或degree", "圆量", "局部方向")),
    (r"(entropy|concentration|turn)", ("由规定弧长或频率质量分布计算的熵或集中度。", "nats或无量纲", "非负实数", "分布形状")),
    (r"(hole|euler|component|endpoint|junction|branch_count|node_count|edge_count|cycle_rank|degree|isolated|pruned)", ("由前景8邻域、背景4邻域、轮廓树或骨架图得到的离散拓扑量。", "count或布尔", "整数或布尔", "拓扑")),
    (r"(grid|projection|top_ratio|bottom_ratio|left_ratio|right_ratio|middle_ratio|center_ratio|center_cell|emptiness)", ("由归一化行列投影或九宫格质量分配得到的空间分布量，九格质量之和为1。", "无量纲", "质量比通常在[0,1]", "内部结构")),
    (r"(bezier|control|dtw|procrustes|alignment|cyclic_shift|reversed|determinant)", ("曲线对齐、三次Bézier拟合或DTW匹配记录，只作统计表示，不表示真实笔顺。", "按列为归一化坐标、rad或count", "实数或布尔", "曲线族")),
    (r"(cluster|silhouette|ari|medoid|k)", ("按页和标签分层且按页重抽样得到的聚类或稳定性统计，不强行解释为离散书写状态。", "count或无量纲", "实数", "曲线族统计")),
    (r"(covariance|loading|score|explained|pc[0-9]|eigen|abs_cosine|subspace)", ("PCA载荷、得分、协方差或子空间稳定性统计，主成分符号按预设规则对齐。", "平方单位、无量纲或得分", "实数", "融合统计")),
    (r"(bootstrap|ci_low|ci_high|interval|valid_runs|multiplicit)", ("以训练页为整块重采样得到的区间、有效次数或页重数，保留重复页。", "同估计量或count", "实数或整数", "区间估计")),
    (r"(p_value|p_label|p_page|p_fdr|f_label|f_page|partial_r2|rss|ss_|df_|residual_variance|rank_full)", ("交叉效应或FDR校验统计，固定效应报告partial SS/R²而不冒称ICC。", "按检验统计量", "实数", "方差分解")),
    (r"(median|mean|variance|mad|iqr|q[0-9]+|quantile)", ("按明确分组和权重计算的分布统计量，页内标签与跨页页等权口径分列。", "同原特征", "实数", "统计汇总")),
    (r"(sample|pages|labels|count|_n$|^n$|pairs|components|rank|rows)", ("规定分组下的样本、页面、标签、配对或模型秩等计数支持。", "count", "非负整数", "统计支持")),
    (r"(valid|usable|eligible|covered|unseen|changed|failed|matched|consistent|supported|overlap|status)", ("有效性、覆盖、一致性或算法状态标记，不以0替代原始缺失。", "布尔或离散状态", "{0,1,false,true}或状态字符串", "质检")),
    (r"(method|comparison|kind|family|layer|group|fold|feature|source|reason|action|selection|aggregation|weighting|standardization|scale_source|interval_tier|definition_status)", ("分组、方法、状态或来源字段，用于限定估计口径和外键连接。", "标识", "离散字符串", "元数据")),
    (r"(path|array|key|index|json|ids|manifest)", ("数组键、文件路径或可序列化成员清单，用于外键和图表来源追溯。", "标识", "字符串或JSON", "元数据")),
))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _write_json(path: Path, value) -> None:
    _write_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def _safe_relative(run: Path, relative: str) -> Path:
    if not relative or Path(relative).is_absolute():
        raise ValueError(f"unsafe artifact path {relative!r}")
    candidate = (run / relative).resolve()
    root = run.resolve()
    if candidate != root and root not in candidate.parents:
        raise ValueError(f"artifact escapes run root {relative!r}")
    return candidate


def _load_whitelist(run: Path):
    path = run / "inputs/train_ids.csv"
    if not path.is_file():
        raise FileNotFoundError("inputs/train_ids.csv is missing")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    required = {"sample_id", "page_id", "label", "character_type", "split", "bounding_box"}
    if not rows or not required <= set(rows[0]):
        raise ValueError("training whitelist schema or row count is invalid")
    metadata = {}
    for row in rows:
        sid, page = row["sample_id"], row["page_id"]
        if not sid or sid in metadata:
            raise ValueError(f"duplicate or empty training ID {sid!r}")
        if row["split"] != "train" or page in HOLDOUT:
            raise ValueError(f"holdout or invalid split in training whitelist {sid}")
        metadata[sid] = row
    run_info = _read_json(run / "run.json")
    pages = sorted({row["page_id"] for row in rows})
    if (run_info.get("train_samples") != len(rows) or
            run_info.get("train_pages") != pages):
        raise ValueError("run metadata does not match the training whitelist")
    if set(run_info.get("holdout_pages_not_analyzed", HOLDOUT)) != HOLDOUT:
        raise ValueError("holdout metadata differs from the frozen split")
    return rows, metadata, pages, run_info


def _verify_manifests(run: Path, config_hash: str):
    verified, drift = {}, []
    for experiment in EXPERIMENTS:
        marker_path = run / experiment / "done.json"
        if not marker_path.is_file():
            raise ValueError(f"required experiment {experiment} has no done.json")
        marker = _read_json(marker_path)
        if marker.get("status") != "passed" or marker.get("config_sha256") != config_hash:
            raise ValueError(f"completion marker is not passed for the current config: {experiment}")
        for record in marker.get("outputs", []):
            relative = record["path"]
            path = _safe_relative(run, relative)
            if not path.is_file():
                raise FileNotFoundError(f"sealed output missing {relative}")
            if path.stat().st_size != record["bytes"] or _sha256(path) != record["sha256"]:
                raise ValueError(f"sealed output changed {relative}")
            verified[relative] = {**record, "experiment": experiment,
                                  "manifest": f"{experiment}/done.json"}
        for record in marker.get("code", []):
            path = Path(__file__).parent / record["path"]
            current = _sha256(path) if path.is_file() else ""
            if current != record["sha256"]:
                drift.append({"experiment": experiment, "path": record["path"],
                              "recorded": record["sha256"], "current": current,
                              "action": "review affected stages; unrelated later modules are not automatic failures"})
        for relative in REQUIRED[experiment] + COMMON_OUTPUTS:
            if not (run / experiment / relative).is_file():
                raise FileNotFoundError(f"required artifact missing {experiment}/{relative}")
    # Every file below a completed experiment must be sealed by its marker.
    for experiment in EXPERIMENTS:
        for path in (run / experiment).rglob("*"):
            if not path.is_file() or path.name == "done.json":
                continue
            relative = path.relative_to(run).as_posix()
            if relative not in verified:
                raise ValueError(f"unsealed experiment artifact {relative}")
    return verified, drift


def _verify_validation(run: Path):
    for relative in VALIDATION_FILES:
        if not (run / relative).is_file():
            raise FileNotFoundError(f"required validation artifact missing {relative}")
    lock = _read_json(run / "validation/lock.json")
    plan = _read_json(run / "validation/validation_plan.json")
    if (lock.get("status") != "locked" or lock.get("validation_executed") is not False or
            plan.get("status") != "locked_not_executed" or
            plan.get("validation_executed") is not False):
        raise ValueError("validation plan/lock is not closed and unexecuted")
    if lock.get("training_run") != run.name or plan.get("training_run") != run.name:
        raise ValueError("validation lock belongs to another run")
    if lock.get("holdout_features_analyzed") != 0 or plan.get("holdout_features_analyzed") != 0:
        raise ValueError("holdout feature analysis recorded in validation artifacts")
    if lock["plan_sha256"] != _sha256(run / "validation/validation_plan.json"):
        raise ValueError("validation plan changed")
    if lock["locked_files_sha256"] != _sha256(run / "validation/locked_files.csv"):
        raise ValueError("locked file list changed")
    count = 0
    with (run / "validation/locked_files.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            path = _safe_relative(run, row["path"])
            if (not path.is_file() or path.stat().st_size != int(row["bytes"]) or
                    _sha256(path) != row["sha256"]):
                raise ValueError(f"locked training artifact changed {row['path']}")
            count += 1
    for record in lock.get("code", []):
        path = Path(__file__).parent / record["path"]
        if not path.is_file() or _sha256(path) != record["sha256"]:
            raise ValueError(f"locked code changed {record['path']}")
    return lock, count


def _validate_csv(path: Path, run: Path, metadata, training_pages):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header {path.relative_to(run)}")
        columns = list(reader.fieldnames)
        if len(columns) != len(set(columns)):
            raise ValueError(f"duplicate CSV columns {path.relative_to(run)}")
        count = 0
        for row in reader:
            count += 1
            sid = (row.get("sample_id") or "").strip()
            if sid and not sid.startswith("__"):
                expected = metadata.get(sid)
                if expected is None:
                    raise ValueError(f"non-training sample ID {sid} in {path.relative_to(run)}")
                if row.get("split") not in (None, "", "train"):
                    raise ValueError(f"non-training split for {sid}")
                if row.get("page_id") not in (None, "", expected["page_id"]):
                    raise ValueError(f"page metadata mismatch for {sid}")
                if row.get("label") not in (None, "", expected["label"]):
                    raise ValueError(f"label metadata mismatch for {sid}")
                if row.get("character_type") not in (None, "", expected["character_type"]):
                    raise ValueError(f"type metadata mismatch for {sid}")
            for key in ("page_id", "held_page"):
                page = (row.get(key) or "").strip()
                if page in HOLDOUT:
                    raise ValueError(f"holdout page reference {page} in {path.relative_to(run)}")
                if page.startswith("MESO_") and page not in training_pages:
                    raise ValueError(f"unknown MESO page {page} in {path.relative_to(run)}")
    return {"path": path.relative_to(run).as_posix(), "rows": count, "columns": columns}


def _logical_path(relative: str) -> str:
    relative = re.sub(r"models/(global_shape|local|combined|reduced)/(full_train|MESO_[0-9]{3})/",
                      r"models/<group>/<fold>/", relative)
    return relative


def _experiment_for_path(relative: str) -> str:
    first = relative.split("/", 1)[0]
    return first if first in EXPERIMENTS or first == "baseline" else "run"


def _granularity(experiment: str, relative: str) -> str:
    name = Path(relative).name
    if "/models/" in relative or name in {"loadings.csv", "scores.csv", "page_scores.csv",
                                           "explained_variance.csv"}:
        return "逐折模型统计，禁止把不同折当作独立样本合并"
    if experiment == "exp12_fusion":
        if name == "predictions.csv":
            return "17次留一训练页预测，按覆盖、失配和未见标签分别汇总"
        if name == "distances.csv":
            return "同字跨页、同页异字和同样本扰动分别配对，保留配对数与反例"
        if name == "variance_components.csv":
            return "固定效应嵌套模型partial SS/R²，不解释为ICC"
        if name in {"bootstrap_intervals.csv", "pca_bootstrap.csv"}:
            return "训练页整块重采样，保留重复页重数和有效次数"
        if name == "feature_evidence.csv":
            return "测量可靠性、同字重复性、跨类别一致性分别估计与排名，不计算总分"
    if name in {"label_page.csv", "eligibility.csv"}:
        return "页内同标签等样本权，跨页等页权，单例页不估计页内方差"
    if "ring" in name or name in {"rings.csv", "ring_energy.csv", "reconstruction_errors.csv", "raster_iou.csv"}:
        return "逐环保留，EXP12仅N=512外环按中位数和90分位聚合"
    if "branch" in name or name in {"nodes.csv", "edges.csv", "orientation.csv",
                                     "histograms.csv", "scale_comparison.csv", "scale_errors.csv"}:
        return "逐分支保留，EXP12主尺度按分支中位数和90分位聚合，不跨缺口插值"
    if name == "sensitivity.csv":
        return "同样本配对处理扰动，只用于测量敏感性，不作为书写变化"
    if experiment == "exp14_profile":
        return "训练页特征接口，折内中心与尺度独立保存，缺失不填补"
    return "逐样本原值，跨页统计先求同标签页中位数再按页等权汇总"


def _scale_for(experiment: str, name: str, family: str) -> str:
    if family in {"整体轮廓", "频谱拟合"}:
        return "逐环RMS半径归一化，N=128/256/512分列，插值不增加原图信息"
    if family in {"局部曲率", "局部弯曲", "局部方向", "局部宽度", "曲线族"}:
        return "数学坐标(x,−y)，回贴逆变换(x,−y)，σ以采样点计并另记像素尺度"
    if family in {"跨页统计", "方差分解", "区间估计", "融合统计", "测量敏感性"}:
        return "保留原量纲，另有按折内标签中心/MAD标准化版本，禁止全数据先标准化"
    if experiment in {"exp01_qc", "exp02_geometry", "exp05_topology", "exp11_layout"}:
        return "原图像素坐标，原点左上，x向右，y向下，归一化量另列"
    return "原图像素与明确归一化尺度并存，不做旋转、镜像或各向异性拉伸"


def _valid_for(experiment: str) -> str:
    return {
        "exp01_qc": "冻结的verified训练掩膜，分项资格独立标记，扰动仅用于质检",
        "exp02_geometry": "eligible_geometry且面积、矩和特征值可计算，零方差方向单列",
        "exp03_fourier": "eligible_fourier、轮廓status=ok且R>0，点轮廓和退化环单列",
        "exp04_spectrum": "存在可用逐环频谱，零能量不取对数，幂律区间需满足拟合条件",
        "exp05_topology": "eligible_topology，图Euler与轮廓树交叉核验，原始图始终保留",
        "exp06_curvature": "eligible_curvature、status=ok且valid_length>0，短分支和速度过低排除",
        "exp07_orientation": "存在正权重有效切向弧段，合向量过弱时主方向缺失",
        "exp08_bending": "至少一个连续有效弧段，缺口两侧分别积分，禁止跨缺口插值",
        "exp09_width": "有效宽度样本存在，端部和交点按0/0.5/1.5倍局部宽度分别过滤",
        "exp10_curves": "质量通过的开放或闭环分支，大拟合误差保留为反例，不强行归类",
        "exp11_layout": "布局成功且投影/九格质量守恒，组件数与EXP05一致",
        "exp12_fusion": "逐特征有效N、标签页数和样本门槛均满足，所有参数在当前折内拟合",
        "exp14_profile": "训练特征接口可用，折内资格与尺度独立，未执行留出验证",
    }.get(experiment, "运行白名单内且对应上游分项有效")


def _missing_for(experiment: str) -> str:
    return {
        "exp01_qc": "无精确掩膜、分项不可用或复核疑点，见failed/exceptions，不以0替代",
        "exp02_geometry": "零面积、零方差或近等轴时相应方向和矩缺失并保留标记",
        "exp03_fourier": "点轮廓、零尺度、退化环或采样失败，见exceptions和failed",
        "exp04_spectrum": "零能量、无有效线性区间或跨采样密度不可比，放弃幂律解释",
        "exp05_topology": "无可用骨架、图或轮廓树不一致时隔离依赖项，原始图不删除",
        "exp06_curvature": "短于12px、速度过低、端部裁剪后无有效弧段，保持NaN和缺口",
        "exp07_orientation": "无有效切向弧段或合向量过弱，主方向缺失而非置零",
        "exp08_bending": "无连续有效弧段，J受噪声影响时标证据不足",
        "exp09_width": "无有效宽度样本或曲率/宽度恒定，相关系数缺失而非置零",
        "exp10_curves": "零尺度、拟合误差过大或聚类不稳定，保留反例和连续变化",
        "exp11_layout": "布局失败或质量守恒不成立，见failed，不以其他样本填补",
        "exp12_fusion": "上游缺失、覆盖不足、零尺度、完整案例淘汰或模型失败，见missingness",
        "exp14_profile": "原始缺失、折内标签不合格或尺度为零分别由掩码表示，z=0仅在零尺度约定下出现",
    }.get(experiment, "上游无效或失败，保留缺失原因，不填零")


def _unit_range_for(name: str, definition: str, fallback_unit: str, fallback_range: str):
    lowered = name.lower()
    if any(token in lowered for token in ("_deg", "degree")):
        return "degree", "圆量，按模180°解释"
    if any(token in lowered for token in ("angle", "direction", "axis_rad", "rotation_rad", "phase")):
        return "rad", "圆量，按列定义的模π或模2π区间"
    if "entropy" in lowered:
        return "nats", "非负实数"
    if any(token in lowered for token in ("relative_rmse", "rmse", "iou", "fill", "ratio", "fraction", "coverage", "share", "reliability", "silhouette", "concentration")):
        return "无量纲", "实数，比例量通常在[0,1]，以数学定义约束"
    if any(token in lowered for token in ("_px", "perimeter", "length", "width", "height", "radius", "translation")):
        return "px", "实数，长度和宽度为非负"
    if "area" in lowered and "relative" not in lowered:
        return "px²或由定义指定的面积比", "非负实数"
    if any(token in lowered for token in ("spearman", "correlation", "cosine", "loading")):
        return "无量纲", "相关系数在[-1,1]，载荷按PCA符号约定"
    return fallback_unit, fallback_range


def _base_name(column: str) -> str:
    base = column
    for prefix in PREFIXES:
        if base.startswith(prefix):
            base = base[len(prefix):]
            break
    return base


def _field_entry(experiment: str, relative: str, column: str, algorithm_version: str):
    name = _base_name(column)
    exact = EXACT.get(column) or EXACT.get(name)
    definition_status = "exact" if exact else "pattern_linked"
    if exact:
        definition, unit, value_range, family = exact
    else:
        definition = unit = value_range = family = None
        for pattern, spec in RULES:
            if pattern.search(name):
                definition, unit, value_range, family = spec
                break
        if definition is None:
            definition_status = "review_required"
            family = "待复核上游量"
            definition = (
                f"列 `{column}` 为该表中的分组统计或元数据值，基名识别为 `{name}`。"
                "当前规则不能唯一给出其几何定义，因此只保留其外键和统计位置，不作物理解释，待人工复核。")
            unit = "未解析"
            value_range = "未知，保留原值"
    unit, value_range = _unit_range_for(name, definition, unit, value_range)
    if name != column:
        definition = f"带来源前缀或聚合后缀的列 `{column}`。{definition}"
    field_type = "metadata" if column in META else "measurement"
    if any(token in column.lower() for token in ("status", "reason", "action", "path", "_key", "json", "method", "selection")):
        field_type = "metadata"
    elif Path(relative).name in {"failed.csv", "exceptions.csv", "missingness.csv", "fit_diagnostics.csv"}:
        field_type = "quality_or_diagnostic"
    elif Path(relative).name in {"label_page.csv", "eligibility.csv", "predictions.csv", "distances.csv",
                                  "variance_components.csv", "bootstrap_intervals.csv", "feature_evidence.csv",
                                  "ablation.csv", "clipping.csv", "loadings.csv", "scores.csv", "page_scores.csv"}:
        field_type = "statistic"
    return {
        "key": f"{_logical_path(relative)}::{column}",
        "experiment": experiment,
        "table": _logical_path(relative),
        "tables": [relative],
        "column": column,
        "field_type": field_type,
        "family": family,
        "definition_status": definition_status,
        "mathematical_definition": definition,
        "unit": unit,
        "scale": _scale_for(experiment, name, family),
        "range": value_range,
        "aggregation": _granularity(experiment, relative),
        "valid_condition": _valid_for(experiment),
        "missing_reason": _missing_for(experiment),
        "algorithm_version": algorithm_version,
    }


def _current_algorithm_version(experiment: str):
    modules = OWNER_MODULES.get(experiment, ("profile_common.py",))
    hashes = []
    for name in modules:
        path = Path(__file__).parent / name
        hashes.append(f"{name}@{_sha256(path)[:12]}" if path.is_file() else f"{name}@missing")
    return "meso_profile_v1/" + "+".join(hashes)


def _build_dictionary(run: Path, schemas, run_info, config_hash):
    grouped = defaultdict(list)
    for schema in schemas:
        experiment = _experiment_for_path(schema["path"])
        grouped[experiment, _logical_path(schema["path"])].append(schema)
    fields = []
    for (experiment, logical), members in sorted(grouped.items()):
        columns = dict.fromkeys(column for member in members for column in member["columns"])
        algorithm_version = _current_algorithm_version(experiment)
        for column in columns:
            entry = _field_entry(experiment, logical, column, algorithm_version)
            entry["tables"] = [member["path"] for member in members if column in member["columns"]]
            fields.append(entry)
    counts = Counter(row["definition_status"] for row in fields)
    unresolved = [{"key": row["key"], "column": row["column"], "table": row["table"]}
                  for row in fields if row["definition_status"] == "review_required"]
    return {
        "version": VERSION,
        "status": "training_page_exploratory",
        "run_id": run.name,
        "generated_utc": datetime.now().astimezone().isoformat(),
        "config_sha256": config_hash,
        "source_checkpoint": run_info.get("checkpoint"),
        "training_scope": {
            "samples": run_info["train_samples"], "pages": run_info["train_pages"],
            "holdout_pages_metadata_only": sorted(HOLDOUT),
            "holdout_features_analyzed": 0,
        },
        "coordinate_conventions": {
            "image": "original page upper-left; x right, y down; bounding boxes half-open",
            "signed_curve": "(x,−y) for EXP06–09; inverse is (x,−y)",
            "fourier": "each ring has its own centre and RMS scale; phase is not aligned",
            "normalization": "uniform scale only; no rotation, reflection or anisotropic stretch in primary features",
        },
        "aggregation_conventions": {
            "glyph": "one vote per glyph; rings and branches are not independent glyphs",
            "page": "median within label×page, then equal-page-weight summaries across pages",
            "validation": "centres, eligibility, scales, clipping and PCA are refitted inside each left-training-page-out fold",
            "missing": "NaN, blank and failure flags remain distinct from numeric zero",
            "curve_order": "branch traversal and statistical means are not writing trajectories",
        },
        "algorithm_version": "meso_profile_v1",
        "tables": schemas,
        "fields": fields,
        "review": {
            "definition_status_counts": dict(sorted(counts.items())),
            "review_required_count": len(unresolved),
            "review_required": unresolved,
            "note": "review_required columns are indexed but have no invented physical interpretation",
        },
        "limitations": [
            "仅有个人样本，结论限于个人稳定性和变异，不证明人群独有。",
            "留出页、跨课程和独立验证未执行，验证计划仅封版。",
            "扫描图不能恢复真实笔顺、速度、压力或交叉处落笔方向。",
            "页面效应可能混入章节、笔具、纸张、扫描和抽样差异。",
        ],
    }


def _markdown_cell(value) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _dictionary_report(dictionary) -> str:
    lines = [
        "# 数学特征字典审阅稿",
        "",
        f"运行编号 `{dictionary['run_id']}`，状态为 `{dictionary['status']}`。",
        f"共索引 {len(dictionary['tables'])} 张 CSV 表，登记 {len(dictionary['fields'])} 个唯一逻辑字段。",
        "定义状态计数为 `" + json.dumps(dictionary["review"]["definition_status_counts"],
                                         ensure_ascii=False) + "`。",
        "标记为 `review_required` 的列已保留位置，但未编造几何含义，需在正式文档中人工补齐。",
        "",
        "## 统一口径",
        "",
        "- 原图坐标原点在左上，x 向右，y 向下。带符号曲线使用 (x,−y)，回贴仍用同一逆变换。",
        "- 每个字形只投一次票。环和分支先逐项保留，跨页统计按同标签页中位数和页等权口径聚合。",
        "- 所有中心、尺度、资格、截断和 PCA 参数均在各训练折内拟合。缺失不填零。",
        "- 逐字段的单位、有效条件和缺失原因见下表及 `feature_dictionary.json`。",
        "",
        "## 待人工复核字段",
        "",
    ]
    unresolved = dictionary["review"]["review_required"]
    lines.extend([f"- `{item['key']}`" for item in unresolved] or ["- 无。"])
    grouped = defaultdict(list)
    for field in dictionary["fields"]:
        grouped[field["experiment"], field["table"]].append(field)
    lines.extend(["", "## 逐表字段", ""])
    for (experiment, table), fields in sorted(grouped.items()):
        lines.extend([
            f"### `{experiment}/{table}`", "",
            "|字段|类型|数学定义|单位|尺度|范围|聚合|有效条件|缺失原因|状态|",
            "|---|---|---|---|---|---|---|---|---|---|",
        ])
        for field in fields:
            values = [field["column"], field["field_type"], field["mathematical_definition"],
                      field["unit"], field["scale"], field["range"], field["aggregation"],
                      field["valid_condition"], field["missing_reason"], field["definition_status"]]
            lines.append("|" + "|".join(_markdown_cell(value) for value in values) + "|")
        lines.append("")
    lines.extend([
        "## 解释边界", "",
        *[f"- {item}" for item in dictionary["limitations"]],
        "",
        "本文件是运行产物的审阅稿。正式文档还需结合原生视觉检查和 EXP12 反例逐项复核，不能把算法输出直接当作个人独有特征。",
    ])
    return "\n".join(lines) + "\n"


def _role(relative: str) -> str:
    path = Path(relative)
    if relative in {"config.json", "run.json", "environment.json"}:
        return "run_configuration"
    if relative.startswith("inputs/"):
        return "training_input_metadata"
    if relative.startswith("validation/"):
        return "validation_lock"
    if relative.startswith("checks/"):
        return "quality_check"
    if relative.startswith("reports/"):
        return "report"
    if path.name in {"failed.csv", "exceptions.csv"}:
        return "failure_ledger"
    if path.suffix == ".png":
        return "figure"
    if path.suffix == ".json" and path.parent.name == "figures":
        return "figure_provenance"
    if path.suffix == ".npz":
        return "dense_array"
    if path.suffix == ".csv":
        return "sample_ring_branch_or_statistic_table" if "tables" in path.parts else "table"
    if path.suffix in {".md"}:
        return "report"
    return "artifact"


def _source_for(relative: str, verified: dict) -> str:
    if relative in verified:
        record = verified[relative]
        return f"{record['manifest']}#outputs"
    if relative.startswith("inputs/"):
        return "frozen source identified by run.json and inputs/checksums.csv; no source image opened"
    if relative in {"feature_dictionary.json", "dictionary_report.md"}:
        return "src/profile_index.py"
    return "training run"


def _file_record(path: Path, run: Path, verified: dict):
    relative = path.relative_to(run).as_posix()
    return {
        "path": relative, "role": _role(relative), "source": _source_for(relative, verified),
        "bytes": path.stat().st_size, "sha256": _sha256(path),
        "sealed_by_experiment": relative in verified,
    }


def _validate_figures(run: Path):
    missing = []
    for path in run.rglob("*.png"):
        relative = path.relative_to(run).as_posix()
        if relative.split("/", 1)[0] in MUTABLE_ROOTS:
            continue
        if not path.with_suffix(".json").is_file():
            missing.append(relative)
    if missing:
        raise ValueError(f"figures without same-name JSON provenance: {missing}")


def finalize(run):
    """Verify A–E artifacts and write the dictionary, review draft and index."""
    run = Path(run).resolve()
    if not run.is_dir():
        raise FileNotFoundError(run)
    for name in ("config.json", "run.json", "environment.json", "progress.json"):
        if not (run / name).is_file():
            raise FileNotFoundError(f"required run metadata missing {name}")
    whitelist, metadata, training_pages, run_info = _load_whitelist(run)
    config_hash = _sha256(run / "config.json")
    verified, code_drift = _verify_manifests(run, config_hash)
    lock, locked_count = _verify_validation(run)
    _validate_figures(run)
    schemas = []
    for experiment in EXPERIMENTS:
        for path in sorted((run / experiment).rglob("*.csv")):
            if "tables" not in path.relative_to(run / experiment).parts:
                continue
            schema = _validate_csv(path, run, metadata, training_pages)
            schema["experiment"] = experiment
            schema["sha256"] = _sha256(path)
            schemas.append(schema)
    for path in sorted((run / "baseline").rglob("*.csv")):
        if "tables" in path.relative_to(run / "baseline").parts:
            schema = _validate_csv(path, run, metadata, training_pages)
            schema["experiment"] = "baseline"
            schema["sha256"] = _sha256(path)
            schemas.append(schema)
    # Reject accidental raw-manufactcript copies and holdout-named images.  PNGs
    # produced from whitelisted training masks remain allowed and are never decoded.
    for path in run.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(run).as_posix()
        if relative.split("/", 1)[0] in MUTABLE_ROOTS:
            continue
        if path.suffix.lower() in IMAGE_SUFFIXES:
            raise ValueError(f"raw manuscript image must not enter the analysis run: {relative}")
        if path.suffix.lower() == ".png" and any(token in path.name for token in HOLDOUT):
            raise ValueError(f"holdout-named image cannot be indexed: {relative}")
    dictionary = _build_dictionary(run, schemas, run_info, config_hash)
    _write_json(run / "feature_dictionary.json", dictionary)
    _write_text(run / "dictionary_report.md", _dictionary_report(dictionary))
    files = []
    excluded = Counter()
    for path in sorted(run.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(run).as_posix()
        first = relative.split("/", 1)[0]
        if first in MUTABLE_ROOTS:
            excluded[first] += 1
            continue
        if path.name == "done.json":
            excluded["done.json"] += 1
            continue
        if relative in MUTABLE_FILES:
            excluded[relative] += 1
            continue
        if path.suffix == ".tmp":
            excluded["temporary"] += 1
            continue
        files.append(_file_record(path, run, verified))
    code = []
    for path in sorted(Path(__file__).parent.glob("*.py")):
        code.append({"path": f"src/{path.name}", "sha256": _sha256(path)})
    completion = []
    for experiment in EXPERIMENTS:
        marker = _read_json(run / experiment / "done.json")
        completion.append({
            "experiment": experiment, "status": marker["status"],
            "finished_utc": marker.get("finished_utc"),
            "outputs": len(marker.get("outputs", [])), "inputs": len(marker.get("inputs", [])),
            "marker": f"{experiment}/done.json",
            "marker_sha256": _sha256(run / experiment / "done.json"),
        })
    index = {
        "version": VERSION, "run_id": run.name,
        "generated_utc": datetime.now().astimezone().isoformat(),
        "status": "training_page_exploratory_indexed",
        "generator": {"path": "src/profile_index.py", "sha256": _sha256(Path(__file__))},
        "git": git_state(),
        "config_sha256": config_hash,
        "source_checkpoint": run_info.get("checkpoint"),
        "training_scope": {"samples": len(whitelist), "pages": training_pages,
                           "holdout_pages_metadata_only": sorted(HOLDOUT),
                           "holdout_features_analyzed": 0},
        "experiments": completion,
        "code": code,
        "code_drift_review": code_drift,
        "validation": {
            "status": lock["status"], "validation_executed": False,
            "holdout_features_analyzed": 0, "locked_file_count": locked_count,
            "plan_sha256": lock["plan_sha256"],
            "locked_files_sha256": lock["locked_files_sha256"],
            "lock_sha256": _sha256(run / "validation/lock.json"),
        },
        "array_interfaces": {
            "contours": {"index": "exp14_profile/tables/ring_index.csv",
                         "foreign_keys": ["sample_id", "ring_id"], "arrays": "exp03_fourier/arrays/<sample_id>.npz"},
            "branches": {"index": "exp14_profile/tables/branch_index.csv",
                         "foreign_keys": ["sample_id", "branch_id"], "arrays": "exp05_topology/arrays/<sample_id>.npz"},
            "curvature": {"index": "exp06_curvature/tables/array_index.csv",
                          "foreign_keys": ["sample_id", "branch_id"]},
            "width": {"index": "exp14_profile/tables/branch_index.csv",
                      "foreign_keys": ["sample_id", "branch_id"], "arrays": "exp09_width/arrays/<sample_id>.npz"},
            "fixed_vectors": {"schema": "exp14_profile/schema.json", "arrays": "exp14_profile/arrays/vectors.npz",
                              "missing_mask": "exp14_profile/arrays/missing_mask.npz"},
        },
        "indexing_rules": {
            "paths": "relative to run root; source images are referenced only by checksum metadata",
            "excluded": ["tmp/", "logs/", "progress.json", "done.json", "index.json", "*.tmp"],
            "figure_rule": "every included PNG has same-name JSON provenance",
            "sample_rule": "sample-bearing CSV rows must match the training whitelist; reserved __ IDs are diagnostic only",
            "raw_image_rule": "JPG/TIFF/WebP and holdout-named images are rejected without decoding",
        },
        "excluded_counts": dict(sorted(excluded.items())),
        "file_count": len(files), "total_bytes": sum(row["bytes"] for row in files),
        "feature_dictionary_sha256": _sha256(run / "feature_dictionary.json"),
        "dictionary_report_sha256": _sha256(run / "dictionary_report.md"),
        "files": files,
    }
    _write_json(run / "index.json", index)
    return {
        "run": str(run), "indexed_files": len(files),
        "dictionary_fields": len(dictionary["fields"]),
        "review_required": dictionary["review"]["review_required_count"],
        "index": str(run / "index.json"),
        "feature_dictionary": str(run / "feature_dictionary.json"),
        "dictionary_report": str(run / "dictionary_report.md"),
    }


def main(argv=None):
    parser = __import__("argparse").ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    finalize_parser = subparsers.add_parser("finalize")
    finalize_parser.add_argument("run", type=Path)
    args = parser.parse_args(argv)
    result = finalize(args.run)
    print(json.dumps(result, ensure_ascii=False))
    return result


if __name__ == "__main__":
    main()
