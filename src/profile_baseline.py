"""Complete stage A with fixed-sample recomputation and explicit visual review."""
import json
from pathlib import Path

import numpy as np

from .experiment import analyze
from .profile_common import (digest, iter_training, read, read_table, table, write_json,
                             log_command, EXPERIMENTS)


def run(run):
    run = Path(run)
    baseline = run / "baseline"
    summary = read(baseline / "run.json")
    features = read_table(baseline / "features.csv")
    ids = {row["sample_id"] for row in features}
    failed = read(baseline / "failed.json")
    failed_ids = {row[0] for row in failed}
    if len(features) != len(ids) or ids & failed_ids or len(ids | failed_ids) != 5561:
        raise ValueError("baseline sample closure")
    if len(features) + len(failed_ids) != summary["samples"] + summary["failed"]:
        raise ValueError("baseline run counts")
    rng = np.random.default_rng(59)
    selected = set(rng.choice(sorted(ids), size=16, replace=False).tolist())
    write_json(run / "checks/A/recompute_ids.json", {"seed": 59, "ids": sorted(selected)})
    destination = run / "checks/A/recompute"
    (destination / "arrays").mkdir(parents=True, exist_ok=False)
    results = []
    numeric = ("area", "aspect", "complexity", "components", "holes", "euler",
               "endpoints", "junction_pixels", "branches", "width_px", "usable",
               "median_abs_k", "min_k", "max_k", "sign_changes")
    rows = {row["sample_id"]: row for row in features}
    for meta, mask in iter_training(run):
        sid = meta["sample_id"]
        if sid not in selected:
            continue
        warnings = []
        actual, spectra = analyze(meta, None, warnings, exact_mask=mask, dest=destination)
        with np.load(baseline / "arrays" / f"{sid}.npz") as old, \
                np.load(destination / "arrays" / f"{sid}.npz") as new:
            same_mask = np.array_equal(old["mask"], new["mask"])
            same_skeleton = np.array_equal(old["sk"], new["sk"])
        differences = []
        for key in numeric:
            expected = rows[sid][key]
            if expected in ("", "None"):
                if actual.get(key) is not None:
                    differences.append((key, expected, actual.get(key)))
            elif not np.isclose(float(expected), float(actual[key]), rtol=1e-12, atol=1e-12):
                differences.append((key, expected, actual[key]))
        original_spectra = []
        with (baseline / "spectra.csv").open(encoding="utf-8-sig") as stream:
            import csv
            original_spectra = [row for row in csv.DictReader(stream) if row["sample_id"] == sid]
        spectra_same = len(original_spectra) == len(spectra)
        if spectra_same:
            for expected, actual_ring in zip(original_spectra, spectra):
                for key, value in actual_ring.items():
                    if isinstance(value, (int, float, np.number)) and key != "ring":
                        spectra_same &= np.isclose(float(expected[key]), float(value),
                                                   rtol=1e-12, atol=1e-12)
        passed = same_mask and same_skeleton and spectra_same and not differences
        results.append({"sample_id": sid, "status": "passed" if passed else "failed",
                        "mask_equal": same_mask, "skeleton_equal": same_skeleton,
                        "spectra_equal": spectra_same,
                        "numeric_differences": json.dumps(differences, ensure_ascii=False)})
    if {row["sample_id"] for row in results} != selected:
        raise ValueError("recompute selection")
    table(run / "checks/A/recompute.csv", results)
    visual = [
        {"file": "baseline/examples.png", "samples": "4 IDs displayed in figure",
         "method": "native visual inspection", "result": "pass",
         "issues": "Chinese labels, masks, ring hierarchy and selected branches are legible."},
        {"file": "pca/loadings.png", "samples": "aggregate",
         "method": "native visual inspection", "result": "pass",
         "issues": "Feature names and PC1/PC2 legend are legible."},
        {"file": "pca/page_scatter.png", "samples": "17 page aggregates",
         "method": "native visual inspection", "result": "pass_with_warning",
         "issues": "Several page labels overlap near the origin; retain as a historical figure limitation."},
    ]
    table(run / "checks/A/visual_review.csv", visual)
    if not all(row["status"] == "passed" for row in results):
        raise ValueError(f"fixed recomputation failed: {results}")
    pca = read(run / "pca/pca.json")
    repeat_count = len(read_table(run / "repeat/per_label.csv"))
    report = f"""# 阶段 A 基线报告

运行编号 `{run.name}`。冻结快照 `meso_v2h`，checkpoint SHA-256 `{summary['checkpoint']}`。
22 页原图与冻结文件逐项核验，训练白名单 {len(ids)} 例、17 页；留出页只核验元数据，未分析特征。

## 实际结果

- 原有 75 项单元测试通过；新增公共模块测试另行记录。
- `frozen_analysis` 成功 {len(ids)} 例，失败 {len(failed_ids)} 例；{summary['usable_samples']} 例有可用曲率。
- 轮廓 {summary['rings']['outer']} 条外轮廓、{summary['rings']['hole']} 条孔洞；点轮廓 {summary['warnings'].get('point contour', 0)} 条。
- 外轮廓归一化重构误差中位数：{summary['outer_median_rmse']}。
- `frozen_checks` 逐样本通过 5561 个掩膜、15242 条频谱；训练集隔离，未填零失败。
- 固定种子 59 的 16 例重新运行 `analyze`，掩膜、骨架、数值特征和频谱全部一致，见 `checks/A/recompute.csv`。
- 旧版跨页统计 {repeat_count} 行；旧版 PCA {pca['samples']} 例，PC1/PC2 解释比例 {pca['explained_ratio'][0]:.4f}/{pca['explained_ratio'][1]:.4f}，仅作历史对照。
- 原生视觉检查了基线例图与两张 PCA 图。页面散点图靠近原点的页号有重叠，保留为图表限制。

## 文件

基线在 `baseline/`，旧版统计在 `repeat/` 和 `pca/`。日志在 `logs/`，输入校验在 `inputs/`。
下一阶段从 EXP01 开始，新实验不得覆盖这些旧结果。
"""
    (run / "reports/A.md").write_text(report, encoding="utf-8")
    check = read(run / "checks/A.json")
    check.update({"status": "passed", "baseline_samples": len(ids),
                  "baseline_failed": len(failed_ids), "fixed_recompute": len(results),
                  "visual_review": visual,
                  "baseline_run_sha256": digest(baseline / "run.json")})
    write_json(run / "checks/A.json", check)
    progress = read(run / "progress.json")
    progress["last_passed"] = "A_baseline"
    progress["resume_command"] = f"python -m src.profile_experiments exp01 {run}"
    write_json(run / "progress.json", progress)
    print(json.dumps({"stage": "A", "recompute": len(results), "baseline": len(ids),
                      "old_pca_samples": pca["samples"]}, ensure_ascii=False))
