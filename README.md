# Personal Handwriting Modeling

四门课程个人手稿的几何分析试验。只分发程序、说明和汇总统计。原始图像、TeX、人工校正结果和所有样本级输出留在本机。详见 [进度](PROGRESS.md) 与 [结果](PILOT.md)。

## 运行

使用 handwriting 环境的 Python 3.12，依赖版本见 requirements.txt。从仓库根目录运行。下列 SOURCE 指包含各课程子目录的资料根目录。

~~~text
python -m unittest discover -s tests
python -m src.catalog SOURCE
python -m src.segment
python -m src.review --contact 0
python -m src.review --page MESO_002
~~~

页面按文件名尾数对应 chapters 内以 % 手稿 或 % 手写 开头的标记，行号从 1 起，两端包含，可跨章。页面原点左上，x 向右、y 向下。标注框 [x,y,X,Y) 左上包含、右下排除，单位 px。灰度 <155 为墨迹。5×5 最大滤波后取八邻域区域，用相对高度、宽高比与密度筛选候选。候选可包含多个字或偏旁。

outputs/review.png 是复核视图。联系表模式配套 review.json 给出 ID。整页视图蓝、绿、红分别代表待复核、已核、拒绝。通过下面的参数形式校正，替换大写占位符。新建 ID 时必须提供页号和坐标。粘连时拒绝旧框并为拆出的字分别新增 ID。改动前的记录进入 history。

~~~text
python -m src.review --page PAGE --id ID --box XMIN YMIN XMAX YMAX --label LABEL --status verified
python -m src.snapshot
python -m src.experiment
python -m src.plots
python -m src.validate
~~~

本机已保留 data/reviewed.json。在空数据库复现时，先建立 pages.json 和候选，用 python -m src.snapshot --restore 代替重新标注和导出。恢复会覆盖同 ID 记录。不可在仍有未导出修改的库中执行。图例固定选择 8、流、力、α 各首例。分析仅查 confirmed。验证器检查本试验集的边界、分组、摘要、频谱及隔离重放。使用 features.csv 中的 ID 读取当前数组，勿扫描旧输出混入新批次。

## MESO v2h 数学特征实验

下一轮见 [M5 数学特征研究技术路线](docs/M5数学特征研究技术路线.md)。第 1 节列出输入和目录，第 3–7 节规定各实验方法与验收，第 8 节说明开发和续跑，第 9 节可直接复制为长任务指令。

当前训练研究使用 `data/meso_v2h` 和 `configs/meso_profile_v1.json`。每次运行必须使用新的独立目录，旧阶段通过后用 `resume` 校验，不能覆盖已有实验。

```powershell
python -m src.profile_run init outputs/meso_profile_v1/<run_id> --config configs/meso_profile_v1.json
python -m src.profile_experiments baseline outputs/meso_profile_v1/<run_id>
python -m src.profile_experiments exp01 outputs/meso_profile_v1/<run_id>
python -m src.profile_experiments exp02 outputs/meso_profile_v1/<run_id>
python -m src.profile_experiments exp03 outputs/meso_profile_v1/<run_id>
python -m src.profile_experiments exp04 outputs/meso_profile_v1/<run_id>
python -m src.profile_experiments exp05 outputs/meso_profile_v1/<run_id>
python -m src.profile_experiments exp06 outputs/meso_profile_v1/<run_id>
python -m src.profile_experiments exp07 outputs/meso_profile_v1/<run_id>
python -m src.profile_experiments exp08 outputs/meso_profile_v1/<run_id>
python -m src.profile_experiments exp09 outputs/meso_profile_v1/<run_id>
python -m src.profile_experiments exp10 outputs/meso_profile_v1/<run_id>
python -m src.profile_experiments exp11 outputs/meso_profile_v1/<run_id>
python -m src.profile_experiments exp12 outputs/meso_profile_v1/<run_id>
python -m src.profile_experiments exp14 outputs/meso_profile_v1/<run_id>
python -m src.profile_index finalize outputs/meso_profile_v1/<run_id>
python -m src.profile_run resume outputs/meso_profile_v1/<run_id>
python -m src.verify_shape outputs/meso_profile_v1/<run_id>
python -m src.verify_fusion outputs/meso_profile_v1/<run_id> --profile
python -m src.crossed_variance outputs/meso_profile_v1/<run_id>
```

若基线已按旧入口运行，可用 `python -m src.profile_run adopt <run_id>` 为既有运行补齐输入白名单与元数据。`baseline` 仅接受该次运行已存在的基线产物。实验以 `done.json` 中的配置、代码和产物哈希为断点，视觉复核写入 `checks/<实验>/visual_review.csv`。后续实验的调度入口随对应模块一起交付，未实现的实验会明确报错，不生成空结果。

恢复时不要机械重跑整段命令。先执行 `resume`，再从 `progress.json` 中第一个没有 `done.json` 的实验继续。失败现场移入同一运行的 `tmp/<实验>_attemptNN/`，不得覆盖。EXP14 只生成训练页探索版画像与封版方案，不执行留出验证，也不创建 EXP13 目录。

实际运行编号为 `20261231_011500`，根目录是 `outputs/meso_profile_v1/20261231_011500`。A–E 已完成，EXP01–12 和 EXP14 共 13 个完成标记均通过 `resume`，旧基线沿用已校验产物。训练页数学画像、验证封版和最终索引均已生成。交接单为该目录的 `reports/handoff.md`，阶段报告为 `reports/A.md` 至 `reports/E.md`。全套 259 项测试通过。

下表把本机运行产物与仓库文档分开。运行目录中的原图关联、数组、样本级表和临时现场均不提交 Git。

|内容|实际路径|
|---|---|
|训练页数学画像|`outputs/meso_profile_v1/20261231_011500/exp14_profile/report.md`|
|总览图及来源|`outputs/meso_profile_v1/20261231_011500/exp14_profile/figures/profile.png`，同名 `.json`|
|特征向量、缺失掩码和归一化|`outputs/meso_profile_v1/20261231_011500/exp14_profile/` 下的 `schema.json`、`normalization.json`、`arrays/`、`tables/`|
|EXP12 融合证据|`outputs/meso_profile_v1/20261231_011500/exp12_fusion/`|
|封版验证方案|`outputs/meso_profile_v1/20261231_011500/validation/` 下的 `validation_plan.json`、`locked_files.csv`、`lock.json`|
|反例与复算|`outputs/meso_profile_v1/20261231_011500/checks/E/`，最新模型审计为其中的 `recompute_latest.csv`|
|交接单|`outputs/meso_profile_v1/20261231_011500/reports/handoff.md`|
|最终文件索引|`outputs/meso_profile_v1/20261231_011500/index.json`，登记 34183 个文件|
|完整字段字典与审阅稿|`outputs/meso_profile_v1/20261231_011500/feature_dictionary.json`、`dictionary_report.md`，共 116 张表、1562 个逻辑字段|
|可提交的特征定义|`docs/数学特征字典.md`|
|后续验证的独立输出根|`outputs/meso_validation_v1/<run_id>/`，本轮未创建|

`resume` 会核验配置、输入、输出和代码来源。非数值代码漂移必须在运行根的 `code_drift_review.json` 中按实验、模块和精确旧/新哈希逐项审查，不能通过刷新 `done.json` 消除。中间源码快照缺失时必须保留审查限制。当前 193 个辅助字段在完整字典中标为 `review_required`，它们没有被赋予未经验证的几何解释，也不等同于 191 个向量特征中有 193 个无法使用。

## 训练版数学特征字典与基线接口

- geometry 按二值前景统计面积 A、紧包围盒宽高比、像素均值重心、二阶中心矩矩阵最大特征方向（模 π）、OpenCV 七个 Hu 矩。轮廓树深度奇数为孔，偶数为外轮廓。Euler 数为区域数减孔数。P 为所有边界像素中心折线的闭合总长，复杂度 P²/(4πA)。
- fourier 对每条闭合边界按弧长等分 128 点，复坐标 z=x+iy 去均值、除以均方根半径。c=FFT(z)/128。按 |n| 取 1–4、5–12、13–64 三段平方模和。截断保留 |n|≤K，误差为对应点复距离的均方根。主轮廓按最大外环均方根半径选取。相位随起点和方向变化。跨页表只汇总主外环的低频能量，其他环均单存。
- skeleton 对细化骨架建八邻图，共用正交邻点时省略对角捷径。度 1 为端点，度大于 2 统计分叉像素，每条边只遍历一次，保留闭环。宽度取骨架点到最近背景像素中心距离的两倍之中位数。该值受分辨率影响。
- curvature 沿折线等弧长采样，间隔不超过 1 px。高斯 σ=1.5 个采样点，闭环周期延拓，开曲线端值延拓。再次按弧长采样，开曲线两端各去掉 3 点。曲率 κ=det(r′,r″)/‖r′‖³。T=r′/‖r′‖，N=(-Ty,Tx)。符号随图遍历方向变化，符号变化计相邻乘积严格小于 0 的次数。曲率中位数取绝对值汇总。没有恢复笔顺、压力或真实速度。
- outputs/arrays 下每个 NPZ 含灰度、骨架、宽度、各 ring 和 fft、原 path 及可用 curve。curve 列为 s,x,y,Tx,Ty,Nx,Ny,κ,展开切角（弧度）。坐标相对裁片。spectra.csv 保留环编号、父环、中心和尺度。figure_index.json 可回溯图表。run.json 含源码摘要、参数和版本记录。

新实验的 191 列定长向量及其来源字段以 [数学特征字典](docs/数学特征字典.md) 为正式入口。完整运行字典覆盖 116 张 CSV，其中 672 个字段为精确匹配，697 个为模式关联，193 个辅助字段待人工复核。每个正式纳入索引的 PNG 均有同名 JSON，39 张图的来源可逐项回溯。

训练版只支持个人样本内的探索性重复性结论。11 个通过预设筛选的列去重后是连通分量数、孔洞数、Euler 示性数、端点数和分叉像素数 5 种拓扑计数，没有局部笔画量入选。分叉像素数在三处疑点排除对照中由 0.899 变为 1.349，超过预设上限 1，必须连同其他反例一起阅读。中位差为零不表示每个字都稳定，Euler 数与连通分量数和孔洞数也不是相互独立的证据。
