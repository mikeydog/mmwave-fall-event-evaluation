# 独立浴室雷达数据集：评价协议复核 v1

本目录只回答一个问题：**把同一套“事件级评价”操作放到另一批独立采集、不同雷达表示的公开数据上，测量结论是否仍会随评价操作而变？**

它不把原论文的 211 维点云模型迁移到新雷达，不比较新旧模型的绝对排名，也不把 P02 当作新的人群外部验证样本。新数据采用距离–多普勒（RD）矩阵；本研究重训一个轻量 HGB，仅用于冻结后生成报警流以复核评价协议。原 v9 论文、数据和结果目录均未改动。

## 1. 当前状态与红线

- 本目录包含可交给你亲自运行的 v1 脚本、冻结协议、输入清单和纯合成测试。**没有下载完整雷达矩阵，没有训练、评分或产生任何真实新数据结果。**
- 按现有清单完成只读审计后的预期规模：训练24条/22,810分数，验证15条/7,517分数，P02测试33条/21,117分数（决策时间暴露1.1731667 h），阴性对照P03 6条、空场5条；P02正式主分母301个跌倒，启动期事件10个，完整可监测敏感性子集291个。这些是输入清单审计值，不是任何模型检测结果。
- 所有需要真实数据、模型拟合、阈值选择、报警或统计的运行都由你在自己的 WSL `(fall)` 环境执行；助手没有运行，也不把合成测试当实证结果。
- v1 的真实 RD 读取入口依据官方示例的发布数据结构：`RD.mat` 内 HDF5 数据集名 `RD`，复合字段 `real/imag`，范围×多普勒维为 51×128，20 Hz。尚未用真实 `RD.mat` 做端到端烟测；第一次运行若报维度或字段不匹配，应保留报错和输出目录，按真实文件结构修正，不能默默换模型或改预算。
- 任何失败输出目录都不覆盖；修复后使用新的 `--output-dir`。原脚本、冻结协议与故障版本均应保留。

## 2. 文件

| 文件 | 作用 |
|---|---|
| `protocol/protocol_v1.json` | 冻结协议：特征、模型、规则网格、主评价、归因、边界。 |
| `protocol/inputs/00_实施方案.md` | 你提供的完整方案与数据审查依据。 |
| `protocol/inputs/01_记录清单.csv` | 你整理的 90 条记录、角色和质量提示。 |
| `protocol/inputs/02_跌倒时限清单.csv` | 你整理的 750 条跌倒起止时间。 |
| `bathroom_protocol.py` | 因果特征、报警解码、事件配对、时限与归因的纯数值核心。 |
| `bathroom_labels.py` | 发布包 `label.csv` 的动作标签解析；兼容 VIA JSON、旧 key、有/无表头。 |
| `audit_annotation_manifest.py` | 只读审计输入清单：QC 隔离、角色计数、时长、事件中 2 s 前置等。 |
| `run_hgb_replication.py` | 真实数据的完整运行入口：读 RD、拟合 HGB、选择/冻结规则、先存 P02 分数报警、后接标签评价。 |
| `tests/test_protocol_synthetic.py` | 12 项合成测试；不读真实雷达、不拟合真实 HGB。 |

## 3. 数据准备（由你执行）

数据集：*An FMCW radar dataset of bathroom activities and falls across shower conditions*，Zenodo DOI [10.5281/zenodo.23087458](https://doi.org/10.5281/zenodo.23087458)，CC BY 4.0，约 14.22 GB。请以官方记录页的下载与解压说明为准。

可在 WSL 中用本目录的下载脚本获取七个官方文件（命名转换、断点续传并校验 MD5）：

```bash
bash /mnt/e/跌倒检测/03_Code/bathroom_fall_replication_v1/download_dataset.sh
```

`md5sum -c` 只是校验本地文件，不会下载数据。

设解压后的数据根为 `DATA_ROOT`，每条清单中的记录应满足：

```text
DATA_ROOT/
  TOP_SPRAY/<记录名>/RD.mat
  TOP_SPRAY/<记录名>/label.csv
  SIDE_SPRAY/<记录名>/RD.mat
  SIDE_SPRAY/<记录名>/label.csv
```

脚本会自动排除 `TOP_SPRAY/0shower_fall_front_p01_run01`（雷达仅 53.95 s，标签延伸到 187.23833 s，26 个跌倒起点在雷达覆盖外），并排除无时间标注记录及 P03/空场记录进入监督拟合和 P02 分母。不要手工修改输入清单或把越界跌倒算作漏检。

## 4. 建议由你亲自执行的顺序

### 4.1 纯合成检查（不读真实数据）

```bash
cd /mnt/e/跌倒检测/03_Code/bathroom_fall_replication_v1
python -m py_compile bathroom_protocol.py bathroom_labels.py audit_annotation_manifest.py run_hgb_replication.py
python -m unittest discover -s tests -v
```

预期为 12 项通过；本次助手在无 h5py/scikit-learn 的捆绑 Python 中已实际跑过这组合成测试，仅用于代码正确性检查。

### 4.2 只读标签审计（可选；不拟合模型）

```bash
python audit_annotation_manifest.py \
  --records protocol/inputs/01_记录清单.csv \
  --falls protocol/inputs/02_跌倒时限清单.csv \
  --output-dir /mnt/e/跌倒检测/04_Experiments/bathroom_fall_replication_v1/audit_20261227_01
```

这仅读取你已经提供的清单，输出角色汇总、逐跌倒/记录审计与 JSON 摘要；输出目录必须是新目录，脚本不会覆盖。

### 4.3 真实复核（由你在 `(fall)` 环境运行）

先确认 `python -c "import sklearn,h5py,numpy,pandas"` 可用。下面的 `/mnt/e/DATA_ROOT` 是**示例占位路径**，不是可以直接执行的路径；`DATA_ROOT` 必须替换成你实际解压目录的名称（通常可以用 `find /mnt/e -maxdepth 5 -type d -name TOP_SPRAY` 找到包含该子目录的上一级目录）。不要在命令里保留尖括号或中文占位文字。找到后先 `cd` 到数据根用 `ls` 确认其中能看到记录目录，再运行：

```bash
export DATA_ROOT=/mnt/e/这里改成实际目录名
ls "$DATA_ROOT"

python run_hgb_replication.py \
  --data-root "$DATA_ROOT" \
  --output-dir /mnt/e/跌倒检测/04_Experiments/bathroom_fall_replication_v1/run_20261227_01
```

不需要传 `--records/--falls`，默认读取本目录冻结的两份输入。输出目录必须事先不存在；依赖检查发生在创建目录之前，缺包时不会留下空结果目录。脚本会读取 train/validation/test及单独阴性对照所需的 RD；不会使用 P02 标签来拟合或选规则。

若真实 HDF5 布局与第 1 节不一致，请保留完整报错；不要运行到一半改预算或阈值。修复后必须使用新的输出目录。

## 5. 真实运行做了什么

1. **记录级审计**：按你的角色列 + 单条 QC 规则；输出 `record_roles_after_qc.csv`、`role_exposure_summary.csv`、`annotation_audit_summary.json`。
2. **固定特征**：每帧 `RD.mat` 的复合实/虚部 → 幅值 `sqrt(real²+imag²)` → `ln(1+abs(RD))`；51×128 RD 按确定性的 `np.array_split` 划为 6×8 块并取算术均值，得到每帧 48 维（幅度/尺度特征，不使用相位）。
3. **因果窗口**：对每个末帧 `end`，取含当前帧在内的 `end-39 … end` 共 40 帧（2 s），计算每池化维过去 40 帧的均值与总体标准差（ddof=0），拼接为 96 维。首分数在 MATLAB 1-based 帧 41，即 zero-based 帧 40、时间 2.0 s；步长 4 帧=0.2 s；时间轴 `2.0, 2.2, …, (n_frames-1)/20`。不使用未来帧、不使用标签中心截窗。
4. **训练/规则**：HGB 仅用 P01 TOP_SPRAY 的纳入训练记录拟合，标签为 score time 落在 `[fall onset, fall end)`；拟合和预处理均不看 P02。阈值 `{0.10,0.15,…,0.95}` × 平滑窗 `{1,3,5}` 个分数 × 最短连续窗 `{1,2,3}` =162 候选。
5. **验证规则**：P01 SIDE_SPRAY 连续分数按因果平滑与最短连续合格窗解码。规则须满足验证事件命中数≥1 且验证非事件报警率≤2.00 次/h。按预先冻结的字典序选择：验证事件命中数→验证及时命中数→验证非事件片段更少→阈值更高→平滑更长→最短窗更长。训练联合目标权重不参与本 v1。
6. **不可行时**：若验证侧没有满意预算的规则，`selected_rule_frozen_before_test_labels.json` 的 `rule_selection_status` 明确标为 `formal_no_eligible_rule; diagnostic_uses_training_only_fallback`。此时使用完全只看 P01 训练段的诊断回退规则；其指标只属探索性诊断，**不是**验证侧可行规则、更不是可写为确认性的复现结果。正式报告须说明不可行、不可把回退结果冒充预注册成功复核。
7. **测试冻结**：P02 的每个分数、平滑分数、合格状态和报警片段先落盘，再打开 P02 原始 `label.csv`；文件 `p02_scoring_complete_before_labels.json` 记录该顺序。规则不依据 P02 修改。
8. **报警解码**：对平滑分数≥阈值且有限的最长连续分数段，若长度≥最短连续窗，则就成为报警片段；输出就绪时刻为达到最短长度的那个分数时刻；片段覆盖 `[ready_time, 最后合格分数时刻+0.2 s]`（闭区间）。时间断点重置等约束由核心代码与合成测试覆盖；v1 只处理连续记录、无缺帧、无跨记录片段。

## 6. 读结果时必须先看的口径

### 6.1 决策时限敏感性（主分析，固定片段）

- P02 所有 33 条测试记录中的 301 个原始跌倒均进入主分母 N；其中 10 条事件起点早于首个可评分时刻 2.0 s，**不删它们、也不把未及时命中当漏检**；其能否及时只按可观察到的首次报警就绪时刻判断。
- 对每个跌倒事件 `e`，`H(δ)`=至少一个报警片段的**首次输出就绪时刻**落在闭区间 `[起始, 终点+δ]` 的事件数；同一事件只计一次，`δ=1.0 s` 与 `δ=0.5 s` 用同一 N=301、同一片段、同一时刻；`timely recall=H(δ)/301`，差为百分点 `100*(H1-H0.5)/N`。
- 输出 `p02_timing_event_level.csv`（逐事件）+ `p02_timing_summary.json`（含 `newly_timely_at_1s`、前置/截尾边界事件计数等）+ by_record/by_collection。还提供“完全可监测”敏感性子集：起始≥2.0 s且终点+1.0 s≤最后决策覆盖末端；按冻结清单审计应有 N=291（去掉10个启动期事件），它仅用于诊断启动/截尾边界，不替换主分母。
- 放宽 δ 只会让 H 不减少，这是定义恒等式，不能仅凭方向宣布验证成功；真正要报告的是差值大小、哪些记录/事件受影响、验证是否可行。

### 6.2 报警归因敏感性（同一输出，仅改计数口径）

- 固定同一批 P02 解码片段、输出时刻和决策时间暴露 `T=n_valid_scores×0.2/3600 h`（每片段的0.2s包含在覆盖末端）。事件关联先做：片段覆盖与任一 `[起始,终点+1.0s]` 相交→event-associated，不算非事件。
- 对未关联事件片段，按冻结优先级归为非事件：①恢复期关联：覆盖与跌倒后、下一次跌倒/站立边界之前的 `Lying posture` 或 `Fall down and get up` 相交；②标注不可判定：活动区间非完全落在已标注活动区间的并集内；③其余为已确认误报。
- 主口径同时报告 `已确认误报/T`（较窄的模型错误分量）与 `全部非事件报警数/T`（含恢复期关联+不可判定+确认；更接近可能需要人工核查的报警负担）。`全部−确认=(恢复期+不可判定)/T`，主表用未舍入计数/T，不可把两者混为一个误报率或宣称同一指标自相矛盾。
- `p02_alarm_episodes_attributed.csv` 给每片段类别；`p02_attribution_summary.json` 给总率与组成；`getup_only_sensitivity` 是将恢复集改为只取 `Fall down and get up` 的敏感性计数（Lying 保留为非事件）。恢复期是离线人工动作标注归因，不是临床恢复结论；非事件报警不等于真人确认的模型错误。

### 6.3 其他输出

- `validation_candidates.csv`：全部162个候选规则在验证和训练上的指标、预算资格、是否选中。`selected_rule*.json`：验证正式规则或无可行时的训练回退标记、冻结顺序。`model_environment.json`：软件版本/训练行数等。
- `continuous_scores/p02/*.csv` 与 `p02_all_scores_and_decisions.csv`：连续原始分、平滑分、是否合格；`p02_alarm_episodes.csv`：固定规则片段。
- `negative_control_by_record.csv` / `negative_control_summary.csv`：P03 下蹲困难记录和空场记录单独描述，绝不混进 P02 的命中、报警率或暴露分母；`participant`列保留原始标识，角色值如 `negative_p03` 与 `negative_empty` 不同。
- `run_summary.json`、`run_config.json`、`protocol_v1_used.json`、最后 `output_sha256_manifest.json`：运行汇总、环境与输出指纹。`output_sha256_manifest.json` 不含自身。
- 运行后请先核对 `run_summary.json` 的 `rule_selection_status`：只有 `formal_rule_selected` 才是验证侧可行规则的正式复核；若为 `formal_no_eligible_rule; diagnostic_uses_training_only_fallback`，必须如实报告不可行，并把后续数值仅置于诊断/探索性语境。

## 7. 解释边界与预设暂不做

- 本实验只增强**评价协议在独立数据、另一研究团队、RD 表示上的适用性证据**。不回答原点云模型跨传感器、跨设备或跨人群的外部效度。
- P02 只有一名带标注跌倒的留出受试者；P01、P02 的受试者数极小，不能作人群代表性、临床有效性、监督部署或普适阈值结论。结果与原研究不同也如实报告，它限定了评价操作/协议的适用条件。
- 不做模型公平性排名；HGB 只是连续报警探针。RF、监测范围的标签条件/重新解码、缺帧干预、环境适配、TCN 对照均不在本 v1 范围；若以后要做，应另立预注册版本和独立输出目录。
- 任何结果只能报告为冻结该 v1 协议的描述性/探索性评价；预算不可行不能改报为零报警或隐藏。
