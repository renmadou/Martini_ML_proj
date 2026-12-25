# Martini 项目总结

> 整理日期：2026-12-25。覆盖范围：`Martini_Mapper`、`MolCluster`、`Martini_ML_proj`（统一工作区）。

## 1. 项目定位

围绕 **Martini 3 粗粒化（CG）映射的自动化**，探索两条技术路线并在统一工作区中做交叉验证：

- **规则路线 — Martini Mapper**：从 SMILES 出发，基于内置化学碎片字典和"最受约束优先"的分层算法，自动划分珠子并生成 GROMACS 可用的 `.gro`/`.itp`/`.txt` 文件；xTB 提供几何与成键参数。
- **机器学习路线 — MolCluster**：无监督框架，分子图 + GNN 学习边权 + Leiden 社区发现，分辨率参数 γ 控制珠子粒度；不依赖预定义规则，可迁移性更强。
- **统一工作区 — Martini_ML_proj**：两个子项目以 git 子树并入（历史完整保留），`pipeline/` 提供跨工具对比层，`benchmarks/` 与 `docs/` 沉淀每周基线与结论。

总体研究目标（见 `docs/Martini-ML_Plan_EN.html`）：粗粒化超分子组装中**界面能与手性识别的保真度审计**——即回答"数据驱动映射与规则映射，谁更能保住关键物理量"。

## 2. 仓库与基础设施

### 2.1 仓库组织

```
Martini_ML_proj/
├── Martini_Mapper/    # 规则映射（fork 自 eliobaby，分支 main）
├── MolCluster/        # ML 映射（原 renmadou/MolCluster，分支 master）
├── pipeline/          # run_comparison.py / molcluster_bisect.py / molcluster_compat.py / week4_summary.py
├── benchmarks/        # 对比产物（γ 扫描、基线 CSV、week3_mapper、week4_molcluster）
├── docs/              # 周备忘录、对比文档、研究计划
└── envs/              # 两个 conda 环境冻结快照
```

原独立仓库 `~/MolCluster`、`~/Martini_Mapper` 保留，仅作 subtree 同步源。

### 2.2 双 conda 环境（硬约束，不可合并）

| 环境 | Python | 关键栈 | 用途 |
|---|---|---|---|
| `molcluster` | 3.9.0 | torch 2.7.1+cu128、PyG 2.6.1 | MolCluster 推理/训练 |
| `martini_mapper` | 3.11.18 | xtb 6.7.1、xtb-python 22.1、rdkit | Martini Mapper |

跨环境调用一律走 `conda run -n <env> python ...` 子进程（`pipeline/run_comparison.py` 已实现）。

### 2.3 主机坑点（勿再踩）

- Rocky Linux 8.10，**glibc 2.28**；RTX 5090（sm_120），CUDA 13.0。
- PyG ≥2.7 需 Python ≥3.10，py39 封顶 2.6.1。
- torch-scatter/sparse 等 PyG 扩展轮子要求 GLIBC_2.32，本机不可加载；只用原生卷积层即可，不受影响。
- `git subtree` 不可用，子树合入用 `read-tree --prefix` 等效实现；无 gh CLI/PAT，push 走 SSH。

## 3. 逐周进展与关键结论

### 第 1 周（2026-11-11）：苯基线打通

- 两个环境配好并冻结（`envs/*.txt`）；xtb 经 conda-forge 安装成功，`--no-xtb` 降级预案未触发。
- 苯（6 原子）：Mapper = 3 beads（3×TC5）；MolCluster 二分搜索 N_target=3，γ_init=[0.01,10]，**3 次迭代收敛于 γ=1.258750**，原子归属与 Mapper **完全一致**（{0,1}{2,3}{4,5}）。
- 关键发现：γ→N_groups 单调不减但呈**阶梯平台**（苯只有 {3,6} 两档）；N_target 落阶梯空隙时二分搜索永不收敛 → 后续用 ε=1 或比例型目标。
- `--no-xtb` 模式：拓扑正确，但键长退化为统一默认、无 angles/dihedrals——仅作拓扑预检。
- 产物：`docs/Week1_baseline_memo.md`、`docs/Benzene_comparison.md`、`benchmarks/Benzene_gamma_sweep.csv`。

### 第 2 周（2026-11-12）：分子集冻结与 Mapper 预检

- 分子集冻结（`benchmarks/molecule_set_SMILES.csv`）：**Folate（叶酸）、BPDC、alpha-CD**；Folate–M²⁺ 片段留第 6 周。元素筛查均只含 C/H/N/O，规避字典对 S/P/卤素的实验性支持。
- 预检结论（`docs/Mapper_precheck_log.md`）：
  - BPDC ✅：8 beads，两个羧基**各自独立成珠**——对"双羧基合并为单一负电珠"假说构成负面先验。
  - alpha-CD ⚠️：24 beads（每葡萄糖 4 beads，Martini 3 原生为 3），糖苷氧归属与 TC3 骨架珠存疑。
  - Folate ❌：两处独立硬伤——蝶呤嘧啶酮环、谷氨酸尾，均属**字典/算法未覆盖**。
- MolCluster 兼容性（`docs/MolCluster_compatibility_log.md`）：三分子图构建/前向全部通过，无降级；保护词表缺口：蝶呤稠环、芳香 NH₂、糖苷键。
- 备注：实验投料为 BPDC **二钠盐**（阎云老师 11-12 确认），后续需补 BPDC²⁻ 对比行。

### 第 3 周（2026-11-17）：Mapper 批量基线

- BPDC ✅ 8 beads，阴性对照通过。
- alpha-CD ⚠️ 24 beads；TC3(C,C) 珠（大环闭合点的不对称切分，两个带羟基碳落入非极性微珠）经人工复核**判定化学错误、不予接受**，记为人工干预点。
- Folate ❌ 维持预检结论，转入 MolCluster-only 降级；遵守硬性边界，未手工拼接碎片强行生成拓扑。
- 产物：`benchmarks/week3_mapper/`、`Mapper_baseline_summary.csv`、`docs/Week3_mapper_log.md`、`run_manifest.csv`。

### 第 4 周（2026-11-18）：MolCluster γ 校准

| 分子 | γ | N_groups | 结论 |
|---|---|---|---|
| BPDC | 2.5075 | 8 | 2 次迭代收敛；羧基单珠与 Mapper SP2 完全一致；联苯环归属存在差异（有效对比素材） |
| alpha-CD | 7.5025 | 23 | 2 次迭代收敛（r 偏差 -4.1%，ε 内）；18 个羟基完整保留；高 γ 出现单碳珠 |
| Folate | 1.0（平台） | 8 | γ 阶梯导致 N_target=9–14 永不收敛（第 1 周风险预案命中）；蝶呤环出现 8 原子混合大珠——域偏移信号 |

- 硬性边界全部遵守（不收敛仅记录、未改损失函数）。
- 产物：`r_target_table.csv`、`gamma_search_log.csv`、`MolCluster_groups_summary.csv/.md`、`group_loss_check.md`、`benchmarks/week4_molcluster/`。

## 4. 核心发现汇总

1. **两条路线在简单体系上互证**：苯的原子归属完全一致；BPDC 的羧基归属完全一致——说明 GNN+Leiden 学到的边界有化学意义。
2. **γ 阶梯平台是 MolCluster 的固有约束**：二分搜索仅在 N_target 落在可达阶梯上时收敛；复杂分子需 ε≥1 或比例型目标。
3. **Mapper 的能力边界在字典**：失败（叶酸蝶呤环、谷氨酸尾）全部是字典/算法未覆盖，而非"化学上不可映射"——这正是 ML 路线的补位空间。
4. **规则映射也会犯化学错误**：alpha-CD 的 TC3 珠案例说明 Mapper 输出不能无条件作为正确性基准，第 5 周对比中 Mapper 侧仅作分辨率参照。
5. **保护词表缺口即域偏移信号**：蝶呤环混合大珠出现在无 SMARTS 保护处，指向词表扩展（蝶啶/嘌呤、糖苷键、芳香胺）作为下一步改进点。

## 5. 待办与后续方向

- **第 5 周分歧表**（候选条目已备）：①α-CD 每葡萄糖 4 vs 3 beads；②糖苷氧归属；③TC3 糖骨架珠；④蝶呤环字典缺口；⑤谷氨酸尾算法缺口；⑥联苯环归属差异量化（逐原子 RDKit 编号对比）。
- **第 6 周**：Folate–M²⁺ 配位片段（Martini 3 无标准金属珠子，配位子结构定义待定）；补 BPDC²⁻（钠盐）对比行。
- **方法学改进**：比例型 N_target 替代绝对值以规避 γ 阶梯；扩展 MolCluster 保护词表（蝶呤/嘌呤稠环、糖苷键、芳香 NH₂）。
- **长期**：Mapper 侧 ML 辅助珠子参数调优；面向界面能/手性识别保真度的端到端审计。

## 6. 关键文件索引

| 文件 | 内容 |
|---|---|
| `Martini_ML_proj/AGENTS.md` | 工作区操作指南（环境、坑点、协作约定） |
| `docs/Week1_baseline_memo.md` | 第 1 周环境与苯基线（含复现索引） |
| `docs/Benzene_comparison.md` | 苯：两工具并排对比 + xtb/noxtb 差异 |
| `docs/Mapper_precheck_log.md` / `docs/Week3_mapper_log.md` | Mapper 能力边界与失败定位 |
| `docs/MolCluster_compatibility_log.md` | MolCluster 输入兼容性与保护词表缺口 |
| `benchmarks/MolCluster_groups_summary.md` | 第 4 周 γ 校准结果与出口检查 |
| `docs/Week3_molecule_freeze_memo.md` | 分子集冻结、质子化态声明、支持矩阵 |
| `docs/Martini-ML_Plan_EN.html` | 总体研究计划（多周路线图） |
| `pipeline/README.md` | 跨工具对比层用法 |
