# LQ-Molecule 1.0.0 中文快速使用指南

[![arXiv:2612.11317](https://img.shields.io/badge/arXiv-2612.11317-b31b1b.svg)](https://arxiv.org/abs/2612.11317) · [论文 PDF](https://arxiv.org/pdf/2612.11317)

本仓库为 **LQ-Molecule**（*LQ-Molecule: Modeling all-atom biomolecular dynamics*，Yi Wang†, Xincheng Zeng†, Sihao Yuan, Shimian Li, Tianyu Zhao, Yilin Han, Zhixiang Ren✉ · **LingQiong AI Lab, Shanghai Smart Logic Technology, Shanghai, China**）的官方推理代码库。模型权重（纯 `SafeTensors` 格式，`6,228` 个张量，独立的 CCD 词典含经校验的 pickle 文件）托管于 Hugging Face Hub（[`LingQiongAILab/LQ-Molecule`](https://huggingface.co/LingQiongAILab/LQ-Molecule)）。

<p align="center">
  <a href="assets/ensemble-fidelity-throughput.pdf"><img src="assets/ensemble-fidelity-throughput.png" width="920" alt="上图比较五个匹配测试集（262 个体系）的构象系综保真度，下图比较单张 NVIDIA GPU 上的吞吐量与保真度。"></a>
</p>

## 论文评测结果

五个匹配测试集共 262 个系统，包括 mdCATH 的 86 个蛋白、ATLAS 的 82 个蛋白、MISATO 和 PDBbind 各 32 个复合物，以及 RNADynBench 的 30 个结构化 RNA。PDBbind 的参考 MD 由本研究生成。LQ-Molecule 在表 1 的十项系综指标上均取得最佳点估计。在两个单体蛋白测试集上，LQ-Molecule 与 BioKinema 的柔性排名相关系数之差的配对 bootstrap 95% 区间均包含零。

| 指标 | 系统数 | LQ-Molecule | 参考或对照 |
| --- | ---: | ---: | --- |
| 触发至少一项局部几何告警的输出比例（图 2b） | 262 | **5.32%** | 参考 MD 为 3.67% |
| PDBbind 配体重原子 RMWD 中位数（图 2e） | 32 | **2.15 Å** | BioEmu2 propagation 为 2.23 Å |
| 前三个参考主成分的自相关函数（ACF）面积误差均值（图 3b） | 262 | **0.2392** | BioEmu2 propagation 为 0.2519 |

局部几何告警率先在各测试集内按系统平均，再对五个测试集等权平均。在覆盖全部系统的八种预测方法中，LQ-Molecule 的告警率最接近参考 MD。

将整个复合物对齐后，用 RMWD 衡量预测轨迹与参考 MD 的配体重原子坐标分布差异，数值越小表示两者越接近。ACF 误差按系统等权平均。

<details>
<summary>查看各方法在 MISATO 和 PDBbind 上的配体系综评测结果（图 2d,e）</summary>

![MISATO 和 PDBbind 各 32 个复合物的配体构象分布距离和结合状态占比误差。](assets/ligand-ensembles.png)

</details>

在另一项单 GPU 速度测试中（图 1d），生成 20 个未来帧时，纯神经采样用时 **2.6 秒**，加入局部松弛后用时 **18.9 秒**。两者的骨架 Cα RMSF 与 200 ns 参考 MD 的 Pearson 相关系数分别为 0.85 和 0.86。加入局部松弛后的吞吐量为 18–100 ns 显式水 OpenMM GaMD 对照的 **132–585 倍**。

## 推理与论文评测

本版提供通用推理。单结构且没有历史帧时，默认使用微时滞初始化。论文评测另用带条件判断的倒推初始化、分数据集采样参数及额外几何处理。默认命令不能直接复现论文表格。本包未附测试集划分及专用评测流程。

仅使用可信输入。模型以 SafeTensors 保存，单独提供的 RDKit 词典使用 pickle，解码前会核验哈希。输入和缓存采用受限加载，含自定义对象的旧文件应先在可信环境转换为普通张量字典。推理包不会向在线 MSA 服务发送序列。指定本地模型目录即可离线加载。

---

## 模型架构

Protenix 和 OpenFold 提供静态 Pairformer、原子注意力和扩散骨干组件。
LQ-Molecule 通过 [CoreIntegration](src/lq_molecule/model/core.py) 将当前状态、历史记忆和位移尺度接入骨干，在同一文件的时序块和坐标解码器中加入连续物理时间与扭转更新。
[采样器](src/lq_molecule/sampler_schedules.py) 为每条轨迹选择历史，并向去噪过程提供噪声和引导回调。
力场引导流程见 [求解器入口](src/lq_molecule/physics_core/certified_solver.py) 和 [窗口恢复策略](src/lq_molecule/physics_core/window_policy.py)。各阶段对应的代码见[英文架构表](README.md#architecture-and-extension-points)。

## 1. 安装方式

```bash
# 方式一：Conda 一键环境（含 PyTorch GPU 与 OpenMM 物理修复依赖）
conda env create -f environment.yml
conda activate lq-molecule

# 方式二：Pip 安装（若首次运行需自动从 Hugging Face 下载权重，请一并安装 [hub]）
pip install ".[hub]"          # 纯神经网络推理
pip install ".[hub,physics]"  # 力场引导推理
```

---

## 从 PDB 或 mmCIF 开始

将 `MODEL_DIR` 指向包含 `weights/` 和 `assets/ccd/` 的[本地模型目录](https://huggingface.co/LingQiongAILab/LQ-Molecule)。在仓库根目录运行以下命令，生成单链蛋白输入并用 CUDA 预测一帧。

```bash
MODEL_DIR=/path/to/local/model
python examples/prepare_protein.py examples/protein.pdb --model-dir "$MODEL_DIR" --out input.pt
lq-molecule-predict --neural-only --model-dir "$MODEL_DIR" --input-pt input.pt \
  --out-dir outputs/first-run --future-frames 1 --dt-ns 1
```

使用 mmCIF 时，将输入文件换成 `examples/protein.cif`。多链蛋白、RNA 和非共价蛋白质–配体复合物见[示例](examples/README.md)。每次运行请使用新的输出路径。其他输入要求见 [INPUTS.md](INPUTS.md)。

## 2. 四大核心推理模式

每次推理请指定新的空输出目录。没有真实历史帧时，micro_lag 构造微滞后历史，raw_zero 将历史槽位标为无效。

安装后可直接使用命令行工具 `lq-molecule-predict`（或 `python run_online.py`）：

### （1）蛋白 / 蛋白-配体 + 在线力场引导与回退修复

在结合柔红霉素的 LmrR（3F8F）中，从 45–68 ns 到 215–238 ns 窗口，口袋宽度的中位数在 LQ-Molecule 轨迹中增加 **9.7 Å**，在参考 MD 中增加 **12.8 Å**。下方显式指定文件的短程示例按 1 ns 间隔生成 40 个未来帧。[图 3d 的轨迹与结构对照](assets/3f8f.png)

```bash
# 标准任务目录模式
lq-molecule-predict --task-root /path/to/task_root --case <CASE_ID> --gpu 0 --workers 8

# 单体系显式文件路径模式
lq-molecule-predict \
  --input-pt /path/to/input.pt \
  --bundle /path/to/chemistry/<CASE_ID> \
  --parameters /path/to/parameters/<CASE_ID>.npz \
  --repair-mapping /path/to/repair_mapping.npz \
  --future-frames 40 \
  --dt-ns 1.0 \
  --gpu 0 \
  --out-dir outputs/guided_run
```

### （2）RNA 全原子动力学推理（自动识别核苷酸并启用 RNA 采样调度）

在 RNADynBench 的 30 个 RNA 上，LQ-Molecule 和 BioEmu2 propagation 的 C1′ RMSF 平均绝对误差分别为 **1.25 Å** 和 **2.97 Å**，参考主成分空间中的平均 Wasserstein 距离（W₂）分别为 **3.70 Å** 和 **5.09 Å**。单个案例 1Y26 A 链的多滞后 MSD 误差分别为 **0.108** 和 **0.860**。论文的 RNA 时间评测采用 1 ns 间隔，下方短程示例采用 0.5 ns。[图 2f 的 30 个 RNA 结果](assets/rna.png)

```bash
lq-molecule-predict \
  --rna-case-dir /path/to/rna_case_dir \
  --anchor-frame 0 \
  --future-frames 40 \
  --dt-ns 0.5 \
  --gpu 0 \
  --out-dir outputs/rna_run
```

### （3）逆向时间倒推（Backward Retrodiction）

在 6PI5 案例中，以锚点及后续观测坐标重建 20 ns 前的构象，口袋 RMSD 为 **0.87 Å**，配体 RMSD 为 **0.61 Å**。[图 5f 的结构与位点误差](assets/6pi5.png)

```bash
lq-molecule-predict \
  --neural-only \
  --direction backward \
  --input-pt /path/to/input.pt \
  --future-frames 40 \
  --dt-ns 1.0 \
  --gpu 0 \
  --out-dir outputs/backward_run
```

### （4）双态过渡路径桥接插值（Two-State Interpolation，输出含首尾共 21 帧）

腺苷酸激酶（AdK）以 4AKE 和 1AKE 为两端。采样五条路径时，对留出晶体结构 1E4Y 的 RMSD 为 **0.95 Å**（图 5a）。图 5c 标注的 **0.75 Å** 衡量 1.6、20、200 ns 三种时长下所得 Cα 过渡路径之间的差异。[图 5c 的路径对照](assets/adk.png)

```bash
lq-molecule-predict \
  --direction interpolate \
  --input-pt /path/to/stateA_input.pt \
  --end-xyz /path/to/stateB_coords.npy \
  --dt-ns 0.2 \
  --gpu 0 \
  --out-dir outputs/interp_run
```

---

## 3. 轨迹有效帧与连续动力学分段校验

```bash
lq-molecule-predict --score-only outputs/guided_run/trajectory_guided.npz
```

在下游评估脚本中读取：
```python
from lq_molecule import LQMoleculePredictor

traj = LQMoleculePredictor.load_guided_trajectory("outputs/guided_run/trajectory_guided.npz")
valid_xyz = traj["positions"][traj["prediction_valid_mask"]]  # 静态构象分布指标仅使用有效预测帧
for seg in traj["dynamics_segments"]:                         # 动力学自相关指标按连续无缺口段评估
    seg_xyz = traj["positions"][seg]
```

---

## 4. 许可证说明

本仓库的推理代码采用[学术研究许可证](LICENSE)。[Hugging Face 上的模型权重](https://huggingface.co/LingQiongAILab/LQ-Molecule)采用 [CC BY-NC-SA 4.0](https://huggingface.co/LingQiongAILab/LQ-Molecule/blob/main/LICENSE)。第三方组件沿用各自上游许可，详见 [NOTICE](NOTICE)。

---

## 5. 引用（Citation）

```bibtex
@misc{wang2026lqmolecule,
  author = {Wang, Yi and Zeng, Xincheng and Yuan, Sihao and Li, Shimian and Zhao, Tianyu and Han, Yilin and Ren, Zhixiang},
  title  = {{LQ-Molecule}: Modeling all-atom biomolecular dynamics},
  year   = {2026},
  eprint = {2612.11317},
  archivePrefix = {arXiv},
  primaryClass = {q-bio.BM},
  doi    = {10.48550/arXiv.2612.11317},
  url    = {https://arxiv.org/abs/2612.11317}
}
```
