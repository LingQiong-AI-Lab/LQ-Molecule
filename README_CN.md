# LQ-Molecule 1.0.0 中文快速使用指南

[![arXiv:2612.11317](https://img.shields.io/badge/arXiv-2612.11317-b31b1b.svg)](https://arxiv.org/abs/2612.11317) · [论文 PDF](https://arxiv.org/pdf/2612.11317)

**LQ-Molecule: Modeling all-atom biomolecular dynamics**<br>
Yi Wang†, Xincheng Zeng†, Sihao Yuan, Shimian Li, Tianyu Zhao, Yilin Han, Zhixiang Ren✉<br>
LingQiong AI Lab, Shanghai Smart Logic Technology, Shanghai, China · † 共同第一作者 · ✉ 通讯作者

[快速开始](#快速开始) · [四类示例](examples/README.md) · [模型权重](https://huggingface.co/LingQiongAILab/LQ-Molecule) · [输入要求](INPUTS.md) · [English](README.md)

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

示例演示如何使用已发布的权重进行推理，不能直接复现论文评测表格。请仅使用可信输入。加载时会校验权重与化学组分词典。离线运行时，用 `--model-dir` 指定本地模型目录。

---

## 模型架构

Protenix 和 OpenFold 提供静态 Pairformer、原子注意力和扩散骨干组件。
LQ-Molecule 通过 [CoreIntegration](src/lq_molecule/model/core.py) 将当前状态、历史记忆和位移尺度接入骨干，在同一文件的时序块和坐标解码器中加入连续物理时间与扭转更新。
[采样器](src/lq_molecule/sampler_schedules.py) 为每条轨迹选择历史，并向去噪过程提供噪声和引导回调。
力场引导流程见 [求解器入口](src/lq_molecule/physics_core/certified_solver.py) 和 [窗口恢复策略](src/lq_molecule/physics_core/window_policy.py)。各阶段对应的代码见[英文架构表](README.md#architecture-and-extension-points)。

## 快速开始

在新的 Python 3.10+ 环境中，从仓库根目录安装四类示例所需的依赖。

```bash
python -m pip install ".[hub,examples]"
```

如需力场引导，请改用 Conda 安装。

```bash
conda env create -f environment.yml
conda activate lq-molecule
```

以下命令将[模型和化学组分词典](https://huggingface.co/LingQiongAILab/LQ-Molecule)下载到 Hugging Face 缓存，并用 CUDA 预测一帧。如果已有包含 `weights/` 和 `assets/ccd/` 的本地目录，将第一行替换为 `MODEL_DIR=/path/to/model`。

```bash
MODEL_DIR=$(python -c 'from lq_molecule import resolve_pretrained_dir; print(resolve_pretrained_dir())')
python examples/prepare_protein.py examples/protein.pdb --model-dir "$MODEL_DIR" --out protein.pt
lq-molecule-predict --neural-only --model-dir "$MODEL_DIR" --input-pt protein.pt \
  --out-dir outputs/protein --future-frames 1 --dt-ns 1
```

轨迹保存在 `outputs/protein/trajectory.npz`。使用 mmCIF 时，将输入文件换成 `examples/protein.cif`。每次运行请使用新的输出路径。另见[四类示例](examples/README.md)和[输入要求](INPUTS.md)。

## 推理示例

### （1）蛋白 / 蛋白-配体 + 在线力场引导与回退修复

在结合柔红霉素的 LmrR（3F8F）中，从 45–68 ns 到 215–238 ns 窗口，口袋宽度的中位数在 LQ-Molecule 轨迹中增加 **9.7 Å**，在参考 MD 中增加 **12.8 Å**。下方显式指定文件的短程示例按 1 ns 间隔生成 40 个未来帧。[图 3d 的轨迹与结构对照](assets/3f8f.png)

```bash
lq-molecule-predict \
  --input-pt /path/to/input.pt \
  --bundle /path/to/chemistry/system \
  --parameters /path/to/parameters/system.npz \
  --repair-mapping /path/to/repair_mapping.npz \
  --future-frames 40 \
  --dt-ns 1.0 \
  --gpu 0 \
  --out-dir outputs/guided_run
```

### （2）RNA 全原子动力学推理

在 RNADynBench 的 30 个 RNA 上，LQ-Molecule 和 BioEmu2 propagation 的 C1′ RMSF 平均绝对误差分别为 **1.25 Å** 和 **2.97 Å**，参考主成分空间中的平均 Wasserstein 距离（W₂）分别为 **3.70 Å** 和 **5.09 Å**。单个案例 1Y26 A 链的多滞后 MSD 误差分别为 **0.108** 和 **0.860**。论文的 RNA 时间评测采用 1 ns 间隔，下方合成示例采用 0.5 ns。请先按[快速开始](#快速开始)设置 `MODEL_DIR`。[图 2f 的 30 个 RNA 结果](assets/rna.png)

```bash
python examples/prepare_rna.py examples/rna.cif --model-dir "$MODEL_DIR" --out rna.pt
lq-molecule-predict --neural-only --model-dir "$MODEL_DIR" --input-pt rna.pt \
  --out-dir outputs/rna --future-frames 1 --dt-ns 0.5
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

## 轨迹有效帧与连续动力学分段校验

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

## 许可证说明

本仓库的推理代码采用[学术研究许可证](LICENSE)。[Hugging Face 上的模型权重](https://huggingface.co/LingQiongAILab/LQ-Molecule)采用 [CC BY-NC-SA 4.0](https://huggingface.co/LingQiongAILab/LQ-Molecule/blob/main/LICENSE)。第三方组件沿用各自上游许可，详见 [NOTICE](NOTICE)。

---

## 引用（Citation）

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
