# LQ-molecule 1.0.0 中文快速使用指南

本仓库为 **LQ-Molecule**（*LQ-Molecule: Modeling all-atom biomolecular dynamics*，Yi Wang†, Xincheng Zeng†, Sihao Yuan, Shimian Li, Tianyu Zhao, Yilin Han, Zhixiang Ren✉ · **LingQiong AI Lab**）的官方推理代码库。模型权重（纯 `SafeTensors` 格式，`6,228` 个张量，独立的 CCD 词典含经校验的 pickle 文件）托管于 Hugging Face Hub（[`LingQiong-Lab/LQ-molecule`](https://huggingface.co/LingQiong-Lab/LQ-molecule)）。

<p align="center">
  <a href="assets/ensemble-fidelity-throughput.png"><img src="assets/ensemble-fidelity-throughput.png" width="920" alt="上图比较五个匹配测试集（262 个体系）的构象系综保真度，下图比较单张 NVIDIA GPU 上的吞吐量与保真度。"></a>
</p>

## 推理与论文评测

本版提供通用推理。单结构且没有历史帧时，默认使用微时滞初始化。论文评测另用带条件判断的倒推初始化、分数据集采样参数及额外几何处理。默认命令不能直接复现论文表格。本包未附测试集划分及专用评测流程。

仅使用可信输入。模型以 SafeTensors 保存，单独提供的 RDKit 词典使用 pickle，解码前会核验哈希。输入和缓存采用受限加载，含自定义对象的旧文件应先在可信环境转换为普通张量字典。推理包不会向在线 MSA 服务发送序列。指定本地模型目录即可离线加载。

---

## 模型架构

Protenix 和 OpenFold 提供静态 Pairformer、原子注意力和扩散骨干组件。
LQ-molecule 通过 [CoreIntegration](src/lq_molecule/model/core.py) 将当前状态、历史记忆和位移尺度接入骨干，在同一文件的时序块和坐标解码器中加入连续物理时间与扭转更新。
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

## 输入前提

以下命令使用预处理后的张量特征。本发布包不能把原始 PDB/mmCIF 或 SMILES 直接转换为 `input.pt`，也不包含力场化学包生成器。引导推理须另行准备同一体系的化学包、引导参数及原子映射；文件要求见 [INPUTS.md](INPUTS.md)。下方占位路径并非随包提供的示例数据。

## 2. 四大核心推理模式

每次推理请指定新的空输出目录。没有真实历史帧时，micro_lag 构造微滞后历史，raw_zero 将历史槽位标为无效。

安装后可直接使用命令行工具 `lq-molecule-predict`（或 `python run_online.py`）：

### （1）蛋白 / 蛋白-配体 + 在线力场引导与回退修复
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

本项目的原创代码与预训练模型权重遵循 [LQ-molecule Non-Commercial Academic Research License v1.0](LICENSE)（仅限非商业学术研究使用）。第三方组件沿用各自上游许可，详见 [NOTICE](NOTICE)。

---

## 5. 引用（Citation）

```bibtex
@misc{wang2026lqmolecule,
  author = {Wang, Yi and Zeng, Xincheng and Yuan, Sihao and Li, Shimian and Zhao, Tianyu and Han, Yilin and Ren, Zhixiang},
  title  = {{LQ-Molecule}: Modeling all-atom biomolecular dynamics},
  year   = {2026},
  note   = {Manuscript}
}
```
