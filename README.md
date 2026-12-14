# 编解码器深度对称对统一图像恢复的影响

基于 [NAFNet](https://github.com/megvii-research/NAFNet) 的三任务联合训练课程实验。比较同一尺度内的网络块如何在编码端与解码端分配。两种模型均为 width 32，共 36 个 NAFBlock、29,159,715 个可训练参数。解码器按低分辨率到高分辨率排列。

| 模型 | 编码器 | 中间层 | 解码器 |
| --- | --- | --- | --- |
| A 原版 | 2, 2, 4, 8 | 12 | 2, 2, 2, 2 |
| B 深度对称 | 2, 2, 3, 5 | 12 | 5, 3, 2, 2 |

## 无需 GPU 的结果核验

使用 Python 3.11 或更高版本，在仓库根目录运行以下命令。两条命令仅依赖标准库。

```bash
python aio_ab.py
python analyze_haze.py /path/to/paired_seed20.csv /path/to/paired_seed30.csv
```

第一条命令读取脚本内保存的正式验证均值，计算三个种子在 4k、8k、12k 的配对差和样本标准差。先对 CBSD68 的三个噪声强度等权平均，再对去噪、去雨、去雾等权平均。第二条命令需要自行提供本地复评 CSV，仓库不包含逐图记录。下表为 12k 时三个种子的平均差值（B 减 A）。

| 任务 | PSNR 差值 (dB) | SSIM 差值 |
| --- | ---: | ---: |
| 去噪 | +0.0237 | +0.000634 |
| 去雨 | −0.1745 | +0.001006 |
| 去雾 | +0.1715 | +0.012956 |
| 三任务平均 | +0.0069 | +0.004865 |

三任务 PSNR 配对差的样本标准差为 0.1993 dB。三个种子中有两个下降，平均增益对训练随机性敏感。

## 去雾误差分析

输入 CSV 每行对应一张图。必需列为 sample_id 以及前缀 A_、B_ 分别搭配 psnr、ssim、mse、dc、spatial 组成的十列。原实验每个种子评估 500 张 SOTS-Outdoor 测试图。符号对的第一位对应 PSNR，第二位对应 SSIM。每张图按 RGB 通道分别计算误差均值，将其平方后对通道取平均，得到 dc。其余去均值后的残差均方值记为 spatial。脚本逐行核对两项之和与 MSE 的一致性。

种子 20 的总 MSE 上升，均值偏差项占净增量的 81.1%。种子 30 的误差下降，同一项占净降幅的 71.1%。这两份 CSV 来自独立的逐图复评，数值精度与正式训练日志略有差别。

## 训练和推理

训练代码由实验使用的 Kaggle Notebook 整理而来，统一了种子参数与入口。原实验种子 10 在 8k 后恢复，整理版按连续训练组织。训练需要 CUDA、PyTorch、NumPy、Pillow、7zz 和上游 NAFNet 仓库的 BasicSR 实现。将上游仓库根目录加入 PYTHONPATH。

```bash
python aio_ab.py smoke --seed 20
python aio_ab.py formal --seed 20
```

训练入口依赖原实验私有 V3 数据挂载及脚本 SUMS 中的文件校验值。请为各次运行使用独立的干净工作目录与临时环境。使用其他数据布局时需要改写 prepare()，并保持训练和测试的清晰底图互不重叠。每次更新仅采样一种任务，每三个更新覆盖全部任务。正式训练每模型 12,000 步。

- 去噪使用 BSD400 和 WED，测试采用 CBSD68，噪声标准差为 15、25、50。
- 去雨训练采用 200 对图像，Rain100L 测试 100 对。
- 去雾训练采用筛选后的 RESIDE OTS，SOTS-Outdoor 测试 500 对。

SIDD 单任务双权重比较脚本使用 PyTorch、lmdb、PyYAML、Pillow 和上游依赖。验证目录应包含 input_crops.lmdb 和 gt_crops.lmdb。输出目录必须尚未存在。

```bash
python scripts/evaluate_sidd_dual.py --val-root datasets/SIDD/val \
  --self-weight self.pth --official-weight official.pth \
  --device cuda --out results/sidd-check --smoke-only
```

完整验证时移除 --smoke-only 并指定新的输出目录。数据集、权重、运行凭据和报告原件均未收录。

## 来源

Chen et al., [Simple Baselines for Image Restoration](https://arxiv.org/abs/2204.04676), ECCV 2022。上游 NAFNet 许可见 NAFNet-LICENSE。课程实验包含网络块重分配、多任务采样、配对评估与误差分析。使用 ChatGPT 和 Codex 辅助整理代码与核对结果。
