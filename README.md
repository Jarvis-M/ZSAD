# CV-RPM v7

基于冻结 **DINOv3-Large** 的跨数据集视觉异常检测。默认使用 **512×512、batch size 8、单阶段10轮**训练，分别选择分类和分割参数，训练结束后自动测试 `data` 下的数据集。

训练监督、双原型库构建和模型选择均使用 VisA。外部目标数据仅用于最终测试，不参与训练、建库或选权。

## 安装

建议使用 Python 3.11 或 3.12。先安装适合本机显卡驱动的 PyTorch，再安装运行依赖：

```bash
python -m pip install -r requirements.txt
```

将官方 DINOv3 源码放在项目根目录的 `DINOv3` 下，使用已验证的提交：

```bash
git clone https://github.com/facebookresearch/dinov3.git DINOv3
git -C DINOv3 checkout 54694f7627fd815f62a5dcc82944ffa6153bbb76
```

按 [DINOv3 官方说明](https://github.com/facebookresearch/dinov3)获取 Large 预训练权重。默认读取本地 Hugging Face 格式目录：

```text
pretrained/DINOv3-Large/
├── config.json
└── model.safetensors
```

也可在 `configs/default.yaml` 的 `backbone.weights` 中指定兼容的官方 ViT-L/16 权重文件。主干源码和预训练权重单独准备；其使用遵循 [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/54694f7627fd815f62a5dcc82944ffa6153bbb76/LICENSE.md)。加载失败会报错，不会回退为随机主干。

## 文件结构

```text
configs/default.yaml     默认 v7 配置
cvrpm/                   模型、训练、数据读取、检索和评价
scripts/audit_data.py     数据标签及掩码检查
tests/                   核心功能与默认版本检查
run.py                   训练、评估及流程验证入口
```

数据放在 `data/<数据集名称>/` 下。VisA 使用原始图片、掩码及官方 `split_csv/2cls_highshot.csv`；CSV 中的图片和掩码路径相对于 `data/VisA`。目标数据使用各自的 test 划分；Kvasir 使用全部配对图片与掩码。

可以在配置中修改 `data_root`、`backbone.repo`、`backbone.weights` 和 `output_dir`。相对路径从项目根目录解析，绝对路径也可直接使用。

## 默认模型

- **分类分支**：读取冻结主干的原始 CLS/patch 特征，经分类专用 adapter、CLS 头和局部 MIL 头输出图像分数，配套图像双原型库。
- **分割分支**：在主干选定层插入残差 adapter，融合空间特征与原始 patch 先验，再用 RGB/边缘细化解码器提高分割分辨率，配套像素双原型库。
- **源域检索**：正常、异常双库由 VisA TRAIN 特征建立，使用源域路由和跨图校准。默认 `fusion: hybrid` 将可靠检索证据融合进任务头输出；目标测试时保持模型与库固定。

分类和分割具有独立的可训练参数，两者在同一个训练循环中共同优化。默认 v7 开关为：

```yaml
model:
  task_decoupling: true
  dense_refinement: true
  evidence_adaptation: false
training:
  epochs: 10
```

默认主干层索引 `[5, 11, 17, 23]` 为零起始索引，对应第6、12、18、24个 block。512输入得到32×32 patch 网格；默认启用分割 crop 监督和源库 crop 特征，关闭分块推理。

## 训练、选权与测试

先检查数据，再启动训练：

```bash
python run.py inspect --data-root data
python run.py train --config configs/default.yaml --device cuda
```

`training.epochs` 表示总训练轮数，默认10轮。每轮只使用 VisA TRAIN 提供监督和构建记忆库，在整个 VisA TEST 上选择参数：

| 文件 | 保存内容 |
|---|---|
| `best_cls.pt` | I-AUROC 最好的分类参数及匹配的图像库 |
| `best_seg.pt` | `(P-AUROC + P-PRO) / 2` 最好的分割参数及匹配的像素库 |
| `last.pt` | 最近一轮参数、优化器、随机状态和最佳任务快照，用于续训 |
| `best.pt` | 训练结束后组合的最佳分类、分割参数与各自匹配的库 |

两个分支可以来自不同轮次；实际轮次记录在 `best.pt` 的 `selected_epochs` 中。原始 DINOv3 权重单独加载，不重复保存到训练 checkpoint。

训练结束后自动执行全数据集评估，并在 `runs/cvrpm_v7_dense_10epochs` 中保存 `metrics.csv`、`metrics.json`、训练历史和来源记录。默认不保存预测图。VisA TEST 用于源域选权，其结果作为源域验证结果解释；其他数据集不参与选权。

续训使用 `last.pt`，继续完成配置规定的总轮数：

```bash
python run.py train --config configs/default.yaml --device cuda --resume runs/cvrpm_v7_dense_10epochs/last.pt
```

单独评估已组合的最佳权重：

```bash
python run.py evaluate --checkpoint runs/cvrpm_v7_dense_10epochs/best.pt --device cuda
```

需要单独记录任务头、纯检索和混合检索结果时，可增加 `--ablations`；训练阶段增加 `--skip-test` 可跳过结束后的自动测试。

## 四项评价指标

每个数据集的全部类别合并计算一次，输出以下列名：

| 列名 | 定义 |
|---|---|
| `I-AUROC` | 图像级 AUROC |
| `I-AP` | 图像级 Average Precision |
| `P-AUROC` | 像素级 AUROC |
| `P-PRO` | FPR≤0.30 范围内的归一化 AUPRO，8连通异常区域等权 |

图像指标精确计算；像素指标采用固定65536分箱。掩码以最近邻方式调整尺寸。没有有效标注或指标无法定义时保留空值并记录原因。仅含异常图片的数据集可能得到 I-AP=1，该数值会附带无分类区分意义的说明。

## 验证代码

安装开发依赖并运行核心检查：

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python run.py smoke --output runs/smoke_v7_release
```

`smoke` 使用随机 Tiny 主干和生成数据，验证10轮训练、独立选权、保存加载及自动测试流程；它不产生正式模型成绩。正式训练使用本地 DINOv3-Large 权重。
