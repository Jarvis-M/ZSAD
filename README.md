# CV-RPM V7 Post（无 MLF）

CV-RPM 使用冻结的 **DINOv3-Large ViT-L/16** 做跨数据集图像异常检测与像素定位。模型在 VisA 上进行单阶段监督训练，在外部目标数据集上进行零样本评测。目标域图片和标签不参与训练、建库或选权。

默认使用 [V7 Post 配置](configs/v7_post.yaml)。分类和分割都采用四层固定等权平均，保留图像库和像素库。输入为 **512 × 512**，训练批大小为 **24**，训练 **20 轮**，随机种子为 **42**。训练完成后自动评测外部数据集。

## 快速开始

建议使用 Python 3.11 或 3.12。先安装与本机显卡驱动匹配的 PyTorch，再安装其余依赖。在项目根目录运行以下命令。

```bash
python -m pip install -r requirements.txt
git clone https://github.com/facebookresearch/dinov3.git DINOv3
git -C DINOv3 checkout 54694f7627fd815f62a5dcc82944ffa6153bbb76
```

按 [DINOv3 官方说明](https://github.com/facebookresearch/dinov3)获取 ViT-L/16 预训练权重。官方源码和预训练权重需单独准备，使用时请遵循 [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/54694f7627fd815f62a5dcc82944ffa6153bbb76/LICENSE.md)。

默认读取本地 Hugging Face 格式的权重目录，也可在配置中将 `backbone.weights` 指向兼容的官方权重文件。

```text
ZSAD/
├── DINOv3/
│   └── dinov3/
├── pretrained/
│   └── DINOv3-Large/
│       ├── config.json
│       └── model.safetensors
└── data/
    ├── VisA/
    │   ├── split_csv/2cls_highshot.csv
    │   └── ...
    ├── MVTec-AD/
    ├── Kvasir/
    └── ...
```

VisA 原始图片和掩码路径按 CSV 中的相对路径解析。其他数据集放在各自的子目录中。配置中的数据、输出、主干源码和权重路径均可使用绝对路径，或相对于项目根目录的路径。

## 训练与评测

检查数据划分、文件存在性和标注覆盖情况，然后启动训练。

```bash
python run.py inspect --data-root data
python run.py train --config configs/v7_post.yaml --device cuda
```

省略 `--config` 时同样使用 V7 Post。`configs/default.yaml` 保留相同配置供旧命令使用。若需复现之前的内部 Adapter 版本，请显式传入 [V7 的 10 轮配置](configs/v7_dense_10epochs.yaml)。

默认输出到 `runs/cvrpm_v7_post_no_mlf_20epochs/`，与旧版输出分开。可用 `--output` 为新实验指定独立目录。添加 `--skip-test` 可以跳过训练后的自动评测。

| 文件 | 内容 |
| --- | --- |
| `best_cls.pt` | VisA TEST 中 I-AUROC 最高的分类分支和同轮图像库 |
| `best_seg.pt` | VisA TEST 中 (P-AUROC + P-PRO) / 2 最高的分割分支和同轮像素库 |
| `last.pt` | 最近完整轮次的参数、优化器、随机状态和历史最优分支快照 |
| `best.pt` | 两个最优分支和各自对应的库，供最终评测使用 |
| `training_summary.json`、`history.json` | 选中轮次、源域验证结果和逐轮训练记录 |
| `metrics.csv`、`metrics.json` | 按数据集汇总的指标、样本数和不可用原因 |

两个分支可以来自不同轮次。冻结的 DINOv3-Large 主干权重始终单独加载。续训使用 `last.pt`，配置中的轮数表示总轮数。

```bash
python run.py train --device cuda --resume runs/cvrpm_v7_post_no_mlf_20epochs/last.pt
```

使用组合权重重新评测。若更换机器，可通过 `--backbone-repo` 和 `--backbone-weights` 指定本地主干路径。

```bash
python run.py evaluate --checkpoint runs/cvrpm_v7_post_no_mlf_20epochs/best.pt --device cuda --data-root data --output runs/post_no_mlf_eval --backbone-repo DINOv3 --backbone-weights pretrained/DINOv3-Large
```

默认只输出指标。添加 `--save-maps` 可保存异常图数组，`--ablations` 可对同一份权重额外比较 `head`、`memory` 和 `hybrid` 三种推理方式。只加载来源可信的训练权重。

旧版 V7 Post 权重仍可通过 `--checkpoint` 显式指定，评测时按权重中保存的原结构加载。移除 MLF 后需从预训练主干重新训练，不能用旧版 `last.pt` 续训新结构。

## 模型结构

主干导出第 6、12、18、24 个 Transformer block 的特征，配置中的零起始索引为 `[5, 11, 17, 23]`。两个分支共享冻结主干的前向结果，各自训练专用参数。

- **图像分类**使用带残差的分类 Adapter，在每层融合 CLS 头和 patch 级 MIL 头的输出，再对四层的分类 logits 取平均。图像库的查询向量由各层归一化的 CLS 描述符等权平均后再次归一化得到。
- **像素定位**在主干输出之后，分别对四层 patch token 应用无跳连的 `LayerNorm → Linear → GELU → Linear`。对空间残差适配器（SRA）的四层输出取平均，直接送入余弦分类头，归一化后的特征用于像素检索。保留原生 patch 预测头和 Sobel 引导的细化解码器。
- **层间聚合**由 `learn_layer_weights: false` 固定为等权平均，四层各占 0.25。`use_multiscale_context: false` 去掉分割端的多尺度上下文卷积和对应跳连。两侧均无可学习的跨层权重。
- **检索融合**只用 VisA TRAIN 特征建立图像库和像素库。两个库各有正常与异常原型。默认采用 `hybrid`，图像与像素检索的融合系数分别为 0.25 和 0.5。`pixel_fusion: direct` 在输出分辨率上按检索支持度直接融合像素库分数与精细分数。无检索支持的区域保留任务头分数。

## 外部评测协议

VisA TEST 用于源域选权，默认从最终评测中排除。每个目标数据集合并全部类别计算一次指标。各数据集优先使用明确的 test 目录或元数据划分，另有以下规则。

- Kvasir 使用全部配对图像与掩码。
- CVC-ColonDB 和 CVC-ClinicDB 优先使用显式 test 划分。无显式划分时，使用根目录 `images/` 和 `masks/` 下相对文件名及扩展名严格一致的配对数据。

| 指标 | 定义 |
| --- | --- |
| I-AUROC | 图像级 ROC 曲线下面积 |
| I-AP | 图像级平均精度 |
| P-AUROC | 像素级 ROC 曲线下面积 |
| P-PRO | 8 连通异常区域等权，FPR 从 0 到 0.30 的 PRO 曲线下面积除以 0.30 |

图像级指标按原始排序计算，像素级指标使用 65,536 个分箱。输出取值为 0 到 1。缺少有效标注或指标无定义时保留空值并记录原因。仅含异常图像的数据集可能得到 I-AP = 1，该数值没有分类区分意义，汇总时应排除。

## 验证安装

```bash
python run.py smoke --output runs/smoke_v7_post
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

`smoke` 使用合成数据和小型随机主干，运行两轮训练、分支选权、保存及评测。完整测试套件还需要上面指定的官方 DINOv3 源码。测试数据的结果仅用于验证流程。
