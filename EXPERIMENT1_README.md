# 实验1：简化图必要性验证

## 研究问题

审稿人质疑：凭什么要把原子杂化（hybridization）、手性（chirality）、芳香性（aromaticity）等特征mask掉？会不会损害性能？

## 实验设计

### 方案B（最终实现）：从预训练开始区分

由于审稿人质疑的是"简化图是否损失信息"，我们需要**从预训练开始**使用不同的图类型，以确保公平比较：

```
预训练模型 A (KeCD):
├── 使用: 简化图(114维) + 知识注入
├── 保存路径: ckpt/20250105_1200_zhishi/
└── 对比学习: G_sim_feat ↔ G_sim_rela

预训练模型 B (Full Graph + KI):
├── 使用: 完整图(273维) + 知识注入
├── 保存路径: ckpt/fullgraph_pretrain/
└── 对比学习: G_full_feat ↔ G_full_rela

微调实验:
├── KeCD: 简化图 + 知识 → 加载模型A权重
└── Full Graph + KI: 完整图 + 知识 → 加载模型B权重
```

### 对照实验组

| 实验组 | 预训练图类型 | 原子特征维度 | 边特征维度 |
|--------|-------------|-------------|-----------|
| **KeCD** | 简化图 + 知识 | 114 + 知识 | 119 |
| **Full Graph + KI** | 完整图 + 知识 | 273 + 知识 | 287 |

### 特征对比

```
完整原子特征 (273维):
├─ atomic_num: 100维 (one-hot)
├─ degree: 7维
├─ formal_charge: 6维
├─ hybridization: 6维 (SP, SP2, SP3, SP3D, SP3D2)
├─ aromaticity: 2维
├─ chiral_tag: 5维
├─ num_Hs: 6维
├─ partial_charge: 1维
├─ radical_electrons: 3维
├─ ring_size: 8维
├─ ... 其他
└─ 总计: 273维

简化原子特征 (114维):
├─ atomic_num: 101维 (one-hot)
├─ degree: 7维
└─ formal_charge: 6维
```

## 预训练运行方法

### 1. KeCD 预训练（已有）

```bash
python DIG-Mol.py
# 模型保存在: ckpt/20250105_1200_zhishi/checkpoints/model.pth
```

### 2. Full Graph + KI 预训练（新创建）

```bash
python DIG-Mol_fullgraph.py
# 模型保存在: ckpt/fullgraph_pretrain/checkpoints/model.pth
```

## 微调运行方法

```bash
# 运行两个对照组 (BBBP)
python experiment1_run.py --task BBBP --exp Both --gpu cuda:0

# 运行两个对照组 (FreeSolv)
python experiment1_run.py --task FreeSolv --exp Both --gpu cuda:0

# 仅运行 KeCD 基线
python experiment1_run.py --task BBBP --exp KeCD

# 仅运行 Full Graph + KI 对照组
python experiment1_run.py --task BBBP --exp FullKI
```

### 详细参数

```bash
python experiment1_run.py \
    --task BBBP \
    --exp Both \
    --knowledge feat \
    --gpu cuda:0 \
    --pretrained 20250105_1200_zhishi   # KeCD 预训练模型
    # 或
    --pretrained fullgraph_pretrain     # Full Graph 预训练模型
```

## 代码文件

| 文件 | 描述 |
|------|------|
| `DIG-Mol.py` | KeCD 预训练脚本 (简化图 + 知识) |
| `DIG-Mol_fullgraph.py` | Full Graph 预训练脚本 (完整图 + 知识) |
| `experiment1_main.py` | 主微调实验脚本 |
| `experiment1_run.py` | 便捷微调运行脚本 |
| `experiment1_full_graph_dataset.py` | Full Graph 微调数据集类 |
| `experiment1_simplified_dataset.py` | 简化图微调数据集类 |
| `models/dignn_fullgraph.py` | Full Graph DIGNN 模型 |
| `models/dignn_fintune_fullki.py` | 支持所有图类型的微调模型 |
| `config_pretrain_fullgraph.yaml` | Full Graph 预训练配置 |

## 新增文件说明

### 1. `DIG-Mol_fullgraph.py`
- 使用完整原子特征(273维) + 知识进行预训练
- 保存路径包含 "fullgraph" 标识

### 2. `models/dignn_fullgraph.py`
- `DIGNN_FullGraphKI`: 完整图 + 知识注入的 DIGNN 模型
- 支持 396维(G_full+feat) 和 391维(G_full+rela) 原子特征

### 3. `dataset/datasets.py` 新增类
- `MolGraph_Full_WithFeat`: 完整图 + 属性知识 (396维原子)
- `MolGraph_Full_WithRela`: 完整图 + 关系知识 (391维原子)
- `BatchMolGraph_Full_WithFeat`: 批量处理
- `BatchMolGraph_Full_WithRela`: 批量处理

## 预期结果分析

### 情况1：KeCD >= Full Graph + KI
```
结论：简化图有效
解释：
- 移除冗余/噪声特征提升了模型泛化能力
- 知识注入补偿了移除特征带来的信息损失
- 原文动机成立："避免干扰"

论文表述：
"The simplified graph representation removes potentially redundant features
(hybridization, chirality, etc.) that may introduce noise during contrastive
learning. The knowledge injection mechanism compensates for this by providing
domain knowledge about element properties and relationships."
```

### 情况2：KeCD < Full Graph + KI
```
结论：需要修正动机
解释：
- 完整特征包含的信息确实有助于下游任务
- 简化图的主要优势可能是计算效率或正则化效果

论文修正：
建议将动机从"避免干扰"改为：
1. "计算效率"：简化图减少内存和计算开销
2. "正则化"：减少过拟合风险
3. "知识引导"：通过知识注入引导学习

原文Motivation段落建议修改为：
"While full molecular features contain rich information, they may introduce
noise in contrastive learning and increase overfitting risk. The simplified
representation reduces feature dimensionality while knowledge injection provides
domain knowledge. This design also improves computational efficiency during
pre-training."
```

## 注意事项

1. **预训练时间**：Full Graph 预训练需要 ~24-48小时（取决于GPU）
2. **GPU 内存**：Full Graph 特征维度更大，需要更多显存
3. **训练顺序**：先运行预训练，再运行微调实验

## 结果记录表

| 数据集 | KeCD (ROC-AUC/RMSE) | Full Graph + KI (ROC-AUC/RMSE) | 结论 |
|--------|---------------------|--------------------------------|------|
| BBBP | | | |
| FreeSolv | | | |
