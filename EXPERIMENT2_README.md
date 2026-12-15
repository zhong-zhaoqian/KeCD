# 实验2：双增强图（AEG + REG）互补性验证

## 研究问题

审稿人质疑：真的需要两个图吗？一个够不够？

## 实验设计

### 核心假设

```
KeCD 使用双图对比学习:
├── G_AEG (属性增强图): 114 + 123 = 237维
└── G_REG (关系增强图): 114 + 118 = 232维

问题：这两种图是否互补？还是功能重复？
```

### 对照实验组

| 实验组 | 预训练方式 | 微调方式 | 假设 |
|--------|-----------|---------|------|
| **AEG-only** | 仅用属性增强图 | 属性增强图 | 单独AEG是否足够？ |
| **REG-only** | 仅用关系增强图 | 关系增强图 | 单独REG是否足够？ |
| **KeCD (Dual)** | 双图对比学习 | 属性增强图 | 双图是否互补？ |

### 预训练对比

```
┌─────────────────────────────────────────────────────────────────┐
│                        预训练阶段                                  │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  AEG-only:        REG-only:         KeCD (Dual):               │
│  ┌─────────┐     ┌─────────┐       ┌─────────┐                │
│  │ G_AEG   │     │ G_REG   │       │ G_AEG   │                │
│  │   ↕     │     │   ↕     │       │   ↕     │                │
│  │ G_AEG'  │     │ G_REG'  │       │ G_REG   │                │
│  └─────────┘     └─────────┘       └─────────┘                │
│                                                                  │
│  对比学习:        对比学习:         对比学习:                    │
│  同图增强         同图增强          跨图增强                    │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

### 特征维度

```
属性增强图 (AEG):
├─ 原子特征: 114 (基础) + 123 (属性知识) = 237维
└─ 边特征: 237 + 5 = 242维

关系增强图 (REG):
├─ 原子特征: 114 (基础) + 118 (关系知识) = 232维
└─ 边特征: 232 + 5 = 237维

双图互补:
├─ AEG 提供: 元素属性知识（电负性、原子半径等）
└─ REG 提供: 元素关系知识（化学键类型、电子分布等）
```

## 数据集

| 数据集 | 任务类型 | 样本数 | 描述 |
|--------|----------|--------|------|
| **BBBP** | 分类 | ~2000 | 血脑屏障渗透性预测 |
| **BACE** | 分类 | ~1500 | β-分泌酶抑制剂预测 |
| **FreeSolv** | 回归 | ~600 | 水合自由能预测 |
| **Lipophilicity** | 回归 | ~4000 | 亲脂性预测 |

## 运行方法

### 1. 预训练

```bash
# AEG-only 预训练
python DIG-Mol_exp2.py --mode AEG --config config_pretrain_exp2.yaml
# 模型保存: ckpt/exp2_pretrain_AEG/

# REG-only 预训练
python DIG-Mol_exp2.py --mode REG --config config_pretrain_exp2.yaml
# 模型保存: ckpt/exp2_pretrain_REG/

# KeCD (Dual) 预训练
python DIG-Mol_exp2.py --mode Dual --config config_pretrain_exp2.yaml
# 模型保存: ckpt/exp2_pretrain_Dual/
```

### 2. 微调

```bash
# 运行所有实验组
python experiment2_run.py --task BBBP --exp All

# 仅运行 AEG-only
python experiment2_run.py --task BBBP --exp AEG

# 仅运行 REG-only
python experiment2_run.py --task BBBP --exp REG

# 仅运行 KeCD (Dual)
python experiment2_run.py --task BBBP --exp Dual
```

### 完整实验脚本

```bash
# 运行所有数据集
for task in BBBP BACE FreeSolv Lipophilicity; do
    python experiment2_run.py --task $task --exp All
done
```

## 代码文件

| 文件 | 描述 |
|------|------|
| `DIG-Mol_exp2.py` | 实验2预训练脚本 (支持AEG/REG/Dual三种模式) |
| `experiment2_run.py` | 实验2微调脚本 |
| `models/dignn_exp2.py` | 支持所有图类型的DIGNN模型 |
| `dataset/datasetchange_exp2.py` | 实验2微调数据集类 |
| `dataset/datasetchange.py` | 实验2预训练数据集类 |
| `config_pretrain_exp2.yaml` | 预训练配置文件 |

## 预期结果分析

### 情况1：KeCD > AEG ≈ REG
```
结论：双图互补有效
解释：
- AEG 和 REG 各有独特信息
- 跨图对比学习促进特征互补
- 单一视图无法捕获完整信息

论文表述：
"The complementary nature of AEG and REG is validated by the superior
performance of KeCD over single-view baselines. AEG captures element
attribute knowledge while REG captures element relational knowledge,
and their combination through cross-view contrastive learning yields
more comprehensive molecular representations."
```

### 情况2：KeCD ≈ AEG ≈ REG
```
结论：双图冗余
解释：
- 两种知识可能重叠
- 简化为单图可能更高效

论文修正：
建议只使用一种图进行预训练，以简化方法。
```

### 情况3：AEG > REG 或 REG > AEG
```
结论：某一知识更重要
解释：
- 属性知识 或 关系知识 更重要
- 可以优先使用更有效的知识类型

论文建议：
"Among the two types of domain knowledge, [AEG/REG] contributes more
to downstream tasks. Future work could explore weighted combinations
or focus on the more informative knowledge type."
```

## 预训练时间估算

| 模式 | 时间 | GPU内存 |
|------|------|---------|
| AEG-only | ~12小时 | 中等 |
| REG-only | ~12小时 | 中等 |
| KeCD (Dual) | ~24小时 | 较大 |

## 结果记录表

| 数据集 | AEG-only | REG-only | KeCD (Dual) | 结论 |
|--------|----------|----------|-------------|------|
| BBBP | | | | |
| BACE | | | | |
| FreeSolv | | | | |
| Lipophilicity | | | | |

## 注意事项

1. **预训练模型**：确保先完成预训练再微调
2. **GPU内存**：Dual模式需要更多显存
3. **训练时间**：完整实验可能需要 2-3天
