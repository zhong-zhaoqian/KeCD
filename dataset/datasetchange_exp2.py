"""
实验2：微调数据集类

支持三种预训练模式:
- AEG-only: 仅使用属性增强图
- REG-only: 仅使用关系增强图
- Dual: 双图对比学习
"""

import os
import sys
import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from rdkit import Chem

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataset.datasets import (
    MolGraph_Simplified_WithFeat, MolGraph_Simplified_WithRela,
    BatchMolGraph_Simplified_WithFeat, BatchMolGraph_Simplified_WithRela,
    ELE_FEAT_DICT, ELE_RELA_DICT, load_element_knowledge
)


class FinetuneDataset_AEG(Dataset):
    """属性增强图微调数据集"""
    def __init__(self, data_path: str, load_knowledge=True):
        df = pd.read_csv(data_path, skip_blank_lines=True)
        self.smiles_list = df.iloc[:, 0].tolist()
        self.labels = df.iloc[:, 1].values.astype(float)

        if load_knowledge:
            load_element_knowledge()

    def __len__(self):
        return len(self.smiles_list)

    def __getitem__(self, idx):
        smiles = self.smiles_list[idx]
        label = torch.tensor(self.labels[idx], dtype=torch.float).unsqueeze(0)
        graph = MolGraph_Simplified_WithFeat(smiles, ELE_FEAT_DICT)
        return graph, label


def finetune_collate_fn_AEG(batch):
    """AEG 微调 collate 函数"""
    graphs, labels = zip(*batch)
    batch_graph = BatchMolGraph_Simplified_WithFeat(list(graphs))
    batch_labels = torch.stack(labels)
    return batch_graph, batch_labels


class FinetuneDataset_REG(Dataset):
    """关系增强图微调数据集"""
    def __init__(self, data_path: str, load_knowledge=True):
        df = pd.read_csv(data_path, skip_blank_lines=True)
        self.smiles_list = df.iloc[:, 0].tolist()
        self.labels = df.iloc[:, 1].values.astype(float)

        if load_knowledge:
            load_element_knowledge()

    def __len__(self):
        return len(self.smiles_list)

    def __getitem__(self, idx):
        smiles = self.smiles_list[idx]
        label = torch.tensor(self.labels[idx], dtype=torch.float).unsqueeze(0)
        graph = MolGraph_Simplified_WithRela(smiles, ELE_RELA_DICT)
        return graph, label


def finetune_collate_fn_REG(batch):
    """REG 微调 collate 函数"""
    graphs, labels = zip(*batch)
    batch_graph = BatchMolGraph_Simplified_WithRela(list(graphs))
    batch_labels = torch.stack(labels)
    return batch_graph, batch_labels


class FinetuneDataset_Dual(Dataset):
    """双图对比学习微调数据集"""
    def __init__(self, data_path: str, load_knowledge=True):
        df = pd.read_csv(data_path, skip_blank_lines=True)
        self.smiles_list = df.iloc[:, 0].tolist()
        self.labels = df.iloc[:, 1].values.astype(float)

        if load_knowledge:
            load_element_knowledge()

    def __len__(self):
        return len(self.smiles_list)

    def __getitem__(self, idx):
        smiles = self.smiles_list[idx]
        label = torch.tensor(self.labels[idx], dtype=torch.float).unsqueeze(0)
        graph_feat = MolGraph_Simplified_WithFeat(smiles, ELE_FEAT_DICT)
        graph_rela = MolGraph_Simplified_WithRela(smiles, ELE_RELA_DICT)
        return graph_feat, graph_rela, label


def finetune_collate_fn_Dual(batch):
    """Dual 微调 collate 函数"""
    graphs_feat, graphs_rela, labels = zip(*batch)
    batch_graph_feat = BatchMolGraph_Simplified_WithFeat(list(graphs_feat))
    batch_graph_rela = BatchMolGraph_Simplified_WithRela(list(graphs_rela))
    batch_labels = torch.stack(labels)
    return (batch_graph_feat, batch_graph_rela), batch_labels
