import torch
from dataset.datasets import mol2graph, MolGraph, MolGraph_ignore_some_content_feat, MolGraph_ignore_some_content_feat2, BatchMolGraph, \
    BatchMolGraph_ignore_some_content_feat, BatchMolGraph_ignore_some_content_feat2, \
    MolGraph_Simplified_WithFeat, MolGraph_Simplified_WithRela, \
    BatchMolGraph_Simplified_WithFeat, BatchMolGraph_Simplified_WithRela, \
    MolGraph_Full_WithFeat, MolGraph_Full_WithRela, \
    BatchMolGraph_Full_WithFeat, BatchMolGraph_Full_WithRela, \
    ELE_FEAT_DICT, ELE_RELA_DICT, load_element_knowledge
from torch_geometric.data import Data, Batch
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from rdkit import Chem
from typing import List, Tuple
import torch

import numpy as np
import torch
from torch.utils.data import DataLoader, SubsetRandomSampler
import pandas as pd
from rdkit import Chem
from dataset import datasets as graph_features
from dataset.molecule_identity import benchmark_identities, molecule_key, parse_molecule
from utils.reproducibility import file_sha256

# ========== 双图 Dataset (知识拼接版本，用于微调) ==========
class DualGraphDataset(torch.utils.data.Dataset):
    def __init__(self, data_path: str, load_knowledge=True):
        df = pd.read_csv(data_path, skip_blank_lines=True)
        self.smiles_list = df.iloc[:, 0].tolist()   # 第一列是SMILES
        self.labels = df.iloc[:, 1].values.astype(float)

        # 加载元素知识
        if load_knowledge:
            load_element_knowledge()

    def __len__(self):
        return len(self.smiles_list)

    def __getitem__(self, idx):
        smiles = self.smiles_list[idx]
        label = torch.tensor(self.labels[idx], dtype=torch.float).unsqueeze(0)

        # 创建三个图:
        # 1. graph_full - 完整图 (用于其他用途)
        # 2. graph_with_feat - 简化图 + 属性知识 (ele_feat, 237维)
        # 3. graph_with_rela - 简化图 + 关系知识 (ele_rela, 232维)
        graph_full = MolGraph(smiles)                           # 完整图
        graph_with_feat = MolGraph_Simplified_WithFeat(smiles, ELE_FEAT_DICT)   # 简化图 + 属性知识
        graph_with_rela = MolGraph_Simplified_WithRela(smiles, ELE_RELA_DICT)   # 简化图 + 关系知识

        return graph_full, graph_with_feat, graph_with_rela, label


def dual_collate_fn(batch):
    graphs_full, graphs_with_feat, graphs_with_rela, labels = zip(*batch)  # unzip batch

    # 构造 BatchMolGraph
    batch_graph_full = BatchMolGraph(list(graphs_full))
    batch_graph_with_feat = BatchMolGraph_Simplified_WithFeat(list(graphs_with_feat))
    batch_graph_with_rela = BatchMolGraph_Simplified_WithRela(list(graphs_with_rela))

    batch_labels = torch.stack(labels)  # [Batch_Size, 1]

    return batch_graph_full, batch_graph_with_feat, batch_graph_with_rela, batch_labels


# ========== 预训练 Dataset (三种图) ==========
class PretrainDataset(torch.utils.data.Dataset):
    """预训练数据集，支持三种图进行对比学习"""
    def __init__(self, data_path: str, load_knowledge=True, exclude_benchmarks=()):
        df = pd.read_csv(data_path, skip_blank_lines=True)
        blocked = benchmark_identities(exclude_benchmarks)
        self.smiles_list = []
        self.source_rows = []
        self.rejected = dict(invalid=0, benchmark_overlap=0, duplicate=0)
        seen = set()
        for row, smiles in enumerate(df.iloc[:, 0]):
            mol = parse_molecule(smiles) if isinstance(smiles, str) else None
            if mol is None:
                self.rejected['invalid'] += 1
                continue
            key = molecule_key(mol)
            if key in blocked:
                self.rejected['benchmark_overlap'] += 1
                continue
            if key in seen:
                self.rejected['duplicate'] += 1
                continue
            seen.add(key)
            self.smiles_list.append(smiles.strip())
            self.source_rows.append(row)

        # 加载元素知识
        self.element_attributes, self.element_relations = (
            graph_features.get_element_tables() if load_knowledge else (None, None))

    def __len__(self):
        return len(self.smiles_list)

    def __getitem__(self, idx):
        smiles = self.smiles_list[idx]
        # 返回三种图用于对比学习
        graph_full = MolGraph(smiles)                           # 完整图
        graph_with_feat = MolGraph_Simplified_WithFeat(smiles, self.element_attributes)
        graph_with_rela = MolGraph_Simplified_WithRela(smiles, self.element_relations)
        return graph_full, graph_with_feat, graph_with_rela


def pretrain_collate_fn(batch):
    """预训练 collate 函数 - 支持三种图"""
    graphs_full, graphs_feat, graphs_rela = zip(*batch)

    # 构造 BatchMolGraph
    batch_graph_full = BatchMolGraph(list(graphs_full))
    batch_graph_feat = BatchMolGraph_Simplified_WithFeat(list(graphs_feat))
    batch_graph_rela = BatchMolGraph_Simplified_WithRela(list(graphs_rela))

    return batch_graph_full, batch_graph_feat, batch_graph_rela


# ========== 图构造函数（示例版本） ==========


# ========== Wrapper ==========
class DualGraphDatasetWrapper(object):
    def __init__(self, batch_size, num_workers, valid_size, data_path, for_pretrain=False,
                 exclude_benchmarks=()):
        super(object, self).__init__()
        self.data_path = data_path
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.valid_size = valid_size
        self.for_pretrain = for_pretrain  # 预训练模式标志
        self.exclude_benchmarks = exclude_benchmarks

    def get_data_loaders(self):
        if self.for_pretrain:
            # 预训练模式：仅使用完整图
            train_dataset = PretrainDataset(self.data_path, exclude_benchmarks=self.exclude_benchmarks)
            print(f"Pretrain dataset size: {len(train_dataset)}")
        else:
            # 微调模式：使用双图 + 标签
            train_dataset = DualGraphDataset(data_path=self.data_path)
            print(f"Finetune dataset size: {len(train_dataset)}")

        train_loader, valid_loader = self.get_train_validation_data_loaders(train_dataset)
        return train_loader, valid_loader

    def get_train_validation_data_loaders(self, dataset):
        num_train = len(dataset)
        indices = list(range(num_train))
        np.random.shuffle(indices)

        split = int(np.floor(self.valid_size * num_train))
        train_idx, valid_idx = indices[split:], indices[:split]

        if self.for_pretrain:
            if min(len(train_idx), len(valid_idx)) < self.batch_size:
                raise ValueError('Pretraining requires at least one full batch in each partition.')
            self.split_info = {
                'data_path': str(self.data_path),
                'data_sha256': file_sha256(self.data_path),
                'excluded_benchmarks_sha256': {
                    str(path): file_sha256(path) for path in self.exclude_benchmarks
                },
                'rejected_rows': dataset.rejected,
                'source_rows': {
                    'train': [dataset.source_rows[i] for i in sorted(train_idx)],
                    'validation': [dataset.source_rows[i] for i in sorted(valid_idx)],
                },
            }

        train_sampler = SubsetRandomSampler(train_idx)
        valid_sampler = SubsetRandomSampler(valid_idx)

        if self.for_pretrain:
            # 预训练 collate 函数
            collate_fn = pretrain_collate_fn
        else:
            # 微调 collate 函数
            collate_fn = dual_collate_fn

        train_loader = DataLoader(dataset, batch_size=self.batch_size, sampler=train_sampler,
                                  num_workers=self.num_workers, drop_last=True,
                                  collate_fn=collate_fn)

        valid_loader = DataLoader(dataset, batch_size=self.batch_size, sampler=valid_sampler,
                                  num_workers=self.num_workers, drop_last=True,
                                  collate_fn=collate_fn)

        return train_loader, valid_loader

# ======== Full Graph 预训练 Dataset (用于实验1) ========
class FullGraphPretrainDataset(torch.utils.data.Dataset):
    """
    Full Graph 预训练数据集，用于实验1对照组

    创建两种图的对比学习:
    - graph_full_feat: 完整图 + 属性知识 (396维原子特征)
    - graph_full_rela: 完整图 + 关系知识 (391维原子特征)
    """
    def __init__(self, data_path: str, load_knowledge=True):
        df = pd.read_csv(data_path, skip_blank_lines=True)
        self.smiles_list = df.iloc[:, 0].tolist()

        # 加载元素知识
        if load_knowledge:
            load_element_knowledge()

    def __len__(self):
        return len(self.smiles_list)

    def __getitem__(self, idx):
        smiles = self.smiles_list[idx]
        # 返回两种图用于对比学习
        graph_full_feat = MolGraph_Full_WithFeat(smiles, ELE_FEAT_DICT)   # 完整图 + 属性
        graph_full_rela = MolGraph_Full_WithRela(smiles, ELE_RELA_DICT)   # 完整图 + 关系
        return graph_full_feat, graph_full_rela


def full_graph_pretrain_collate_fn(batch):
    """Full Graph 预训练 collate 函数 - 支持两种图"""
    graphs_feat, graphs_rela = zip(*batch)

    # 构造 BatchMolGraph
    batch_graph_feat = BatchMolGraph_Full_WithFeat(list(graphs_feat))
    batch_graph_rela = BatchMolGraph_Full_WithRela(list(graphs_rela))

    return batch_graph_feat, batch_graph_rela


# ======== 实验2：双增强图互补性验证数据集 ========

# AEG-only 预训练数据集
class PretrainDataset_AEG(torch.utils.data.Dataset):
    """仅使用属性增强图的预训练数据集"""
    def __init__(self, data_path: str, load_knowledge=True):
        df = pd.read_csv(data_path, skip_blank_lines=True)
        self.smiles_list = df.iloc[:, 0].tolist()
        if load_knowledge:
            load_element_knowledge()

    def __len__(self):
        return len(self.smiles_list)

    def __getitem__(self, idx):
        smiles = self.smiles_list[idx]
        # 返回两个属性增强图（用于对比学习）
        graph_feat1 = MolGraph_Simplified_WithFeat(smiles, ELE_FEAT_DICT)
        graph_feat2 = MolGraph_Simplified_WithFeat(smiles, ELE_FEAT_DICT)
        return graph_feat1, graph_feat2


def pretrain_collate_fn_AEG(batch):
    """AEG 预训练 collate 函数"""
    graphs1, graphs2 = zip(*batch)
    batch_graph1 = BatchMolGraph_Simplified_WithFeat(list(graphs1))
    batch_graph2 = BatchMolGraph_Simplified_WithFeat(list(graphs2))
    return batch_graph1, batch_graph2


class PretrainDataset_AEG_Wrapper:
    """AEG 预训练数据集包装器"""
    def __init__(self, batch_size, num_workers, valid_size, data_path):
        self.data_path = data_path
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.valid_size = valid_size

    def get_data_loaders(self):
        dataset = PretrainDataset_AEG(data_path=self.data_path)
        print(f"AEG Pretrain dataset size: {len(dataset)}")

        num_train = len(dataset)
        indices = list(range(num_train))
        np.random.shuffle(indices)
        split = int(np.floor(self.valid_size * num_train))
        train_idx, valid_idx = indices[split:], indices[:split]

        train_sampler = SubsetRandomSampler(train_idx)
        valid_sampler = SubsetRandomSampler(valid_idx)

        train_loader = DataLoader(dataset, batch_size=self.batch_size,
                                  sampler=train_sampler, num_workers=self.num_workers,
                                  drop_last=True, collate_fn=pretrain_collate_fn_AEG)
        valid_loader = DataLoader(dataset, batch_size=self.batch_size,
                                  sampler=valid_sampler, num_workers=self.num_workers,
                                  drop_last=True, collate_fn=pretrain_collate_fn_AEG)
        return train_loader, valid_loader


# REG-only 预训练数据集
class PretrainDataset_REG(torch.utils.data.Dataset):
    """仅使用关系增强图的预训练数据集"""
    def __init__(self, data_path: str, load_knowledge=True):
        df = pd.read_csv(data_path, skip_blank_lines=True)
        self.smiles_list = df.iloc[:, 0].tolist()
        if load_knowledge:
            load_element_knowledge()

    def __len__(self):
        return len(self.smiles_list)

    def __getitem__(self, idx):
        smiles = self.smiles_list[idx]
        # 返回两个关系增强图（用于对比学习）
        graph_rela1 = MolGraph_Simplified_WithRela(smiles, ELE_RELA_DICT)
        graph_rela2 = MolGraph_Simplified_WithRela(smiles, ELE_RELA_DICT)
        return graph_rela1, graph_rela2


def pretrain_collate_fn_REG(batch):
    """REG 预训练 collate 函数"""
    graphs1, graphs2 = zip(*batch)
    batch_graph1 = BatchMolGraph_Simplified_WithRela(list(graphs1))
    batch_graph2 = BatchMolGraph_Simplified_WithRela(list(graphs2))
    return batch_graph1, batch_graph2


class PretrainDataset_REG_Wrapper:
    """REG 预训练数据集包装器"""
    def __init__(self, batch_size, num_workers, valid_size, data_path):
        self.data_path = data_path
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.valid_size = valid_size

    def get_data_loaders(self):
        dataset = PretrainDataset_REG(data_path=self.data_path)
        print(f"REG Pretrain dataset size: {len(dataset)}")

        num_train = len(dataset)
        indices = list(range(num_train))
        np.random.shuffle(indices)
        split = int(np.floor(self.valid_size * num_train))
        train_idx, valid_idx = indices[split:], indices[:split]

        train_sampler = SubsetRandomSampler(train_idx)
        valid_sampler = SubsetRandomSampler(valid_idx)

        train_loader = DataLoader(dataset, batch_size=self.batch_size,
                                  sampler=train_sampler, num_workers=self.num_workers,
                                  drop_last=True, collate_fn=pretrain_collate_fn_REG)
        valid_loader = DataLoader(dataset, batch_size=self.batch_size,
                                  sampler=valid_sampler, num_workers=self.num_workers,
                                  drop_last=True, collate_fn=pretrain_collate_fn_REG)
        return train_loader, valid_loader


# Dual (KeCD) 预训练数据集
class PretrainDataset_Dual(torch.utils.data.Dataset):
    """双图对比学习预训练数据集 (现有KeCD方法)"""
    def __init__(self, data_path: str, load_knowledge=True):
        df = pd.read_csv(data_path, skip_blank_lines=True)
        self.smiles_list = df.iloc[:, 0].tolist()
        if load_knowledge:
            load_element_knowledge()

    def __len__(self):
        return len(self.smiles_list)

    def __getitem__(self, idx):
        smiles = self.smiles_list[idx]
        # 返回属性图和关系图（用于对比学习）
        graph_feat = MolGraph_Simplified_WithFeat(smiles, ELE_FEAT_DICT)
        graph_rela = MolGraph_Simplified_WithRela(smiles, ELE_RELA_DICT)
        return graph_feat, graph_rela


def pretrain_collate_fn_Dual(batch):
    """Dual 预训练 collate 函数"""
    graphs_feat, graphs_rela = zip(*batch)
    batch_graph_feat = BatchMolGraph_Simplified_WithFeat(list(graphs_feat))
    batch_graph_rela = BatchMolGraph_Simplified_WithRela(list(graphs_rela))
    return batch_graph_feat, batch_graph_rela


class PretrainDataset_Dual_Wrapper:
    """Dual 预训练数据集包装器"""
    def __init__(self, batch_size, num_workers, valid_size, data_path):
        self.data_path = data_path
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.valid_size = valid_size

    def get_data_loaders(self):
        dataset = PretrainDataset_Dual(data_path=self.data_path)
        print(f"Dual (KeCD) Pretrain dataset size: {len(dataset)}")

        num_train = len(dataset)
        indices = list(range(num_train))
        np.random.shuffle(indices)
        split = int(np.floor(self.valid_size * num_train))
        train_idx, valid_idx = indices[split:], indices[:split]

        train_sampler = SubsetRandomSampler(train_idx)
        valid_sampler = SubsetRandomSampler(valid_idx)

        train_loader = DataLoader(dataset, batch_size=self.batch_size,
                                  sampler=train_sampler, num_workers=self.num_workers,
                                  drop_last=True, collate_fn=pretrain_collate_fn_Dual)
        valid_loader = DataLoader(dataset, batch_size=self.batch_size,
                                  sampler=valid_sampler, num_workers=self.num_workers,
                                  drop_last=True, collate_fn=pretrain_collate_fn_Dual)
        return train_loader, valid_loader


# ======== 测试 ========
if __name__ == "__main__":
    wrapper = DualGraphDatasetWrapper(batch_size=2, num_workers=0,
                                      valid_size=0.2, data_path="data/bace.csv")
    train_loader, valid_loader = wrapper.get_data_loaders()

    for batch_full, batch_pruned,batch_labels in train_loader:
        print("Batch full f_atoms shape:", batch_full.f_atoms.shape)
        print("Batch pruned f_atoms shape:", batch_pruned.f_atoms.shape)
        print("Labels shape:", batch_labels.shape)
        break
