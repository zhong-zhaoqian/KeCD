import os
import csv
import math
import time
import random
import numpy as np
import torch
from torch.utils.data.sampler import SubsetRandomSampler
from torch_geometric.data import Data, Dataset, DataLoader
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

from dataset.datasets import MolGraph, MolGraph_ignore_some_content_feat, \
    BatchMolGraph, BatchMolGraph_ignore_some_content_feat
from dataset.datasets import (
    MolGraph, MolGraph_ignore_some_content_feat,
    BatchMolGraph, BatchMolGraph_ignore_some_content_feat,
    atom_features_simplified, bond_features_simplified,
    load_element_knowledge, ATOM_FDIM_ELE_FEAT, ATOM_FDIM_SIMPLIFIED,
    ATOM_FDIM_SIMPLIFIED_WITH_FEAT, BOND_FDIM_SIMPLIFIED
)
from dataset import datasets as graph_features
from dataset.molecule_identity import parse_molecule
from utils.reproducibility import file_sha256
from sklearn.model_selection import train_test_split


# ========== Scaffold Split ==========

def _generate_scaffold(smiles, include_chirality=False):
    mol = Chem.MolFromSmiles(smiles)
    return MurckoScaffoldSmiles(mol=mol, includeChirality=include_chirality)

def generate_scaffolds(dataset, log_every_n=1000):
    scaffolds = {}
    data_len = len(dataset)
    print(f"Dataset size: {data_len}")

    for ind, smiles in enumerate(dataset.smiles_data):
        if ind % log_every_n == 0:
            print(f"Generating scaffold {ind}/{data_len}")
        scaffold = _generate_scaffold(smiles)
        if scaffold not in scaffolds:
            scaffolds[scaffold] = [ind]
        else:
            scaffolds[scaffold].append(ind)

    # 按 scaffold 大小从大到小排序
    scaffolds = {key: sorted(value) for key, value in scaffolds.items()}
    scaffold_sets = [
        scaffold_set for (scaffold, scaffold_set) in sorted(
            scaffolds.items(), key=lambda x: (len(x[1]), x[1][0]), reverse=True)
    ]
    return scaffold_sets

def scaffold_split(dataset, valid_size, test_size):
    """Scaffold split for dataset partitioning"""
    train_size = 1.0 - valid_size - test_size
    scaffold_sets = generate_scaffolds(dataset)

    train_cutoff = train_size * len(dataset)
    valid_cutoff = (train_size + valid_size) * len(dataset)
    train_groups, valid_groups, test_groups = [], [], []
    train_count = valid_count = 0

    print("About to split by scaffold sets")
    for scaffold_set in scaffold_sets:
        size = len(scaffold_set)
        if train_count + size > train_cutoff:
            if train_count + valid_count + size > valid_cutoff:
                test_groups.append(scaffold_set)
            else:
                valid_groups.append(scaffold_set)
                valid_count += size
        else:
            train_groups.append(scaffold_set)
            train_count += size

    partitions = [train_groups, valid_groups, test_groups]
    required = [group for group, fraction in zip(partitions, (train_size, valid_size, test_size))
                if fraction > 0]
    for partition in required:
        if partition:
            continue
        donors = [other for other in partitions if len(other) > 1]
        if not donors:
            raise ValueError('Too few distinct scaffolds for the requested nonempty partitions.')
        donor = max(donors, key=lambda other: sum(map(len, other)))
        partition.append(donor.pop())
    return tuple([index for group in partition for index in group] for partition in partitions)


# ========== 双图 Dataset ==========
def read_smiles(data_path, target, task, *, include_source_rows=False):
    """读取 SMILES 数据，按 target 提取标签"""
    if task not in ('classification', 'regression'):
        raise ValueError('task must be either regression or classification')
    smiles_data, labels, source_rows = [], [], []
    with open(data_path, encoding='utf-8-sig', newline='') as csv_file:
        csv_reader = csv.DictReader(csv_file, delimiter=',')
        for index, row in enumerate(csv_reader):
            smiles = row['smiles'] or ''
            label = row[target]
            try:
                value = float(label)
            except (ValueError, TypeError):
                continue
            if not math.isfinite(value) or parse_molecule(smiles) is None:
                continue
            if task == 'classification' and value not in (0, 1):
                raise ValueError(f'{target} must be binary; found {value} at record {index}')
            smiles_data.append(smiles.strip())
            labels.append(int(value) if task == 'classification' else value)
            source_rows.append(index)
    print(f"Target '{target}': {len(smiles_data)} valid samples")
    if include_source_rows:
        return smiles_data, labels, source_rows
    return smiles_data, labels
class DualGraphDataset(Dataset):
    def __init__(self, data_path: str, task, target):
        self.smiles_data, self.labels, self.source_rows = read_smiles(
            data_path, target, task, include_source_rows=True)
        self.task = task

        # 加载元素知识（与预训练一致）
        self.element_attributes, _ = graph_features.get_element_tables()

        self.conversion = 1
        if 'qm9' in data_path and target in ['homo', 'lumo', 'gap', 'zpve', 'u0']:
            self.conversion = 27.211386246
            print(target, 'Unit conversion needed!')

    def _get_atom_features_with_knowledge(self, atom):
        """构建原子特征：基础简化特征(114) + 属性知识(123) = 237维"""
        f_atom = atom_features_simplified(atom)

        # 添加属性知识 (ele_feat)
        knowledge = self.element_attributes.get(atom.GetSymbol())
        return f_atom + (list(knowledge) if knowledge is not None else [0] * ATOM_FDIM_ELE_FEAT)

    def __len__(self):
        return len(self.smiles_data)

    def __getitem__(self, idx):
        smiles = self.smiles_data[idx]

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"[MolGraph] Invalid SMILES string: '{smiles}'")

        # 使用带知识的原子特征 (237维)
        f_atoms = [self._get_atom_features_with_knowledge(atom) for atom in mol.GetAtoms()]
        f_bonds = []
        bonds = []
        a2b, b2a, b2revb = [[] for _ in range(len(f_atoms))], [], []
        self_bond_dim = BOND_FDIM_SIMPLIFIED  # 5维

        n_bonds = 0
        n_atoms = len(f_atoms)

        if n_atoms == 1:
            # 单原子分子：添加自环
            f_bonds.append(f_atoms[0] + [0] * self_bond_dim)
            bonds.append([0, 0])
            a2b[0].append(0)
            b2a.append(0)
            b2revb.append(0)
            n_bonds = 1
        else:
            for a1 in range(n_atoms):
                for a2 in range(a1 + 1, n_atoms):
                    bond = mol.GetBondBetweenAtoms(a1, a2)
                    if bond is None:
                        continue

                    f_bond = bond_features_simplified(bond)

                    # 双向边的 edge_attr（与你原来一致：每个方向拼接对应起点原子特征）
                    f_bonds.append(f_atoms[a1] + f_bond)  # a1 -> a2
                    f_bonds.append(f_atoms[a2] + f_bond)  # a2 -> a1

                    # 双向边的 edge_index
                    bonds.append([a1, a2])  # a1 -> a2
                    bonds.append([a2, a1])  # a2 -> a1

                    b1 = n_bonds
                    b2 = b1 + 1
                    a2b[a2].append(b1)
                    b2a.append(a1)
                    a2b[a1].append(b2)
                    b2a.append(a2)
                    b2revb.append(b2)
                    b2revb.append(b1)
                    n_bonds += 2

        x = torch.tensor(f_atoms, dtype=torch.float)
        edge_index = torch.tensor(bonds, dtype=torch.long).reshape(-1, 2).t().contiguous()
        edge_attr = torch.tensor(f_bonds, dtype=torch.float).reshape(
            -1, ATOM_FDIM_SIMPLIFIED_WITH_FEAT + BOND_FDIM_SIMPLIFIED)

        # if self.task == 'classification':
        #     y = torch.tensor(label, dtype=torch.long)
        # elif self.task == 'regression':
        #     y = torch.tensor(label * self.conversion, dtype=torch.float)
            # 标签处理

        #
        # if self.task == 'classification':
        #     if label.size == 1:
        #         # 单标签分类
        #         y = torch.tensor(int(label.item()), dtype=torch.long)
        #     else:
        #         # 多标签分类 (FDA_APPROVED, CT_TOX)
        #         y = torch.tensor(label, dtype=torch.float)
        # elif self.task == 'regression':
        #     y = torch.tensor(label * self.conversion, dtype=torch.float)
        # else:
        #     raise ValueError(f"Unknown task type: {self.task}")

        if self.task == 'classification':
            y = torch.tensor(self.labels[idx], dtype=torch.long).view(1, -1)
        elif self.task == 'regression':
            y = torch.tensor(self.labels[idx] * self.conversion, dtype=torch.float).view(1, -1)
        # if self.task == 'classification':
        #     label = self.labels[idx]
        #     if isinstance(label, (list, np.ndarray)):
        #         # 多标签: e.g. [FDA_APPROVED, CT_TOX]
        #         y = torch.tensor(label, dtype=torch.float)  # [2]
        #     else:
        #         # 单标签: e.g. FDA_APPROVED
        #         y = torch.tensor(label, dtype=torch.long)  # []
        # elif self.task == 'regression':
        #     y = torch.tensor(self.labels[idx] * self.conversion, dtype=torch.float)
        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)

        return data


# ========== Wrapper ==========

class DualGraphDatasetWrapper(object):
    def __init__(self, batch_size, num_workers, valid_size, test_size, data_path,task,target, splitting):
        super(object, self).__init__()
        self.data_path = data_path
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.valid_size = valid_size
        self.test_size = test_size
        self.splitting = splitting
        self.task=task
        self.target=target
        assert splitting in ["random", "scaffold", "stratified"]

    def get_data_loaders(self):
        dataset = DualGraphDataset(self.data_path,self.task,self.target)
        train_loader, valid_loader, test_loader = self._split_loaders(dataset)



        return train_loader, valid_loader, test_loader

    def _split_loaders(self, dataset):
        num_data = len(dataset)

        if self.splitting == "random":
            indices = list(range(num_data))
            np.random.shuffle(indices)

            split_valid = int(np.floor(self.valid_size * num_data))
            split_test = int(np.floor(self.test_size * num_data))
            valid_idx = indices[:split_valid]
            test_idx = indices[split_valid:split_valid + split_test]
            train_idx = indices[split_valid + split_test:]

        elif self.splitting == "scaffold":
            train_idx, valid_idx, test_idx = scaffold_split(dataset, self.valid_size, self.test_size)


        elif self.splitting == "stratified":
            labels = np.array(dataset.labels)

            # Stratified split 保持原样
            train_idx, temp_idx = train_test_split(range(num_data), test_size=self.valid_size + self.test_size,
                                                   stratify=labels)

            valid_idx, test_idx = train_test_split(temp_idx,
                                                   test_size=self.test_size / (self.valid_size + self.test_size),
                                                   stratify=labels[temp_idx])

        self.split_info = {
            'data_path': str(self.data_path),
            'data_sha256': file_sha256(self.data_path),
            'target': self.target,
            'splitting': self.splitting,
            'source_rows': {
                name: [dataset.source_rows[i] for i in sorted(indices)]
                for name, indices in zip(('train', 'validation', 'test'),
                                         (train_idx, valid_idx, test_idx))
            },
        }
        train_sampler = SubsetRandomSampler(train_idx)
        valid_sampler = SubsetRandomSampler(valid_idx)
        test_sampler = SubsetRandomSampler(test_idx)

        train_loader = DataLoader(dataset, batch_size=self.batch_size, sampler=train_sampler,
                                  num_workers=self.num_workers, drop_last=False,
                                  )
        valid_loader = DataLoader(dataset, batch_size=self.batch_size, sampler=valid_sampler,
                                  num_workers=self.num_workers, drop_last=False,
                                  )
        test_loader = DataLoader(dataset, batch_size=self.batch_size, sampler=test_sampler,
                                 num_workers=self.num_workers, drop_last=False,
                                 )
        self.check_class_distribution(dataset, train_idx, "Train")
        self.check_class_distribution(dataset, valid_idx, "Validation")
        self.check_class_distribution(dataset, test_idx, "Test")
        return train_loader, valid_loader, test_loader

    # 在 `DualGraphDatasetWrapper` 中添加一个方法来检查类别分布
    def check_class_distribution(self, dataset, indices, dataset_name=""):
        labels = [dataset.labels[i] for i in indices]
        labels = np.array(labels)
        unique, counts = np.unique(labels, return_counts=True)
        # print(f"{dataset_name} Class distribution: {dict(zip(unique, counts))}")
