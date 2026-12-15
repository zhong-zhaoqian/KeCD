"""
实验1：简化图必要性验证
对照实验：Full Graph + Knowledge Injection vs KeCD (Simplified Graph + Knowledge Injection)

审稿人质疑：凭什么要把原子杂化、手性、芳香性等特征mask掉？会不会损害性能？
实验设计：
- KeCD (当前): G_sim (简化图) + 知识注入
- Full Graph + KI: G_orl (完整图) + 知识注入

在 BBBP (分类) 和 FreeSolv (回归) 两个数据集上验证
"""

import os
import csv
import numpy as np
import torch
from torch.utils.data.sampler import SubsetRandomSampler
from torch_geometric.data import Data, Dataset, DataLoader
from rdkit import Chem
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

import pickle
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataset.datasets import (
    atom_features, bond_features,
    ATOM_FDIM_ORIGINAL, BOND_FDIM,
    ELE_FEAT_DICT, ELE_RELA_DICT, load_element_knowledge
)

# ========== Scaffold Split ==========
def _generate_scaffold(smiles, include_chirality=False):
    mol = Chem.MolFromSmiles(smiles)
    try:
        scaffold = MurckoScaffoldSmiles(mol=mol, includeChirality=include_chirality)
    except RuntimeError:
        scaffold = None
    return scaffold

def generate_scaffolds(dataset, log_every_n=1000):
    scaffolds = {}
    data_len = len(dataset)
    print(f"Dataset size: {data_len}")

    for ind, smiles in enumerate(dataset.smiles_data):
        if ind % log_every_n == 0:
            print(f"Generating scaffold {ind}/{data_len}")
        scaffold = _generate_scaffold(smiles)
        if scaffold is None:
            scaffold = smiles
        if scaffold not in scaffolds:
            scaffolds[scaffold] = [ind]
        else:
            scaffolds[scaffold].append(ind)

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
    train_inds, valid_inds, test_inds = [], [], []

    print("About to split by scaffold sets")
    for scaffold_set in scaffold_sets:
        if len(train_inds) + len(scaffold_set) > train_cutoff:
            if len(train_inds) + len(valid_inds) + len(scaffold_set) > valid_cutoff:
                test_inds += scaffold_set
            else:
                valid_inds += scaffold_set
        else:
            train_inds += scaffold_set

    # Fallback strategies
    if len(valid_inds) == 0:
        valid_inds = train_inds[:int(len(train_inds) * valid_size)]
        train_inds = train_inds[int(len(train_inds) * valid_size):]

    if len(test_inds) == 0:
        test_inds = train_inds[:int(len(train_inds) * test_size)]
        train_inds = train_inds[int(len(train_inds) * test_size):]

    return train_inds, valid_inds, test_inds


# ========== Full Graph Dataset with Knowledge Injection ==========
def read_smiles(data_path, target, task):
    """读取 SMILES 数据，按 target 提取标签"""
    smiles_data, labels = [], []
    with open(data_path) as csv_file:
        csv_reader = csv.DictReader(csv_file, delimiter=',')
        for row in csv_reader:
            smiles = row['smiles']
            label = row[target]
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None and label != '':
                smiles_data.append(smiles)
                if task == 'classification':
                    labels.append(int(label))
                elif task == 'regression':
                    labels.append(float(label))
                else:
                    raise ValueError('task must be either regression or classification')
    print(f"Target '{target}': {len(smiles_data)} valid samples")
    return smiles_data, labels


class FullGraphDatasetWithKI(Dataset):
    """
    Full Graph Dataset with Knowledge Injection for ablation study.

    This creates the "Full Graph + Knowledge Injection" baseline:
    - Uses original G_orl features (273-dim atom, 14-dim bond)
    - Optionally concatenates element knowledge (attribute or relation)
    - Uses complete molecular features including:
      * Atomic number, degree, formal charge
      * Hybridization (SP, SP2, SP3, SP3D, SP3D2)
      * Aromaticity, chirality, etc.

    特征维度:
    - G_orl: 273-dim atom, 287-dim edge (atom + bond)
    - G_orl + feat: 273 + 123 = 396-dim atom, 410-dim edge
    - G_orl + rela: 273 + 118 = 391-dim atom, 405-dim edge
    """

    ATOM_FDIM_FULL = 118 + 32 + 123  # 273维, 原始完整原子特征

    def __init__(self, data_path: str, task: str, target: str,
                 knowledge_type: str = 'none'):
        """
        Args:
            data_path: Path to CSV file
            task: 'classification' or 'regression'
            target: Target column name
            knowledge_type: 'none', 'feat' (attribute), or 'rela' (relation)
        """
        self.smiles_data, self.labels = read_smiles(data_path, target, task)
        self.task = task
        self.knowledge_type = knowledge_type
        self.conversion = 1

        # 加载元素知识
        load_element_knowledge()

        # 计算特征维度
        if knowledge_type == 'feat':
            self.atom_dim = self.ATOM_FDIM_FULL + 123  # 396
        elif knowledge_type == 'rela':
            self.atom_dim = self.ATOM_FDIM_FULL + 118  # 391
        else:
            self.atom_dim = self.ATOM_FDIM_FULL  # 273

        self.bond_dim = BOND_FDIM  # 14
        self.edge_dim = self.atom_dim + self.bond_dim

        print(f"Full Graph with KI - Knowledge type: {knowledge_type}")
        print(f"  Atom feature dim: {self.atom_dim}")
        print(f"  Bond feature dim: {self.bond_dim}")
        print(f"  Edge feature dim: {self.edge_dim}")

    def __len__(self):
        return len(self.smiles_data)

    def _get_atom_features(self, atom: Chem.rdchem.Atom) -> list:
        """
        构建完整原子特征 (包含杂化、芳香性、手性等)
        原始特征: 118维 (来自 atom_features)
        需要 padding 到: 273维 (ATOM_FDIM_ORIGINAL = 118+32+123)
        """
        # 基础原子特征
        features = atom_features(atom)  # 121维

        # Padding 到 273维 (原始完整特征维度)
        target_dim = ATOM_FDIM_ORIGINAL  # 273维
        if len(features) < target_dim:
            features = features + [0] * (target_dim - len(features))
        elif len(features) > target_dim:
            features = features[:target_dim]

        # 拼接元素知识
        if self.knowledge_type == 'feat' and ELE_FEAT_DICT:
            ele_feat = ELE_FEAT_DICT.get(atom.GetSymbol(), np.zeros(123))
            features = features + ele_feat.tolist()
        elif self.knowledge_type == 'rela' and ELE_RELA_DICT:
            ele_rela = ELE_RELA_DICT.get(atom.GetSymbol(), np.zeros(118))
            features = features + ele_rela.tolist()

        return features

    def _pad_features(self, features: list, target_dim: int) -> list:
        """统一特征维度到 target_dim"""
        padded = []
        for f in features:
            if len(f) < target_dim:
                f = f + [0] * (target_dim - len(f))
            elif len(f) > target_dim:
                f = f[:target_dim]
            padded.append(f)
        return padded

    def __getitem__(self, idx):
        smiles = self.smiles_data[idx]

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES string: '{smiles}'")

        # 构建原子特征并 padding 到 ATOM_FDIM_FULL (273维)
        f_atoms = [self._get_atom_features(atom) for atom in mol.GetAtoms()]
        f_atoms = self._pad_features(f_atoms, self.atom_dim)

        # 构建键特征和边索引
        f_bonds = []
        bonds = []
        n_atoms = len(f_atoms)

        if n_atoms == 1:
            # 单原子分子：添加自环
            f_bonds.append(f_atoms[0] + [0] * self.bond_dim)  # 边特征
            bonds.append([0, 0])  # 自环
        else:
            for a1 in range(n_atoms):
                for a2 in range(a1 + 1, n_atoms):
                    bond = mol.GetBondBetweenAtoms(a1, a2)
                    if bond is None:
                        continue

                    f_bond = bond_features(bond)

                    # 双向边的 edge_attr
                    f_bonds.append(f_atoms[a1] + f_bond)  # a1 -> a2
                    f_bonds.append(f_atoms[a2] + f_bond)  # a2 -> a1

                    # 双向边的 edge_index
                    bonds.append([a1, a2])  # a1 -> a2
                    bonds.append([a2, a1])  # a2 -> a1

        x = torch.tensor(f_atoms, dtype=torch.float)
        edge_index = torch.tensor(bonds, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(f_bonds, dtype=torch.float)

        if self.task == 'classification':
            y = torch.tensor(self.labels[idx], dtype=torch.long).view(1, -1)
        elif self.task == 'regression':
            y = torch.tensor(self.labels[idx] * self.conversion, dtype=torch.float).view(1, -1)

        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)


class FullGraphDatasetWrapper:
    """Wrapper for Full Graph Dataset with data loading utilities"""

    def __init__(self, batch_size: int, num_workers: int,
                 valid_size: float, test_size: float,
                 data_path: str, task: str, target: str,
                 splitting: str = 'scaffold',
                 knowledge_type: str = 'none'):
        super().__init__()
        self.data_path = data_path
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.valid_size = valid_size
        self.test_size = test_size
        self.splitting = splitting
        self.task = task
        self.target = target
        self.knowledge_type = knowledge_type

        assert splitting in ["random", "scaffold", "stratified"]

    def get_data_loaders(self):
        dataset = FullGraphDatasetWithKI(
            self.data_path, self.task, self.target,
            knowledge_type=self.knowledge_type
        )
        train_loader, valid_loader, test_loader = self._split_loaders(dataset)
        return train_loader, valid_loader, test_loader

    def _split_loaders(self, dataset):
        from sklearn.model_selection import train_test_split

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
            train_idx, valid_idx, test_idx = scaffold_split(
                dataset, self.valid_size, self.test_size
            )

        elif self.splitting == "stratified":
            labels = np.array(dataset.labels)
            train_idx, temp_idx = train_test_split(
                range(num_data),
                test_size=self.valid_size + self.test_size,
                stratify=labels
            )
            valid_idx, test_idx = train_test_split(
                temp_idx,
                test_size=self.test_size / (self.valid_size + self.test_size),
                stratify=labels[temp_idx]
            )

        train_sampler = SubsetRandomSampler(train_idx)
        valid_sampler = SubsetRandomSampler(valid_idx)
        test_sampler = SubsetRandomSampler(test_idx)

        train_loader = DataLoader(
            dataset, batch_size=self.batch_size, sampler=train_sampler,
            num_workers=self.num_workers, drop_last=False
        )
        valid_loader = DataLoader(
            dataset, batch_size=self.batch_size, sampler=valid_sampler,
            num_workers=self.num_workers, drop_last=False
        )
        test_loader = DataLoader(
            dataset, batch_size=self.batch_size, sampler=test_sampler,
            num_workers=self.num_workers, drop_last=False
        )

        self._check_class_distribution(dataset, train_idx, "Train")
        self._check_class_distribution(dataset, valid_idx, "Validation")
        self._check_class_distribution(dataset, test_idx, "Test")

        return train_loader, valid_loader, test_loader

    def _check_class_distribution(self, dataset, indices, dataset_name=""):
        labels = [dataset.labels[i] for i in indices]
        labels = np.array(labels)
        unique, counts = np.unique(labels, return_counts=True)
        print(f"{dataset_name} Class distribution: {dict(zip(unique, counts))}")


class FullGraphDatasetWrapper:
    """Full Graph 数据集包装器"""
    def __init__(self, batch_size: int, num_workers: int,
                 valid_size: float, test_size: float,
                 data_path: str, task: str, target: str,
                 splitting: str = 'scaffold',
                 knowledge_type: str = 'feat'):
        super().__init__()
        self.data_path = data_path
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.valid_size = valid_size
        self.test_size = test_size
        self.splitting = splitting
        self.task = task
        self.target = target
        self.knowledge_type = knowledge_type

        assert splitting in ["random", "scaffold", "stratified"]

    def get_data_loaders(self):
        dataset = FullGraphDatasetWithKI(
            self.data_path, self.task, self.target,
            knowledge_type=self.knowledge_type
        )
        train_loader, valid_loader, test_loader = self._split_loaders(dataset)
        return train_loader, valid_loader, test_loader

    def _split_loaders(self, dataset):
        from sklearn.model_selection import train_test_split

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
            train_idx, valid_idx, test_idx = scaffold_split(
                dataset, self.valid_size, self.test_size
            )

        elif self.splitting == "stratified":
            labels = np.array(dataset.labels)
            train_idx, temp_idx = train_test_split(
                range(num_data),
                test_size=self.valid_size + self.test_size,
                stratify=labels
            )
            valid_idx, test_idx = train_test_split(
                temp_idx,
                test_size=self.test_size / (self.valid_size + self.test_size),
                stratify=labels[temp_idx]
            )

        train_sampler = SubsetRandomSampler(train_idx)
        valid_sampler = SubsetRandomSampler(valid_idx)
        test_sampler = SubsetRandomSampler(test_idx)

        train_loader = DataLoader(
            dataset, batch_size=self.batch_size, sampler=train_sampler,
            num_workers=self.num_workers, drop_last=False
        )
        valid_loader = DataLoader(
            dataset, batch_size=self.batch_size, sampler=valid_sampler,
            num_workers=self.num_workers, drop_last=False
        )
        test_loader = DataLoader(
            dataset, batch_size=self.batch_size, sampler=test_sampler,
            num_workers=self.num_workers, drop_last=False
        )

        self._check_class_distribution(dataset, train_idx, "Train")
        self._check_class_distribution(dataset, valid_idx, "Validation")
        self._check_class_distribution(dataset, test_idx, "Test")

        return train_loader, valid_loader, test_loader

    def _check_class_distribution(self, dataset, indices, dataset_name=""):
        labels = [dataset.labels[i] for i in indices]
        labels = np.array(labels)
        unique, counts = np.unique(labels, return_counts=True)
        print(f"{dataset_name} Class distribution: {dict(zip(unique, counts))}")


if __name__ == "__main__":
    # 测试数据集
    dataset = FullGraphDatasetWithKI(
        data_path='data/bbbp.csv',
        task='classification',
        target='p_np',
        knowledge_type='feat'
    )
    print(f"\nDataset size: {len(dataset)}")
    data = dataset[0]
    print(f"First sample:")
    print(f"  x shape: {data.x.shape}")
    print(f"  edge_index shape: {data.edge_index.shape}")
    print(f"  edge_attr shape: {data.edge_attr.shape}")
    print(f"  y shape: {data.y.shape}")
