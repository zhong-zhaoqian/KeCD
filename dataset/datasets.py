import os
import csv
from typing import List, Tuple, Union
import math
import time
import random
import networkx as nx
import numpy as np
from copy import deepcopy

import torch
import torch.nn.functional as F
# from torch.utils.data import Dataset, DataLoader
from torch.utils.data.sampler import SubsetRandomSampler
import torchvision.transforms as transforms

from torch_scatter import scatter
from torch_geometric.data import Data, Dataset
from torch.utils.data import DataLoader
import rdkit
from rdkit import Chem
from rdkit.Chem.rdchem import HybridizationType
from rdkit.Chem.rdchem import BondType as BT
from rdkit.Chem import AllChem




####修改
# Atom feature sizes
MAX_ATOMIC_NUM = 100
ATOM_FEATURES = {
    'atomic_num': list(range(MAX_ATOMIC_NUM)),
    'degree': [0, 1, 2, 3, 4, 5],
    'formal_charge': [-1, -2, 1, 2, 0],
    'hybridization': [
        Chem.rdchem.HybridizationType.SP,
        Chem.rdchem.HybridizationType.SP2,
        Chem.rdchem.HybridizationType.SP3,
        Chem.rdchem.HybridizationType.SP3D,
        Chem.rdchem.HybridizationType.SP3D2
    ],
}
ATOM_FEATURES2 = {
    'atomic_num': list(range(MAX_ATOMIC_NUM)),
    'chiral_tag': [0, 1, 2, 3],

}
ATOM_FEATURES3 = {
    'atomic_num': list(range(MAX_ATOMIC_NUM)),
    'num_Hs': [0, 1, 2, 3, 4],

}

# Distance feature sizes
PATH_DISTANCE_BINS = list(range(10))
THREE_D_DISTANCE_MAX = 20
THREE_D_DISTANCE_STEP = 1
THREE_D_DISTANCE_BINS = list(range(0, THREE_D_DISTANCE_MAX + 1, THREE_D_DISTANCE_STEP))

# Original atom feature dimension for full graph
ATOM_FDIM_ORIGINAL = 118+32+123  # 273
BOND_FDIM = 14

# Atom feature dimensions for knowledge-injected graphs
ATOM_FDIM_RELA = 118 + 4 + 1  # 123: ele_rela(118) + chiral_tag(4) + mass(1)
ATOM_FDIM_FEAT = 123 + 5      # 128: ele_feat(123) + num_Hs(5)
ATOM_FDIM = ATOM_FDIM_RELA    # Default for compatibility

# Bond feature dimensions for knowledge-injected graphs
BOND_FDIM_RELA = ATOM_FDIM_RELA + BOND_FDIM  # 137
BOND_FDIM_FEAT = ATOM_FDIM_FEAT + BOND_FDIM  # 142

# 简化图的统一特征维度 (不使用知识注入)
# 原子特征: atomic_num(100→101) + degree(6→7) + formal_charge(5→6) = 114维
ATOM_FDIM_SIMPLIFIED = 101 + 7 + 6  # 114维
# 简化图的键特征: single(0), double(1), triple(2), aromatic(3), self-loop(4) = 5维
BOND_FDIM_SIMPLIFIED = 5

# ========== 简化图 + 知识拼接的特征维度 ==========
# 简化图基础特征 (114维)
ATOM_FDIM_SIMPLIFIED_BASE = ATOM_FDIM_SIMPLIFIED  # 114维
# 属性知识特征维度 (ele_feat: 123维)
ATOM_FDIM_ELE_FEAT = 123
# 关系知识特征维度 (ele_rela: 118维)
ATOM_FDIM_ELE_RELA = 118

# 简化图 + 属性知识的原子特征维度: base(114) + feat(123) = 237维
ATOM_FDIM_SIMPLIFIED_WITH_FEAT = ATOM_FDIM_SIMPLIFIED_BASE + ATOM_FDIM_ELE_FEAT  # 237维
# 简化图 + 关系知识的原子特征维度: base(114) + rela(118) = 232维
ATOM_FDIM_SIMPLIFIED_WITH_RELA = ATOM_FDIM_SIMPLIFIED_BASE + ATOM_FDIM_ELE_RELA  # 232维

# 边特征维度 = 原子特征 + 键特征
EDGE_FDIM_SIMPLIFIED_WITH_FEAT = ATOM_FDIM_SIMPLIFIED_WITH_FEAT + BOND_FDIM_SIMPLIFIED  # 242维
EDGE_FDIM_SIMPLIFIED_WITH_RELA = ATOM_FDIM_SIMPLIFIED_WITH_RELA + BOND_FDIM_SIMPLIFIED  # 237维

# ========== 完整图 + 知识拼接的特征维度 (用于实验1对照组) ==========
# 完整图原子特征维度 (273维)
ATOM_FDIM_FULL = 118 + 32 + 123  # 273维
# 完整图 + 属性知识: 273 + 123 = 396维
ATOM_FDIM_FULL_WITH_FEAT = ATOM_FDIM_FULL + ATOM_FDIM_ELE_FEAT  # 396维
# 完整图 + 关系知识: 273 + 118 = 391维
ATOM_FDIM_FULL_WITH_RELA = ATOM_FDIM_FULL + ATOM_FDIM_ELE_RELA  # 391维

# 完整图边特征维度 = 原子特征 + 键特征(14)
EDGE_FDIM_FULL = ATOM_FDIM_FULL + BOND_FDIM  # 287维
EDGE_FDIM_FULL_WITH_FEAT = ATOM_FDIM_FULL_WITH_FEAT + BOND_FDIM  # 410维
EDGE_FDIM_FULL_WITH_RELA = ATOM_FDIM_FULL_WITH_RELA + BOND_FDIM  # 405维

# 元素知识字典 (全局变量，用于知识拼接)
ELE_FEAT_DICT = None  # 属性知识字典
ELE_RELA_DICT = None  # 关系知识字典


def load_element_knowledge():
    """
    加载元素知识字典 (属性知识和关系知识)
    需要在 Dataset 初始化前调用
    """
    global ELE_FEAT_DICT, ELE_RELA_DICT
    import pickle
    import os

    # 获取当前文件所在目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # pkl 文件位于 element 目录下
    element_dir = os.path.join(os.path.dirname(current_dir), 'element')

    # 加载属性知识 (ele_feat.pkl)
    if ELE_FEAT_DICT is None:
        feat_path = os.path.join(element_dir, 'ele_feat.pkl')
        try:
            with open(feat_path, 'rb') as f:
                ELE_FEAT_DICT = pickle.load(f)
            print(f"加载属性知识字典成功，共 {len(ELE_FEAT_DICT)} 个元素")
        except FileNotFoundError:
            print(f"警告: {feat_path} 不存在，属性知识拼接将失败")
            ELE_FEAT_DICT = {}

    # 加载关系知识 (ele_rela.pkl)
    if ELE_RELA_DICT is None:
        rela_path = os.path.join(element_dir, 'ele_rela.pkl')
        try:
            with open(rela_path, 'rb') as f:
                ELE_RELA_DICT = pickle.load(f)
            print(f"加载关系知识字典成功，共 {len(ELE_RELA_DICT)} 个元素")
        except FileNotFoundError:
            print(f"警告: {rela_path} 不存在，关系知识拼接将失败")
            ELE_RELA_DICT = {}


def get_element_tables():
    load_element_knowledge()
    if not ELE_FEAT_DICT or not ELE_RELA_DICT:
        raise FileNotFoundError('KeCD requires element/ele_feat.pkl and element/ele_rela.pkl.')
    attributes = {}
    periodic_table = Chem.GetPeriodicTable()
    for symbol, vector in ELE_FEAT_DICT.items():
        vector = np.asarray(vector, dtype=float)
        if len(vector) == 118 + ATOM_FDIM_ELE_FEAT:
            identity = np.zeros(118)
            identity[periodic_table.GetAtomicNumber(symbol) - 1] = 1
            if not np.array_equal(vector[:118], identity):
                raise ValueError(f'Unexpected elemental identity encoding for {symbol}')
            vector = vector[118:]
        if len(vector) != ATOM_FDIM_ELE_FEAT:
            raise ValueError(f'Expected {ATOM_FDIM_ELE_FEAT} elemental attributes for {symbol}')
        attributes[symbol] = vector
    if any(len(vector) != ATOM_FDIM_ELE_RELA for vector in ELE_RELA_DICT.values()):
        raise ValueError(f'Expected {ATOM_FDIM_ELE_RELA} entries per elemental relation vector')
    relations = {symbol: np.asarray(vector, dtype=float) for symbol, vector in ELE_RELA_DICT.items()}
    return attributes, relations

# Memoization
SMILES_TO_GRAPH = {}


def clear_cache():
    """Clears featurization cache."""
    global SMILES_TO_GRAPH
    SMILES_TO_GRAPH = {}

def pad_features(features, target_dim):
    """统一 feature 维度"""
    padded = []
    for f in features:
        if len(f) < target_dim:
            f = f + [0] * (target_dim - len(f))
        padded.append(f)
    return padded
def read_smiles(data_path):
    smiles_data = []
    with open(data_path) as csv_file:
        csv_reader = csv.reader(csv_file, delimiter=',')
        for i, row in enumerate(csv_reader):
            if i == 0 and not Chem.MolFromSmiles(row[0]):  # 可能是表头
                continue
            smiles = row[0]
            if Chem.MolFromSmiles(smiles) is None:
                print(f"[read_smiles] Skipping invalid SMILES at line {i+1}: {smiles}")
                continue
            smiles_data.append(smiles)
    return smiles_data


def mol2graph(smiles_batch):
    """
    Converts a list of SMILES strings to a BatchMolGraph containing the batch of molecular graphs.

    :param smiles_batch: A list of SMILES strings.
    :param args: Arguments.
    :return: A BatchMolGraph containing the combined molecular graph for the molecules
    """
    print(f"mol2graph called with: {smiles_batch}")
    mol_graphs = []
    for smiles in smiles_batch:
        print(f"processing smiles: {smiles}")
        if smiles in SMILES_TO_GRAPH:
            mol_graph = SMILES_TO_GRAPH[smiles]
        else:
            mol_graph = MolGraph(smiles)

        mol_graphs.append(mol_graph)

    # print("mol2graph    mol_graphs.f_atoms:", len(mol_graphs[0].f_atoms[0]))
    return BatchMolGraph(mol_graphs)


def mol2graph_ignore_some_content_feat(smiles_batch):
    """
    Converts a list of SMILES strings to a BatchMolGraph containing the batch of molecular graphs.

    :param smiles_batch: A list of SMILES strings.
    :param args: Arguments.
    :return: A BatchMolGraph containing the combined molecular graph for the molecules
    """

    mol_graphs = []
    for smiles in smiles_batch:
        mol_graph = MolGraph_ignore_some_content_feat(smiles)
        mol_graphs.append(mol_graph)

    # print("mol2graph_ignore_content_feat         mol_graphs.f_atoms:", len(mol_graphs[0].f_atoms[0]))

    return BatchMolGraph_ignore_some_content_feat(mol_graphs)


# 100+1+13


# 100+1+32
def get_atom_fdim() -> int:
    """
    Gets the dimensionality of atom features.

    :param: Arguments.
    """
    return ATOM_FDIM  # 133


# 5
def get_bond_fdim_ignore_content_feat() -> int:
    """
    Gets the dimensionality of bond features.

    :param: Arguments.
    """
    return 5


def get_atom_fdim_ignore_some_content_feat() -> int:
    """
    Gets the dimensionality of atom features.

    :param: Arguments.
    """
    # return 120
    return 114


# 14
def get_bond_fdim() -> int:
    """
    Gets the dimensionality of bond features.

    :param: Arguments.
    """
    return BOND_FDIM


def onek_encoding_unk(value: int, choices: List[int]) -> List[int]:
    """
    Creates a one-hot encoding.

    :param value: The value for which the encoding should be one.
    :param choices: A list of possible values.
    :return: A one-hot encoding of the value in a list of length len(choices) + 1.
    If value is not in the list of choices, then the final element in the encoding is 1.
    """
    encoding = [0] * (len(choices) + 1)
    index = choices.index(value) if value in choices else -1
    encoding[index] = 1

    return encoding

def atom_features_ignore_some_content_feat2(ele_feat_dict,atom: Chem.rdchem.Atom, functional_groups: List[int] = None) -> List[
    Union[bool, int, float]]:
    """
    Builds a feature vector for an atom.

    :param atom: An RDKit atom.
    :param functional_groups: A k-hot vector indicating the functional groups the atom belongs to.
    :return: A list containing the atom features.
    """
    if atom.GetSymbol() in ele_feat_dict.keys():
    # features = onek_encoding_unk(atom.GetAtomicNum() - 1, ATOM_FEATURES3['atomic_num']) + \
    #            onek_encoding_unk(int(atom.GetChiralTag()), ATOM_FEATURES3['num_Hs'])
        features = ele_feat_dict[atom.GetSymbol()].tolist() + \
                   onek_encoding_unk(int(atom.GetChiralTag()), ATOM_FEATURES3['num_Hs'])


    if functional_groups is not None:
        features += functional_groups
    return features

def atom_features_ignore_some_content_feat(ele_rela_dict,atom: Chem.rdchem.Atom, functional_groups: List[int] = None) -> List[
    Union[bool, int, float]]:
    """
    Builds a feature vector for an atom.

    :param atom: An RDKit atom.
    :param functional_groups: A k-hot vector indicating the functional groups the atom belongs to.
    :return: A list containing the atom features.
    """
    if atom.GetSymbol() in ele_rela_dict.keys():
        # features = onek_encoding_unk(atom.GetAtomicNum() - 1, ATOM_FEATURES2['atomic_num']) + \
        #            ele_feat_dict[atom.GetSymbol()].tolist() + \
        #            onek_encoding_unk(int(atom.GetChiralTag()), ATOM_FEATURES2['chiral_tag']) + \
        #            [atom.GetMass() * 0.01]

        features = ele_rela_dict[atom.GetSymbol()].tolist() + \
                   onek_encoding_unk(int(atom.GetChiralTag()), ATOM_FEATURES2['chiral_tag']) + \
                   [atom.GetMass() * 0.01]

    if functional_groups is not None:
        features += functional_groups

    return features

def atom_features(atom: Chem.rdchem.Atom, functional_groups: List[int] = None) -> List[Union[bool, int, float]]:
    """
    Builds a feature vector for an atom.

    :param atom: An RDKit atom.
    :param functional_groups: A k-hot vector indicating the functional groups the atom belongs to.
    :return: A list containing the atom features.
    """
    features = onek_encoding_unk(atom.GetAtomicNum() - 1, ATOM_FEATURES['atomic_num']) + \
               onek_encoding_unk(atom.GetTotalDegree(), ATOM_FEATURES['degree']) + \
               onek_encoding_unk(atom.GetFormalCharge(), ATOM_FEATURES['formal_charge']) + \
               onek_encoding_unk(int(atom.GetHybridization()), ATOM_FEATURES['hybridization']) + \
               [1 if atom.GetIsAromatic() else 0]
                 # scaled to about the same range as other features
    if functional_groups is not None:
        features += functional_groups
    # print("atom_features  len_features:", len(features))
    return features

def atom_features_simplified(atom: Chem.rdchem.Atom, functional_groups: List[int] = None) -> List[Union[bool, int, float]]:
    """
    Builds a simplified feature vector for an atom (统一简化图特征).

    Features: Atomic number, Total degree, Formal charge
    Total dimension: 101 + 7 + 6 = 114维

    :param atom: An RDKit atom.
    :param functional_groups: A k-hot vector indicating the functional groups the atom belongs to.
    :return: A list containing the atom features.
    """
    features = onek_encoding_unk(atom.GetAtomicNum() - 1, ATOM_FEATURES['atomic_num']) + \
               onek_encoding_unk(atom.GetTotalDegree(), ATOM_FEATURES['degree']) + \
               onek_encoding_unk(atom.GetFormalCharge(), ATOM_FEATURES['formal_charge'])

    if functional_groups is not None:
        features += functional_groups
    return features

def bond_features_simplified(bond: Chem.rdchem.Bond) -> List[Union[bool, int, float]]:
    """
    Builds a simplified feature vector for a bond (统一简化图键特征).

    Features: Single, double, triple, aromatic
    Total dimension: 5维

    :param bond: A RDKit bond.
    :return: A list containing the bond features.
    """
    bt = bond.GetBondType()
    fbond = [
        0,  # default to 0
        0,
        0,
        0,
        0
    ]
    if bt == Chem.rdchem.BondType.SINGLE:
        fbond[0] = 1
    elif bt == Chem.rdchem.BondType.DOUBLE:
        fbond[1] = 1
    elif bt == Chem.rdchem.BondType.TRIPLE:
        fbond[2] = 1
    elif bt == Chem.rdchem.BondType.AROMATIC:
        fbond[3] = 1
    else:
        # default to self-loop or unknown
        fbond[4] = 1

    return fbond

def bond_features_ignore_content_feat2(bond: Chem.rdchem.Bond) -> List[Union[bool, int, float]]:
    """
    Builds a feature vector for a bond.

    :param bond: A RDKit bond.
    :return: A list containing the bond features.
    """
    if bond is None:
        fbond = [1] + [0] * (4)
    else:
        bt = bond.GetBondType()
        fbond = [
            0,  # bond is not None
            bt == Chem.rdchem.BondType.SINGLE,
            bt == Chem.rdchem.BondType.DOUBLE,
            bt == Chem.rdchem.BondType.TRIPLE,
            bt == Chem.rdchem.BondType.AROMATIC,

        ]

    return fbond
def bond_features_ignore_content_feat(bond: Chem.rdchem.Bond) -> List[Union[bool, int, float]]:
    """
    Builds a feature vector for a bond.

    :param bond: A RDKit bond.
    :return: A list containing the bond features.
    """
    if bond is None:
        fbond = [1] + [0] * (4)
    else:
        bt = bond.GetBondType()
        fbond = [
            0,  # bond is not None
            bt == Chem.rdchem.BondType.SINGLE,
            bt == Chem.rdchem.BondType.DOUBLE,
            bt == Chem.rdchem.BondType.TRIPLE,
            bt == Chem.rdchem.BondType.AROMATIC,

        ]

    return fbond


def bond_features(bond: Chem.rdchem.Bond) -> List[Union[bool, int, float]]:
    """
    Builds a feature vector for a bond.

    :param bond: A RDKit bond.
    :return: A list containing the bond features.
    """
    if bond is None:
        fbond = [1] + [0] * (BOND_FDIM - 1)
    else:
        bt = bond.GetBondType()
        fbond = [
            0,  # bond is not None
            bt == Chem.rdchem.BondType.SINGLE,
            bt == Chem.rdchem.BondType.DOUBLE,
            bt == Chem.rdchem.BondType.TRIPLE,
            bt == Chem.rdchem.BondType.AROMATIC,
            (bond.GetIsConjugated() if bt is not None else 0),
            (bond.IsInRing() if bt is not None else 0)
        ]
        fbond += onek_encoding_unk(int(bond.GetStereo()), list(range(6)))
    return fbond

class MolGraph_ignore_some_content_feat2:
    def __init__(self, smiles: str,element_feat_dict):
        self.smiles = smiles
        self.element_feat_dict = element_feat_dict
        self.n_atoms = 0
        self.n_bonds = 0
        self.f_atoms = []
        self.f_bonds = []
        self.a2b = []
        self.b2a = []
        self.b2revb = []
        self.bonds = []

        mol = Chem.MolFromSmiles(smiles)
        self.n_atoms = mol.GetNumAtoms()
        for _ in range(self.n_atoms):
            self.a2b.append([])

        # 构建 atom features - 使用元素属性知识 (123维)
        for atom in mol.GetAtoms():
            f_atom = torch.tensor(atom_features_ignore_some_content_feat2(self.element_feat_dict,atom), dtype=torch.float)
            # padding / 截断到128维 (ATOM_FDIM_FEAT = 123 + 5)
            target_dim = ATOM_FDIM_FEAT  # 128维
            if len(f_atom) < target_dim:
                f_atom = torch.cat([f_atom, torch.zeros(target_dim - len(f_atom))], dim=0)
            elif len(f_atom) > target_dim:
                f_atom = f_atom[:target_dim]
            self.f_atoms.append(f_atom)
        self.f_atoms = torch.stack(self.f_atoms, dim=0)

        # 构建 bond features - 边特征包含原子特征 (128+14=142维)
        for a1 in range(self.n_atoms):
            for a2 in range(a1 + 1, self.n_atoms):
                bond = mol.GetBondBetweenAtoms(a1, a2)
                if bond is None:
                    continue
                f_bond = torch.tensor(bond_features_ignore_content_feat2(bond), dtype=torch.float)
                if len(f_bond) < BOND_FDIM:
                    f_bond = torch.cat([f_bond, torch.zeros(BOND_FDIM - len(f_bond))], dim=0)
                elif len(f_bond) > BOND_FDIM:
                    f_bond = f_bond[:BOND_FDIM]

                # 边特征 = 原子特征(128) + 键特征(14) = 142维
                f_bond1 = torch.cat([self.f_atoms[a1], f_bond], dim=0)
                f_bond2 = torch.cat([self.f_atoms[a2], f_bond], dim=0)
                self.f_bonds.append(f_bond1)
                self.f_bonds.append(f_bond2)

                # index mapping
                b1 = self.n_bonds
                b2 = b1 + 1
                self.a2b[a2].append(b1)
                self.a2b[a1].append(b2)
                self.b2a.append(a1)
                self.b2a.append(a2)
                self.b2revb.append(b2)
                self.b2revb.append(b1)
                self.bonds.append(np.array([a1, a2]))
                self.n_bonds += 2

        if self.f_bonds:
            self.f_bonds = torch.stack(self.f_bonds, dim=0)
        else:
            self.f_bonds = torch.zeros((0, BOND_FDIM_FEAT), dtype=torch.float)
        # print("shape:",self.f_atoms.shape)
        # print("shape:",self.f_bonds.shape)


class MolGraph_ignore_some_content_feat:
    def __init__(self, smiles: str,element_rela_dict):
        self.smiles = smiles
        self.element_rela_dict = element_rela_dict
        self.n_atoms = 0
        self.n_bonds = 0
        self.f_atoms = []
        self.f_bonds = []
        self.a2b = []
        self.b2a = []
        self.b2revb = []
        self.bonds = []

        mol = Chem.MolFromSmiles(smiles)
        self.n_atoms = mol.GetNumAtoms()
        for _ in range(self.n_atoms):
            self.a2b.append([])

        # 构建 atom features - 使用元素关系知识 (118维)
        for atom in mol.GetAtoms():
            f_atom = torch.tensor(atom_features_ignore_some_content_feat(self.element_rela_dict,atom), dtype=torch.float)
            # padding / 截断到123维 (ATOM_FDIM_RELA = 118 + 4 + 1)
            target_dim = ATOM_FDIM_RELA  # 123维
            if len(f_atom) < target_dim:
                f_atom = torch.cat([f_atom, torch.zeros(target_dim - len(f_atom))], dim=0)
            elif len(f_atom) > target_dim:
                f_atom = f_atom[:target_dim]
            self.f_atoms.append(f_atom)
        self.f_atoms = torch.stack(self.f_atoms, dim=0)

        # 构建 bond features - 边特征包含原子特征 (123+14=137维)
        for a1 in range(self.n_atoms):
            for a2 in range(a1 + 1, self.n_atoms):
                bond = mol.GetBondBetweenAtoms(a1, a2)
                if bond is None:
                    continue
                f_bond = torch.tensor(bond_features_ignore_content_feat(bond), dtype=torch.float)
                if len(f_bond) < BOND_FDIM:
                    f_bond = torch.cat([f_bond, torch.zeros(BOND_FDIM - len(f_bond))], dim=0)
                elif len(f_bond) > BOND_FDIM:
                    f_bond = f_bond[:BOND_FDIM]

                # 边特征 = 原子特征(123) + 键特征(14) = 137维
                f_bond1 = torch.cat([self.f_atoms[a1], f_bond], dim=0)
                f_bond2 = torch.cat([self.f_atoms[a2], f_bond], dim=0)
                self.f_bonds.append(f_bond1)
                self.f_bonds.append(f_bond2)

                # index mapping
                b1 = self.n_bonds
                b2 = b1 + 1
                self.a2b[a2].append(b1)
                self.a2b[a1].append(b2)
                self.b2a.append(a1)
                self.b2a.append(a2)
                self.b2revb.append(b2)
                self.b2revb.append(b1)
                self.bonds.append(np.array([a1, a2]))
                self.n_bonds += 2

        if self.f_bonds:
            self.f_bonds = torch.stack(self.f_bonds, dim=0)
        else:
            self.f_bonds = torch.zeros((0, BOND_FDIM_RELA), dtype=torch.float)
        # print("shape:",self.f_atoms.shape)
        # print("shape:",self.f_bonds.shape)


class MolGraph_Simplified:
    """
    统一简化图类 - 不使用知识注入，使用标准基础特征

    原子特征: Atomic number, Total degree, Formal charge (114维)
    键特征: Single, double, triple, aromatic (5维)
    """
    def __init__(self, smiles: str):
        self.smiles = smiles
        self.n_atoms = 0
        self.n_bonds = 0
        self.f_atoms = []
        self.f_bonds = []
        self.a2b = []
        self.b2a = []
        self.b2revb = []
        self.bonds = []

        mol = Chem.MolFromSmiles(smiles)
        self.n_atoms = mol.GetNumAtoms()
        for _ in range(self.n_atoms):
            self.a2b.append([])

        # 构建 atom features - 使用统一简化特征 (114维)
        for atom in mol.GetAtoms():
            f_atom = torch.tensor(atom_features_simplified(atom), dtype=torch.float)
            target_dim = ATOM_FDIM_SIMPLIFIED  # 114维
            if len(f_atom) < target_dim:
                f_atom = torch.cat([f_atom, torch.zeros(target_dim - len(f_atom))], dim=0)
            elif len(f_atom) > target_dim:
                f_atom = f_atom[:target_dim]
            self.f_atoms.append(f_atom)
        self.f_atoms = torch.stack(self.f_atoms, dim=0)

        # 构建 bond features - 使用统一简化键特征 (5维)
        for a1 in range(self.n_atoms):
            for a2 in range(a1 + 1, self.n_atoms):
                bond = mol.GetBondBetweenAtoms(a1, a2)
                if bond is None:
                    continue
                f_bond = torch.tensor(bond_features_simplified(bond), dtype=torch.float)
                if len(f_bond) < BOND_FDIM_SIMPLIFIED:
                    f_bond = torch.cat([f_bond, torch.zeros(BOND_FDIM_SIMPLIFIED - len(f_bond))], dim=0)
                elif len(f_bond) > BOND_FDIM_SIMPLIFIED:
                    f_bond = f_bond[:BOND_FDIM_SIMPLIFIED]

                # 边特征 = 原子特征(114) + 键特征(5) = 119维
                f_bond1 = torch.cat([self.f_atoms[a1], f_bond], dim=0)
                f_bond2 = torch.cat([self.f_atoms[a2], f_bond], dim=0)
                self.f_bonds.append(f_bond1)
                self.f_bonds.append(f_bond2)

                # index mapping
                b1 = self.n_bonds
                b2 = b1 + 1
                self.a2b[a2].append(b1)
                self.a2b[a1].append(b2)
                self.b2a.append(a1)
                self.b2a.append(a2)
                self.b2revb.append(b2)
                self.b2revb.append(b1)
                self.bonds.append(np.array([a1, a2]))
                self.n_bonds += 2

        if self.f_bonds:
            self.f_bonds = torch.stack(self.f_bonds, dim=0)
        else:
            self.f_bonds = torch.zeros((0, ATOM_FDIM_SIMPLIFIED + BOND_FDIM_SIMPLIFIED), dtype=torch.float)


class MolGraph_Simplified_WithFeat:
    """
    简化图 + 属性知识拼接

    原子特征: 基础简化特征(114) + 属性知识(ele_feat, 123) = 237维
    边特征: 原子特征(237) + 键特征(5) = 242维
    """
    def __init__(self, smiles: str, ele_feat_dict: dict = None):
        self.smiles = smiles
        self.n_atoms = 0
        self.n_bonds = 0
        self.f_atoms = []
        self.f_bonds = []
        self.a2b = []
        self.b2a = []
        self.b2revb = []
        self.bonds = []

        mol = Chem.MolFromSmiles(smiles)
        self.n_atoms = mol.GetNumAtoms()
        for _ in range(self.n_atoms):
            self.a2b.append([])

        # 构建 atom features - 基础简化特征(114维)
        for atom in mol.GetAtoms():
            # 基础简化特征
            f_base = torch.tensor(atom_features_simplified(atom), dtype=torch.float)
            target_dim_base = ATOM_FDIM_SIMPLIFIED_BASE  # 114维
            if len(f_base) < target_dim_base:
                f_base = torch.cat([f_base, torch.zeros(target_dim_base - len(f_base))], dim=0)
            elif len(f_base) > target_dim_base:
                f_base = f_base[:target_dim_base]

            # 属性知识拼接
            if ele_feat_dict is not None and atom.GetSymbol() in ele_feat_dict.keys():
                f_feat = torch.tensor(ele_feat_dict[atom.GetSymbol()], dtype=torch.float)
            else:
                f_feat = torch.zeros(ATOM_FDIM_ELE_FEAT, dtype=torch.float)  # 123维

            # 拼接: base(114) + feat(123) = 237维
            f_atom = torch.cat([f_base, f_feat], dim=0)
            self.f_atoms.append(f_atom)
        self.f_atoms = torch.stack(self.f_atoms, dim=0)

        # 构建 bond features - 使用简化键特征 (5维)
        for a1 in range(self.n_atoms):
            for a2 in range(a1 + 1, self.n_atoms):
                bond = mol.GetBondBetweenAtoms(a1, a2)
                if bond is None:
                    continue
                f_bond = torch.tensor(bond_features_simplified(bond), dtype=torch.float)
                if len(f_bond) < BOND_FDIM_SIMPLIFIED:
                    f_bond = torch.cat([f_bond, torch.zeros(BOND_FDIM_SIMPLIFIED - len(f_bond))], dim=0)
                elif len(f_bond) > BOND_FDIM_SIMPLIFIED:
                    f_bond = f_bond[:BOND_FDIM_SIMPLIFIED]

                # 边特征 = 原子特征(237) + 键特征(5) = 242维
                f_bond1 = torch.cat([self.f_atoms[a1], f_bond], dim=0)
                f_bond2 = torch.cat([self.f_atoms[a2], f_bond], dim=0)
                self.f_bonds.append(f_bond1)
                self.f_bonds.append(f_bond2)

                # index mapping
                b1 = self.n_bonds
                b2 = b1 + 1
                self.a2b[a2].append(b1)
                self.a2b[a1].append(b2)
                self.b2a.append(a1)
                self.b2a.append(a2)
                self.b2revb.append(b2)
                self.b2revb.append(b1)
                self.bonds.append(np.array([a1, a2]))
                self.n_bonds += 2

        if self.f_bonds:
            self.f_bonds = torch.stack(self.f_bonds, dim=0)
        else:
            self.f_bonds = torch.zeros((0, EDGE_FDIM_SIMPLIFIED_WITH_FEAT), dtype=torch.float)


class MolGraph_Simplified_WithRela:
    """
    简化图 + 关系知识拼接

    原子特征: 基础简化特征(114) + 关系知识(ele_rela, 118) = 232维
    边特征: 原子特征(232) + 键特征(5) = 237维
    """
    def __init__(self, smiles: str, ele_rela_dict: dict = None):
        self.smiles = smiles
        self.n_atoms = 0
        self.n_bonds = 0
        self.f_atoms = []
        self.f_bonds = []
        self.a2b = []
        self.b2a = []
        self.b2revb = []
        self.bonds = []

        mol = Chem.MolFromSmiles(smiles)
        self.n_atoms = mol.GetNumAtoms()
        for _ in range(self.n_atoms):
            self.a2b.append([])

        # 构建 atom features - 基础简化特征(114维)
        for atom in mol.GetAtoms():
            # 基础简化特征
            f_base = torch.tensor(atom_features_simplified(atom), dtype=torch.float)
            target_dim_base = ATOM_FDIM_SIMPLIFIED_BASE  # 114维
            if len(f_base) < target_dim_base:
                f_base = torch.cat([f_base, torch.zeros(target_dim_base - len(f_base))], dim=0)
            elif len(f_base) > target_dim_base:
                f_base = f_base[:target_dim_base]

            # 关系知识拼接
            if ele_rela_dict is not None and atom.GetSymbol() in ele_rela_dict.keys():
                f_rela = torch.tensor(ele_rela_dict[atom.GetSymbol()], dtype=torch.float)
            else:
                f_rela = torch.zeros(ATOM_FDIM_ELE_RELA, dtype=torch.float)  # 118维

            # 拼接: base(114) + rela(118) = 232维
            f_atom = torch.cat([f_base, f_rela], dim=0)
            self.f_atoms.append(f_atom)
        self.f_atoms = torch.stack(self.f_atoms, dim=0)

        # 构建 bond features - 使用简化键特征 (5维)
        for a1 in range(self.n_atoms):
            for a2 in range(a1 + 1, self.n_atoms):
                bond = mol.GetBondBetweenAtoms(a1, a2)
                if bond is None:
                    continue
                f_bond = torch.tensor(bond_features_simplified(bond), dtype=torch.float)
                if len(f_bond) < BOND_FDIM_SIMPLIFIED:
                    f_bond = torch.cat([f_bond, torch.zeros(BOND_FDIM_SIMPLIFIED - len(f_bond))], dim=0)
                elif len(f_bond) > BOND_FDIM_SIMPLIFIED:
                    f_bond = f_bond[:BOND_FDIM_SIMPLIFIED]

                # 边特征 = 原子特征(232) + 键特征(5) = 237维
                f_bond1 = torch.cat([self.f_atoms[a1], f_bond], dim=0)
                f_bond2 = torch.cat([self.f_atoms[a2], f_bond], dim=0)
                self.f_bonds.append(f_bond1)
                self.f_bonds.append(f_bond2)

                # index mapping
                b1 = self.n_bonds
                b2 = b1 + 1
                self.a2b[a2].append(b1)
                self.a2b[a1].append(b2)
                self.b2a.append(a1)
                self.b2a.append(a2)
                self.b2revb.append(b2)
                self.b2revb.append(b1)
                self.bonds.append(np.array([a1, a2]))
                self.n_bonds += 2

        if self.f_bonds:
            self.f_bonds = torch.stack(self.f_bonds, dim=0)
        else:
            self.f_bonds = torch.zeros((0, EDGE_FDIM_SIMPLIFIED_WITH_RELA), dtype=torch.float)


# ========== 完整图 + 知识的图类 (用于实验1对照组预训练) ==========
class MolGraph_Full_WithFeat:
    """
    完整图 + 属性知识拼接

    原子特征: 完整原子特征(273) + 属性知识(ele_feat, 123) = 396维
    边特征: 原子特征(396) + 键特征(14) = 410维
    """
    def __init__(self, smiles: str, ele_feat_dict: dict = None):
        self.smiles = smiles
        self.n_atoms = 0
        self.n_bonds = 0
        self.f_atoms = []
        self.f_bonds = []
        self.a2b = []
        self.b2a = []
        self.b2revb = []
        self.bonds = []

        mol = Chem.MolFromSmiles(smiles)
        self.n_atoms = mol.GetNumAtoms()
        for _ in range(self.n_atoms):
            self.a2b.append([])

        # 构建 atom features - 完整原子特征(273维) + 属性知识(123维)
        for atom in mol.GetAtoms():
            # 完整原子特征
            f_full = torch.tensor(atom_features(atom), dtype=torch.float)
            if len(f_full) < ATOM_FDIM_FULL:
                f_full = torch.cat([f_full, torch.zeros(ATOM_FDIM_FULL - len(f_full))], dim=0)
            elif len(f_full) > ATOM_FDIM_FULL:
                f_full = f_full[:ATOM_FDIM_FULL]

            # 属性知识拼接
            if ele_feat_dict is not None and atom.GetSymbol() in ele_feat_dict.keys():
                f_feat = torch.tensor(ele_feat_dict[atom.GetSymbol()], dtype=torch.float)
            else:
                f_feat = torch.zeros(ATOM_FDIM_ELE_FEAT, dtype=torch.float)  # 123维

            # 拼接: full(273) + feat(123) = 396维
            f_atom = torch.cat([f_full, f_feat], dim=0)
            self.f_atoms.append(f_atom)
        self.f_atoms = torch.stack(self.f_atoms, dim=0)

        # 构建 bond features - 使用完整键特征 (14维)
        for a1 in range(self.n_atoms):
            for a2 in range(a1 + 1, self.n_atoms):
                bond = mol.GetBondBetweenAtoms(a1, a2)
                if bond is None:
                    continue
                f_bond = torch.tensor(bond_features(bond), dtype=torch.float)
                if len(f_bond) < BOND_FDIM:
                    f_bond = torch.cat([f_bond, torch.zeros(BOND_FDIM - len(f_bond))], dim=0)
                elif len(f_bond) > BOND_FDIM:
                    f_bond = f_bond[:BOND_FDIM]

                # 边特征 = 原子特征(396) + 键特征(14) = 410维
                f_bond1 = torch.cat([self.f_atoms[a1], f_bond], dim=0)
                f_bond2 = torch.cat([self.f_atoms[a2], f_bond], dim=0)
                self.f_bonds.append(f_bond1)
                self.f_bonds.append(f_bond2)

                # index mapping
                b1 = self.n_bonds
                b2 = b1 + 1
                self.a2b[a2].append(b1)
                self.a2b[a1].append(b2)
                self.b2a.append(a1)
                self.b2a.append(a2)
                self.b2revb.append(b2)
                self.b2revb.append(b1)
                self.bonds.append(np.array([a1, a2]))
                self.n_bonds += 2

        if self.f_bonds:
            self.f_bonds = torch.stack(self.f_bonds, dim=0)
        else:
            self.f_bonds = torch.zeros((0, EDGE_FDIM_FULL_WITH_FEAT), dtype=torch.float)


class MolGraph_Full_WithRela:
    """
    完整图 + 关系知识拼接

    原子特征: 完整原子特征(273) + 关系知识(ele_rela, 118) = 391维
    边特征: 原子特征(391) + 键特征(14) = 405维
    """
    def __init__(self, smiles: str, ele_rela_dict: dict = None):
        self.smiles = smiles
        self.n_atoms = 0
        self.n_bonds = 0
        self.f_atoms = []
        self.f_bonds = []
        self.a2b = []
        self.b2a = []
        self.b2revb = []
        self.bonds = []

        mol = Chem.MolFromSmiles(smiles)
        self.n_atoms = mol.GetNumAtoms()
        for _ in range(self.n_atoms):
            self.a2b.append([])

        # 构建 atom features - 完整原子特征(273维) + 关系知识(118维)
        for atom in mol.GetAtoms():
            # 完整原子特征
            f_full = torch.tensor(atom_features(atom), dtype=torch.float)
            if len(f_full) < ATOM_FDIM_FULL:
                f_full = torch.cat([f_full, torch.zeros(ATOM_FDIM_FULL - len(f_full))], dim=0)
            elif len(f_full) > ATOM_FDIM_FULL:
                f_full = f_full[:ATOM_FDIM_FULL]

            # 关系知识拼接
            if ele_rela_dict is not None and atom.GetSymbol() in ele_rela_dict.keys():
                f_rela = torch.tensor(ele_rela_dict[atom.GetSymbol()], dtype=torch.float)
            else:
                f_rela = torch.zeros(ATOM_FDIM_ELE_RELA, dtype=torch.float)  # 118维

            # 拼接: full(273) + rela(118) = 391维
            f_atom = torch.cat([f_full, f_rela], dim=0)
            self.f_atoms.append(f_atom)
        self.f_atoms = torch.stack(self.f_atoms, dim=0)

        # 构建 bond features - 使用完整键特征 (14维)
        for a1 in range(self.n_atoms):
            for a2 in range(a1 + 1, self.n_atoms):
                bond = mol.GetBondBetweenAtoms(a1, a2)
                if bond is None:
                    continue
                f_bond = torch.tensor(bond_features(bond), dtype=torch.float)
                if len(f_bond) < BOND_FDIM:
                    f_bond = torch.cat([f_bond, torch.zeros(BOND_FDIM - len(f_bond))], dim=0)
                elif len(f_bond) > BOND_FDIM:
                    f_bond = f_bond[:BOND_FDIM]

                # 边特征 = 原子特征(391) + 键特征(14) = 405维
                f_bond1 = torch.cat([self.f_atoms[a1], f_bond], dim=0)
                f_bond2 = torch.cat([self.f_atoms[a2], f_bond], dim=0)
                self.f_bonds.append(f_bond1)
                self.f_bonds.append(f_bond2)

                # index mapping
                b1 = self.n_bonds
                b2 = b1 + 1
                self.a2b[a2].append(b1)
                self.a2b[a1].append(b2)
                self.b2a.append(a1)
                self.b2a.append(a2)
                self.b2revb.append(b2)
                self.b2revb.append(b1)
                self.bonds.append(np.array([a1, a2]))
                self.n_bonds += 2

        if self.f_bonds:
            self.f_bonds = torch.stack(self.f_bonds, dim=0)
        else:
            self.f_bonds = torch.zeros((0, EDGE_FDIM_FULL_WITH_RELA), dtype=torch.float)


class MolGraph:
    """
    A MolGraph represents the graph structure and featurization of a single molecule.

    A MolGraph computes the following attributes:
    - smiles: Smiles string.
    - n_atoms: The number of atoms in the molecule.
    - n_bonds: The number of bonds in the molecule.
    - f_atoms: A mapping from an atom index to a list atom features.
    - f_bonds: A mapping from a bond index to a list of bond features.
    - a2b: A mapping from an atom index to a list of incoming bond indices.
    - b2a: A mapping from a bond index to the index of the atom the bond originates from.
    - b2revb: A mapping from a bond index to the index of the reverse bond.
    """

    def __init__(self, smiles: str):
        """
        Computes the graph structure and featurization of a molecule.

        :param smiles: A smiles string.
        :param args: Arguments.
        """
        self.smiles = smiles
        self.n_atoms = 0  # number of atoms
        self.n_bonds = 0  # number of bonds
        self.f_atoms = []  # mapping from atom index to atom features
        self.f_bonds = []  # mapping from bond index to concat(in_atom, bond) features
        self.a2b = []  # mapping from atom index to incoming bond indices
        self.b2a = []  # mapping from bond index to the index of the atom the bond is coming from
        self.b2revb = []  # mapping from bond index to the index of the reverse bond
        self.bonds = []
        # Convert smiles to molecule
        # print(f"[MolGraph init] smiles type: {type(smiles)}, value: {smiles}")
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"[MolGraph] Invalid SMILES string: '{smiles}'")
        # fake the number of "atoms" if we are collapsing substructures
        self.n_atoms = mol.GetNumAtoms()
        # print()

        # # Get atom features
        # for i, atom in enumerate(mol.GetAtoms()):
        #     self.f_atoms.append(atom_features(atom))
        # self.f_atoms = [self.f_atoms[i] for i in range(self.n_atoms)]

        # 构建 atom features
        for atom in mol.GetAtoms():
            f_atom = torch.tensor(atom_features(atom),
                                  dtype=torch.float)
            # padding / 截断
            if len(f_atom) < 118+32+123 :
                f_atom = torch.cat([f_atom, torch.zeros(118+32+123  - len(f_atom))], dim=0)
            elif len(f_atom) > 118+32+123 :
                f_atom = f_atom[:118+32+123 ]
            self.f_atoms.append(f_atom)
        self.f_atoms = torch.stack(self.f_atoms, dim=0)

        for _ in range(self.n_atoms):
            self.a2b.append([])

        # Get bond features
        for a1 in range(self.n_atoms):
            for a2 in range(a1 + 1, self.n_atoms):
                bond = mol.GetBondBetweenAtoms(a1, a2)

                if bond is None:
                    continue

                f_bond = bond_features(bond)
                # print("f_bond:", f_bond)
                f_bond = torch.tensor(f_bond, dtype=torch.float)
                f_bond1 = torch.cat([self.f_atoms[a1], f_bond], dim=0)
                f_bond2 = torch.cat([self.f_atoms[a2], f_bond], dim=0)
                self.f_bonds.append(f_bond1)
                self.f_bonds.append(f_bond2)

                # self.f_bonds.append(self.f_atoms[a1] + f_bond)
                # self.f_bonds.append(self.f_atoms[a2] + f_bond)

                # Update index mappings
                b1 = self.n_bonds
                b2 = b1 + 1
                self.a2b[a2].append(b1)  # b1 = a1 --> a2
                self.b2a.append(a1)
                self.a2b[a1].append(b2)  # b2 = a2 --> a1
                self.b2a.append(a2)
                self.b2revb.append(b2)
                self.b2revb.append(b1)
                self.n_bonds += 2
                self.bonds.append(np.array([a1, a2]))
        # arr1 = np.array(self.f_atoms)
        # print("fullshape",arr1.shape)
        # arr2 = np.array(self.f_bonds)
        # print("fullshape",arr2.shape)


def one_hot_vector(val, lst, add_unknown=True):
    if add_unknown:
        vec = np.zeros(len(lst) + 1)
    else:
        vec = np.zeros(len(lst))

    vec[lst.index(val) if val in lst else -1] = 1
    return vec


class BatchMolGraph_Simplified:
    """
    统一简化图的批量处理类
    """
    def __init__(self, mol_graphs):
        self.smiles_batch = [mol_graph.smiles for mol_graph in mol_graphs]
        self.n_mols = len(self.smiles_batch)
        self.a_scope = []
        self.b_scope = []
        self.n_atoms = 1  # start from 1 for padding
        self.n_bonds = 1  # start from 1 for padding

        # start with padding row
        f_atoms = [torch.zeros(ATOM_FDIM_SIMPLIFIED, dtype=torch.float)]
        f_bonds = [torch.zeros(ATOM_FDIM_SIMPLIFIED + BOND_FDIM_SIMPLIFIED, dtype=torch.float)]
        a2b = [[]]
        b2a = [0]
        b2revb = [0]
        bonds = [[0, 0]]

        for g in mol_graphs:
            f_atoms.extend(g.f_atoms)
            f_bonds.extend(g.f_bonds)

            # atom->bonds mapping
            for a in range(g.n_atoms):
                a2b.append([b + self.n_bonds for b in g.a2b[a]])

            # bonds mapping
            for b in range(g.n_bonds):
                b2a.append(self.n_atoms + g.b2a[b])
                b2revb.append(self.n_bonds + g.b2revb[b])
                bonds.append([b2a[-1], self.n_atoms + g.b2a[g.b2revb[b]]])

            self.a_scope.append((self.n_atoms, g.n_atoms))
            self.b_scope.append((self.n_bonds, g.n_bonds))
            self.n_atoms += g.n_atoms
            self.n_bonds += g.n_bonds

        self.max_num_bonds = max(1, max(len(in_bonds) for in_bonds in a2b))

        self.f_atoms = torch.stack(f_atoms, dim=0)
        self.f_bonds = torch.stack(f_bonds, dim=0)
        self.a2b = torch.LongTensor([a2b[a][:self.max_num_bonds] + [0] * (self.max_num_bonds - len(a2b[a])) for a in range(self.n_atoms)])
        self.b2a = torch.LongTensor(b2a)
        self.b2revb = torch.LongTensor(b2revb)
        self.bonds = torch.LongTensor(np.array(bonds).T)

    def to_pyg_data(self):
        """
        Converts the batch to PyG Data object with correct padding.
        """
        # 1) 丢弃 padding 边的那一列（第一列），并把所有索引整体 -1
        edge_index = self.bonds[:, 1:] - 1  # [2, E]

        # 2) 同步丢弃第 0 条虚拟边对应的 edge_attr
        edge_attr = self.f_bonds[1:]  # [E, ATOM_FDIM_SIMPLIFIED + BOND_FDIM_SIMPLIFIED]

        # 3) batch：与 x 同步丢弃 padding 的第 0 个原子
        batch = [0]
        for mol_idx, (start_atom, num_atoms) in enumerate(self.a_scope):
            batch.extend([mol_idx] * num_atoms)
        batch = torch.LongTensor(batch)[1:]  # [N]

        data = Data(
            x=self.f_atoms[1:],  # [N, ATOM_FDIM_SIMPLIFIED]
            edge_index=edge_index.long(),
            edge_attr=edge_attr.float(),
            batch=batch.long()
        )

        return data


# ========== Batch 类 for Full Graph + Knowledge (用于实验1) ==========
class BatchMolGraph_Full_WithFeat:
    """
    完整图 + 属性知识的批量处理类

    原子特征维度: 396维 (273完整 + 123属性知识)
    边特征维度: 410维
    """
    def __init__(self, mol_graphs):
        self.smiles_batch = [mol_graph.smiles for mol_graph in mol_graphs]
        self.n_mols = len(self.smiles_batch)
        self.a_scope = []
        self.b_scope = []
        self.n_atoms = 1  # start from 1 for padding
        self.n_bonds = 1  # start from 1 for padding

        # start with padding row - 边特征 410维
        f_atoms = [torch.zeros(ATOM_FDIM_FULL_WITH_FEAT, dtype=torch.float)]
        f_bonds = [torch.zeros(EDGE_FDIM_FULL_WITH_FEAT, dtype=torch.float)]
        a2b = [[]]
        b2a = [0]
        b2revb = [0]
        bonds = [[0, 0]]

        for g in mol_graphs:
            f_atoms.extend(g.f_atoms)
            f_bonds.extend(g.f_bonds)

            for a in range(g.n_atoms):
                a2b.append([b + self.n_bonds for b in g.a2b[a]])

            for b in range(g.n_bonds):
                b2a.append(self.n_atoms + g.b2a[b])
                b2revb.append(self.n_bonds + g.b2revb[b])
                bonds.append([b2a[-1], self.n_atoms + g.b2a[g.b2revb[b]]])

            self.a_scope.append((self.n_atoms, g.n_atoms))
            self.b_scope.append((self.n_bonds, g.n_bonds))
            self.n_atoms += g.n_atoms
            self.n_bonds += g.n_bonds

        self.max_num_bonds = max(1, max(len(in_bonds) for in_bonds in a2b))

        self.f_atoms = torch.stack(f_atoms, dim=0)
        self.f_bonds = torch.stack(f_bonds, dim=0)
        self.a2b = torch.LongTensor([a2b[a][:self.max_num_bonds] + [0] * (self.max_num_bonds - len(a2b[a])) for a in range(self.n_atoms)])
        self.b2a = torch.LongTensor(b2a)
        self.b2revb = torch.LongTensor(b2revb)
        self.bonds = torch.LongTensor(np.array(bonds).T)

    def to_pyg_data(self):
        edge_index = self.bonds[:, 1:] - 1  # [2, E]
        edge_attr = self.f_bonds[1:]  # [E, EDGE_FDIM_FULL_WITH_FEAT]

        batch = [0]
        for mol_idx, (start_atom, num_atoms) in enumerate(self.a_scope):
            batch.extend([mol_idx] * num_atoms)
        batch = torch.LongTensor(batch)[1:]  # [N]

        data = Data(
            x=self.f_atoms[1:],  # [N, ATOM_FDIM_FULL_WITH_FEAT]
            edge_index=edge_index.long(),
            edge_attr=edge_attr.float(),
            batch=batch.long()
        )

        return data


class BatchMolGraph_Full_WithRela:
    """
    完整图 + 关系知识的批量处理类

    原子特征维度: 391维 (273完整 + 118关系知识)
    边特征维度: 405维
    """
    def __init__(self, mol_graphs):
        self.smiles_batch = [mol_graph.smiles for mol_graph in mol_graphs]
        self.n_mols = len(self.smiles_batch)
        self.a_scope = []
        self.b_scope = []
        self.n_atoms = 1  # start from 1 for padding
        self.n_bonds = 1  # start from 1 for padding

        # start with padding row - 边特征 405维
        f_atoms = [torch.zeros(ATOM_FDIM_FULL_WITH_RELA, dtype=torch.float)]
        f_bonds = [torch.zeros(EDGE_FDIM_FULL_WITH_RELA, dtype=torch.float)]
        a2b = [[]]
        b2a = [0]
        b2revb = [0]
        bonds = [[0, 0]]

        for g in mol_graphs:
            f_atoms.extend(g.f_atoms)
            f_bonds.extend(g.f_bonds)

            for a in range(g.n_atoms):
                a2b.append([b + self.n_bonds for b in g.a2b[a]])

            for b in range(g.n_bonds):
                b2a.append(self.n_atoms + g.b2a[b])
                b2revb.append(self.n_bonds + g.b2revb[b])
                bonds.append([b2a[-1], self.n_atoms + g.b2a[g.b2revb[b]]])

            self.a_scope.append((self.n_atoms, g.n_atoms))
            self.b_scope.append((self.n_bonds, g.n_bonds))
            self.n_atoms += g.n_atoms
            self.n_bonds += g.n_bonds

        self.max_num_bonds = max(1, max(len(in_bonds) for in_bonds in a2b))

        self.f_atoms = torch.stack(f_atoms, dim=0)
        self.f_bonds = torch.stack(f_bonds, dim=0)
        self.a2b = torch.LongTensor([a2b[a][:self.max_num_bonds] + [0] * (self.max_num_bonds - len(a2b[a])) for a in range(self.n_atoms)])
        self.b2a = torch.LongTensor(b2a)
        self.b2revb = torch.LongTensor(b2revb)
        self.bonds = torch.LongTensor(np.array(bonds).T)

    def to_pyg_data(self):
        edge_index = self.bonds[:, 1:] - 1  # [2, E]
        edge_attr = self.f_bonds[1:]  # [E, EDGE_FDIM_FULL_WITH_RELA]

        batch = [0]
        for mol_idx, (start_atom, num_atoms) in enumerate(self.a_scope):
            batch.extend([mol_idx] * num_atoms)
        batch = torch.LongTensor(batch)[1:]  # [N]

        data = Data(
            x=self.f_atoms[1:],  # [N, ATOM_FDIM_FULL_WITH_RELA]
            edge_index=edge_index.long(),
            edge_attr=edge_attr.float(),
            batch=batch.long()
        )

        return data


class BatchMolGraph_Simplified_WithFeat:
    """
    简化图 + 属性知识的批量处理类

    原子特征维度: 237维 (114基础 + 123属性知识)
    边特征维度: 242维
    """
    def __init__(self, mol_graphs):
        self.smiles_batch = [mol_graph.smiles for mol_graph in mol_graphs]
        self.n_mols = len(self.smiles_batch)
        self.a_scope = []
        self.b_scope = []
        self.n_atoms = 1  # start from 1 for padding
        self.n_bonds = 1  # start from 1 for padding

        # start with padding row - 边特征 242维
        f_atoms = [torch.zeros(ATOM_FDIM_SIMPLIFIED_WITH_FEAT, dtype=torch.float)]
        f_bonds = [torch.zeros(EDGE_FDIM_SIMPLIFIED_WITH_FEAT, dtype=torch.float)]
        a2b = [[]]
        b2a = [0]
        b2revb = [0]
        bonds = [[0, 0]]

        for g in mol_graphs:
            f_atoms.extend(g.f_atoms)
            f_bonds.extend(g.f_bonds)

            # atom->bonds mapping
            for a in range(g.n_atoms):
                a2b.append([b + self.n_bonds for b in g.a2b[a]])

            # bonds mapping
            for b in range(g.n_bonds):
                b2a.append(self.n_atoms + g.b2a[b])
                b2revb.append(self.n_bonds + g.b2revb[b])
                bonds.append([b2a[-1], self.n_atoms + g.b2a[g.b2revb[b]]])

            self.a_scope.append((self.n_atoms, g.n_atoms))
            self.b_scope.append((self.n_bonds, g.n_bonds))
            self.n_atoms += g.n_atoms
            self.n_bonds += g.n_bonds

        self.max_num_bonds = max(1, max(len(in_bonds) for in_bonds in a2b))

        self.f_atoms = torch.stack(f_atoms, dim=0)
        self.f_bonds = torch.stack(f_bonds, dim=0)
        self.a2b = torch.LongTensor([a2b[a][:self.max_num_bonds] + [0] * (self.max_num_bonds - len(a2b[a])) for a in range(self.n_atoms)])
        self.b2a = torch.LongTensor(b2a)
        self.b2revb = torch.LongTensor(b2revb)
        self.bonds = torch.LongTensor(np.array(bonds).T)

    def to_pyg_data(self):
        """
        Converts the batch to PyG Data object with correct padding.
        """
        # 1) 丢弃 padding 边的那一列（第一列），并把所有索引整体 -1
        edge_index = self.bonds[:, 1:] - 1  # [2, E]

        # 2) 同步丢弃第 0 条虚拟边对应的 edge_attr
        edge_attr = self.f_bonds[1:]  # [E, EDGE_FDIM_SIMPLIFIED_WITH_FEAT]

        # 3) batch：与 x 同步丢弃 padding 的第 0 个原子
        batch = [0]
        for mol_idx, (start_atom, num_atoms) in enumerate(self.a_scope):
            batch.extend([mol_idx] * num_atoms)
        batch = torch.LongTensor(batch)[1:]  # [N]

        data = Data(
            x=self.f_atoms[1:],  # [N, ATOM_FDIM_SIMPLIFIED_WITH_FEAT]
            edge_index=edge_index.long(),
            edge_attr=edge_attr.float(),
            batch=batch.long()
        )

        return data


# ========== Batch 类 for Full Graph + Knowledge (用于实验1) ==========
class BatchMolGraph_Full_WithFeat:
    """
    完整图 + 属性知识的批量处理类

    原子特征维度: 396维 (273完整 + 123属性知识)
    边特征维度: 410维
    """
    def __init__(self, mol_graphs):
        self.smiles_batch = [mol_graph.smiles for mol_graph in mol_graphs]
        self.n_mols = len(self.smiles_batch)
        self.a_scope = []
        self.b_scope = []
        self.n_atoms = 1  # start from 1 for padding
        self.n_bonds = 1  # start from 1 for padding

        # start with padding row - 边特征 410维
        f_atoms = [torch.zeros(ATOM_FDIM_FULL_WITH_FEAT, dtype=torch.float)]
        f_bonds = [torch.zeros(EDGE_FDIM_FULL_WITH_FEAT, dtype=torch.float)]
        a2b = [[]]
        b2a = [0]
        b2revb = [0]
        bonds = [[0, 0]]

        for g in mol_graphs:
            f_atoms.extend(g.f_atoms)
            f_bonds.extend(g.f_bonds)

            for a in range(g.n_atoms):
                a2b.append([b + self.n_bonds for b in g.a2b[a]])

            for b in range(g.n_bonds):
                b2a.append(self.n_atoms + g.b2a[b])
                b2revb.append(self.n_bonds + g.b2revb[b])
                bonds.append([b2a[-1], self.n_atoms + g.b2a[g.b2revb[b]]])

            self.a_scope.append((self.n_atoms, g.n_atoms))
            self.b_scope.append((self.n_bonds, g.n_bonds))
            self.n_atoms += g.n_atoms
            self.n_bonds += g.n_bonds

        self.max_num_bonds = max(1, max(len(in_bonds) for in_bonds in a2b))

        self.f_atoms = torch.stack(f_atoms, dim=0)
        self.f_bonds = torch.stack(f_bonds, dim=0)
        self.a2b = torch.LongTensor([a2b[a][:self.max_num_bonds] + [0] * (self.max_num_bonds - len(a2b[a])) for a in range(self.n_atoms)])
        self.b2a = torch.LongTensor(b2a)
        self.b2revb = torch.LongTensor(b2revb)
        self.bonds = torch.LongTensor(np.array(bonds).T)

    def to_pyg_data(self):
        edge_index = self.bonds[:, 1:] - 1  # [2, E]
        edge_attr = self.f_bonds[1:]  # [E, EDGE_FDIM_FULL_WITH_FEAT]

        batch = [0]
        for mol_idx, (start_atom, num_atoms) in enumerate(self.a_scope):
            batch.extend([mol_idx] * num_atoms)
        batch = torch.LongTensor(batch)[1:]  # [N]

        data = Data(
            x=self.f_atoms[1:],  # [N, ATOM_FDIM_FULL_WITH_FEAT]
            edge_index=edge_index.long(),
            edge_attr=edge_attr.float(),
            batch=batch.long()
        )

        return data


class BatchMolGraph_Full_WithRela:
    """
    完整图 + 关系知识的批量处理类

    原子特征维度: 391维 (273完整 + 118关系知识)
    边特征维度: 405维
    """
    def __init__(self, mol_graphs):
        self.smiles_batch = [mol_graph.smiles for mol_graph in mol_graphs]
        self.n_mols = len(self.smiles_batch)
        self.a_scope = []
        self.b_scope = []
        self.n_atoms = 1  # start from 1 for padding
        self.n_bonds = 1  # start from 1 for padding

        # start with padding row - 边特征 405维
        f_atoms = [torch.zeros(ATOM_FDIM_FULL_WITH_RELA, dtype=torch.float)]
        f_bonds = [torch.zeros(EDGE_FDIM_FULL_WITH_RELA, dtype=torch.float)]
        a2b = [[]]
        b2a = [0]
        b2revb = [0]
        bonds = [[0, 0]]

        for g in mol_graphs:
            f_atoms.extend(g.f_atoms)
            f_bonds.extend(g.f_bonds)

            for a in range(g.n_atoms):
                a2b.append([b + self.n_bonds for b in g.a2b[a]])

            for b in range(g.n_bonds):
                b2a.append(self.n_atoms + g.b2a[b])
                b2revb.append(self.n_bonds + g.b2revb[b])
                bonds.append([b2a[-1], self.n_atoms + g.b2a[g.b2revb[b]]])

            self.a_scope.append((self.n_atoms, g.n_atoms))
            self.b_scope.append((self.n_bonds, g.n_bonds))
            self.n_atoms += g.n_atoms
            self.n_bonds += g.n_bonds

        self.max_num_bonds = max(1, max(len(in_bonds) for in_bonds in a2b))

        self.f_atoms = torch.stack(f_atoms, dim=0)
        self.f_bonds = torch.stack(f_bonds, dim=0)
        self.a2b = torch.LongTensor([a2b[a][:self.max_num_bonds] + [0] * (self.max_num_bonds - len(a2b[a])) for a in range(self.n_atoms)])
        self.b2a = torch.LongTensor(b2a)
        self.b2revb = torch.LongTensor(b2revb)
        self.bonds = torch.LongTensor(np.array(bonds).T)

    def to_pyg_data(self):
        edge_index = self.bonds[:, 1:] - 1  # [2, E]
        edge_attr = self.f_bonds[1:]  # [E, EDGE_FDIM_FULL_WITH_RELA]

        batch = [0]
        for mol_idx, (start_atom, num_atoms) in enumerate(self.a_scope):
            batch.extend([mol_idx] * num_atoms)
        batch = torch.LongTensor(batch)[1:]  # [N]

        data = Data(
            x=self.f_atoms[1:],  # [N, ATOM_FDIM_FULL_WITH_RELA]
            edge_index=edge_index.long(),
            edge_attr=edge_attr.float(),
            batch=batch.long()
        )

        return data


class BatchMolGraph_Simplified_WithRela:
    """
    简化图 + 关系知识的批量处理类

    原子特征维度: 232维 (114基础 + 118关系知识)
    边特征维度: 237维
    """
    def __init__(self, mol_graphs):
        self.smiles_batch = [mol_graph.smiles for mol_graph in mol_graphs]
        self.n_mols = len(self.smiles_batch)
        self.a_scope = []
        self.b_scope = []
        self.n_atoms = 1  # start from 1 for padding
        self.n_bonds = 1  # start from 1 for padding

        # start with padding row - 边特征 237维
        f_atoms = [torch.zeros(ATOM_FDIM_SIMPLIFIED_WITH_RELA, dtype=torch.float)]
        f_bonds = [torch.zeros(EDGE_FDIM_SIMPLIFIED_WITH_RELA, dtype=torch.float)]
        a2b = [[]]
        b2a = [0]
        b2revb = [0]
        bonds = [[0, 0]]

        for g in mol_graphs:
            f_atoms.extend(g.f_atoms)
            f_bonds.extend(g.f_bonds)

            # atom->bonds mapping
            for a in range(g.n_atoms):
                a2b.append([b + self.n_bonds for b in g.a2b[a]])

            # bonds mapping
            for b in range(g.n_bonds):
                b2a.append(self.n_atoms + g.b2a[b])
                b2revb.append(self.n_bonds + g.b2revb[b])
                bonds.append([b2a[-1], self.n_atoms + g.b2a[g.b2revb[b]]])

            self.a_scope.append((self.n_atoms, g.n_atoms))
            self.b_scope.append((self.n_bonds, g.n_bonds))
            self.n_atoms += g.n_atoms
            self.n_bonds += g.n_bonds

        self.max_num_bonds = max(1, max(len(in_bonds) for in_bonds in a2b))

        self.f_atoms = torch.stack(f_atoms, dim=0)
        self.f_bonds = torch.stack(f_bonds, dim=0)
        self.a2b = torch.LongTensor([a2b[a][:self.max_num_bonds] + [0] * (self.max_num_bonds - len(a2b[a])) for a in range(self.n_atoms)])
        self.b2a = torch.LongTensor(b2a)
        self.b2revb = torch.LongTensor(b2revb)
        self.bonds = torch.LongTensor(np.array(bonds).T)

    def to_pyg_data(self):
        """
        Converts the batch to PyG Data object with correct padding.
        """
        # 1) 丢弃 padding 边的那一列（第一列），并把所有索引整体 -1
        edge_index = self.bonds[:, 1:] - 1  # [2, E]

        # 2) 同步丢弃第 0 条虚拟边对应的 edge_attr
        edge_attr = self.f_bonds[1:]  # [E, EDGE_FDIM_SIMPLIFIED_WITH_RELA]

        # 3) batch：与 x 同步丢弃 padding 的第 0 个原子
        batch = [0]
        for mol_idx, (start_atom, num_atoms) in enumerate(self.a_scope):
            batch.extend([mol_idx] * num_atoms)
        batch = torch.LongTensor(batch)[1:]  # [N]

        data = Data(
            x=self.f_atoms[1:],  # [N, ATOM_FDIM_SIMPLIFIED_WITH_RELA]
            edge_index=edge_index.long(),
            edge_attr=edge_attr.float(),
            batch=batch.long()
        )

        return data


# ========== Batch 类 for Full Graph + Knowledge (用于实验1) ==========
class BatchMolGraph_Full_WithFeat:
    """
    完整图 + 属性知识的批量处理类

    原子特征维度: 396维 (273完整 + 123属性知识)
    边特征维度: 410维
    """
    def __init__(self, mol_graphs):
        self.smiles_batch = [mol_graph.smiles for mol_graph in mol_graphs]
        self.n_mols = len(self.smiles_batch)
        self.a_scope = []
        self.b_scope = []
        self.n_atoms = 1  # start from 1 for padding
        self.n_bonds = 1  # start from 1 for padding

        # start with padding row - 边特征 410维
        f_atoms = [torch.zeros(ATOM_FDIM_FULL_WITH_FEAT, dtype=torch.float)]
        f_bonds = [torch.zeros(EDGE_FDIM_FULL_WITH_FEAT, dtype=torch.float)]
        a2b = [[]]
        b2a = [0]
        b2revb = [0]
        bonds = [[0, 0]]

        for g in mol_graphs:
            f_atoms.extend(g.f_atoms)
            f_bonds.extend(g.f_bonds)

            for a in range(g.n_atoms):
                a2b.append([b + self.n_bonds for b in g.a2b[a]])

            for b in range(g.n_bonds):
                b2a.append(self.n_atoms + g.b2a[b])
                b2revb.append(self.n_bonds + g.b2revb[b])
                bonds.append([b2a[-1], self.n_atoms + g.b2a[g.b2revb[b]]])

            self.a_scope.append((self.n_atoms, g.n_atoms))
            self.b_scope.append((self.n_bonds, g.n_bonds))
            self.n_atoms += g.n_atoms
            self.n_bonds += g.n_bonds

        self.max_num_bonds = max(1, max(len(in_bonds) for in_bonds in a2b))

        self.f_atoms = torch.stack(f_atoms, dim=0)
        self.f_bonds = torch.stack(f_bonds, dim=0)
        self.a2b = torch.LongTensor([a2b[a][:self.max_num_bonds] + [0] * (self.max_num_bonds - len(a2b[a])) for a in range(self.n_atoms)])
        self.b2a = torch.LongTensor(b2a)
        self.b2revb = torch.LongTensor(b2revb)
        self.bonds = torch.LongTensor(np.array(bonds).T)

    def to_pyg_data(self):
        edge_index = self.bonds[:, 1:] - 1  # [2, E]
        edge_attr = self.f_bonds[1:]  # [E, EDGE_FDIM_FULL_WITH_FEAT]

        batch = [0]
        for mol_idx, (start_atom, num_atoms) in enumerate(self.a_scope):
            batch.extend([mol_idx] * num_atoms)
        batch = torch.LongTensor(batch)[1:]  # [N]

        data = Data(
            x=self.f_atoms[1:],  # [N, ATOM_FDIM_FULL_WITH_FEAT]
            edge_index=edge_index.long(),
            edge_attr=edge_attr.float(),
            batch=batch.long()
        )

        return data


class BatchMolGraph_Full_WithRela:
    """
    完整图 + 关系知识的批量处理类

    原子特征维度: 391维 (273完整 + 118关系知识)
    边特征维度: 405维
    """
    def __init__(self, mol_graphs):
        self.smiles_batch = [mol_graph.smiles for mol_graph in mol_graphs]
        self.n_mols = len(self.smiles_batch)
        self.a_scope = []
        self.b_scope = []
        self.n_atoms = 1  # start from 1 for padding
        self.n_bonds = 1  # start from 1 for padding

        # start with padding row - 边特征 405维
        f_atoms = [torch.zeros(ATOM_FDIM_FULL_WITH_RELA, dtype=torch.float)]
        f_bonds = [torch.zeros(EDGE_FDIM_FULL_WITH_RELA, dtype=torch.float)]
        a2b = [[]]
        b2a = [0]
        b2revb = [0]
        bonds = [[0, 0]]

        for g in mol_graphs:
            f_atoms.extend(g.f_atoms)
            f_bonds.extend(g.f_bonds)

            for a in range(g.n_atoms):
                a2b.append([b + self.n_bonds for b in g.a2b[a]])

            for b in range(g.n_bonds):
                b2a.append(self.n_atoms + g.b2a[b])
                b2revb.append(self.n_bonds + g.b2revb[b])
                bonds.append([b2a[-1], self.n_atoms + g.b2a[g.b2revb[b]]])

            self.a_scope.append((self.n_atoms, g.n_atoms))
            self.b_scope.append((self.n_bonds, g.n_bonds))
            self.n_atoms += g.n_atoms
            self.n_bonds += g.n_bonds

        self.max_num_bonds = max(1, max(len(in_bonds) for in_bonds in a2b))

        self.f_atoms = torch.stack(f_atoms, dim=0)
        self.f_bonds = torch.stack(f_bonds, dim=0)
        self.a2b = torch.LongTensor([a2b[a][:self.max_num_bonds] + [0] * (self.max_num_bonds - len(a2b[a])) for a in range(self.n_atoms)])
        self.b2a = torch.LongTensor(b2a)
        self.b2revb = torch.LongTensor(b2revb)
        self.bonds = torch.LongTensor(np.array(bonds).T)

    def to_pyg_data(self):
        edge_index = self.bonds[:, 1:] - 1  # [2, E]
        edge_attr = self.f_bonds[1:]  # [E, EDGE_FDIM_FULL_WITH_RELA]

        batch = [0]
        for mol_idx, (start_atom, num_atoms) in enumerate(self.a_scope):
            batch.extend([mol_idx] * num_atoms)
        batch = torch.LongTensor(batch)[1:]  # [N]

        data = Data(
            x=self.f_atoms[1:],  # [N, ATOM_FDIM_FULL_WITH_RELA]
            edge_index=edge_index.long(),
            edge_attr=edge_attr.float(),
            batch=batch.long()
        )

        return data


class BatchMolGraph:
    """
    A BatchMolGraph represents the graph structure and featurization of a batch of molecules.

    A BatchMolGraph contains the attributes of a MolGraph plus:
    - smiles_batch: A list of smiles strings.
    - n_mols: The number of molecules in the batch.
    - atom_fdim: The dimensionality of the atom features.
    - bond_fdim: The dimensionality of the bond features (technically the combined atom/bond features).
    - a_scope: A list of tuples indicating the start and end atom indices for each molecule.
    - b_scope: A list of tuples indicating the start and end bond indices for each molecule.
    - max_num_bonds: The maximum number of bonds neighboring an atom in this batch.
    - b2b: (Optional) A mapping from a bond index to incoming bond indices.
    - a2a: (Optional): A mapping from an atom index to neighboring atom indices.
    """

    def __init__(self, mol_graphs):
        assert isinstance(mol_graphs, list)
        assert all(hasattr(g, 'smiles') for g in mol_graphs)
        self.smiles_batch = [mol_graph.smiles for mol_graph in mol_graphs]
        self.n_mols = len(self.smiles_batch)

        # self.atom_fdim = sum(len(choices) + 1 for choices in ATOM_FEATURES.values()) + 1  # 133
        self.atom_fdim = 273  # 133
        self.bond_fdim = 14 +  self.atom_fdim  # * 2

        # Start n_atoms and n_bonds at 1 b/c zero padding
        self.n_atoms = 1  # number of atoms (start at 1 b/c need index 0 as padding)
        self.n_bonds = 1  # number of bonds (start at 1 b/c need index 0 as padding)
        self.a_scope = []  # list of tuples indicating (start_atom_index, num_atoms) for each molecule
        self.b_scope = []  # list of tuples indicating (start_bond_index, num_bonds) for each molecule

        # All start with zero padding so that indexing with zero padding returns zeros
        f_atoms = [[0] * self.atom_fdim]  # atom features
        f_bonds = [[0] * self.bond_fdim]  # combined atom/bond features
        a2b = [[]]  # mapping from atom index to incoming bond indices
        b2a = [0]  # mapping from bond index to the index of the atom the bond is coming from
        b2revb = [0]  # mapping from bond index to the index of the reverse bond
        bonds = [[0, 0]]
        for mol_graph in mol_graphs:
            f_atoms.extend(mol_graph.f_atoms)
            f_bonds.extend(mol_graph.f_bonds)

            for a in range(mol_graph.n_atoms):
                a2b.append([b + self.n_bonds for b in mol_graph.a2b[a]])  # if b!=-1 else 0

            for b in range(mol_graph.n_bonds):
                b2a.append(self.n_atoms + mol_graph.b2a[b])
                b2revb.append(self.n_bonds + mol_graph.b2revb[b])
                bonds.append([b2a[-1],
                              self.n_atoms + mol_graph.b2a[mol_graph.b2revb[b]]])
            self.a_scope.append((self.n_atoms, mol_graph.n_atoms))
            self.b_scope.append((self.n_bonds, mol_graph.n_bonds))
            self.n_atoms += mol_graph.n_atoms
            self.n_bonds += mol_graph.n_bonds

        bonds = np.array(bonds).transpose(1, 0)

        self.max_num_bonds = max(1, max(
            len(in_bonds) for in_bonds in a2b))  # max with 1 to fix a crash in rare case of all single-heavy-atom mols

        self.f_atoms = torch.FloatTensor(f_atoms)
        self.f_bonds = torch.FloatTensor(f_bonds)
        self.a2b = torch.LongTensor(
            [a2b[a][:self.max_num_bonds] + [0] * (self.max_num_bonds - len(a2b[a])) for a in range(self.n_atoms)])
        self.b2a = torch.LongTensor(b2a)
        self.bonds = torch.LongTensor(bonds)
        self.b2revb = torch.LongTensor(b2revb)
        self.b2b = None  # try to avoid computing b2b b/c O(n_atoms^3)
        self.a2a = None  # only needed if using atom messages
        # print("== FULL ==")
        # for i, (start, num) in enumerate(self.a_scope):
        #     print(f"mol {i}: start={start}, num_atoms={num}")
        # print("sum full atoms:", sum(num for _, num in self.a_scope))
    def get_components(self) :
        """
        Returns the components of the BatchMolGraph.

        :return: A tuple containing PyTorch tensors with the atom features, bond features, and graph structure
        and two lists indicating the scope of the atoms and bonds (i.e. which molecules they belong to).
        """
        return self.f_atoms, self.f_bonds, self.a2b, self.b2a, self.b2revb, self.a_scope, self.b_scope, self.bonds

    def get_b2b(self) -> torch.LongTensor:
        """
        Computes (if necessary) and returns a mapping from each bond index to all the incoming bond indices.

        :return: A PyTorch tensor containing the mapping from each bond index to all the incoming bond indices.
        """

        if self.b2b is None:
            b2b = self.a2b[self.b2a]  # num_bonds x max_num_bonds
            # b2b includes reverse edge for each bond so need to mask out
            revmask = (b2b != self.b2revb.unsqueeze(1).repeat(1, b2b.size(1))).long()  # num_bonds x max_num_bonds
            self.b2b = b2b * revmask

        return self.b2b

    def get_a2a(self) -> torch.LongTensor:
        """
        Computes (if necessary) and returns a mapping from each atom index to all neighboring atom indices.

        :return: A PyTorch tensor containing the mapping from each bond index to all the incodming bond indices.
        """
        if self.a2a is None:
            # b = a1 --> a2
            # a2b maps a2 to all incoming bonds b
            # b2a maps each bond b to the atom it comes from a1
            # thus b2a[a2b] maps atom a2 to neighboring atoms a1
            self.a2a = self.b2a[self.a2b]  # num_atoms x max_num_bonds

        return self.a2a


    def to_pyg_data(self):
        # 丢弃 padding 的行/列并重编号
        x = self.f_atoms[1:].float()                       # [N, 133]
        edge_attr = self.f_bonds[1:].float()               # [E, 147]
        edge_index = (self.bonds[:, 1:] - 1).long()        # [2, E]
        # edge_index = self.bonds[:, 1:].long() - 1


        # batch：与 x 的行数严格一致（每个分子 num_atoms，注意不含 padding）
        batch_list = []
        for mol_idx, (_, num_atoms) in enumerate(self.a_scope):
            batch_list.extend([mol_idx] * num_atoms)
        batch = torch.LongTensor(batch_list)               # [N]

        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, batch=batch)

        # 可选：自检
        # print("x:", x.shape, "edge_index:", edge_index.shape, "edge_attr:", edge_attr.shape, "batch:", batch.shape)
        # print("max(node idx) =", int(edge_index.max().item()), "vs x.size(0)-1 =", x.size(0)-1)

        return data


# ========== Batch 类 for Full Graph + Knowledge (用于实验1) ==========
class BatchMolGraph_Full_WithFeat:
    """
    完整图 + 属性知识的批量处理类

    原子特征维度: 396维 (273完整 + 123属性知识)
    边特征维度: 410维
    """
    def __init__(self, mol_graphs):
        self.smiles_batch = [mol_graph.smiles for mol_graph in mol_graphs]
        self.n_mols = len(self.smiles_batch)
        self.a_scope = []
        self.b_scope = []
        self.n_atoms = 1  # start from 1 for padding
        self.n_bonds = 1  # start from 1 for padding

        # start with padding row - 边特征 410维
        f_atoms = [torch.zeros(ATOM_FDIM_FULL_WITH_FEAT, dtype=torch.float)]
        f_bonds = [torch.zeros(EDGE_FDIM_FULL_WITH_FEAT, dtype=torch.float)]
        a2b = [[]]
        b2a = [0]
        b2revb = [0]
        bonds = [[0, 0]]

        for g in mol_graphs:
            f_atoms.extend(g.f_atoms)
            f_bonds.extend(g.f_bonds)

            for a in range(g.n_atoms):
                a2b.append([b + self.n_bonds for b in g.a2b[a]])

            for b in range(g.n_bonds):
                b2a.append(self.n_atoms + g.b2a[b])
                b2revb.append(self.n_bonds + g.b2revb[b])
                bonds.append([b2a[-1], self.n_atoms + g.b2a[g.b2revb[b]]])

            self.a_scope.append((self.n_atoms, g.n_atoms))
            self.b_scope.append((self.n_bonds, g.n_bonds))
            self.n_atoms += g.n_atoms
            self.n_bonds += g.n_bonds

        self.max_num_bonds = max(1, max(len(in_bonds) for in_bonds in a2b))

        self.f_atoms = torch.stack(f_atoms, dim=0)
        self.f_bonds = torch.stack(f_bonds, dim=0)
        self.a2b = torch.LongTensor([a2b[a][:self.max_num_bonds] + [0] * (self.max_num_bonds - len(a2b[a])) for a in range(self.n_atoms)])
        self.b2a = torch.LongTensor(b2a)
        self.b2revb = torch.LongTensor(b2revb)
        self.bonds = torch.LongTensor(np.array(bonds).T)

    def to_pyg_data(self):
        edge_index = self.bonds[:, 1:] - 1  # [2, E]
        edge_attr = self.f_bonds[1:]  # [E, EDGE_FDIM_FULL_WITH_FEAT]

        batch = [0]
        for mol_idx, (start_atom, num_atoms) in enumerate(self.a_scope):
            batch.extend([mol_idx] * num_atoms)
        batch = torch.LongTensor(batch)[1:]  # [N]

        data = Data(
            x=self.f_atoms[1:],  # [N, ATOM_FDIM_FULL_WITH_FEAT]
            edge_index=edge_index.long(),
            edge_attr=edge_attr.float(),
            batch=batch.long()
        )

        return data


class BatchMolGraph_Full_WithRela:
    """
    完整图 + 关系知识的批量处理类

    原子特征维度: 391维 (273完整 + 118关系知识)
    边特征维度: 405维
    """
    def __init__(self, mol_graphs):
        self.smiles_batch = [mol_graph.smiles for mol_graph in mol_graphs]
        self.n_mols = len(self.smiles_batch)
        self.a_scope = []
        self.b_scope = []
        self.n_atoms = 1  # start from 1 for padding
        self.n_bonds = 1  # start from 1 for padding

        # start with padding row - 边特征 405维
        f_atoms = [torch.zeros(ATOM_FDIM_FULL_WITH_RELA, dtype=torch.float)]
        f_bonds = [torch.zeros(EDGE_FDIM_FULL_WITH_RELA, dtype=torch.float)]
        a2b = [[]]
        b2a = [0]
        b2revb = [0]
        bonds = [[0, 0]]

        for g in mol_graphs:
            f_atoms.extend(g.f_atoms)
            f_bonds.extend(g.f_bonds)

            for a in range(g.n_atoms):
                a2b.append([b + self.n_bonds for b in g.a2b[a]])

            for b in range(g.n_bonds):
                b2a.append(self.n_atoms + g.b2a[b])
                b2revb.append(self.n_bonds + g.b2revb[b])
                bonds.append([b2a[-1], self.n_atoms + g.b2a[g.b2revb[b]]])

            self.a_scope.append((self.n_atoms, g.n_atoms))
            self.b_scope.append((self.n_bonds, g.n_bonds))
            self.n_atoms += g.n_atoms
            self.n_bonds += g.n_bonds

        self.max_num_bonds = max(1, max(len(in_bonds) for in_bonds in a2b))

        self.f_atoms = torch.stack(f_atoms, dim=0)
        self.f_bonds = torch.stack(f_bonds, dim=0)
        self.a2b = torch.LongTensor([a2b[a][:self.max_num_bonds] + [0] * (self.max_num_bonds - len(a2b[a])) for a in range(self.n_atoms)])
        self.b2a = torch.LongTensor(b2a)
        self.b2revb = torch.LongTensor(b2revb)
        self.bonds = torch.LongTensor(np.array(bonds).T)

    def to_pyg_data(self):
        edge_index = self.bonds[:, 1:] - 1  # [2, E]
        edge_attr = self.f_bonds[1:]  # [E, EDGE_FDIM_FULL_WITH_RELA]

        batch = [0]
        for mol_idx, (start_atom, num_atoms) in enumerate(self.a_scope):
            batch.extend([mol_idx] * num_atoms)
        batch = torch.LongTensor(batch)[1:]  # [N]

        data = Data(
            x=self.f_atoms[1:],  # [N, ATOM_FDIM_FULL_WITH_RELA]
            edge_index=edge_index.long(),
            edge_attr=edge_attr.float(),
            batch=batch.long()
        )

        return data





class BatchMolGraph_ignore_some_content_feat:
    def __init__(self, mol_graphs):
        """
        mol_graphs: list of MolGraph_ignore_some_content_feat
        """
        self.smiles_batch = [mol_graph.smiles for mol_graph in mol_graphs]
        self.n_mols = len(self.smiles_batch)
        self.a_scope = []
        self.b_scope = []
        self.n_atoms = 1  # start from 1 for padding
        self.n_bonds = 1  # start from 1 for padding

        # start with padding row
        f_atoms = [torch.zeros(ATOM_FDIM, dtype=torch.float)]
        f_bonds = [torch.zeros(ATOM_FDIM + BOND_FDIM, dtype=torch.float)]
        a2b = [[]]
        b2a = [0]
        b2revb = [0]
        bonds = [[0, 0]]

        for g in mol_graphs:
            f_atoms.extend(g.f_atoms)
            f_bonds.extend(g.f_bonds)

            # atom->bonds mapping
            for a in range(g.n_atoms):
                a2b.append([b + self.n_bonds for b in g.a2b[a]])

            # bonds mapping
            for b in range(g.n_bonds):
                b2a.append(self.n_atoms + g.b2a[b])
                b2revb.append(self.n_bonds + g.b2revb[b])
                bonds.append([b2a[-1], self.n_atoms + g.b2a[g.b2revb[b]]])

            self.a_scope.append((self.n_atoms, g.n_atoms))
            self.b_scope.append((self.n_bonds, g.n_bonds))
            self.n_atoms += g.n_atoms
            self.n_bonds += g.n_bonds

        self.max_num_bonds = max(1, max(len(in_bonds) for in_bonds in a2b))

        self.f_atoms = torch.stack(f_atoms, dim=0)
        self.f_bonds = torch.stack(f_bonds, dim=0)
        self.a2b = torch.LongTensor([a2b[a][:self.max_num_bonds] + [0] * (self.max_num_bonds - len(a2b[a])) for a in range(self.n_atoms)])
        self.b2a = torch.LongTensor(b2a)
        self.b2revb = torch.LongTensor(b2revb)
        self.bonds = torch.LongTensor(np.array(bonds).T)
        # print("== PRUNED ==")
        # for i, (start, num) in enumerate(self.a_scope):
        #     print(f"mol {i}: start={start}, num_atoms={num}")
        # print("sum pruned atoms:", sum(num for _, num in self.a_scope))

    def to_pyg_data(self):
        """
        Converts the batch to PyG Data object with correct padding.
        """
        # 1) 丢弃 padding 边的那一列（第一列），并把所有索引整体 -1，使之与 x=self.f_atoms[1:] 对齐
        edge_index = self.bonds[:, 1:] - 1  # [2, E]

        # 2) 同步丢弃第 0 条虚拟边对应的 edge_attr
        edge_attr = self.f_bonds[1:]  # [E, 147]

        # 3) batch：与 x 同步丢弃 padding 的第 0 个原子
        batch = [0]
        for mol_idx, (start_atom, num_atoms) in enumerate(self.a_scope):
            batch.extend([mol_idx] * num_atoms)
        batch = torch.LongTensor(batch)[1:]  # [N]

        data = Data(
            x=self.f_atoms[1:],  # [N, 133]
            edge_index=edge_index.long(),  # 确保是 LongTensor
            edge_attr=edge_attr.float(),  # [E, 147]
            batch=batch.long()
        )

        # 可选：快速自检，训练前直接 print 一次
        # print("x:", data.x.shape, "edge_index:", data.edge_index.shape, "edge_attr:", data.edge_attr.shape, "batch:",
        #       data.batch.shape)
        # print("max(node idx) =", int(data.edge_index.max().item()), "vs x.size(0)-1 =", data.x.size(0) - 1)

        return data


# ========== Batch 类 for Full Graph + Knowledge (用于实验1) ==========
class BatchMolGraph_Full_WithFeat:
    """
    完整图 + 属性知识的批量处理类

    原子特征维度: 396维 (273完整 + 123属性知识)
    边特征维度: 410维
    """
    def __init__(self, mol_graphs):
        self.smiles_batch = [mol_graph.smiles for mol_graph in mol_graphs]
        self.n_mols = len(self.smiles_batch)
        self.a_scope = []
        self.b_scope = []
        self.n_atoms = 1  # start from 1 for padding
        self.n_bonds = 1  # start from 1 for padding

        # start with padding row - 边特征 410维
        f_atoms = [torch.zeros(ATOM_FDIM_FULL_WITH_FEAT, dtype=torch.float)]
        f_bonds = [torch.zeros(EDGE_FDIM_FULL_WITH_FEAT, dtype=torch.float)]
        a2b = [[]]
        b2a = [0]
        b2revb = [0]
        bonds = [[0, 0]]

        for g in mol_graphs:
            f_atoms.extend(g.f_atoms)
            f_bonds.extend(g.f_bonds)

            for a in range(g.n_atoms):
                a2b.append([b + self.n_bonds for b in g.a2b[a]])

            for b in range(g.n_bonds):
                b2a.append(self.n_atoms + g.b2a[b])
                b2revb.append(self.n_bonds + g.b2revb[b])
                bonds.append([b2a[-1], self.n_atoms + g.b2a[g.b2revb[b]]])

            self.a_scope.append((self.n_atoms, g.n_atoms))
            self.b_scope.append((self.n_bonds, g.n_bonds))
            self.n_atoms += g.n_atoms
            self.n_bonds += g.n_bonds

        self.max_num_bonds = max(1, max(len(in_bonds) for in_bonds in a2b))

        self.f_atoms = torch.stack(f_atoms, dim=0)
        self.f_bonds = torch.stack(f_bonds, dim=0)
        self.a2b = torch.LongTensor([a2b[a][:self.max_num_bonds] + [0] * (self.max_num_bonds - len(a2b[a])) for a in range(self.n_atoms)])
        self.b2a = torch.LongTensor(b2a)
        self.b2revb = torch.LongTensor(b2revb)
        self.bonds = torch.LongTensor(np.array(bonds).T)

    def to_pyg_data(self):
        edge_index = self.bonds[:, 1:] - 1  # [2, E]
        edge_attr = self.f_bonds[1:]  # [E, EDGE_FDIM_FULL_WITH_FEAT]

        batch = [0]
        for mol_idx, (start_atom, num_atoms) in enumerate(self.a_scope):
            batch.extend([mol_idx] * num_atoms)
        batch = torch.LongTensor(batch)[1:]  # [N]

        data = Data(
            x=self.f_atoms[1:],  # [N, ATOM_FDIM_FULL_WITH_FEAT]
            edge_index=edge_index.long(),
            edge_attr=edge_attr.float(),
            batch=batch.long()
        )

        return data


class BatchMolGraph_Full_WithRela:
    """
    完整图 + 关系知识的批量处理类

    原子特征维度: 391维 (273完整 + 118关系知识)
    边特征维度: 405维
    """
    def __init__(self, mol_graphs):
        self.smiles_batch = [mol_graph.smiles for mol_graph in mol_graphs]
        self.n_mols = len(self.smiles_batch)
        self.a_scope = []
        self.b_scope = []
        self.n_atoms = 1  # start from 1 for padding
        self.n_bonds = 1  # start from 1 for padding

        # start with padding row - 边特征 405维
        f_atoms = [torch.zeros(ATOM_FDIM_FULL_WITH_RELA, dtype=torch.float)]
        f_bonds = [torch.zeros(EDGE_FDIM_FULL_WITH_RELA, dtype=torch.float)]
        a2b = [[]]
        b2a = [0]
        b2revb = [0]
        bonds = [[0, 0]]

        for g in mol_graphs:
            f_atoms.extend(g.f_atoms)
            f_bonds.extend(g.f_bonds)

            for a in range(g.n_atoms):
                a2b.append([b + self.n_bonds for b in g.a2b[a]])

            for b in range(g.n_bonds):
                b2a.append(self.n_atoms + g.b2a[b])
                b2revb.append(self.n_bonds + g.b2revb[b])
                bonds.append([b2a[-1], self.n_atoms + g.b2a[g.b2revb[b]]])

            self.a_scope.append((self.n_atoms, g.n_atoms))
            self.b_scope.append((self.n_bonds, g.n_bonds))
            self.n_atoms += g.n_atoms
            self.n_bonds += g.n_bonds

        self.max_num_bonds = max(1, max(len(in_bonds) for in_bonds in a2b))

        self.f_atoms = torch.stack(f_atoms, dim=0)
        self.f_bonds = torch.stack(f_bonds, dim=0)
        self.a2b = torch.LongTensor([a2b[a][:self.max_num_bonds] + [0] * (self.max_num_bonds - len(a2b[a])) for a in range(self.n_atoms)])
        self.b2a = torch.LongTensor(b2a)
        self.b2revb = torch.LongTensor(b2revb)
        self.bonds = torch.LongTensor(np.array(bonds).T)

    def to_pyg_data(self):
        edge_index = self.bonds[:, 1:] - 1  # [2, E]
        edge_attr = self.f_bonds[1:]  # [E, EDGE_FDIM_FULL_WITH_RELA]

        batch = [0]
        for mol_idx, (start_atom, num_atoms) in enumerate(self.a_scope):
            batch.extend([mol_idx] * num_atoms)
        batch = torch.LongTensor(batch)[1:]  # [N]

        data = Data(
            x=self.f_atoms[1:],  # [N, ATOM_FDIM_FULL_WITH_RELA]
            edge_index=edge_index.long(),
            edge_attr=edge_attr.float(),
            batch=batch.long()
        )

        return data

class BatchMolGraph_ignore_some_content_feat2:
    def __init__(self, mol_graphs):
        """
        mol_graphs: list of MolGraph_ignore_some_content_feat
        """
        self.smiles_batch = [mol_graph.smiles for mol_graph in mol_graphs]
        self.n_mols = len(self.smiles_batch)
        self.a_scope = []
        self.b_scope = []
        self.n_atoms = 1  # start from 1 for padding
        self.n_bonds = 1  # start from 1 for padding

        # start with padding row
        f_atoms = [torch.zeros(ATOM_FDIM, dtype=torch.float)]
        f_bonds = [torch.zeros(ATOM_FDIM + BOND_FDIM, dtype=torch.float)]
        a2b = [[]]
        b2a = [0]
        b2revb = [0]
        bonds = [[0, 0]]

        for g in mol_graphs:
            f_atoms.extend(g.f_atoms)
            f_bonds.extend(g.f_bonds)

            # atom->bonds mapping
            for a in range(g.n_atoms):
                a2b.append([b + self.n_bonds for b in g.a2b[a]])

            # bonds mapping
            for b in range(g.n_bonds):
                b2a.append(self.n_atoms + g.b2a[b])
                b2revb.append(self.n_bonds + g.b2revb[b])
                bonds.append([b2a[-1], self.n_atoms + g.b2a[g.b2revb[b]]])

            self.a_scope.append((self.n_atoms, g.n_atoms))
            self.b_scope.append((self.n_bonds, g.n_bonds))
            self.n_atoms += g.n_atoms
            self.n_bonds += g.n_bonds

        self.max_num_bonds = max(1, max(len(in_bonds) for in_bonds in a2b))

        self.f_atoms = torch.stack(f_atoms, dim=0)
        self.f_bonds = torch.stack(f_bonds, dim=0)
        self.a2b = torch.LongTensor([a2b[a][:self.max_num_bonds] + [0] * (self.max_num_bonds - len(a2b[a])) for a in range(self.n_atoms)])
        self.b2a = torch.LongTensor(b2a)
        self.b2revb = torch.LongTensor(b2revb)
        self.bonds = torch.LongTensor(np.array(bonds).T)
        # print("== PRUNED ==")
        # for i, (start, num) in enumerate(self.a_scope):
        #     print(f"mol {i}: start={start}, num_atoms={num}")
        # print("sum pruned atoms:", sum(num for _, num in self.a_scope))

    def to_pyg_data(self):
        """
        Converts the batch to PyG Data object with correct padding.
        """
        # 1) 丢弃 padding 边的那一列（第一列），并把所有索引整体 -1，使之与 x=self.f_atoms[1:] 对齐
        edge_index = self.bonds[:, 1:] - 1  # [2, E]

        # 2) 同步丢弃第 0 条虚拟边对应的 edge_attr
        edge_attr = self.f_bonds[1:]  # [E, 147]

        # 3) batch：与 x 同步丢弃 padding 的第 0 个原子
        batch = [0]
        for mol_idx, (start_atom, num_atoms) in enumerate(self.a_scope):
            batch.extend([mol_idx] * num_atoms)
        batch = torch.LongTensor(batch)[1:]  # [N]

        data = Data(
            x=self.f_atoms[1:],  # [N, 133]
            edge_index=edge_index.long(),  # 确保是 LongTensor
            edge_attr=edge_attr.float(),  # [E, 147]
            batch=batch.long()
        )

        # 可选：快速自检，训练前直接 print 一次
        # print("x:", data.x.shape, "edge_index:", data.edge_index.shape, "edge_attr:", data.edge_attr.shape, "batch:",
        #       data.batch.shape)
        # print("max(node idx) =", int(data.edge_index.max().item()), "vs x.size(0)-1 =", data.x.size(0) - 1)

        return data


# ========== Batch 类 for Full Graph + Knowledge (用于实验1) ==========
class BatchMolGraph_Full_WithFeat:
    """
    完整图 + 属性知识的批量处理类

    原子特征维度: 396维 (273完整 + 123属性知识)
    边特征维度: 410维
    """
    def __init__(self, mol_graphs):
        self.smiles_batch = [mol_graph.smiles for mol_graph in mol_graphs]
        self.n_mols = len(self.smiles_batch)
        self.a_scope = []
        self.b_scope = []
        self.n_atoms = 1  # start from 1 for padding
        self.n_bonds = 1  # start from 1 for padding

        # start with padding row - 边特征 410维
        f_atoms = [torch.zeros(ATOM_FDIM_FULL_WITH_FEAT, dtype=torch.float)]
        f_bonds = [torch.zeros(EDGE_FDIM_FULL_WITH_FEAT, dtype=torch.float)]
        a2b = [[]]
        b2a = [0]
        b2revb = [0]
        bonds = [[0, 0]]

        for g in mol_graphs:
            f_atoms.extend(g.f_atoms)
            f_bonds.extend(g.f_bonds)

            for a in range(g.n_atoms):
                a2b.append([b + self.n_bonds for b in g.a2b[a]])

            for b in range(g.n_bonds):
                b2a.append(self.n_atoms + g.b2a[b])
                b2revb.append(self.n_bonds + g.b2revb[b])
                bonds.append([b2a[-1], self.n_atoms + g.b2a[g.b2revb[b]]])

            self.a_scope.append((self.n_atoms, g.n_atoms))
            self.b_scope.append((self.n_bonds, g.n_bonds))
            self.n_atoms += g.n_atoms
            self.n_bonds += g.n_bonds

        self.max_num_bonds = max(1, max(len(in_bonds) for in_bonds in a2b))

        self.f_atoms = torch.stack(f_atoms, dim=0)
        self.f_bonds = torch.stack(f_bonds, dim=0)
        self.a2b = torch.LongTensor([a2b[a][:self.max_num_bonds] + [0] * (self.max_num_bonds - len(a2b[a])) for a in range(self.n_atoms)])
        self.b2a = torch.LongTensor(b2a)
        self.b2revb = torch.LongTensor(b2revb)
        self.bonds = torch.LongTensor(np.array(bonds).T)

    def to_pyg_data(self):
        edge_index = self.bonds[:, 1:] - 1  # [2, E]
        edge_attr = self.f_bonds[1:]  # [E, EDGE_FDIM_FULL_WITH_FEAT]

        batch = [0]
        for mol_idx, (start_atom, num_atoms) in enumerate(self.a_scope):
            batch.extend([mol_idx] * num_atoms)
        batch = torch.LongTensor(batch)[1:]  # [N]

        data = Data(
            x=self.f_atoms[1:],  # [N, ATOM_FDIM_FULL_WITH_FEAT]
            edge_index=edge_index.long(),
            edge_attr=edge_attr.float(),
            batch=batch.long()
        )

        return data


class BatchMolGraph_Full_WithRela:
    """
    完整图 + 关系知识的批量处理类

    原子特征维度: 391维 (273完整 + 118关系知识)
    边特征维度: 405维
    """
    def __init__(self, mol_graphs):
        self.smiles_batch = [mol_graph.smiles for mol_graph in mol_graphs]
        self.n_mols = len(self.smiles_batch)
        self.a_scope = []
        self.b_scope = []
        self.n_atoms = 1  # start from 1 for padding
        self.n_bonds = 1  # start from 1 for padding

        # start with padding row - 边特征 405维
        f_atoms = [torch.zeros(ATOM_FDIM_FULL_WITH_RELA, dtype=torch.float)]
        f_bonds = [torch.zeros(EDGE_FDIM_FULL_WITH_RELA, dtype=torch.float)]
        a2b = [[]]
        b2a = [0]
        b2revb = [0]
        bonds = [[0, 0]]

        for g in mol_graphs:
            f_atoms.extend(g.f_atoms)
            f_bonds.extend(g.f_bonds)

            for a in range(g.n_atoms):
                a2b.append([b + self.n_bonds for b in g.a2b[a]])

            for b in range(g.n_bonds):
                b2a.append(self.n_atoms + g.b2a[b])
                b2revb.append(self.n_bonds + g.b2revb[b])
                bonds.append([b2a[-1], self.n_atoms + g.b2a[g.b2revb[b]]])

            self.a_scope.append((self.n_atoms, g.n_atoms))
            self.b_scope.append((self.n_bonds, g.n_bonds))
            self.n_atoms += g.n_atoms
            self.n_bonds += g.n_bonds

        self.max_num_bonds = max(1, max(len(in_bonds) for in_bonds in a2b))

        self.f_atoms = torch.stack(f_atoms, dim=0)
        self.f_bonds = torch.stack(f_bonds, dim=0)
        self.a2b = torch.LongTensor([a2b[a][:self.max_num_bonds] + [0] * (self.max_num_bonds - len(a2b[a])) for a in range(self.n_atoms)])
        self.b2a = torch.LongTensor(b2a)
        self.b2revb = torch.LongTensor(b2revb)
        self.bonds = torch.LongTensor(np.array(bonds).T)

    def to_pyg_data(self):
        edge_index = self.bonds[:, 1:] - 1  # [2, E]
        edge_attr = self.f_bonds[1:]  # [E, EDGE_FDIM_FULL_WITH_RELA]

        batch = [0]
        for mol_idx, (start_atom, num_atoms) in enumerate(self.a_scope):
            batch.extend([mol_idx] * num_atoms)
        batch = torch.LongTensor(batch)[1:]  # [N]

        data = Data(
            x=self.f_atoms[1:],  # [N, ATOM_FDIM_FULL_WITH_RELA]
            edge_index=edge_index.long(),
            edge_attr=edge_attr.float(),
            batch=batch.long()
        )

        return data
