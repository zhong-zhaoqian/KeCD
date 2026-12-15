import math
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch import nn
from torch.nn import Parameter
import torch.nn.functional as F
from torch.nn import Linear, LayerNorm, ReLU

import torch_sparse
from torch_sparse import SparseTensor, matmul, fill_diag, sum as sparsesum, mul
from torch_scatter import scatter
from torch_scatter import scatter_add

from torch_geometric.nn import MessagePassing, GCNConv
from torch_geometric.utils import add_self_loops, degree, softmax
from torch_geometric.nn import global_add_pool, global_mean_pool, global_max_pool
from torch_geometric.utils.num_nodes import maybe_num_nodes
from rdkit import Chem

# 从 datasets 导入维度常量
from dataset.datasets import (
    ATOM_FDIM_SIMPLIFIED, BOND_FDIM_SIMPLIFIED,
    ATOM_FDIM_ORIGINAL, BOND_FDIM,
    ATOM_FDIM_SIMPLIFIED_WITH_FEAT, BOND_FDIM_SIMPLIFIED,
    ATOM_FDIM_SIMPLIFIED_WITH_RELA,
    ATOM_FDIM_ELE_FEAT, ATOM_FDIM_ELE_RELA
)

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
ATOM_FDIM = sum(len(choices) + 1 for choices in ATOM_FEATURES.values()) + 1


def gcn_norm(edge_index, num_nodes=None):
    num_nodes = maybe_num_nodes(edge_index, num_nodes)

    edge_weight = torch.ones((edge_index.size(1),), device=edge_index.device)

    row, col = edge_index[0], edge_index[1]

    deg = scatter_add(edge_weight, col, dim=0, dim_size=num_nodes)

    deg_inv_sqrt = deg.pow_(-0.5)
    deg_inv_sqrt.masked_fill_(deg_inv_sqrt == float('inf'), 0)
    return edge_index, deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]


class GCNConv(MessagePassing):
    def __init__(self, emb_dim, bond_fdim=None, aggr="add"):
        super(GCNConv, self).__init__(aggr=aggr)
        self.emb_dim = emb_dim
        self.aggr = aggr

        self.weight = Parameter(torch.Tensor(emb_dim, emb_dim))
        self.bias = Parameter(torch.Tensor(emb_dim))

        # 始终创建 edge_lin，维度为 emb_dim x emb_dim，与预训练模型兼容
        self.edge_lin = nn.Linear(emb_dim, emb_dim)
        nn.init.xavier_uniform_(self.edge_lin.weight.data)

        self.reset_parameters()

    def reset_parameters(self):
        stdv = math.sqrt(6.0 / (self.weight.size(-2) + self.weight.size(-1)))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.fill_(0)

    def forward(self, x, edge_index, edge_attr):
        edge_index, _ = add_self_loops(edge_index, num_nodes=x.size(0))

        num_nodes = x.size(0)
        emb_dim = edge_attr.size(1)
        self_loop_attr = torch.zeros((num_nodes, emb_dim), dtype=edge_attr.dtype, device=edge_attr.device)
        self_loop_attr[:, 0] = 4.0

        edge_attr = torch.cat([edge_attr, self_loop_attr], dim=0)

        edge_embeddings = self.edge_lin(edge_attr)

        edge_index_norm = edge_index
        edge_index_norm, norm = gcn_norm(edge_index_norm, num_nodes=x.size(0))

        x = x @ self.weight

        out = self.propagate(edge_index_norm, x=x, edge_attr=edge_embeddings, size=None)
        if self.bias is not None:
            out = out + self.bias
        return out

    def message(self, x_j, edge_attr):
        return x_j if edge_attr is None else edge_attr + x_j

    def message_and_aggregate(self, adj_t, x):
        return torch_sparse.matmul(adj_t, x, reduce=self.aggr)



ATOM_FDIM_FINETUNE = 101 + 7 + 6 + 6 + 1  # 121维, 用于微调 (旧定义，保留兼容性)
BOND_FDIM_FINETUNE = 7 + 6  # 13维, 用于微调

class DIGNN(nn.Module):
    def __init__(self, task, emb_dim=300, feat_dim=512, pool='mean', num_layer=5,
                 drop_ratio=0.3):
        super(DIGNN, self).__init__()
        self.num_layer = num_layer
        self.emb_dim = emb_dim
        self.feat_dim = feat_dim
        self.drop_ratio = drop_ratio
        self.task = task

        if self.num_layer < 1:
            raise ValueError("Number of GNN layers must be greater than 1.")

        # 边特征投影层 (与预训练模型保持一致)
        self.edge_proj_full = nn.Linear(ATOM_FDIM_ORIGINAL + 14, emb_dim)  # 287维 (273+14)
        self.edge_proj_with_feat = nn.Linear(ATOM_FDIM_SIMPLIFIED_WITH_FEAT + BOND_FDIM_SIMPLIFIED, emb_dim)  # 242维
        self.edge_proj_with_rela = nn.Linear(ATOM_FDIM_SIMPLIFIED_WITH_RELA + BOND_FDIM_SIMPLIFIED, emb_dim)  # 237维
        self.edge_proj_simplified = nn.Linear(ATOM_FDIM_SIMPLIFIED + BOND_FDIM_SIMPLIFIED, emb_dim)  # 119维 (微调用)

        # 原子特征投影层 - 支持多种维度 (命名与预训练模型保持一致)
        self.x_proj_full = nn.Linear(ATOM_FDIM_ORIGINAL, emb_dim)  # 273维
        self.x_proj_with_feat = nn.Linear(ATOM_FDIM_SIMPLIFIED_WITH_FEAT, emb_dim)  # 237维
        self.x_proj_with_rela = nn.Linear(ATOM_FDIM_SIMPLIFIED_WITH_RELA, emb_dim)  # 232维
        self.x_proj_simplified = nn.Linear(ATOM_FDIM_SIMPLIFIED, emb_dim)  # 114维 (微调用)

        nn.init.xavier_uniform_(self.x_proj_full.weight.data)

        self.gnns = nn.ModuleList()
        for layer in range(num_layer):
            self.gnns.append(GCNConv(emb_dim, bond_fdim=emb_dim, aggr="add"))

        self.batch_norms = nn.ModuleList()
        for layer in range(num_layer):
            self.batch_norms.append(nn.LayerNorm(emb_dim))

        if pool == 'mean':
            self.pool = global_mean_pool
        elif pool == 'add':
            self.pool = global_add_pool
        elif pool == 'max':
            self.pool = global_max_pool
        else:
            raise ValueError('Not defined pooling!')

        self.feat_lin = nn.Linear(self.emb_dim, self.feat_dim)

        if self.task == 'classification':
            self.pred_head = nn.Sequential(
                nn.Linear(self.feat_dim, self.feat_dim // 2),
                nn.ReLU(),
                nn.Dropout(self.drop_ratio),
                nn.Linear(self.feat_dim // 2, 2)  # 直接输出 logits
            )

        elif self.task == 'regression':
            self.pred_head = nn.Sequential(
                nn.Linear(self.feat_dim, self.feat_dim // 2),
                nn.ReLU(),
                nn.Dropout(self.drop_ratio),
                nn.Linear(self.feat_dim // 2, 1)
            )

    def _project_x(self, x):
        """根据原子特征维度选择投影层 (与预训练模型保持一致)"""
        atom_dim = x.size(1)
        if atom_dim == ATOM_FDIM_ORIGINAL:  # 273维 (完整图)
            return self.x_proj_full(x)
        elif atom_dim == ATOM_FDIM_SIMPLIFIED_WITH_FEAT:  # 237维
            return self.x_proj_with_feat(x)
        elif atom_dim == ATOM_FDIM_SIMPLIFIED_WITH_RELA:  # 232维
            return self.x_proj_with_rela(x)
        elif atom_dim == ATOM_FDIM_SIMPLIFIED:  # 114维 (简化图)
            return self.x_proj_simplified(x)
        else:
            # 默认使用完整图投影层
            return self.x_proj_full(x)

    def _project_edge_attr(self, edge_attr):
        """根据边特征维度选择投影层"""
        bond_dim = edge_attr.size(1)
        if bond_dim == ATOM_FDIM_ORIGINAL + 14:  # 287维 (完整图)
            return self.edge_proj_full(edge_attr)
        elif bond_dim == ATOM_FDIM_SIMPLIFIED_WITH_FEAT + BOND_FDIM_SIMPLIFIED:  # 242维
            return self.edge_proj_with_feat(edge_attr)
        elif bond_dim == ATOM_FDIM_SIMPLIFIED_WITH_RELA + BOND_FDIM_SIMPLIFIED:  # 237维
            return self.edge_proj_with_rela(edge_attr)
        elif bond_dim == ATOM_FDIM_SIMPLIFIED + BOND_FDIM_SIMPLIFIED:  # 119维 (简化图)
            return self.edge_proj_simplified(edge_attr)
        else:
            return self.edge_proj_full(edge_attr)

    def forward(self, data):
        x = data.x
        edge_index = data.edge_index
        edge_attr = data.edge_attr

        x = self._project_x(x)
        edge_attr_proj = self._project_edge_attr(edge_attr)

        h = x

        for layer in range(self.num_layer):
            h = self.gnns[layer](h, edge_index, edge_attr_proj)
            h = self.batch_norms[layer](h)
            if layer == self.num_layer - 1:
                h = F.dropout(h, self.drop_ratio, training=self.training)
            else:
                h = F.dropout(F.relu(h), self.drop_ratio, training=self.training)

        h = self.pool(h, data.batch)
        h = self.feat_lin(h)
        pred = self.pred_head(h)


        return h, pred

    def load_my_state_dict(self, state_dict):
        own_state = self.state_dict()
        loaded_count = 0
        skipped_count = 0

        for name, param in state_dict.items():
            if name not in own_state:
                print(f"[Adapter] Pretrained layer '{name}' not found in current model, skipping.")
                continue

            if isinstance(param, nn.parameter.Parameter):
                param = param.data

            if own_state[name].shape == param.shape:
                own_state[name].copy_(param)
                loaded_count += 1
            else:
                print(f"[Adapter] Skipped '{name}' due to dimension mismatch: "
                      f"Current {own_state[name].shape} vs Pretrained {param.shape}")
                skipped_count += 1

        print(f"[Adapter] Loaded {loaded_count} layers, skipped {skipped_count} layers.")
        print(f"[Adapter] Note: New projection layers (edge_proj_*) will be trained from scratch.")


if __name__ == "__main__":
    model = DIGNN()
    print(model)
    for name, param in model.named_parameters():
        print(f"{name}: {param.size()}")
