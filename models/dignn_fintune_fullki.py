"""
DIGNN 模型扩展：支持 Full Graph + Knowledge Injection

实验1对照模型：
- KeCD: Simplified Graph + Knowledge Injection (114+知识维度)
- Full Graph + KI: Original Graph + Knowledge Injection (273+知识维度)

新增投影层:
- edge_proj_full_with_feat: 处理 396维边特征 (273+123)
- edge_proj_full_with_rela: 处理 391维边特征 (273+118)
"""

import math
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
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 从 datasets 导入维度常量
from dataset.datasets import (
    ATOM_FDIM_SIMPLIFIED, BOND_FDIM_SIMPLIFIED,
    ATOM_FDIM_ORIGINAL, BOND_FDIM,
    ATOM_FDIM_SIMPLIFIED_WITH_FEAT, BOND_FDIM_SIMPLIFIED,
    ATOM_FDIM_SIMPLIFIED_WITH_RELA,
    ATOM_FDIM_ELE_FEAT, ATOM_FDIM_ELE_RELA
)

MAX_ATOMIC_NUM = 100


# Full Graph 特征维度
ATOM_FDIM_FULL = 118 + 32 + 123  # 273维
ATOM_FDIM_FULL_WITH_FEAT = ATOM_FDIM_FULL + ATOM_FDIM_ELE_FEAT  # 396维 (273+123)
ATOM_FDIM_FULL_WITH_RELA = ATOM_FDIM_FULL + ATOM_FDIM_ELE_RELA  # 391维 (273+118)

# Full Graph 边特征维度
EDGE_FDIM_FULL = ATOM_FDIM_FULL + BOND_FDIM  # 287维
EDGE_FDIM_FULL_WITH_FEAT = ATOM_FDIM_FULL_WITH_FEAT + BOND_FDIM  # 410维
EDGE_FDIM_FULL_WITH_RELA = ATOM_FDIM_FULL_WITH_RELA + BOND_FDIM  # 405维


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


class DIGNN_FullKI(nn.Module):
    """
    DIGNN 模型扩展：支持 Full Graph + Knowledge Injection

    支持的图类型:
    1. Simplified Graph: 114 + 5 = 119维边
    2. Simplified Graph + Feat: 237 + 5 = 242维边
    3. Simplified Graph + Rela: 232 + 5 = 237维边
    4. Full Graph: 273 + 14 = 287维边
    5. Full Graph + Feat: 396 + 14 = 410维边
    6. Full Graph + Rela: 391 + 14 = 405维边
    """

    def __init__(self, task, emb_dim=300, feat_dim=512, pool='mean', num_layer=5,
                 drop_ratio=0.3):
        super(DIGNN_FullKI, self).__init__()
        self.num_layer = num_layer
        self.emb_dim = emb_dim
        self.feat_dim = feat_dim
        self.drop_ratio = drop_ratio
        self.task = task

        if self.num_layer < 1:
            raise ValueError("Number of GNN layers must be greater than 1.")

        # ========== 原有投影层 ==========
        # Full Graph (原始)
        self.edge_proj_full = nn.Sequential(
            nn.Linear(ATOM_FDIM_ORIGINAL + BOND_FDIM, emb_dim),
            nn.ReLU()
        )
        # Simplified Graph
        self.edge_proj_simplified = nn.Sequential(
            nn.Linear(ATOM_FDIM_SIMPLIFIED + BOND_FDIM_SIMPLIFIED, emb_dim),
            nn.ReLU()
        )
        # Simplified Graph + Attribute Knowledge
        self.edge_proj_with_feat = nn.Sequential(
            nn.Linear(ATOM_FDIM_SIMPLIFIED_WITH_FEAT + BOND_FDIM_SIMPLIFIED, emb_dim),
            nn.ReLU()
        )
        # Simplified Graph + Relation Knowledge
        self.edge_proj_with_rela = nn.Sequential(
            nn.Linear(ATOM_FDIM_SIMPLIFIED_WITH_RELA + BOND_FDIM_SIMPLIFIED, emb_dim),
            nn.ReLU()
        )

        # ========== 新增投影层: Full Graph + Knowledge ==========
        # Full Graph + Attribute Knowledge
        self.edge_proj_full_with_feat = nn.Sequential(
            nn.Linear(EDGE_FDIM_FULL_WITH_FEAT, emb_dim),
            nn.ReLU()
        )
        # Full Graph + Relation Knowledge
        self.edge_proj_full_with_rela = nn.Sequential(
            nn.Linear(EDGE_FDIM_FULL_WITH_RELA, emb_dim),
            nn.ReLU()
        )

        # 原子特征嵌入层
        self.x_embedding_full = nn.Linear(ATOM_FDIM_FULL, emb_dim)
        self.x_embedding_full_with_feat = nn.Linear(ATOM_FDIM_FULL_WITH_FEAT, emb_dim)
        self.x_embedding_full_with_rela = nn.Linear(ATOM_FDIM_FULL_WITH_RELA, emb_dim)

        self.x_embedding_simplified = nn.Linear(ATOM_FDIM_SIMPLIFIED, emb_dim)
        self.x_embedding_with_feat = nn.Linear(ATOM_FDIM_SIMPLIFIED_WITH_FEAT, emb_dim)
        self.x_embedding_with_rela = nn.Linear(ATOM_FDIM_SIMPLIFIED_WITH_RELA, emb_dim)

        # 初始化
        for embed in [self.x_embedding_full, self.x_embedding_full_with_feat,
                      self.x_embedding_full_with_rela, self.x_embedding_simplified,
                      self.x_embedding_with_feat, self.x_embedding_with_rela]:
            nn.init.xavier_uniform_(embed.weight.data)

        # GNN 层
        self.gnns = nn.ModuleList()
        for layer in range(num_layer):
            self.gnns.append(GCNConv(emb_dim, bond_fdim=emb_dim, aggr="add"))

        self.batch_norms = nn.ModuleList()
        for layer in range(num_layer):
            self.batch_norms.append(nn.LayerNorm(emb_dim))

        # 池化
        if pool == 'mean':
            self.pool = global_mean_pool
        elif pool == 'add':
            self.pool = global_add_pool
        elif pool == 'max':
            self.pool = global_max_pool
        else:
            raise ValueError('Not defined pooling!')

        # 特征变换和预测头
        self.feat_lin = nn.Linear(self.emb_dim, self.feat_dim)

        if self.task == 'classification':
            self.pred_head = nn.Sequential(
                nn.Linear(self.feat_dim, self.feat_dim // 2),
                nn.ReLU(),
                nn.Dropout(self.drop_ratio),
                nn.Linear(self.feat_dim // 2, 2)
            )
        elif self.task == 'regression':
            self.pred_head = nn.Sequential(
                nn.Linear(self.feat_dim, self.feat_dim // 2),
                nn.ReLU(),
                nn.Dropout(self.drop_ratio),
                nn.Linear(self.feat_dim // 2, 1)
            )

    def _project_edge_attr(self, edge_attr):
        """根据边特征维度选择投影层"""
        bond_dim = edge_attr.size(1)

        if bond_dim == EDGE_FDIM_FULL_WITH_FEAT:
            return self.edge_proj_full_with_feat(edge_attr)
        elif bond_dim == EDGE_FDIM_FULL_WITH_RELA:
            return self.edge_proj_full_with_rela(edge_attr)
        elif bond_dim == ATOM_FDIM_ORIGINAL + BOND_FDIM:
            return self.edge_proj_full(edge_attr)
        elif bond_dim == ATOM_FDIM_SIMPLIFIED + BOND_FDIM_SIMPLIFIED:
            return self.edge_proj_simplified(edge_attr)
        elif bond_dim == ATOM_FDIM_SIMPLIFIED_WITH_FEAT + BOND_FDIM_SIMPLIFIED:
            return self.edge_proj_with_feat(edge_attr)
        elif bond_dim == ATOM_FDIM_SIMPLIFIED_WITH_RELA + BOND_FDIM_SIMPLIFIED:
            return self.edge_proj_with_rela(edge_attr)
        else:
            # 默认使用 full graph 投影
            print(f"Warning: Unknown edge_dim {bond_dim}, using full graph projection")
            return self.edge_proj_full(edge_attr)

    def _project_x(self, x):
        """根据原子特征维度选择嵌入层"""
        atom_dim = x.size(1)

        if atom_dim == ATOM_FDIM_FULL_WITH_FEAT:
            return self.x_embedding_full_with_feat(x)
        elif atom_dim == ATOM_FDIM_FULL_WITH_RELA:
            return self.x_embedding_full_with_rela(x)
        elif atom_dim == ATOM_FDIM_FULL:
            return self.x_embedding_full(x)
        elif atom_dim == ATOM_FDIM_SIMPLIFIED_WITH_FEAT:
            return self.x_embedding_with_feat(x)
        elif atom_dim == ATOM_FDIM_SIMPLIFIED_WITH_RELA:
            return self.x_embedding_with_rela(x)
        elif atom_dim == ATOM_FDIM_SIMPLIFIED:
            return self.x_embedding_simplified(x)
        else:
            print(f"Warning: Unknown atom_dim {atom_dim}, using full embedding")
            return self.x_embedding_full(x)

    def forward(self, data):
        x = data.x
        edge_index = data.edge_index
        edge_attr = data.edge_attr

        # 投影边特征和原子特征
        edge_attr_proj = self._project_edge_attr(edge_attr)
        h = self._project_x(x)

        # GNN 层
        for layer in range(self.num_layer):
            h = self.gnns[layer](h, edge_index, edge_attr_proj)
            h = self.batch_norms[layer](h)
            if layer == self.num_layer - 1:
                h = F.dropout(h, self.drop_ratio, training=self.training)
            else:
                h = F.dropout(F.relu(h), self.drop_ratio, training=self.training)

        # 池化和预测
        h = self.pool(h, data.batch)
        h = self.feat_lin(h)
        pred = self.pred_head(h)

        return h, pred

    def load_my_state_dict(self, state_dict):
        """
        加载预训练权重，支持维度适配
        用于从 KeCD 预训练模型加载权重到 Full Graph 模型
        """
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
        print(f"[Adapter] Note: New projection layers (edge_proj_full_*, x_embedding_*) will be trained from scratch.")


if __name__ == "__main__":
    # 测试模型
    model = DIGNN_FullKI(task='classification')
    print(model)
    print("\nModel parameters:")
    for name, param in model.named_parameters():
        print(f"  {name}: {param.size()}")
