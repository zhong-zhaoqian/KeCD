"""
实验2：DIGNN模型 - 支持所有图类型

支持:
- 简化图 + 属性知识 (237维)
- 简化图 + 关系知识 (232维)
- 简化图基础 (114维)
- 完整图 + 属性知识 (396维)
- 完整图 + 关系知识 (391维)
"""

import math
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_sparse
from torch_sparse import SparseTensor
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops
from torch_geometric.nn import global_add_pool, global_mean_pool, global_max_pool
from torch_geometric.utils.num_nodes import maybe_num_nodes
from torch_scatter import scatter_add

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataset.datasets import (
    # 简化图维度
    ATOM_FDIM_SIMPLIFIED_WITH_FEAT, EDGE_FDIM_SIMPLIFIED_WITH_FEAT,
    ATOM_FDIM_SIMPLIFIED_WITH_RELA, EDGE_FDIM_SIMPLIFIED_WITH_RELA,
    ATOM_FDIM_SIMPLIFIED,
    # 完整图维度
    ATOM_FDIM_FULL_WITH_FEAT, EDGE_FDIM_FULL_WITH_FEAT,
    ATOM_FDIM_FULL_WITH_RELA, EDGE_FDIM_FULL_WITH_RELA,
    ATOM_FDIM_FULL, BOND_FDIM,
)

# 计算边特征维度
EDGE_FDIM_SIMPLIFIED_BASE = ATOM_FDIM_SIMPLIFIED + 5  # 119
EDGE_FDIM_FULL_BASE = ATOM_FDIM_FULL + BOND_FDIM  # 287


def gcn_norm(edge_index, num_nodes=None):
    """GCN 归一化"""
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

        self.weight = nn.Parameter(torch.Tensor(emb_dim, emb_dim))
        self.bias = nn.Parameter(torch.Tensor(emb_dim))

        self.use_edge_proj = (bond_fdim is not None and bond_fdim != emb_dim)
        if self.use_edge_proj:
            self.edge_lin = nn.Linear(bond_fdim, emb_dim)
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

        if self.use_edge_proj:
            edge_embeddings = self.edge_lin(edge_attr)
        else:
            edge_embeddings = edge_attr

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


class DIGNN_Exp2(nn.Module):
    """
    实验2 DIGNN 模型 - 支持所有图类型

    简化图:
    - Simplified+Feat: 237维原子特征, 242维边特征
    - Simplified+Rela: 232维原子特征, 237维边特征
    - Simplified base: 114维原子特征, 119维边特征

    完整图:
    - Full+Feat: 396维原子特征, 410维边特征
    - Full+Rela: 391维原子特征, 405维边特征
    - Full base: 273维原子特征, 287维边特征
    """

    def __init__(self, num_layer, emb_dim, feat_dim, drop_ratio, pool='mean'):
        super(DIGNN_Exp2, self).__init__()
        self.num_layer = num_layer
        self.emb_dim = emb_dim
        self.feat_dim = feat_dim
        self.drop_ratio = drop_ratio

        if self.num_layer < 2:
            raise ValueError("Number of GNN layers must be greater than 1.")

        # === 简化图投影层 ===
        self.x_proj_sim_feat = nn.Linear(ATOM_FDIM_SIMPLIFIED_WITH_FEAT, emb_dim)  # 237
        self.x_proj_sim_rela = nn.Linear(ATOM_FDIM_SIMPLIFIED_WITH_RELA, emb_dim)  # 232
        self.x_proj_sim_base = nn.Linear(ATOM_FDIM_SIMPLIFIED, emb_dim)  # 114

        self.edge_proj_sim_feat = nn.Linear(EDGE_FDIM_SIMPLIFIED_WITH_FEAT, emb_dim)  # 242
        self.edge_proj_sim_rela = nn.Linear(EDGE_FDIM_SIMPLIFIED_WITH_RELA, emb_dim)  # 237
        self.edge_proj_sim_base = nn.Linear(EDGE_FDIM_SIMPLIFIED_BASE, emb_dim)  # 119

        # === 完整图投影层 ===
        self.x_proj_full_feat = nn.Linear(ATOM_FDIM_FULL_WITH_FEAT, emb_dim)  # 396
        self.x_proj_full_rela = nn.Linear(ATOM_FDIM_FULL_WITH_RELA, emb_dim)  # 391
        self.x_proj_full_base = nn.Linear(ATOM_FDIM_FULL, emb_dim)  # 273

        self.edge_proj_full_feat = nn.Linear(EDGE_FDIM_FULL_WITH_FEAT, emb_dim)  # 410
        self.edge_proj_full_rela = nn.Linear(EDGE_FDIM_FULL_WITH_RELA, emb_dim)  # 405
        self.edge_proj_full_base = nn.Linear(EDGE_FDIM_FULL_BASE, emb_dim)  # 287

        nn.init.xavier_uniform_(self.x_proj_sim_feat.weight.data)

        # GNN 层
        self.gnns = nn.ModuleList()
        for layer in range(self.num_layer):
            self.gnns.append(GCNConv(emb_dim, bond_fdim=emb_dim, aggr="add"))

        self.batch_norms = nn.ModuleList()
        for layer in range(self.num_layer):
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
        self.out_lin = nn.Sequential(
            nn.Linear(self.feat_dim, self.feat_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.feat_dim, self.feat_dim // 2)
        )

    def _project_x(self, x):
        """根据原子特征维度选择投影层"""
        atom_dim = x.size(1)
        if atom_dim == ATOM_FDIM_SIMPLIFIED_WITH_FEAT:
            return self.x_proj_sim_feat(x)
        elif atom_dim == ATOM_FDIM_SIMPLIFIED_WITH_RELA:
            return self.x_proj_sim_rela(x)
        elif atom_dim == ATOM_FDIM_SIMPLIFIED:
            return self.x_proj_sim_base(x)
        elif atom_dim == ATOM_FDIM_FULL_WITH_FEAT:
            return self.x_proj_full_feat(x)
        elif atom_dim == ATOM_FDIM_FULL_WITH_RELA:
            return self.x_proj_full_rela(x)
        elif atom_dim == ATOM_FDIM_FULL:
            return self.x_proj_full_base(x)
        else:
            # 默认使用简化+feat
            return self.x_proj_sim_feat(x)

    def _project_edge_attr(self, edge_attr):
        """根据边特征维度选择投影层"""
        bond_dim = edge_attr.size(1)
        if bond_dim == EDGE_FDIM_SIMPLIFIED_WITH_FEAT:
            return self.edge_proj_sim_feat(edge_attr)
        elif bond_dim == EDGE_FDIM_SIMPLIFIED_WITH_RELA:
            return self.edge_proj_sim_rela(edge_attr)
        elif bond_dim == EDGE_FDIM_SIMPLIFIED_BASE:
            return self.edge_proj_sim_base(edge_attr)
        elif bond_dim == EDGE_FDIM_FULL_WITH_FEAT:
            return self.edge_proj_full_feat(edge_attr)
        elif bond_dim == EDGE_FDIM_FULL_WITH_RELA:
            return self.edge_proj_full_rela(edge_attr)
        elif bond_dim == EDGE_FDIM_FULL_BASE:
            return self.edge_proj_full_base(edge_attr)
        else:
            return self.edge_proj_sim_feat(edge_attr)

    def forward(self, data):
        x = data.x
        edge_index = data.edge_index
        edge_attr = data.edge_attr
        batch = data.batch

        x = self._project_x(x)
        edge_attr = self._project_edge_attr(edge_attr)

        h = x

        for layer in range(self.num_layer):
            h = self.gnns[layer](h, edge_index, edge_attr)
            h = self.batch_norms[layer](h)
            if layer == self.num_layer - 1:
                h = F.dropout(h, self.drop_ratio, training=self.training)
            else:
                h = F.dropout(F.relu(h), self.drop_ratio, training=self.training)

        h = self.pool(h, batch)
        h = self.feat_lin(h)
        out = self.out_lin(h)

        return h, out


class EMA():
    """指数移动平均"""
    def __init__(self, beta):
        super().__init__()
        self.beta = beta

    def update_average(self, old, new):
        if old is None:
            return new
        return old * self.beta + (1 - self.beta) * new


def set_requires_grad(model, val):
    """设置模型参数是否需要梯度"""
    for p in model.parameters():
        p.requires_grad = val


def update_moving_average(ema_updater, ma_model, current_model):
    """更新移动平均"""
    for current_params, ma_params in zip(current_model.parameters(), ma_model.parameters()):
        old_weight, up_weight = ma_params.data, current_params.data
        ma_params.data = ema_updater.update_average(old_weight, up_weight)


class MERIT_Exp2(nn.Module):
    """
    Momentum Contrastive Encoder for Exp2
    """
    def __init__(self, config, moving_average_decay):
        super(MERIT_Exp2, self).__init__()
        self.config = config

        self.online_encoder = DIGNN_Exp2(
            num_layer=self.config["num_layer"],
            emb_dim=self.config["emb_dim"],
            feat_dim=self.config["feat_dim"],
            drop_ratio=self.config["drop_ratio"],
            pool=self.config["pool"]
        )
        self.target_encoder = copy.deepcopy(self.online_encoder)
        set_requires_grad(self.target_encoder, False)
        self.target_ema_updater = EMA(moving_average_decay)

    def update_ma(self):
        """更新移动平均"""
        assert self.target_encoder is not None, 'target encoder has not been created yet'
        update_moving_average(self.target_ema_updater, self.target_encoder, self.online_encoder)

    def forward(self):
        """返回目标编码器"""
        return self.target_encoder


if __name__ == "__main__":
    model = DIGNN_Exp2(
        num_layer=5,
        emb_dim=300,
        feat_dim=512,
        drop_ratio=0.4
    )
    print(model)
    print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters())}")
