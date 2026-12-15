import math

import torch
from torch import nn
from torch.nn import Parameter
import torch.nn.functional as F
from torch.nn import Linear, LayerNorm, ReLU
import os
import sys
import copy
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
# from torchvision.models import resnet50
import torch.nn.init as init
import torch_sparse
from torch_sparse import SparseTensor, matmul, fill_diag, sum as sparsesum, mul
from torch_scatter import scatter
from torch_scatter import scatter_add

from torch_geometric.nn import MessagePassing, GCNConv
from torch_geometric.utils import add_self_loops, degree, softmax
from torch_geometric.nn import global_add_pool, global_mean_pool, global_max_pool
from torch_geometric.utils.num_nodes import maybe_num_nodes
from rdkit import Chem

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
ATOM_FDIM = 118+32+123  # 273维 (完整图原子特征)

# 简化图 + 属性知识的维度
ATOM_FDIM_SIMPLIFIED_WITH_FEAT = 237  # 原子特征
EDGE_FDIM_SIMPLIFIED_WITH_FEAT = 242  # 原子特征 + 键特征

# 简化图 + 关系知识的维度
ATOM_FDIM_SIMPLIFIED_WITH_RELA = 232  # 原子特征
EDGE_FDIM_SIMPLIFIED_WITH_RELA = 237  # 原子特征 + 键特征

# 键特征维度
BOND_FDIM_SIMPLIFIED = 5

def gcn_norm(edge_index, num_nodes=None):
    # 定义gcn准则函数
    '''edge_index = tensor([[1, 9],
                            [9, 1]])'''
    num_nodes = maybe_num_nodes(edge_index, num_nodes)
    # 根据边关系存储, 返回可能的节点个数

    edge_weight = torch.ones((edge_index.size(1),), device=edge_index.device)
    # edge_weight为一个长度为edge_index.size(1)=2 元素全为1的张量
    # tensor([1.,1.])

    row, col = edge_index[0], edge_index[1]
    # row=([1,9])
    # col=([9,1])

    deg = scatter_add(edge_weight, col, dim=0, dim_size=num_nodes)
    # self.scatter_(dim, index, src, reduce)
    '''dim即维度，是对于self而言的，即在self的哪一dim进行操作 dim=0为行 dim=1为列
       index是索引，即要在self的哪一index进行操作
       index的维度可以小于等于src，如果二者维度相同，则相当于将src的每一个数字都加到self的对应index上
       如果index维度小，例如src: shape[5,3], index: shape[3,2]则代表只有src[:3,:2]的数字参与了操作
       src是待操作的源数字
       reduce代表操作的方式，none代表直接赋值，add则是+=，multiply是*=
       因此scatter的意思就是 将src中前index部分的数字以一定的方式scatter(散布)到self中

       dim=0时 src分布的行索引由index确定 列索引由自身分散元素所在列确定
       dim=1时 src分布的行索引由自身分散元素所在行确定 列索引由index确定'''

    deg_inv_sqrt = deg.pow_(-0.5)
    deg_inv_sqrt.masked_fill_(deg_inv_sqrt == float('inf'), 0)
    return edge_index, deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]
    '''这个返回值应该可以理解为对于边权重的行列方向的变化'''



class GCNConv(MessagePassing):
    def __init__(self, emb_dim, bond_fdim=None, aggr="add"):
        super(GCNConv, self).__init__(aggr=aggr)
        self.emb_dim = emb_dim
        self.aggr = aggr

        self.weight = Parameter(torch.Tensor(emb_dim, emb_dim))
        self.bias = Parameter(torch.Tensor(emb_dim))

        # 如果传入 bond_fdim，则使用内部的 edge_lin 进行投影
        # 如果 bond_fdim=None 或与 emb_dim 相同，则假设边特征已经投影好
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
        # edge_index: [2, E], edge_attr: [E, emb_dim] (已经投影好的边特征)
        # 1) 添加自循环到 edge_index
        edge_index, _ = add_self_loops(edge_index, num_nodes=x.size(0))

        # 2) 为自循环构造 edge_attr（emb_dim 维度）
        num_nodes = x.size(0)
        emb_dim = edge_attr.size(1)
        self_loop_attr = torch.zeros((num_nodes, emb_dim), dtype=edge_attr.dtype, device=edge_attr.device)
        self_loop_attr[:, 0] = 4.0  # 自环标记

        # 3) 把原始 edge_attr 与自循环的 edge_attr 拼接
        edge_attr = torch.cat([edge_attr, self_loop_attr], dim=0)  # [E + num_nodes, emb_dim]

        # 4) 如果需要投影，则投影边特征
        if self.use_edge_proj:
            edge_embeddings = self.edge_lin(edge_attr)
        else:
            edge_embeddings = edge_attr

        # 5) GCN 归一化
        edge_index_norm = edge_index
        edge_index_norm, norm = gcn_norm(edge_index_norm, num_nodes=x.size(0))

        # 6) 节点特征变换
        x = x @ self.weight  # [N, emb_dim]

        # 7) propagate
        out = self.propagate(edge_index_norm, x=x, edge_attr=edge_embeddings, size=None)
        if self.bias is not None:
            out = out + self.bias
        return out

    # def message(self, x_j, edge_attr, norm):
    #
    #     # x_j: [E, emb_dim]
    #     # edge_attr: [E, emb_dim]
    #     # norm: [E]
    #     # 对 message 作归一化
    #     # 如果 edge_attr 无效（None），只返回 norm * x_j
    #     if edge_attr is None:
    #         return (norm.view(-1, 1) * x_j)
    #     # shape match: edge_attr already projected to emb_dim
    #     return (norm.view(-1, 1) * (x_j + edge_attr))
    def message(self, x_j, edge_attr):
        # return x_j if edge_attr is None else edge_attr.view(-1, 1) * x_j
        return x_j if edge_attr is None else edge_attr + x_j

    def message_and_aggregate(self, adj_t, x):
        return torch_sparse.matmul(adj_t, x, reduce=self.aggr)




class DIGNN(nn.Module):
    def __init__(self, num_layer, emb_dim, feat_dim, drop_ratio, pool='mean'):
        # def __init__(self,args):
        super(DIGNN, self).__init__()
        '''self.num_layer = num_layer
        self.emb_dim = emb_dim
        self.feat_dim = feat_dim
        self.drop_ratio = drop_ratio'''
        self.num_layer = num_layer
        self.emb_dim = emb_dim
        self.feat_dim = feat_dim
        self.drop_ratio = drop_ratio
        pool = 'mean'

        if self.num_layer < 2:
            raise ValueError("Number of GNN layers must be greater than 1.")

        # === 1. 原子特征投影层 (将不同维度的原子特征投影到统一的 emb_dim) ===
        # 完整图: 273维
        self.x_proj_full = nn.Linear(ATOM_FDIM, emb_dim)

        # 简化图 + 属性知识: 237维
        self.x_proj_with_feat = nn.Linear(ATOM_FDIM_SIMPLIFIED_WITH_FEAT, emb_dim)

        # 简化图 + 关系知识: 232维
        self.x_proj_with_rela = nn.Linear(ATOM_FDIM_SIMPLIFIED_WITH_RELA, emb_dim)

        # === 2. 边特征投影层 (将不同维度的边特征投影到统一的 emb_dim) ===
        # 完整图: 287维
        self.edge_proj_full = nn.Linear(ATOM_FDIM + 14, emb_dim)

        # 简化图 + 属性知识: 242维
        self.edge_proj_with_feat = nn.Linear(EDGE_FDIM_SIMPLIFIED_WITH_FEAT, emb_dim)

        # 简化图 + 关系知识: 237维
        self.edge_proj_with_rela = nn.Linear(EDGE_FDIM_SIMPLIFIED_WITH_RELA, emb_dim)

        nn.init.xavier_uniform_(self.x_proj_full.weight.data)

        # List of MLPs
        self.gnns = nn.ModuleList()
        for layer in range(self.num_layer):
            # 边特征维度统一为 emb_dim (经过投影后)
            self.gnns.append(GCNConv(emb_dim, bond_fdim=emb_dim, aggr="add"))

        # List of batchnorms
        self.batch_norms = nn.ModuleList()
        for layer in range(self.num_layer):
            # self.batch_norms.append(nn.BatchNorm1d(emb_dim))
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
            # nn.Softplus(),
            nn.Linear(self.feat_dim, self.feat_dim // 2)
        )

    def _project_x(self, x):
        """根据原子特征的维度动态选择对应的投影层"""
        atom_dim = x.size(1)
        if atom_dim == ATOM_FDIM:  # 273维 (完整图)
            return self.x_proj_full(x)
        elif atom_dim == ATOM_FDIM_SIMPLIFIED_WITH_FEAT:  # 237维
            return self.x_proj_with_feat(x)
        elif atom_dim == ATOM_FDIM_SIMPLIFIED_WITH_RELA:  # 232维
            return self.x_proj_with_rela(x)
        else:
            # 默认使用完整图投影层
            return self.x_proj_full(x)

    def _project_edge_attr(self, edge_attr):
        """根据边特征的维度动态选择对应的投影层"""
        bond_dim = edge_attr.size(1)
        if bond_dim == ATOM_FDIM + 14:  # 287维 (完整图)
            return self.edge_proj_full(edge_attr)
        elif bond_dim == EDGE_FDIM_SIMPLIFIED_WITH_FEAT:  # 242维
            return self.edge_proj_with_feat(edge_attr)
        elif bond_dim == EDGE_FDIM_SIMPLIFIED_WITH_RELA:  # 237维
            return self.edge_proj_with_rela(edge_attr)
        else:
            # 默认使用完整图投影层
            return self.edge_proj_full(edge_attr)

    def forward(self, data):
        x = data.x
        edge_index = data.edge_index
        edge_attr = data.edge_attr
        batch = data.batch
        # print("x.size(0):", x.size(0))
        # print("batch.size(0):", batch.size(0))

        # 原子特征和边特征投影到统一维度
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
        # # 在池化之后添加 Dropout
        # h = F.dropout(h, self.drop_ratio, training=self.training)
        h = self.feat_lin(h)
        out = self.out_lin(h)

        return h, out


class EMA():

    def __init__(self, beta):
        super().__init__()
        self.beta = beta

    def update_average(self, old, new):
        if old is None:
            return new
        return old * self.beta + (1 - self.beta) * new


def set_requires_grad(model, val):
    for p in model.parameters():
        p.requires_grad = val


def update_moving_average(ema_updater, ma_model, current_model):
    for current_params, ma_params in zip(current_model.parameters(), ma_model.parameters()):
        old_weight, up_weight = ma_params.data, current_params.data
        ma_params.data = ema_updater.update_average(old_weight, up_weight)


class MERIT(nn.Module):
    def __init__(self, config, moving_average_decay, online_encoder=None):
        super().__init__()
        self.config = config

        self.online_encoder = online_encoder if online_encoder is not None else DIGNN(**config)
        self.target_encoder = copy.deepcopy(self.online_encoder)
        set_requires_grad(self.target_encoder, False)
        self.target_ema_updater = EMA(moving_average_decay)

    def update_ma(self):
        assert self.target_encoder is not None, 'target encoder has not been created yet'
        update_moving_average(self.target_ema_updater, self.target_encoder, self.online_encoder)

    def forward(self):
        # model1 = self.online_encoder(args)
        model2 = self.target_encoder
        return model2


if __name__ == "__main__":
    model = DIGNN()
    print(model)
