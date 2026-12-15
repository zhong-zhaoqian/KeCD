#
# import torch.nn.functional as F
# import torch.nn as nn
# import torch
# import logging
# logger = logging.getLogger()
#
# # # KANO 原文
# # class ContrastiveLoss(nn.Module):
# #     def __init__(self, loss_computer: str, temperature: float, args) -> None:
# #         super().__init__()
# #         self.device = args.device
#
# #         if loss_computer == 'nce_softmax':
# #             self.loss_computer = NCESoftmaxLoss(self.device)
# #         else:
# #             raise NotImplementedError(f"Loss Computer {loss_computer} not Support!")
# #         self.temperature = temperature
#
# #     def forward(self, z_i, z_j):
# #         # SimCSE
# #         batch_size = z_i.size(0)
#
# #         emb = F.normalize(torch.cat([z_i, z_j]))
#
# #         similarity = torch.matmul(emb, emb.t()) - torch.eye(batch_size*2).to(self.device) * 1e12
# #         similarity = similarity * 20
#
# #         loss = self.loss_computer(similarity)
#
# #         return loss
#
#
#
# # 等效
# class ContrastiveLoss(nn.Module):
#     def __init__(self, loss_computer: str, temperature: float, args) -> None:
#         super().__init__()
#         self.device = args.device
#
#         if loss_computer == 'nce_softmax':
#             # self.loss_computer = NCESoftmaxLoss(self.device)
#             self.loss_computer = nn.CrossEntropyLoss()
#         else:
#             raise NotImplementedError(f"Loss Computer {loss_computer} not Support!")
#         self.temperature = temperature
#
#     def forward(self, z_i, z_j):
#         # SimCSE
#         batch_size = z_i.size(0)
#
#         emb = F.normalize(torch.cat([z_i, z_j]))
#
#         similarity = torch.matmul(emb, emb.t()) - torch.eye(batch_size*2).to(self.device) * 1e12
#         similarity = similarity * 20
#
#         batch_size = similarity.size(0) // 2
#         label = torch.tensor([(batch_size + i) % (batch_size*2) for i in range(batch_size*2)]).to(self.device).long()
#
#         loss = self.loss_computer(similarity, label)
#
#         return loss
#
#
#
#
#
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
#
# from math import log
# class SupervisedContrastiveLoss(nn.Module):
#     def __init__(self, temperature=0.5):
#         """
#         Implementation of the loss described in the paper Supervised Contrastive Learning :
#         https://arxiv.org/abs/2004.11362
#         :param temperature: int
#         """
#         super(SupervisedContrastiveLoss, self).__init__()
#         self.temperature = temperature
#
#     # T = 0.5  #温度参数T
#     # label = torch.tensor([1,0,1,0,1])
#     # n = label.shape[0]  # batch
#
#     # #假设我们的输入是5 * 3  5是batch，3是句向量
#     # representations = torch.tensor([[1, 2, 3],[1.2, 2.2, 3.3],
#     #                                 [1.3, 2.3, 4.3],[1.5, 2.6, 3.9],
#     #                                 [5.1, 2.1, 3.4]])
#
#     def forward(self, representations, label):
#
#
#         n = label.shape[0]
#         #这步得到它的相似度矩阵
#         similarity_matrix = F.cosine_similarity(representations.unsqueeze(1), representations.unsqueeze(0), dim=2)
#         #这步得到它的label矩阵，相同label的位置为1
#
#         # print(similarity_matrix.device)
#         # print(label.device)
#         mask = torch.ones_like(similarity_matrix) * (label.expand(n, n).eq(label.expand(n, n).t()))
#
#         #这步得到它的不同类的矩阵，不同类的位置为1
#         mask_no_sim = torch.ones_like(mask) - mask
#
#         #这步产生一个对角线全为0的，其他位置为1的矩阵
#         mask_dui_jiao_0 = (torch.ones(n ,n) - torch.eye(n, n)).cuda()
#
#         #这步给相似度矩阵求exp,并且除以温度参数T
#         similarity_matrix = torch.exp(similarity_matrix/self.temperature)
#
#         #这步将相似度矩阵的对角线上的值全置0，因为对比损失不需要自己与自己的相似度
#         similarity_matrix = similarity_matrix*mask_dui_jiao_0
#
#
#         #这步产生了相同类别的相似度矩阵，标签相同的位置保存它们的相似度，其他位置都是0，对角线上也为0
#         sim = mask*similarity_matrix
#
#
#         #用原先的对角线为0的相似度矩阵减去相同类别的相似度矩阵就是不同类别的相似度矩阵
#         no_sim = similarity_matrix - sim
#
#
#         #把不同类别的相似度矩阵按行求和，得到的是对比损失的分母(还差一个与分子相同的那个相似度，后面会加上)
#         no_sim_sum = torch.sum(no_sim , dim=1)
#
#         '''
#         将上面的矩阵扩展一下，再转置，加到sim（也就是相同标签的矩阵上），然后再把sim矩阵与sim_num矩阵做除法。
#         至于为什么这么做，就是因为对比损失的分母存在一个同类别的相似度，就是分子的数据。做了除法之后，就能得到
#         每个标签相同的相似度与它不同标签的相似度的值，它们在一个矩阵（loss矩阵）中。
#         '''
#         no_sim_sum_expend = no_sim_sum.repeat(n, 1).T
#         sim_sum  = sim + no_sim_sum_expend
#         loss = torch.div(sim , sim_sum)
#
#
#         '''
#         由于loss矩阵中，存在0数值，那么在求-log的时候会出错。这时候，我们就将loss矩阵里面为0的地方
#         全部加上1，然后再去求loss矩阵的值，那么-log1 = 0 ，就是我们想要的。
#         '''
#         loss = mask_no_sim + loss + torch.eye(n, n).cuda()
#
#
#         #接下来就是算一个批次中的loss了
#         loss = -torch.log(loss)  #求-log
#         loss = torch.sum(torch.sum(loss, dim=1) )/(2*n)  #将所有数据都加起来除以2n
#
#         print(loss)  #0.9821
#
#         return loss
#
#
# class SupervisedContrastiveLoss(nn.Module):
#     def __init__(self, temperature=0.1):
#         super(SupervisedContrastiveLoss, self).__init__()
#         self.temperature = temperature
#
#     def forward(self, features, labels):
#         """
#         features: [Batch_Size, Feat_Dim]
#         labels: [Batch_Size]
#         """
#         device = features.device
#         batch_size = features.shape[0]
#
#         # 1. 标签掩码 (Mask): 标识哪些样本属于同一类
#         labels = labels.contiguous().view(-1, 1)
#         if labels.shape[0] != batch_size:
#             raise ValueError('Num of labels does not match num of features')
#         # mask[i, j] = 1 if labels[i] == labels[j]
#         mask = torch.eq(labels, labels.T).float().to(device)
#
#         # 2. 计算相似度 (Logits)
#         # features 需先做 normalized (L2 norm)
#         # logits: [N, N]
#         anchor_dot_contrast = torch.div(
#             torch.matmul(features, features.T),
#             self.temperature
#         )
#
#         # 3. 数值稳定性处理: 减去每行的最大值
#         logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
#         logits = anchor_dot_contrast - logits_max.detach()
#
#         # 4. 构建 mask: 消除自身对比 (对角线)
#         logits_mask = torch.scatter(
#             torch.ones_like(mask),
#             1,
#             torch.arange(batch_size).view(-1, 1).to(device),
#             0
#         )
#         mask = mask * logits_mask  # 仅保留同类且非自身的正样本
#
#         # 5. 计算 Log_Prob
#         # denominator: sum(exp(logits)) over all negatives AND positives (except self)
#         exp_logits = torch.exp(logits) * logits_mask
#         log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))
#
#         # 6. 计算 Mean Log-Likelihood over positive pairs
#         # (mask * log_prob).sum(1) = Sum of log_probs for positive pairs
#         # mask.sum(1) = Number of positive pairs for each anchor
#
#         # 防止除以 0 (若某样本无同类)
#         mask_pos_pairs = mask.sum(1)
#         mask_pos_pairs = torch.where(mask_pos_pairs < 1e-6, torch.ones_like(mask_pos_pairs), mask_pos_pairs)
#
#         mean_log_prob_pos = (mask * log_prob).sum(1) / mask_pos_pairs
#
#         # Loss
#         loss = - (self.temperature / 0.1) * mean_log_prob_pos  # 可选: 缩放因子
#         loss = loss.mean()
#
#         return loss
#
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
#
#
# class SupervisedContrastiveLoss(nn.Module):
#     def __init__(self, temperature=0.1):
#         """
#         Implementation of the loss described in the paper Supervised Contrastive Learning.
#         :param temperature: float, 温度系数
#         """
#         super(SupervisedContrastiveLoss, self).__init__()
#         self.temperature = temperature
#
#     def forward(self, features, labels):
#         """
#         输入:
#             features: [batch_size, feature_dim], 务必经过 normalized (L2 norm)
#             labels: [batch_size]
#         """
#         device = features.device
#         batch_size = features.shape[0]
#
#         # ------------------------------------------------------------------
#         # 1. 标签处理
#         # ------------------------------------------------------------------
#         # 确保 labels 是 1D，如果输入是 [N, 1] 此时转为 [N] 方便后续处理
#         # 但为了 mask 计算，我们需要将其 reshape 为 [N, 1]
#         labels = labels.contiguous().view(-1, 1)
#
#         # mask: [batch, batch], 同类为1, 不同类为0
#         mask = torch.eq(labels, labels.T).float().to(device)
#
#         # ------------------------------------------------------------------
#         # 2. 构建 Logits Mask (排除自身)
#         # ------------------------------------------------------------------
#         # logits_mask: 对角线为0 (自身), 其他为1
#         logits_mask = torch.scatter(
#             torch.ones_like(mask),
#             1,
#             torch.arange(batch_size).view(-1, 1).to(device),
#             0
#         )
#
#         # mask: 最终只保留“同类”且“非自身”的位置为1
#         mask = mask * logits_mask
#
#         # ------------------------------------------------------------------
#         # 3. 计算相似度 (Logits)
#         # ------------------------------------------------------------------
#         # features 必须已经 normalize 过，这样 matmul 才是 cosine similarity
#         anchor_dot_contrast = torch.div(
#             torch.matmul(features, features.T),
#             self.temperature
#         )
#
#         # ------------------------------------------------------------------
#         # 4. 数值稳定性处理 (Log-Sum-Exp Trick)
#         # ------------------------------------------------------------------
#         # 减去每行的最大值，防止 exp 溢出
#         logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
#         logits = anchor_dot_contrast - logits_max.detach()
#
#         # ------------------------------------------------------------------
#         # 5. 计算 Loss
#         # ------------------------------------------------------------------
#         # 分母: sum(exp(logits)) 包含所有正负样本，但不包含自身(logits_mask作用)
#         exp_logits = torch.exp(logits) * logits_mask
#         log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-6)  # 加 epsilon 防止 log(0)
#
#         # 计算每个 anchor 有多少个正样本对 (防止除以0)
#         mask_pos_pairs = mask.sum(1)
#         mask_pos_pairs = torch.where(mask_pos_pairs < 1e-6, torch.ones_like(mask_pos_pairs), mask_pos_pairs)
#
#         # 只取正样本对的 log_prob 求平均
#         mean_log_prob_pos = (mask * log_prob).sum(1) / mask_pos_pairs
#
#         # loss
#         loss = - mean_log_prob_pos
#         loss = loss.mean()
#
#         return loss
import torch
import torch.nn as nn
import torch.nn.functional as F


class SupervisedContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.1):
        """
        Implementation of Eq. (5) from KEGGCL paper.
        """
        super(SupervisedContrastiveLoss, self).__init__()
        self.temperature = temperature

    def forward(self, features, labels):
        """
        Args:
            features: [Batch_Size, Feat_Dim] (Combined views)
            labels: [Batch_Size] (Pseudo-labels from QED)
        """
        device = features.device
        batch_size = features.shape[0]

        # 1. 特征归一化 (论文要求 Cosine Similarity)
        features = F.normalize(features, dim=1)

        # 2. 计算 Logits (Cosine Similarity / Temperature)
        # sim_matrix: [N, N]
        sim_matrix = torch.matmul(features, features.T) / self.temperature

        # 3. 数值稳定性处理 (Max subtraction trick)
        # 减去每行的最大值以防止 exp 溢出
        sim_max, _ = torch.max(sim_matrix, dim=1, keepdim=True)
        sim_matrix = sim_matrix - sim_max.detach()

        # 4. 构建掩码 (Masks)
        labels = labels.contiguous().view(-1, 1)
        # mask_eq: 同类 (l_i == l_j)
        mask_eq = torch.eq(labels, labels.T).float().to(device)
        # mask_neq: 不同类 (l_i != l_j), 即公式中的 sum_{b} I(l_i != l_b)
        mask_neq = 1.0 - mask_eq

        # mask_pos: 同类 且 非自身 (i != j) -> 用于分子和外层求和
        logits_mask = torch.scatter(
            torch.ones_like(mask_eq),
            1,
            torch.arange(batch_size).view(-1, 1).to(device),
            0
        )
        mask_pos = mask_eq * logits_mask

        # 5. 计算分母项 (Denominator terms)
        exp_sim = torch.exp(sim_matrix)

        # 负样本项之和: Sum_{b} I(l_i != l_b) * exp(s_ib)
        # sum_neg_exp: [N, 1]
        sum_neg_exp = (exp_sim * mask_neq).sum(dim=1, keepdim=True)

        # 6. 计算 Log Probability
        # 论文公式 (5): log [ exp(s_ij) / ( exp(s_ij) + sum_neg_exp[i] ) ]
        #            = s_ij - log( exp(s_ij) + sum_neg_exp[i] )

        # 注意：这里的 denominator 对于矩阵中每个 (i,j) 都是独特的
        # exp_sim 是 [N, N], sum_neg_exp 是 [N, 1], 广播相加
        denominator = exp_sim + sum_neg_exp
        log_prob = sim_matrix - torch.log(denominator + 1e-6)

        # 7. 计算最终 Loss
        # 只取正样本对 (i!=j, l_i==l_j) 的 log_prob
        # sum_log_prob: [N] (每个 anchor i 的分子求和)
        sum_log_prob = (log_prob * mask_pos).sum(dim=1)

        # 计算每个 anchor 的正样本数量 (M_{l_i} - 1)
        num_positives = mask_pos.sum(dim=1)

        # 防止除以 0 (虽然在多视图对比中通常 num_positives >= 1)
        mask_valid = (num_positives > 0).float()
        num_positives = torch.max(num_positives, torch.ones_like(num_positives))

        # 对每个 anchor 求平均: (1 / (M_{l_i}-1)) * sum(...)
        loss_per_anchor = - (sum_log_prob / num_positives) * mask_valid


        loss = loss_per_anchor.mean()

        return loss