import os
import sys
import argparse

import torch
import yaml
import numpy as np

import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from torch.optim.lr_scheduler import CosineAnnealingLR

from utils.avge import AverageMeter
from utils.nt_xent import NTXentLoss
from utils.loss import SupervisedContrastiveLoss
from dataset.datasetchange import DualGraphDatasetWrapper
from utils.reproducibility import save_run_metadata, seed_run

import matplotlib.pyplot as plt
apex_support = False
try:
    sys.path.append('./apex')
    from apex import amp

    apex_support = True
except:
    print("Please install apex for mixed precision training from: https://github.com/NVIDIA/apex")
    apex_support = False


class DIG_Mol(object):
    def __init__(self, dataset, config):
        self.config = config
        self.device = self._get_device()

        dir_name = config['logtime']

        log_dir = os.path.join('ckpt', dir_name)
        os.makedirs(log_dir, exist_ok=False)

        self.writer = SummaryWriter(log_dir=log_dir)

        self.dataset = dataset
        self.nt_xent_criterion = NTXentLoss(self.device, config['batch_size'], **config['loss'])
        self.SupervisedContrastiveLoss = SupervisedContrastiveLoss(config['loss']['temperature'])


    def _get_device(self):
        if torch.cuda.is_available() and self.config['gpu'] != 'cpu':
            device = self.config['gpu']

            torch.cuda.set_device(device)
        else:
            device = 'cpu'
        print("Running on:", device)

        return device

    def _step(self, model, xis, xjs, n_iter):
        # get the representations and the projections
        ris, zis = model(xis)  # [N,C]

        # get the representations and the projections
        rjs, zjs = model(xjs)  # [N,C]

        # normalize projection feature vectors
        # 特征向量标准化
        zis = F.normalize(zis, dim=1)
        zjs = F.normalize(zjs, dim=1)

        loss = self.nt_xent_criterion(zis, zjs)
        return loss

    def _step_n2(self, model, xis, xjs, n_iter):
        # get the representations and the projections
        with torch.no_grad():
            ris, zis = model(xis)  # [N,C]

        # get the representations and the projections
        with torch.no_grad():
            rjs, zjs = model(xjs)  # [N,C]

        # normalize projection feature vectors
        # 特征向量标准化
        zis = F.normalize(zis, dim=1)
        zjs = F.normalize(zjs, dim=1)

        loss = self.nt_xent_criterion(zis, zjs)
        # self.nt_xent_criterion不作为函数 为何可以进行计算
        return loss

    def _step_1(self, model_1, model_2, xis, n_iter):
        # get the representations and the projections
        ris, zis = model_1(xis)  # [N,C]

        # get the representations and the projections
        with torch.no_grad():
            rjs, zjs = model_2(xis)  # [N,C]

        # normalize projection feature vectors
        # 特征向量标准化
        zis = F.normalize(zis, dim=1)
        zjs = F.normalize(zjs, dim=1)

        loss = self.nt_xent_criterion(zis, zjs)
        return loss

    def _step_2(self, model_1, model_2, xjs, n_iter):
        # get the representations and the projections
        ris, zis = model_1(xjs)  # [N,C]

        # get the representations and the projections
        with torch.no_grad():
            rjs, zjs = model_2(xjs)  # [N,C]

        # normalize projection feature vectors
        # 特征向量标准化
        zis = F.normalize(zis, dim=1)
        zjs = F.normalize(zjs, dim=1)

        loss = self.nt_xent_criterion(zis, zjs)
        return loss
    def _step_n1n2(self, model_1, model_2, xis, xjs, n_iter):
        # get the representations and the projections
        ris, zis = model_1(xis)  # [N,C]

        # get the representations and the projections
        with torch.no_grad():
            rjs, zjs = model_2(xjs)  # [N,C]

        # normalize projection feature vectors
        # 特征向量标准化
        zis = F.normalize(zis, dim=1)
        # print(f"zis  is: {zis}")
        zjs = F.normalize(zjs, dim=1)

        loss = self.nt_xent_criterion(zis, zjs)
        return loss

    def lq(self, model_1, model_2, xis, xjs, labels):
        # get the representations and the projections
        ris1, zis1 = model_1(xis)  # [N,C]
        rjs1, zjs1 = model_1(xjs)

        # get the representations and the projections
        with torch.no_grad():
            ris2, zis2 = model_2(xis)  # [N,C]
        with torch.no_grad():
            rjs2, zjs2 = model_2(xjs)

        # normalize projection feature vectors
        # 特征向量标准化
        zis1 = F.normalize(zis1, dim=1)
        zjs1 = F.normalize(zjs1, dim=1)
        zis2 = F.normalize(zis2, dim=1)
        zjs2 = F.normalize(zjs2, dim=1)

        # 确保 labels 是 1D 张量 [Batch_Size]
        if labels.dim() > 1:
            labels = labels.view(-1)

        # 拼接特征和标签 (使用两个视图)
        features_sup = torch.cat([zis1, zjs1,zis2,zjs2], dim=0)
        # 必须与 features_sup 的第一维度对齐
        labels_sup = torch.cat([labels, labels, labels, labels], dim=0)



        # 计算监督损失
        loss = self.SupervisedContrastiveLoss(features_sup, labels_sup)


        return loss

    def train(self):
        train_loader, valid_loader = self.dataset.get_data_loaders()

        print(f"Train loader size: {len(train_loader)}")
        print(f"Valid loader size: {len(valid_loader)}")
        train_loss_history = []
        valid_loss_history = []

        if self.config['model_type'] == 'dignn':###
            from models.dignn import DIGNN, MERIT
            model = DIGNN(**self.config["model"]).to(self.device)
            model = self._load_pre_trained_weights(model)#加载预训练权重（如果有）
            decay = self.config.get('ema_decay', 0.8)
            merit1 = MERIT(self.config["model"], decay, online_encoder=model).to(self.device)
            merit2 = MERIT(self.config["model"], decay, online_encoder=model).to(self.device)
            point_model = merit1().to(self.device)
            point_model2 = merit2().to(self.device)

        elif self.config['model_type'] == 'gcn':
            from models.gcn import GCN, MERIT
            model = GCN(**self.config["model"]).to(self.device)
            model = self._load_pre_trained_weights(model)
            merit = MERIT(self.config["model"], 0.8).to(self.device)
            point_model = merit().to(self.device)

        elif self.config['model_type'] == 'gin':
            from models.gin import GINet, MERIT
            model = GINet(**self.config["model"]).to(self.device)
            model = self._load_pre_trained_weights(model)
            merit = MERIT(self.config["model"], 0.8).to(self.device)
            point_model = merit().to(self.device)


        else:
            raise ValueError('Undefined GNN model.')
        print(model)

        optimizer = torch.optim.Adam(
            model.parameters(), self.config['init_lr'],
            weight_decay=float(self.config['weight_decay'])
        )


        scheduler = CosineAnnealingLR(
            optimizer, T_max=self.config['epochs'] - self.config['warm_up'],
            eta_min=0, last_epoch=-1
        )#余弦退火学习率调度


        if apex_support and self.config['fp16_precision']:
            model, optimizer = amp.initialize(
                model, optimizer, opt_level='O2', keep_batchnorm_fp32=True
            )# 混合精度训练 if 启用apex混合精度:初始化amp优化

        model_checkpoints_folder = os.path.join(self.writer.log_dir, 'checkpoints')

        save_run_metadata(model_checkpoints_folder, self.config, self.device, self.dataset.split_info)

        n_iter = 0
        valid_n_iter = 0
        best_valid_loss = np.inf

        for epoch_counter in range(self.config['epochs']):
            #(d1,d2)*(n1,n2)=din1,d1n2,d2n1,d2n2
            #l1--d1n1-d2n1
            #l2--d1n2-d2n2
            #l3--d1n1-d1n2
            #l4--d2n1-d2n2
            #l5--d1n2-d2n1
            #l6--d1n1-d2n2
            #遍历训练轮次
            train_losses = AverageMeter()
            train_1_losses = AverageMeter()
            train_2_losses = AverageMeter()
            train_3_losses = AverageMeter()
            train_4_losses = AverageMeter()
            train_5_losses = AverageMeter()
            train_6_losses = AverageMeter()

            train_11_losses = AverageMeter()
            train_22_losses = AverageMeter()
            train_33_losses = AverageMeter()
            train_44_losses = AverageMeter()

            train_q1_losses = AverageMeter()
            train_q2_losses = AverageMeter()

            for bn, (xis_full, xjs_feat, xjs_rela) in enumerate(train_loader):
                # 预训练模式：三种图用于对比学习
                if xis_full is None or xjs_feat is None or xjs_rela is None:
                    print(f"Invalid batch")
                    continue

                # 转换为 PyG Data 格式
                xis_full = xis_full.to_pyg_data()
                xjs_feat = xjs_feat.to_pyg_data()
                xjs_rela = xjs_rela.to_pyg_data()

                optimizer.zero_grad()

                xis_full = xis_full.to(self.device)
                xjs_feat = xjs_feat.to(self.device)
                xjs_rela = xjs_rela.to(self.device)

                # 完整图 vs 简化图+属性知识的对比学习
                loss_1 = self._step(model, xis_full, xjs_feat, n_iter)
                loss_2 = self._step_n2(point_model, xis_full, xjs_feat, n_iter)
                loss_3 = self._step_n1n2(model, point_model, xis_full, xis_full, n_iter)
                loss_4 = self._step_n1n2(model, point_model, xjs_feat, xjs_feat, n_iter)

                # 完整图 vs 简化图+关系知识的对比学习
                loss_11 = self._step(model, xis_full, xjs_rela, n_iter)
                loss_22 = self._step_n2(point_model2, xis_full, xjs_rela, n_iter)
                loss_33 = self._step_n1n2(model, point_model2, xis_full, xis_full, n_iter)
                loss_44 = self._step_n1n2(model, point_model2, xjs_rela, xjs_rela, n_iter)

                total_loss = 0.5 * (loss_1 + loss_2 + loss_11 + loss_22) + 0.5 * (loss_3 + loss_4 + loss_33 + loss_44)

                train_losses.update(total_loss.item(), self.config['batch_size'])
                train_1_losses.update(loss_1.item(), self.config['batch_size'])
                train_2_losses.update(loss_2.item(), self.config['batch_size'])
                train_3_losses.update(loss_3.item(), self.config['batch_size'])
                train_4_losses.update(loss_4.item(), self.config['batch_size'])

                if n_iter % self.config['log_every_n_steps'] == 0:
                    self.writer.add_scalar('train_loss', total_loss, global_step=n_iter)
                    self.writer.add_scalar('cosine_lr_decay', scheduler.get_last_lr()[0], global_step=n_iter)
                    print(f'epoch counter:{epoch_counter} batch num:{bn}')
                    print(f'loss1:{loss_1.item():.4f}, loss2:{loss_2.item():.4f}, loss3:{loss_3.item():.4f}, loss4:{loss_4.item():.4f}')
                    print(f'loss11:{loss_11.item():.4f}, loss22:{loss_22.item():.4f}, loss33:{loss_33.item():.4f}, loss44:{loss_44.item():.4f}')
                    print(f'total loss:{train_losses.avg:.4f}\n')

                if apex_support and self.config['fp16_precision']:
                    with amp.scale_loss(total_loss, optimizer) as scaled_loss:
                        scaled_loss.backward()
                else:
                    total_loss.backward()
                optimizer.step()
                merit1.update_ma()
                merit2.update_ma()


                n_iter += 1
            train_loss_history.append(train_losses.avg)

            # validate the model if requested
            if epoch_counter % self.config['eval_every_n_epochs'] == 0:
                valid_loss = self._validate(model, point_model, point_model2, valid_loader)

                print(f'epoch counter:{epoch_counter} batch num:{bn}')
                print(f'validate loss:{valid_loss}')
                valid_loss_history.append(valid_loss)
                if valid_loss < best_valid_loss:
                    # save the model weights
                    best_valid_loss = valid_loss
                    torch.save(model.state_dict(), os.path.join(model_checkpoints_folder, 'model.pth'))

                self.writer.add_scalar('validation_loss', valid_loss, global_step=valid_n_iter)
                valid_n_iter += 1

            if (epoch_counter + 1) % self.config['save_every_n_epochs'] == 0:
                torch.save(model.state_dict(),
                           os.path.join(model_checkpoints_folder, 'model_{}.pth'.format(str(epoch_counter))))

            # warmup for the first few epochs
            if epoch_counter >= self.config['warm_up']:
                scheduler.step()

        plt.figure(figsize=(8, 6))
        plt.plot(range(1, len(train_loss_history) + 1), train_loss_history, label="Train Loss")
        eval_epochs = range(1, self.config['epochs'] + 1, self.config['eval_every_n_epochs'])
        plt.plot(eval_epochs, valid_loss_history, label="Validation Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training & Validation Loss Curve")
        plt.legend()
        plt.savefig(os.path.join(self.writer.log_dir, 'loss.png'))
        plt.close()
        self.writer.close()

    def _load_pre_trained_weights(self, model):
        run = self.config.get('load_model')
        if run and run != 'None':
            path = os.path.join('./ckpt', run, 'checkpoints', 'model.pth')
            model.load_state_dict(torch.load(path, map_location=self.device))

        return model

    def _validate(self, model, point_model, point_model2, valid_loader):
        # validation steps
        with torch.no_grad():
            # 当前计算不需要反向传播
            model.eval()
            point_model.eval()
            point_model2.eval()

            valid_loss = 0.0
            counter = 0
            print(valid_loader)
            for (xis_full, xjs_feat, xjs_rela) in valid_loader:
                print(f"Processing batch {counter + 1}")

                xis_full = xis_full.to_pyg_data()
                xjs_feat = xjs_feat.to_pyg_data()
                xjs_rela = xjs_rela.to_pyg_data()

                xis_full = xis_full.to(self.device)
                xjs_feat = xjs_feat.to(self.device)
                xjs_rela = xjs_rela.to(self.device)

                # 完整图 vs 简化图+属性知识的对比学习
                loss_1 = self._step(model, xis_full, xjs_feat, counter)
                loss_2 = self._step_n2(point_model, xis_full, xjs_feat, counter)
                loss_3 = self._step_n1n2(model, point_model, xis_full, xis_full, counter)
                loss_4 = self._step_n1n2(model, point_model, xjs_feat, xjs_feat, counter)

                # 完整图 vs 简化图+关系知识的对比学习
                loss_11 = self._step(model, xis_full, xjs_rela, counter)
                loss_22 = self._step_n2(point_model2, xis_full, xjs_rela, counter)
                loss_33 = self._step_n1n2(model, point_model2, xis_full, xis_full, counter)
                loss_44 = self._step_n1n2(model, point_model2, xjs_rela, xjs_rela, counter)

                total_loss = 0.5 * (loss_1 + loss_2 + loss_11 + loss_22) + 0.5 * (loss_3 + loss_4 + loss_33 + loss_44)
                valid_loss += total_loss.item()
                counter += 1

            # valid_loss /= counter
            print(f"Counter value after validation: {counter}")  # 打印计数器值
            if counter > 0:
                valid_loss /= counter
            else:
                valid_loss = float('inf')  # 如果没有有效的批次，设置为无穷大


        model.train()
        point_model.train()
        point_model2.train()
        return valid_loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--data-path', help='Override dataset.data_path in the YAML configuration')
    args = parser.parse_args()
    with open(args.config, encoding='utf-8') as source:
        config = yaml.safe_load(source)
    if args.data_path:
        config['dataset']['data_path'] = args.data_path
    if config['dataset'].get('exclude_benchmarks') and config.get('load_model') not in (None, 'None'):
        raise ValueError('Start from scratch to establish benchmark exclusion for this run.')
    seed_run(config.get('seed', 42))
    print(config)

    # 预训练使用 datasetchange.py 中的 DualGraphDatasetWrapper
    dataset = DualGraphDatasetWrapper(
        config['batch_size'], for_pretrain=True, **config['dataset']
    )
    dig = DIG_Mol(dataset, config)
    dig.train()



if __name__ == "__main__":
    main()
