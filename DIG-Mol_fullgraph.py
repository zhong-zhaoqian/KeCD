"""
Full Graph + Knowledge Injection 预训练脚本 (用于实验1对照组)

与 DIG-Mol.py 的区别：
- 使用完整原子特征(273维) + 知识，而非简化特征(114维)
- 对比学习：G_full+feat vs G_full+rela

模型保存路径：ckpt/fullgraph_pretrain/
"""

import os
import sys

if sys.version_info >= (3, 8):
    for dll_path in [
        r"D:\anaconda\envs\test1\Library\bin",
        r"D:\anaconda\envs\test1\Library\mingw-w64\bin",
        r"D:\anaconda\envs\test1\bin",
    ]:
        if os.path.exists(dll_path):
            os.add_dll_directory(dll_path)
else:
    os.environ["PATH"] = r"D:\anaconda\envs\test1\Library\bin;" + os.environ["PATH"]
    os.environ["PATH"] = r"D:\anaconda\envs\test1\Library\mingw-w64\bin;" + os.environ["PATH"]
    os.environ["PATH"] = r"D:\anaconda\envs\test1\bin;" + os.environ["PATH"]

import scipy
from scipy.special import rel_entr

import shutil
import torch
import yaml
import numpy as np
from datetime import datetime

import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from torch.optim.lr_scheduler import CosineAnnealingLR

from utils.avge import AverageMeter
from utils.nt_xent import NTXentLoss
from utils.loss import SupervisedContrastiveLoss
from dataset.datasetchange import FullGraphPretrainDataset, full_graph_pretrain_collate_fn

import matplotlib.pyplot as plt

apex_support = False
try:
    sys.path.append('./apex')
    from apex import amp
    apex_support = True
except:
    print("Please install apex for mixed precision training from: https://github.com/NVIDIA/apex")
    apex_support = False


def _save_config_file(model_checkpoints_folder, config):
    if not os.path.exists(model_checkpoints_folder):
        os.makedirs(model_checkpoints_folder)
        shutil.copy('./config_pretrain_fullgraph.yaml',
                   os.path.join(model_checkpoints_folder, 'config_pretrain_fullgraph.yaml'))


class DIG_Mol_FullGraph(object):
    """
    Full Graph + Knowledge Injection 预训练

    使用完整原子特征(273维) + 知识进行对比学习
    """

    def __init__(self, dataset, config):
        self.config = config
        self.device = self._get_device()

        # 目录名包含 "fullgraph" 标识
        dir_name = config['logtime']
        log_dir = os.path.join('ckpt', dir_name)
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
        ris, zis = model(xis)
        rjs, zjs = model(xjs)
        zis = F.normalize(zis, dim=1)
        zjs = F.normalize(zjs, dim=1)
        loss = self.nt_xent_criterion(zis, zjs)
        return loss

    def _step_n2(self, model, xis, xjs, n_iter):
        with torch.no_grad():
            ris, zis = model(xis)
            rjs, zjs = model(xjs)
        zis = F.normalize(zis, dim=1)
        zjs = F.normalize(zjs, dim=1)
        loss = self.nt_xent_criterion(zis, zjs)
        return loss

    def _step_n1n2(self, model_1, model_2, xis, xjs, n_iter):
        ris, zis = model_1(xis)
        with torch.no_grad():
            rjs, zjs = model_2(xjs)
        zis = F.normalize(zis, dim=1)
        zjs = F.normalize(zjs, dim=1)
        loss = self.nt_xent_criterion(zis, zjs)
        return loss

    def lq(self, model_1, model_2, xis, xjs, labels):
        ris1, zis1 = model_1(xis)
        rjs1, zjs1 = model_1(xjs)

        with torch.no_grad():
            ris2, zis2 = model_2(xis)
            rjs2, zjs2 = model_2(xjs)

        zis1 = F.normalize(zis1, dim=1)
        zjs1 = F.normalize(zjs1, dim=1)
        zis2 = F.normalize(zis2, dim=1)
        zjs2 = F.normalize(zjs2, dim=1)

        if labels.dim() > 1:
            labels = labels.view(-1)

        features_sup = torch.cat([zis1, zjs1, zis2, zjs2], dim=0)
        labels_sup = torch.cat([labels, labels, labels, labels], dim=0)

        loss = self.SupervisedContrastiveLoss(features_sup, labels_sup)
        return loss

    def train(self):
        train_loader, valid_loader = self.dataset.get_data_loaders()

        print(f"Train loader size: {len(train_loader)}")
        print(f"Valid loader size: {len(valid_loader)}")
        print("Using Full Graph + Knowledge Injection for pre-training")
        train_loss_history = []
        valid_loss_history = []

        # 使用 Full Graph 模型
        if self.config['model_type'] == 'dignn_fullgraph':
            from models.dignn_fullgraph import DIGNN_FullGraphKI, MERIT_FullGraphKI
            model = DIGNN_FullGraphKI(**self.config["model"]).to(self.device)
            model = self._load_pre_trained_weights(model)
            merit1 = MERIT_FullGraphKI(self.config["model"], 0.8).to(self.device)
            merit2 = MERIT_FullGraphKI(self.config["model"], 0.8).to(self.device)
            point_model = merit1().to(self.device)
            point_model2 = merit2().to(self.device)
            self._merit1 = merit1
            self._merit2 = merit2
        else:
            raise ValueError(f"Unsupported model type: {self.config['model_type']}")

        print(model)

        optimizer = torch.optim.Adam(
            model.parameters(), self.config['init_lr'],
            weight_decay=eval(self.config['weight_decay'])
        )

        scheduler = CosineAnnealingLR(
            optimizer, T_max=self.config['epochs'] - self.config['warm_up'],
            eta_min=0, last_epoch=-1
        )

        if apex_support and self.config['fp16_precision']:
            model, optimizer = amp.initialize(
                model, optimizer, opt_level='O2', keep_batchnorm_fp32=True
            )

        model_checkpoints_folder = os.path.join(self.writer.log_dir, 'checkpoints')
        _save_config_file(model_checkpoints_folder, self.config)

        n_iter = 0
        valid_n_iter = 0
        best_valid_loss = np.inf

        for epoch_counter in range(self.config['epochs']):
            train_losses = AverageMeter()
            train_1_losses = AverageMeter()
            train_2_losses = AverageMeter()
            train_11_losses = AverageMeter()
            train_22_losses = AverageMeter()

            for bn, (xjs_feat, xjs_rela) in enumerate(train_loader):
                if xjs_feat is None or xjs_rela is None:
                    print(f"Invalid batch")
                    continue

                # 转换为 PyG Data 格式
                xjs_feat = xjs_feat.to_pyg_data()
                xjs_rela = xjs_rela.to_pyg_data()

                optimizer.zero_grad()

                xjs_feat = xjs_feat.to(self.device)
                xjs_rela = xjs_rela.to(self.device)

                # 对比学习: G_full+feat vs G_full+rela
                # 由于两种图维度不同，不能直接对比
                # 改为：在线-目标一致性学习

                # loss_1/2: G_full+feat 的在线-目标一致性
                loss_1 = self._step(model, xjs_feat, xjs_feat, n_iter)
                loss_2 = self._step_n2(point_model, xjs_feat, xjs_feat, n_iter)

                # loss_11/22: G_full+rela 的在线-目标一致性
                loss_11 = self._step(model, xjs_rela, xjs_rela, n_iter)
                loss_22 = self._step_n2(point_model2, xjs_rela, xjs_rela, n_iter)

                # 总损失：两种图的一致性损失
                total_loss = 0.5 * (loss_1 + loss_2 + loss_11 + loss_22)

                train_losses.update(total_loss.item(), self.config['batch_size'])
                train_1_losses.update(loss_1.item(), self.config['batch_size'])
                train_2_losses.update(loss_2.item(), self.config['batch_size'])
                train_11_losses.update(loss_11.item(), self.config['batch_size'])
                train_22_losses.update(loss_22.item(), self.config['batch_size'])

                if n_iter % self.config['log_every_n_steps'] == 0:
                    self.writer.add_scalar('train_loss', total_loss, global_step=n_iter)
                    self.writer.add_scalar('cosine_lr_decay', scheduler.get_last_lr()[0], global_step=n_iter)
                    print(f'Epoch {epoch_counter}, Batch {bn}')
                    print(f'Loss_feat: {loss_1.item():.4f}, {loss_2.item():.4f}')
                    print(f'Loss_rela: {loss_11.item():.4f}, {loss_22.item():.4f}')
                    print(f'Total loss: {train_losses.avg:.4f}\n')

                if apex_support and self.config['fp16_precision']:
                    with amp.scale_loss(total_loss, optimizer) as scaled_loss:
                        scaled_loss.backward()
                else:
                    total_loss.backward()
                    optimizer.step()
                    self._merit1.update_ma()
                    self._merit2.update_ma()

                n_iter += 1

            train_loss_history.append(train_losses.avg)

            # Validate
            if epoch_counter % self.config['eval_every_n_epochs'] == 0:
                valid_loss = self._validate(model, point_model, point_model2, valid_loader)

                print(f'Epoch {epoch_counter}: validate loss: {valid_loss}')
                valid_loss_history.append(valid_loss)

                if valid_loss < best_valid_loss:
                    best_valid_loss = valid_loss
                    torch.save(model.state_dict(),
                              os.path.join(model_checkpoints_folder, 'model.pth'))

                self.writer.add_scalar('validation_loss', valid_loss, global_step=valid_n_iter)
                valid_n_iter += 1

            if (epoch_counter + 1) % self.config['save_every_n_epochs'] == 0:
                torch.save(model.state_dict(),
                          os.path.join(model_checkpoints_folder, f'model_{epoch_counter}.pth'))

            if epoch_counter >= self.config['warm_up']:
                scheduler.step()

            # 绘制损失曲线
            plt.figure(figsize=(8, 6))
            plt.plot(train_loss_history, label="Train Loss")
            plt.plot(valid_loss_history, label="Validation Loss")
            plt.xlabel("Epoch")
            plt.ylabel("Loss")
            plt.title("Full Graph Pre-training Loss Curve")
            plt.legend()
            plt.savefig(os.path.join(self.writer.log_dir, 'loss_curve.png'), dpi=150)
            plt.close()

        print(f"\n{'='*60}")
        print("Pre-training completed!")
        print(f"Best validation loss: {best_valid_loss:.4f}")
        print(f"Model saved to: {model_checkpoints_folder}")
        print(f"{'='*60}")

    def _load_pre_trained_weights(self, model):
        try:
            checkpoints_folder = os.path.join('./ckpt', self.config['load_model'], 'checkpoints')
            state_dict = torch.load(os.path.join(checkpoints_folder, 'model.pth'))
            model.load_state_dict(state_dict)
            print("Loaded pre-trained model with success.")
        except (FileNotFoundError, KeyError):
            print("No pre-trained weights found. Training from scratch.")
        return model

    def _validate(self, model, point_model, point_model2, valid_loader):
        model.eval()
        losses = AverageMeter()

        with torch.no_grad():
            for bn, (xjs_feat, xjs_rela) in enumerate(valid_loader):
                if xjs_feat is None or xjs_rela is None:
                    continue

                xjs_feat = xjs_feat.to_pyg_data().to(self.device)
                xjs_rela = xjs_rela.to_pyg_data().to(self.device)

                loss_1 = self._step(model, xjs_feat, xjs_feat, bn)
                loss_2 = self._step_n2(point_model, xjs_feat, xjs_feat, bn)
                loss_11 = self._step(model, xjs_rela, xjs_rela, bn)
                loss_22 = self._step_n2(point_model2, xjs_rela, xjs_rela, bn)

                total_loss = 0.5 * (loss_1 + loss_2 + loss_11 + loss_22)
                losses.update(total_loss.item(), self.config['batch_size'])

        model.train()
        return losses.avg


class FullGraphPretrainDatasetWrapper:
    """Full Graph 预训练数据集包装器"""

    def __init__(self, batch_size, num_workers, valid_size, data_path):
        super().__init__()
        self.data_path = data_path
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.valid_size = valid_size

    def get_data_loaders(self):
        dataset = FullGraphPretrainDataset(data_path=self.data_path)
        print(f"Full Graph Pretrain dataset size: {len(dataset)}")

        num_train = len(dataset)
        indices = list(range(num_train))
        np.random.shuffle(indices)

        split = int(np.floor(self.valid_size * num_train))
        train_idx, valid_idx = indices[split:], indices[:split]

        from torch.utils.data import SubsetRandomSampler
        train_sampler = SubsetRandomSampler(train_idx)
        valid_sampler = SubsetRandomSampler(valid_idx)

        train_loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=self.batch_size,
            sampler=train_sampler,
            num_workers=self.num_workers,
            drop_last=True,
            collate_fn=full_graph_pretrain_collate_fn
        )

        valid_loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=self.batch_size,
            sampler=valid_sampler,
            num_workers=self.num_workers,
            drop_last=True,
            collate_fn=full_graph_pretrain_collate_fn
        )

        return train_loader, valid_loader


def main():
    # 加载配置
    config_path = 'config_pretrain_fullgraph.yaml'
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    print(f"""
╔══════════════════════════════════════════════════════════════════════════════╗
║              Full Graph + Knowledge Injection Pre-training                    ║
║                        (Experiment 1 Control Group)                          ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  This script pre-trains using FULL atomic features (273-dim) + Knowledge    ║
║                                                                              ║
║  Graph Types:                                                               ║
║    - G_full_feat: 273 + 123 (attribute) = 396-dim atom features            ║
║    - G_full_rela: 273 + 118 (relation) = 391-dim atom features            ║
║                                                                              ║
║  Comparison with KeCD:                                                       ║
║    KeCD uses: 114-dim simplified features + Knowledge                        ║
║    This uses: 273-dim full features + Knowledge                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
    """)

    # 创建数据集
    dataset = FullGraphPretrainDatasetWrapper(
        batch_size=config['batch_size'],
        num_workers=config['dataset']['num_workers'],
        valid_size=config['dataset']['valid_size'],
        data_path=config['dataset']['data_path']
    )

    # 开始预训练
    trainer = DIG_Mol_FullGraph(dataset, config)
    trainer.train()


if __name__ == "__main__":
    main()
