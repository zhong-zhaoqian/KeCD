"""
实验2：双增强图（AEG + REG）互补性验证

对比三种预训练方式：
1. AEG-only: 仅使用属性增强图 (Attribute Enhanced Graph)
2. REG-only: 仅使用关系增强图 (Relation Enhanced Graph)
3. KeCD (Dual): 双图对比学习 (现有方法)

运行示例：
    python DIG-Mol_exp2.py --mode AEG    # 仅属性增强图预训练
    python DIG-Mol_exp2.py --mode REG    # 仅关系增强图预训练
    python DIG-Mol_exp2.py --mode Dual   # 双图对比学习 (等同于原 DIG-Mol.py)
"""

import os
import sys
import argparse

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
from dataset.datasetchange import (
    PretrainDataset_AEG, pretrain_collate_fn_AEG,
    PretrainDataset_REG, pretrain_collate_fn_REG,
    PretrainDataset_Dual, pretrain_collate_fn_Dual
)

import matplotlib.pyplot as plt

apex_support = False
try:
    sys.path.append('./apex')
    from apex import amp
    apex_support = True
except:
    print("Please install apex for mixed precision training from: https://github.com/NVIDIA/apex")
    apex_support = False


def _save_config_file(model_checkpoints_folder, config_path):
    if not os.path.exists(model_checkpoints_folder):
        os.makedirs(model_checkpoints_folder)
        shutil.copy(config_path, os.path.join(model_checkpoints_folder, os.path.basename(config_path)))


class DIG_Mol_Exp2:
    """
    实验2预训练：支持三种模式
    - AEG-only: 仅使用属性增强图
    - REG-only: 仅使用关系增强图
    - Dual: 双图对比学习
    """

    def __init__(self, dataset, config, mode):
        self.config = config
        self.mode = mode
        self.device = self._get_device()

        # 目录名包含模式标识
        dir_name = f"{config['logtime']}_{mode}"
        log_dir = os.path.join('ckpt', dir_name)
        self.writer = SummaryWriter(log_dir=log_dir)

        self.dataset = dataset
        self.nt_xent_criterion = NTXentLoss(self.device, config['batch_size'], **config['loss'])
        self.SupervisedContrastiveLoss = SupervisedContrastiveLoss(config['loss']['temperature'])

        print(f"\n{'='*60}")
        print(f"实验2预训练 - 模式: {mode}")
        print(f"{'='*60}")
        print(f"模式说明:")
        if mode == "AEG":
            print(f"  - AEG-only: 仅使用属性增强图进行对比学习")
            print(f"  - 使用数据增强创建两个视图")
        elif mode == "REG":
            print(f"  - REG-only: 仅使用关系增强图进行对比学习")
            print(f"  - 使用数据增强创建两个视图")
        else:  # Dual
            print(f"  - KeCD (Dual): 双图对比学习")
            print(f"  - G_AEG vs G_REG")
        print(f"{'='*60}\n")

    def _get_device(self):
        if torch.cuda.is_available() and self.config['gpu'] != 'cpu':
            device = self.config['gpu']
            torch.cuda.set_device(device)
        else:
            device = 'cpu'
        print("Running on:", device)
        return device

    def _step_single(self, model, x1, x2, n_iter):
        """单图对比学习步骤（用于AEG-only和REG-only）"""
        ris, zis = model(x1)
        rjs, zjs = model(x2)
        zis = F.normalize(zis, dim=1)
        zjs = F.normalize(zjs, dim=1)
        loss = self.nt_xent_criterion(zis, zjs)
        return loss

    def _step_dual(self, model, xis_feat, xjs_rela, n_iter):
        """双图对比学习步骤"""
        ris, zis = model(xis_feat)
        rjs, zjs = model(xjs_rela)
        zis = F.normalize(zis, dim=1)
        zjs = F.normalize(zjs, dim=1)
        loss = self.nt_xent_criterion(zis, zjs)
        return loss

    def _step_n2(self, model, xis, xjs, n_iter):
        """无梯度版本"""
        with torch.no_grad():
            ris, zis = model(xis)
            rjs, zjs = model(xjs)
        zis = F.normalize(zis, dim=1)
        zjs = F.normalize(zjs, dim=1)
        loss = self.nt_xent_criterion(zis, zjs)
        return loss

    def train(self):
        train_loader, valid_loader = self.dataset.get_data_loaders()

        print(f"Train loader size: {len(train_loader)}")
        print(f"Valid loader size: {len(valid_loader)}")
        train_loss_history = []
        valid_loss_history = []

        # 根据模式选择模型
        from models.dignn_exp2 import DIGNN_Exp2, MERIT_Exp2
        model = DIGNN_Exp2(**self.config["model"]).to(self.device)
        model = self._load_pre_trained_weights(model)
        merit1 = MERIT_Exp2(self.config["model"], 0.8).to(self.device)
        merit2 = MERIT_Exp2(self.config["model"], 0.8).to(self.device)
        point_model = merit1().to(self.device)
        point_model2 = merit2().to(self.device)
        self._merit1 = merit1
        self._merit2 = merit2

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
        _save_config_file(model_checkpoints_folder, 'config_pretrain_exp2.yaml')

        n_iter = 0
        valid_n_iter = 0
        best_valid_loss = np.inf

        for epoch_counter in range(self.config['epochs']):
            train_losses = AverageMeter()
            train_1_losses = AverageMeter()
            train_2_losses = AverageMeter()

            for bn, batch in enumerate(train_loader):
                optimizer.zero_grad()

                if self.mode == "AEG":
                    batch_graph1, batch_graph2 = batch
                    xjs = batch_graph1.to_pyg_data().to(self.device)
                    loss_1 = self._step(model, xjs, xjs, n_iter)
                    loss_2 = self._step_n2(point_model, xjs, xjs, n_iter)
                    total_loss = 0.5 * (loss_1 + loss_2)

                elif self.mode == "REG":
                    batch_graph1, batch_graph2 = batch
                    xjs = batch_graph1.to_pyg_data().to(self.device)
                    loss_1 = self._step(model, xjs, xjs, n_iter)
                    loss_2 = self._step_n2(point_model, xjs, xjs, n_iter)
                    total_loss = 0.5 * (loss_1 + loss_2)

                else:  # Dual
                    xjs_feat, xjs_rela = batch
                    xjs_feat = xjs_feat.to_pyg_data().to(self.device)
                    xjs_rela = xjs_rela.to_pyg_data().to(self.device)
                    loss_1 = self._step_dual(model, xjs_feat, xjs_rela, n_iter)
                    loss_2 = self._step_n2(point_model, xjs_feat, xjs_rela, n_iter)
                    total_loss = 0.5 * (loss_1 + loss_2)

                train_losses.update(total_loss.item(), self.config['batch_size'])
                train_1_losses.update(loss_1.item(), self.config['batch_size'])
                train_2_losses.update(loss_2.item(), self.config['batch_size'])

                if n_iter % self.config['log_every_n_steps'] == 0:
                    self.writer.add_scalar('train_loss', total_loss, global_step=n_iter)
                    print(f'Epoch {epoch_counter}, Batch {bn}')
                    print(f'Loss_1: {loss_1.item():.4f}, Loss_2: {loss_2.item():.4f}')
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
                valid_loss = self._validate(model, point_model, valid_loader)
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
            plt.title(f"Exp2 Pre-training ({self.mode}) Loss Curve")
            plt.legend()
            plt.savefig(os.path.join(self.writer.log_dir, 'loss_curve.png'), dpi=150)
            plt.close()

        print(f"\n{'='*60}")
        print("Pre-training completed!")
        print(f"Mode: {self.mode}")
        print(f"Best validation loss: {best_valid_loss:.4f}")
        print(f"Model saved to: {model_checkpoints_folder}")
        print(f"{'='*60}")

    def _step(self, model, xis, xjs, n_iter):
        """单图对比学习（带dropout增强）"""
        ris, zis = model(xis)
        rjs, zjs = model(xjs)
        zis = F.normalize(zis, dim=1)
        zjs = F.normalize(zjs, dim=1)
        loss = self.nt_xent_criterion(zis, zjs)
        return loss

    def _load_pre_trained_weights(self, model):
        try:
            checkpoints_folder = os.path.join('./ckpt', self.config['load_model'], 'checkpoints')
            state_dict = torch.load(os.path.join(checkpoints_folder, 'model.pth'))
            model.load_state_dict(state_dict)
            print("Loaded pre-trained model with success.")
        except (FileNotFoundError, KeyError):
            print("No pre-trained weights found. Training from scratch.")
        return model

    def _validate(self, model, point_model, valid_loader):
        model.eval()
        losses = AverageMeter()

        with torch.no_grad():
            for bn, batch in enumerate(valid_loader):
                if self.mode in ["AEG", "REG"]:
                    batch_graph1, batch_graph2 = batch
                    xjs = batch_graph1.to_pyg_data().to(self.device)
                    loss_1 = self._step(model, xjs, xjs, bn)
                    loss_2 = self._step_n2(point_model, xjs, xjs, bn)
                else:  # Dual
                    xjs_feat, xjs_rela = batch
                    xjs_feat = xjs_feat.to_pyg_data().to(self.device)
                    xjs_rela = xjs_rela.to_pyg_data().to(self.device)
                    loss_1 = self._step_dual(model, xjs_feat, xjs_rela, bn)
                    loss_2 = self._step_n2(point_model, xjs_feat, xjs_rela, bn)

                total_loss = 0.5 * (loss_1 + loss_2)
                losses.update(total_loss.item(), self.config['batch_size'])

        model.train()
        return losses.avg


def main():
    parser = argparse.ArgumentParser(description='实验2预训练：双增强图互补性验证')
    parser.add_argument('--mode', type=str, default='Dual',
                       choices=['AEG', 'REG', 'Dual'],
                       help='预训练模式: AEG(仅属性图), REG(仅关系图), Dual(双图对比)')
    parser.add_argument('--config', type=str, default='config_pretrain_exp2.yaml',
                       help='配置文件路径')
    args = parser.parse_args()

    # 加载配置
    config_path = args.config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    print(f"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                   实验2：双增强图互补性验证                                  ║
║                        Pre-training Mode: {args.mode:<8}                        ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  AEG-only:  仅使用属性增强图 (Attribute Enhanced Graph)                      ║
║  REG-only:  仅使用关系增强图 (Relation Enhanced Graph)                        ║
║  KeCD-Dual: 双图对比学习 (G_AEG ↔ G_REG)                                   ║
╚══════════════════════════════════════════════════════════════════════════════╝
    """)

    # 根据模式创建数据集
    if args.mode == "AEG":
        from dataset.datasetchange import PretrainDataset_AEG_Wrapper
        dataset = PretrainDataset_AEG_Wrapper(
            batch_size=config['batch_size'],
            num_workers=config['dataset']['num_workers'],
            valid_size=config['dataset']['valid_size'],
            data_path=config['dataset']['data_path']
        )
    elif args.mode == "REG":
        from dataset.datasetchange import PretrainDataset_REG_Wrapper
        dataset = PretrainDataset_REG_Wrapper(
            batch_size=config['batch_size'],
            num_workers=config['dataset']['num_workers'],
            valid_size=config['dataset']['valid_size'],
            data_path=config['dataset']['data_path']
        )
    else:  # Dual
        from dataset.datasetchange import PretrainDataset_Dual_Wrapper
        dataset = PretrainDataset_Dual_Wrapper(
            batch_size=config['batch_size'],
            num_workers=config['dataset']['num_workers'],
            valid_size=config['dataset']['valid_size'],
            data_path=config['dataset']['data_path']
        )

    # 开始预训练
    trainer = DIG_Mol_Exp2(dataset, config, args.mode)
    trainer.train()


if __name__ == "__main__":
    main()
