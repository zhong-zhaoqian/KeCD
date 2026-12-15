"""
消融实验脚本
用于测试 KeCD 模型中各组件的贡献度

实验设计:
1. Full Model (完整模型) - baseline
2. w/o Cross-Graph (移除 L_CG) - 只保留在线-目标一致性
3. w/o Online-Target (移除 L_OT) - 只保留跨图对比
4. w/o Both (两者都移除) - 仅基线对比学习
"""

import os
import sys
import shutil
import yaml
import torch
import numpy as np
import pandas as pd
from datetime import datetime

import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from torch.optim.lr_scheduler import CosineAnnealingLR

from utils.avge import AverageMeter
from utils.nt_xent import NTXentLoss
from dataset.datasetchange import DualGraphDatasetWrapper

import matplotlib.pyplot as plt

apex_support = False
try:
    sys.path.append('./apex')
    from apex import amp
    apex_support = True
except:
    print("Apex not found, mixed precision disabled")


def _save_config_file(model_checkpoints_folder, config_name='config.yaml'):
    if not os.path.exists(model_checkpoints_folder):
        os.makedirs(model_checkpoints_folder)
        shutil.copy(f'./{config_name}', os.path.join(model_checkpoints_folder, f'config_{config_name}'))


class AblationExperiment:
    def __init__(self, config, ablation_type='full'):
        """
        ablation_type: 'full', 'w/o_CG', 'w/o_OT', 'w/o_Both'
        """
        self.config = config
        self.ablation_type = ablation_type
        self.device = self._get_device()

        self.logtime = config['logtime'] + f'_{ablation_type}'
        log_dir = os.path.join('ckpt', self.logtime)
        self.writer = SummaryWriter(log_dir=log_dir)

        self.dataset = DualGraphDatasetWrapper(
            config['batch_size'],
            data_path=config['dataset']['data_path'],
            num_workers=config['dataset']['num_workers'],
            valid_size=config['dataset']['valid_size'],
            for_pretrain=True
        )

        self.nt_xent_criterion = NTXentLoss(self.device, config['batch_size'], **config['loss'])

    def _get_device(self):
        if torch.cuda.is_available() and self.config['gpu'] != 'cpu':
            device = self.config['gpu']
            torch.cuda.set_device(device)
        else:
            device = 'cpu'
        print(f"[{self.ablation_type}] Running on: {device}")
        return device

    def _step(self, model, xis, xjs, n_iter):
        """标准 NT-Xent 对比损失"""
        ris, zis = model(xis)
        rjs, zjs = model(xjs)
        zis = F.normalize(zis, dim=1)
        zjs = F.normalize(zjs, dim=1)
        return self.nt_xent_criterion(zis, zjs)

    def _step_n2(self, model, xis, xjs, n_iter):
        """目标网络 (不更新梯度)"""
        with torch.no_grad():
            ris, zis = model(xis)
            rjs, zjs = model(xjs)
        zis = F.normalize(zis, dim=1)
        zjs = F.normalize(zjs, dim=1)
        return self.nt_xent_criterion(zis, zjs)

    def _step_n1n2(self, model_1, model_2, xis, xjs, n_iter):
        """在线-目标一致性"""
        ris, zis = model_1(xis)
        with torch.no_grad():
            rjs, zjs = model_2(xjs)
        zis = F.normalize(zis, dim=1)
        zjs = F.normalize(zjs, dim=1)
        return self.nt_xent_criterion(zis, zjs)

    def _compute_loss(self, model, point_model, point_model2, xis_full, xjs_feat, xjs_rela):
        """
        根据 ablation_type 计算不同的损失
        """
        losses = {}

        # 完整图 vs 属性增强图
        loss_1 = self._step(model, xis_full, xjs_feat, 0)  # 在线网络
        loss_2 = self._step_n2(point_model, xis_full, xjs_feat, 0)  # 目标网络

        # 完整图 vs 关系增强图
        loss_11 = self._step(model, xis_full, xjs_rela, 0)
        loss_22 = self._step_n2(point_model2, xis_full, xjs_rela, 0)

        # 在线-目标一致性 (L_OT)
        loss_3 = self._step_n1n2(model, point_model, xis_full, xis_full, 0)
        loss_4 = self._step_n1n2(model, point_model, xjs_feat, xjs_feat, 0)
        loss_33 = self._step_n1n2(model, point_model2, xis_full, xis_full, 0)
        loss_44 = self._step_n1n2(model, point_model2, xjs_rela, xjs_rela, 0)

        losses['CG_feat'] = loss_1 + loss_2  # 属性增强的跨图对比
        losses['CG_rela'] = loss_11 + loss_22  # 关系增强的跨图对比
        losses['OT_feat'] = loss_3 + loss_4  # 属性分支的在线-目标一致性
        losses['OT_rela'] = loss_33 + loss_44  # 关系分支的在线-目标一致性

        # 根据实验类型计算总损失
        if self.ablation_type == 'full':
            # 完整模型: L_CG + L_OT
            total_loss = 0.5 * (losses['CG_feat'] + losses['CG_rela']) + \
                        0.5 * (losses['OT_feat'] + losses['OT_rela'])
        elif self.ablation_type == 'w/o_CG':
            # 移除跨图对比: 只保留 L_OT
            total_loss = 0.5 * (losses['OT_feat'] + losses['OT_rela'])
        elif self.ablation_type == 'w/o_OT':
            # 移除在线-目标一致性: 只保留 L_CG
            total_loss = 0.5 * (losses['CG_feat'] + losses['CG_rela'])
        elif self.ablation_type == 'w/o_Both':
            # 两者都移除: 只保留基础对比学习 (原始图的两个增强视图对比)
            total_loss = 0.5 * (losses['CG_feat'] + losses['CG_rela'])  # 等于只保留 L_CG 中的在线部分
        else:
            raise ValueError(f"Unknown ablation type: {self.ablation_type}")

        losses['total'] = total_loss
        return losses

    def train(self):
        train_loader, valid_loader = self.dataset.get_data_loaders()
        print(f"[{self.ablation_type}] Train loader size: {len(train_loader)}")
        print(f"[{self.ablation_type}] Valid loader size: {len(valid_loader)}")

        if self.config['model_type'] == 'dignn':
            from models.dignn import DIGNN, MERIT
            model = DIGNN(**self.config["model"]).to(self.device)
            merit1 = MERIT(self.config["model"], 0.8).to(self.device)
            merit2 = MERIT(self.config["model"], 0.8).to(self.device)
            point_model = merit1().to(self.device)
            point_model2 = merit2().to(self.device)
        else:
            raise ValueError(f"Unsupported model type: {self.config['model_type']}")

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
        _save_config_file(model_checkpoints_folder)

        n_iter = 0
        best_valid_loss = np.inf
        train_loss_history = []
        valid_loss_history = []

        for epoch_counter in range(self.config['epochs']):
            train_losses = AverageMeter()
            train_losses_cg = AverageMeter()
            train_losses_ot = AverageMeter()

            for bn, (xis_full, xjs_feat, xjs_rela) in enumerate(train_loader):
                if xis_full is None or xjs_feat is None or xjs_rela is None:
                    continue

                xis_full = xis_full.to_pyg_data().to(self.device)
                xjs_feat = xjs_feat.to_pyg_data().to(self.device)
                xjs_rela = xjs_rela.to_pyg_data().to(self.device)

                optimizer.zero_grad()

                losses = self._compute_loss(
                    model, point_model, point_model2,
                    xis_full, xjs_feat, xjs_rela
                )

                train_losses.update(losses['total'].item(), self.config['batch_size'])
                train_losses_cg.update(
                    0.5 * (losses['CG_feat'] + losses['CG_rela']).item(),
                    self.config['batch_size']
                )
                train_losses_ot.update(
                    0.5 * (losses['OT_feat'] + losses['OT_rela']).item(),
                    self.config['batch_size']
                )

                if n_iter % self.config['log_every_n_steps'] == 0:
                    print(f'[{self.ablation_type}] Epoch {epoch_counter}, Batch {bn}')
                    print(f'  Total: {losses["total"].item():.4f}, '
                          f'L_CG: {train_losses_cg.avg:.4f}, '
                          f'L_OT: {train_losses_ot.avg:.4f}')

                    self.writer.add_scalar('train_loss/total', losses['total'], n_iter)
                    self.writer.add_scalar('train_loss/L_CG', train_losses_cg.avg, n_iter)
                    self.writer.add_scalar('train_loss/L_OT', train_losses_ot.avg, n_iter)

                if apex_support and self.config['fp16_precision']:
                    with amp.scale_loss(losses['total'], optimizer) as scaled_loss:
                        scaled_loss.backward()
                else:
                    losses['total'].backward()
                    optimizer.step()
                    merit1.update_ma()
                    merit2.update_ma()

                n_iter += 1

            train_loss_history.append(train_losses.avg)

            # 验证
            if epoch_counter % self.config['eval_every_n_epochs'] == 0:
                valid_loss = self._validate(model, point_model, point_model2, valid_loader)
                valid_loss_history.append(valid_loss)

                print(f'[{self.ablation_type}] Epoch {epoch_counter}: '
                      f'Valid Loss = {valid_loss:.4f}')

                self.writer.add_scalar('valid_loss', valid_loss, epoch_counter)

                if valid_loss < best_valid_loss:
                    best_valid_loss = valid_loss
                    torch.save(model.state_dict(),
                              os.path.join(model_checkpoints_folder, 'model.pth'))

            if (epoch_counter + 1) % self.config['save_every_n_epochs'] == 0:
                torch.save(model.state_dict(),
                          os.path.join(model_checkpoints_folder,
                                      f'model_{epoch_counter}.pth'))

            if epoch_counter >= self.config['warm_up']:
                scheduler.step()

        # 保存训练曲线
        plt.figure(figsize=(10, 5))
        plt.plot(train_loss_history, label='Train Loss', color='#2E86AB')
        plt.plot(valid_loss_history, label='Valid Loss', color='#E94F37')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title(f'{self.ablation_type} - Training Curve')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(self.writer.log_dir, 'training_curve.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()

        print(f'[{self.ablation_type}] Training completed. Best valid loss: {best_valid_loss:.4f}')
        return best_valid_loss, self.writer.log_dir

    def _validate(self, model, point_model, point_model2, valid_loader):
        with torch.no_grad():
            model.eval()
            point_model.eval()
            point_model2.eval()

            valid_loss = 0.0
            counter = 0

            for (xis_full, xjs_feat, xjs_rela) in valid_loader:
                xis_full = xis_full.to_pyg_data().to(self.device)
                xjs_feat = xjs_feat.to_pyg_data().to(self.device)
                xjs_rela = xjs_rela.to_pyg_data().to(self.device)

                losses = self._compute_loss(
                    model, point_model, point_model2,
                    xis_full, xjs_feat, xjs_rela
                )
                valid_loss += losses['total'].item()
                counter += 1

            valid_loss /= max(counter, 1)

        model.train()
        return valid_loss


def run_ablation_experiments(config_path='config.yaml',
                              downstream_tasks=None,
                              ablation_types=None):
    """
    运行所有消融实验

    Args:
        config_path: 配置文件路径
        downstream_tasks: 下游任务配置列表
        ablation_types: 要测试的消融类型 ['full', 'w/o_CG', 'w/o_OT', 'w/o_Both']
    """
    if ablation_types is None:
        ablation_types = ['full', 'w/o_CG', 'w/o_OT']

    if downstream_tasks is None:
        downstream_tasks = [
            {'name': 'BBBP', 'metric': 'ROC-AUC'},
            {'name': 'FreeSolv', 'metric': 'RMSE'},
        ]

    config = yaml.load(open(config_path, "r"), Loader=yaml.FullLoader)

    results = []

    for ablation_type in ablation_types:
        print(f"\n{'='*60}")
        print(f"Running Ablation Experiment: {ablation_type}")
        print(f"{'='*60}\n")

        # 修改 logtime 以区分不同实验
        config['logtime'] = config.get('logtime', datetime.now().strftime('%Y%m%d_%H%M'))
        config['logtime'] = f"{config['logtime']}_{ablation_type}"

        # 运行预训练
        exp = AblationExperiment(config, ablation_type)
        best_loss, log_dir = exp.train()

        results.append({
            'ablation_type': ablation_type,
            'pretrain_valid_loss': best_loss,
            'log_dir': log_dir
        })

        # 清理显存
        torch.cuda.empty_cache()

    # 汇总结果
    print(f"\n{'='*60}")
    print("Ablation Experiment Summary")
    print(f"{'='*60}")

    df = pd.DataFrame(results)
    summary_path = f"ablation_results_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
    df.to_csv(summary_path, index=False)
    print(f"\nResults saved to: {summary_path}")
    print(df.to_string(index=False))

    return results


def visualize_ablation_results(results_path):
    """可视化消融实验结果"""
    df = pd.DataFrame(results_path)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 预训练损失对比
    ax1 = axes[0]
    ablation_types = df['ablation_type'].tolist()
    pretrain_losses = df['pretrain_valid_loss'].tolist()

    colors = ['#2E86AB', '#E94F37', '#F39C12', '#27AE60']
    bars = ax1.bar(ablation_types, pretrain_losses, color=colors[:len(ablation_types)])

    ax1.set_xlabel('Ablation Type')
    ax1.set_ylabel('Validation Loss')
    ax1.set_title('Pre-training Validation Loss')
    ax1.grid(True, alpha=0.3, axis='y')

    for bar, val in zip(bars, pretrain_losses):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{val:.4f}', ha='center', va='bottom', fontsize=10)

    plt.tight_layout()
    plt.savefig('ablation_summary.png', dpi=300, bbox_inches='tight')
    plt.close()

    print("Visualization saved to: ablation_summary.png")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Ablation Experiments for KeCD')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to config file')
    parser.add_argument('--ablation', type=str, nargs='+',
                       default=['full', 'w/o_CG', 'w/o_OT'],
                       choices=['full', 'w/o_CG', 'w/o_OT', 'w/o_Both'],
                       help='Ablation types to run')
    args = parser.parse_args()

    results = run_ablation_experiments(
        config_path=args.config,
        ablation_types=args.ablation
    )

    visualize_ablation_results(results)
