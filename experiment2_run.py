"""
实验2：双增强图互补性验证 微调脚本
与原版 DIG-Mol_fintune.py 保持一致
"""

import os
import shutil
import sys
import yaml
import numpy as np
import pandas as pd
from datetime import datetime
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import roc_auc_score, mean_squared_error, mean_absolute_error, r2_score
from sklearn.metrics import roc_curve, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt


class Normalizer(object):
    """标准化器，用于回归任务"""
    def __init__(self, tensor):
        self.mean = torch.mean(tensor)
        self.std = torch.std(tensor)

    def norm(self, tensor):
        return (tensor - self.mean) / self.std

    def denorm(self, normed_tensor):
        return normed_tensor * self.std + self.mean

    def state_dict(self):
        return {'mean': self.mean, 'std': self.std}

    def load_state_dict(self, state_dict):
        self.mean = state_dict['mean']
        self.std = state_dict['std']


def _save_config_file(model_checkpoints_folder):
    if not os.path.exists(model_checkpoints_folder):
        os.makedirs(model_checkpoints_folder)


class FineTune_Exp2(object):
    """实验2微调 - 与原版 DIG-Mol_fintune.py 一致"""

    def __init__(self, config, task, exp_mode, pretrained_path=None):
        self.config = config
        self.task = task
        self.exp_mode = exp_mode
        self.pretrained_path = pretrained_path
        self.device = self._get_device()

        current_time = datetime.now().strftime('%b%d_%H-%M-%S')
        dir_name = f"{current_time}_{exp_mode}_{task}"
        log_dir = os.path.join('finetune', dir_name)
        self.writer = SummaryWriter(log_dir=log_dir)

        self.use_class_weight = False
        self.class_weights = None
        self.normalizer = None

        # 根据任务类型设置损失函数
        if config['dataset']['task'] == 'classification':
            if config.get('use_class_weight', True):
                self.criterion = None
                self.use_class_weight = True
            else:
                self.criterion = nn.CrossEntropyLoss()
        elif config['dataset']['task'] == 'regression':
            self.criterion = nn.MSELoss()

    def _get_device(self):
        if torch.cuda.is_available() and self.config['gpu'] != 'cpu':
            device = self.config['gpu']
            torch.cuda.set_device(device)
        else:
            device = 'cpu'
        print("Running on:", device)
        return device

    def _step(self, model, data, n_iter):
        __, pred = model(data)

        if self.config['dataset']['task'] == 'classification':
            if self.use_class_weight and self.class_weights is not None:
                loss = F.cross_entropy(pred, data.y.flatten(), weight=self.class_weights.to(self.device))
            else:
                loss = F.cross_entropy(pred, data.y.flatten())
        elif self.config['dataset']['task'] == 'regression':
            if self.normalizer:
                loss = self.criterion(pred, self.normalizer.norm(data.y))
            else:
                loss = self.criterion(pred, data.y)

        return loss

    def train(self):
        from dataset.dataset_test import DualGraphDatasetWrapper

        dataset = DualGraphDatasetWrapper(self.config['batch_size'], **self.config['dataset'])
        train_loader, valid_loader, test_loader = dataset.get_data_loaders()

        print(f"Train loader size: {len(train_loader)}")
        print(f"Valid loader size: {len(valid_loader)}")
        print(f"Test loader size: {len(test_loader)}")

        # 回归任务使用 Z-score 标准化
        if self.config['dataset']['task'] == 'regression':
            labels = []
            for d in train_loader:
                labels.append(d.y)
            labels = torch.cat(labels)
            self.normalizer = Normalizer(labels)
            print(f"Normalizer stats - mean: {self.normalizer.mean:.4f}, std: {self.normalizer.std:.4f}")

        # 创建模型
        if self.config['model_type'] == 'dignn':
            from models.dignn_fintune import DIGNN
            model = DIGNN(self.config['dataset']['task'], **self.config["model"]).to(self.device)
        else:
            raise ValueError(f"Unsupported model type: {self.config['model_type']}")

        # 加载预训练权重
        if self.pretrained_path:
            model = self._load_pre_trained_weights(model)

        # 计算类别权重
        self.class_weights = None
        if self.use_class_weight:
            all_labels = []
            for d in train_loader:
                all_labels.extend(d.y.cpu().numpy().flatten().tolist())
            all_labels = np.array(all_labels)
            unique, counts = np.unique(all_labels, return_counts=True)
            total = len(all_labels)
            weights = total / (len(unique) * counts)
            self.class_weights = torch.FloatTensor(weights)
            print(f"Class weights: {dict(zip(unique, weights))}")

        # 分离参数：分类头 vs 主干网络
        layer_list = []
        for name, param in model.named_parameters():
            if 'pred_head' in name:
                print(name, param.requires_grad)
                layer_list.append(name)

        params = list(map(lambda x: x[1], list(filter(lambda kv: kv[0] in layer_list, model.named_parameters()))))
        base_params = list(
            map(lambda x: x[1], list(filter(lambda kv: kv[0] not in layer_list, model.named_parameters()))))

        optimizer = torch.optim.Adam(
            [{'params': base_params, 'lr': self.config['init_base_lr']}, {'params': params}],
            self.config['init_lr'],
            weight_decay=eval(self.config['weight_decay'])
        )

        scheduler = CosineAnnealingLR(
            optimizer, T_max=self.config['epochs'],
            eta_min=0, last_epoch=-1
        )

        model_checkpoints_folder = os.path.join(self.writer.log_dir, 'checkpoints')
        _save_config_file(model_checkpoints_folder)

        n_iter = 0
        best_valid_loss = np.inf
        best_valid_rgr = np.inf
        best_valid_cls = 0

        for epoch_counter in range(self.config['epochs']):
            model.train()
            for bn, data in enumerate(train_loader):
                optimizer.zero_grad()
                data = data.to(self.device)
                loss = self._step(model, data, n_iter)

                if n_iter % self.config['log_every_n_steps'] == 0:
                    self.writer.add_scalar('train_loss', loss, global_step=n_iter)
                    print(f"Epoch {epoch_counter}, Batch {bn}, Loss: {loss.item():.4f}")

                loss.backward()
                optimizer.step()
                n_iter += 1

            scheduler.step()

            if epoch_counter % self.config['eval_every_n_epochs'] == 0:
                if self.config['dataset']['task'] == 'classification':
                    valid_loss, valid_cls = self._validate(model, valid_loader)
                    if valid_cls > best_valid_cls:
                        best_valid_cls = valid_cls
                        torch.save(model.state_dict(), os.path.join(model_checkpoints_folder, 'model.pth'))
                        print(f">>> New best ROC AUC: {best_valid_cls:.4f}")
                elif self.config['dataset']['task'] == 'regression':
                    valid_loss, valid_rgr = self._validate(model, valid_loader)
                    if valid_rgr < best_valid_rgr:
                        best_valid_rgr = valid_rgr
                        torch.save(model.state_dict(), os.path.join(model_checkpoints_folder, 'model.pth'))
                        print(f">>> New best RMSE: {best_valid_rgr:.4f}")

        # 测试集评估
        self._test(model, test_loader)

        return best_valid_cls if self.config['dataset']['task'] == 'classification' else best_valid_rgr

    def _load_pre_trained_weights(self, model):
        try:
            checkpoints_folder = os.path.join('./ckpt', self.pretrained_path, 'checkpoints')
            state_dict = torch.load(os.path.join(checkpoints_folder, 'model.pth'), map_location=self.device)
            model.load_my_state_dict(state_dict)
            print("Loaded pre-trained model with success.")
        except (FileNotFoundError, KeyError) as e:
            print(f"Pre-trained weights not found ({e}). Training from scratch.")

        return model

    def _validate(self, model, valid_loader):
        predictions = []
        labels = []

        with torch.no_grad():
            model.eval()
            valid_loss = 0.0
            num_data = 0

            for bn, data in enumerate(valid_loader):
                data = data.to(self.device)
                __, pred = model(data)
                loss = self._step(model, data, bn)

                valid_loss += loss.item() * data.y.size(0)
                num_data += data.y.size(0)

                if self.config['dataset']['task'] == 'regression' and self.normalizer:
                    pred = self.normalizer.denorm(pred)

                if self.config['dataset']['task'] == 'classification':
                    pred = F.softmax(pred, dim=-1)

                if self.device == 'cpu':
                    predictions.extend(pred.detach().numpy())
                    labels.extend(data.y.flatten().numpy())
                else:
                    predictions.extend(pred.cpu().detach().numpy())
                    labels.extend(data.y.cpu().flatten().numpy())

            valid_loss /= num_data

        model.train()

        labels = np.array(labels)
        predictions = np.array(predictions)

        if self.config['dataset']['task'] == 'regression':
            mse = mean_squared_error(labels, predictions)
            rmse = np.sqrt(mse)
            print('Validation loss:', valid_loss, 'RMSE:', rmse)
            return valid_loss, rmse

        elif self.config['dataset']['task'] == 'classification':
            unique_labels = np.unique(labels)
            if len(unique_labels) > 1:
                roc_auc = roc_auc_score(labels, predictions[:, 1])
                print('Validation loss:', valid_loss, 'ROC AUC:', roc_auc)
                return valid_loss, roc_auc
            else:
                return valid_loss, 1.0 - valid_loss

    def _test(self, model, test_loader):
        model_path = os.path.join(self.writer.log_dir, 'checkpoints', 'model.pth')
        state_dict = torch.load(model_path, map_location=self.device)
        model.load_state_dict(state_dict)
        print("Loaded trained model with success.")

        predictions = []
        labels = []

        with torch.no_grad():
            model.eval()
            test_loss = 0.0
            num_data = 0

            for bn, data in enumerate(test_loader):
                data = data.to(self.device)
                __, pred = model(data)
                loss = self._step(model, data, bn)

                test_loss += loss.item() * data.y.size(0)
                num_data += data.y.size(0)

                if self.config['dataset']['task'] == 'regression' and self.normalizer:
                    pred = self.normalizer.denorm(pred)

                if self.config['dataset']['task'] == 'classification':
                    pred = F.softmax(pred, dim=-1)

                if self.device == 'cpu':
                    predictions.extend(pred.detach().numpy())
                    labels.extend(data.y.flatten().numpy())
                else:
                    predictions.extend(pred.cpu().detach().numpy())
                    labels.extend(data.y.cpu().flatten().numpy())

            test_loss /= num_data

        model.train()

        if self.config['dataset']['task'] == 'regression':
            predictions = np.array(predictions)
            labels = np.array(labels)
            r2 = r2_score(labels, predictions)
            mse = mean_squared_error(labels, predictions)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(labels, predictions)
            print(f"Test R2: {r2:.4f}, RMSE: {rmse:.4f}, MAE: {mae:.4f}")

            # 绘制回归散点图
            plt.figure(figsize=(7, 6))
            plt.scatter(labels, predictions, alpha=0.6, color='#6495ED', edgecolors='b', linewidth=0.5)
            data_min = min(labels.min(), predictions.min())
            data_max = max(labels.max(), predictions.max())
            buffer = (data_max - data_min) * 0.05
            plt.plot([data_min - buffer, data_max + buffer], [data_min - buffer, data_max + buffer],
                    color='gray', linestyle='--', linewidth=1.5)
            plt.xlim(data_min - buffer, data_max + buffer)
            plt.ylim(data_min - buffer, data_max + buffer)
            plt.grid(True, alpha=0.3)
            text_str = f'$\\mathbf{{RMSE = {rmse:.3f}}}$'
            plt.text(0.05, 0.95, text_str, transform=plt.gca().transAxes, fontsize=12, verticalalignment='top')
            plt.xlabel('True', fontsize=12)
            plt.ylabel('Predicted', fontsize=12)
            plt.title(f'{self.exp_mode} {self.task} Regression Results', fontsize=14)
            save_path = os.path.join(self.writer.log_dir, 'regression_scatter.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"Regression plot saved to {save_path}")

            self.rmse = rmse
            self.r2 = r2

        elif self.config['dataset']['task'] == 'classification':
            predictions = np.array(predictions)
            labels = np.array(labels)
            roc_auc = roc_auc_score(labels, predictions[:, 1])
            print(f'Test loss: {test_loss:.4f}, Test ROC AUC: {roc_auc:.4f}')

            # 绘制 ROC 曲线
            fpr, tpr, _ = roc_curve(labels, predictions[:, 1])
            plt.figure(figsize=(8, 6))
            plt.plot(fpr, tpr, color='#2E86AB', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
            plt.plot([0, 1], [0, 1], color='gray', lw=1.5, linestyle='--')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate', fontsize=12)
            plt.ylabel('True Positive Rate', fontsize=12)
            plt.title(f'{self.exp_mode} {self.task} ROC Curve', fontsize=14)
            plt.legend(loc='lower right')
            plt.grid(True, alpha=0.3)
            save_path = os.path.join(self.writer.log_dir, 'roc_curve.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()

            # 绘制混淆矩阵
            pred_labels = (predictions[:, 1] > 0.5).astype(int)
            cm = confusion_matrix(labels, pred_labels)
            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                        xticklabels=['Negative', 'Positive'],
                        yticklabels=['Negative', 'Positive'])
            plt.xlabel('Predicted', fontsize=12)
            plt.ylabel('Actual', fontsize=12)
            plt.title(f'{self.exp_mode} {self.task} Confusion Matrix', fontsize=14)
            tn, fp, fn, tp = cm.ravel()
            accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            metric_text = f'Acc: {accuracy:.4f}\nPre: {precision:.4f}\nRec: {recall:.4f}\nF1: {f1:.4f}'
            plt.text(0.65, 0.55, metric_text, transform=plt.gca().transAxes, fontsize=11, verticalalignment='top')
            save_path = os.path.join(self.writer.log_dir, 'confusion_matrix.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()

            self.roc_auc = roc_auc


def parse_args():
    import argparse
    parser = argparse.ArgumentParser(description='实验2微调：双增强图互补性验证')
    parser.add_argument('--task', type=str, default='BBBP',
                       help='任务名称: BBBP, BACE, FreeSolv, Lipophilicity')
    parser.add_argument('--exp', type=str, default='All',
                       choices=['AEG', 'REG', 'Dual', 'All'],
                       help='实验类型: AEG, REG, Dual, All')
    parser.add_argument('--gpu', type=str, default='cuda:0',
                       help='GPU设备')
    parser.add_argument('--pretrained', type=str, default=None,
                       help='预训练模型路径(相对于ckpt目录)')
    return parser.parse_args()


def main():
    args = parse_args()

    # 预训练模型路径
    pretrained_paths = {
        'AEG': 'exp2_pretrain_AEG',
        'REG': 'exp2_pretrain_REG',
        'Dual': 'exp2_pretrain_Dual'
    }

    # 任务配置
    task_configs = {
        'BBBP': {
            'task': 'classification',
            'data_path': 'data/bbbp.csv',
            'target': 'p_np',
            'num_workers': 4,
            'valid_size': 0.1,
            'test_size': 0.1,
            'splitting': 'scaffold'
        },
        'BACE': {
            'task': 'classification',
            'data_path': 'data/bace.csv',
            'target': 'Class',
            'num_workers': 4,
            'valid_size': 0.1,
            'test_size': 0.1,
            'splitting': 'scaffold'
        },
        'FreeSolv': {
            'task': 'regression',
            'data_path': 'data/freesolv.csv',
            'target': 'freesolv',
            'num_workers': 4,
            'valid_size': 0.1,
            'test_size': 0.1,
            'splitting': 'scaffold'
        },
        'Lipophilicity': {
            'task': 'regression',
            'data_path': 'data/lipophilicity.csv',
            'target': 'exp',
            'num_workers': 4,
            'valid_size': 0.1,
            'test_size': 0.1,
            'splitting': 'scaffold'
        }
    }

    # 通用配置 - 与原版 config_finetune.yaml 一致
    config = {
        'gpu': args.gpu,
        'batch_size': 64,
        'epochs': 50,
        'init_lr': 0.0005,
        'init_base_lr': 0.0001,
        'weight_decay': '1e-4',
        'log_every_n_steps': 50,
        'eval_every_n_epochs': 1,
        'use_class_weight': True,
        'model_type': 'dignn',
        'model': {
            'num_layer': 5,
            'emb_dim': 300,
            'feat_dim': 512,
            'drop_ratio': 0.3,
            'pool': 'mean'
        },
        'dataset': task_configs.get(args.task, task_configs['BBBP'])
    }

    results = {}

    # 确定要运行的实验
    if args.exp == 'All':
        experiments = ['AEG', 'REG', 'Dual']
    else:
        experiments = [args.exp]

    # 运行实验
    for exp in experiments:
        print(f"\n{'#'*60}")
        print(f"Running Experiment: {exp} on {args.task}")
        print(f"{'#'*60}")

        finetuner = FineTune_Exp2(
            config=config,
            task=args.task,
            exp_mode=exp,
            pretrained_path=pretrained_paths.get(exp)
        )
        best_metric = finetuner.train()
        results[exp] = best_metric

    # 汇总结果
    print(f"\n{'='*60}")
    print(f"实验2 汇总结果 - {args.task}")
    print(f"{'='*60}")
    for exp, metric in results.items():
        print(f"{exp}: {metric:.4f}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
