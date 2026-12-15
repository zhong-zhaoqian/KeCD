"""
实验1：简化图必要性验证 - 主实验脚本

审稿人质疑：凭什么要把原子杂化、手性、芳香性等特征mask掉？会不会损害性能？

实验设计:
1. KeCD (当前基线): Simplified Graph + Knowledge Injection
   - G_sim+feat: 237维原子特征 (114基础 + 123属性知识)
   - G_sim+rela: 232维原子特征 (114基础 + 118关系知识)

2. Full Graph + KI (对照组): Original Full Graph + Knowledge Injection
   - G_orl+feat: 396维原子特征 (273原始 + 123属性知识)
   - G_orl+rela: 391维原子特征 (273原始 + 118关系知识)

数据集: BBBP (分类), FreeSolv (回归)
评估指标:
- BBBP: ROC-AUC
- FreeSolv: RMSE

预期结果分析:
- 若 KeCD >= Full Graph+KI: 说明简化有效，避免冗余特征干扰
- 若 KeCD < Full Graph+KI: 修正动机，强调"计算效率"而非"避免干扰"
"""

import os
import sys
import shutil
import yaml
import argparse
import numpy as np
import pandas as pd
from datetime import datetime
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import (
    roc_auc_score, mean_squared_error, mean_absolute_error,
    r2_score, roc_curve, confusion_matrix
)
import seaborn as sns
import matplotlib.pyplot as plt

# 添加项目路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from experiment1_full_graph_dataset import FullGraphDatasetWrapper
from models.dignn_fintune_fullki import DIGNN_FullKI


def _save_config_file(model_checkpoints_folder, config):
    if not os.path.exists(model_checkpoints_folder):
        os.makedirs(model_checkpoints_folder)
        # 保存配置
        with open(os.path.join(model_checkpoints_folder, 'config.yaml'), 'w') as f:
            yaml.dump(config, f)


class Normalizer(object):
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


class Experiment1Runner:
    """
    实验1：简化图必要性验证

    运行两种配置的微调实验:
    1. KeCD: Simplified Graph + Knowledge Injection
    2. Full Graph + KI: Original Full Graph + Knowledge Injection
    """

    def __init__(self, config, experiment_type='KeCD'):
        """
        Args:
            config: 配置字典
            experiment_type: 'KeCD' 或 'FullKI'
        """
        self.config = config
        self.experiment_type = experiment_type
        self.device = self._get_device()

        # 实验结果目录
        current_time = datetime.now().strftime('%b%d_%H-%M-%S')
        exp_name = f"Exp1_{experiment_type}_{config['task_name']}_{current_time}"
        log_dir = os.path.join('finetune', exp_name)
        self.writer = SummaryWriter(log_dir=log_dir)

        self.normalizer = None
        self.use_class_weight = config.get('use_class_weight', True)
        self.class_weights = None

        if config['dataset']['task'] == 'classification':
            self.criterion = None  # 使用 weighted cross entropy
        elif config['dataset']['task'] == 'regression':
            self.criterion = nn.MSELoss()

    def _get_device(self):
        if torch.cuda.is_available() and self.config['gpu'] != 'cpu':
            device = self.config['gpu']
            torch.cuda.set_device(device)
        else:
            device = 'cpu'
        print(f"Running on device: {device}")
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

    def _create_dataset(self):
        """创建数据集"""
        if self.experiment_type == 'KeCD':
            # 使用简化图数据集 (与预训练模型一致)
            from experiment1_simplified_dataset import SimplifiedGraphDatasetWrapper
            # 根据 knowledge_type 选择知识类型
            knowledge_type = self.config.get('knowledge_type', 'feat')
            return SimplifiedGraphDatasetWrapper(
                batch_size=self.config['batch_size'],
                num_workers=self.config['dataset']['num_workers'],
                valid_size=self.config['dataset']['valid_size'],
                test_size=self.config['dataset']['test_size'],
                data_path=self.config['dataset']['data_path'],
                task=self.config['dataset']['task'],
                target=self.config['dataset']['target'],
                splitting=self.config['dataset']['splitting'],
                knowledge_type=knowledge_type
            )
        elif self.experiment_type == 'FullKI':
            # 使用 Full Graph + Knowledge Injection 数据集
            # 根据 knowledge_type 选择知识类型
            knowledge_type = self.config.get('knowledge_type', 'feat')
            return FullGraphDatasetWrapper(
                batch_size=self.config['batch_size'],
                num_workers=self.config['dataset']['num_workers'],
                valid_size=self.config['dataset']['valid_size'],
                test_size=self.config['dataset']['test_size'],
                data_path=self.config['dataset']['data_path'],
                task=self.config['dataset']['task'],
                target=self.config['dataset']['target'],
                splitting=self.config['dataset']['splitting'],
                knowledge_type=knowledge_type
            )

    def _create_model(self):
        """创建模型"""
        if self.experiment_type == 'KeCD':
            from models.dignn_fintune import DIGNN
            model = DIGNN(
                self.config['dataset']['task'],
                **self.config["model"]
            ).to(self.device)
        elif self.experiment_type == 'FullKI':
            model = DIGNN_FullKI(
                self.config['dataset']['task'],
                **self.config["model"]
            ).to(self.device)

        return model

    def train(self):
        """运行训练"""
        print(f"\n{'='*60}")
        print(f"Running Experiment: {self.experiment_type}")
        print(f"Task: {self.config['task_name']}")
        print(f"Data: {self.config['dataset']['data_path']}")
        if self.experiment_type == 'FullKI':
            print(f"Knowledge Type: {self.config.get('knowledge_type', 'none')}")
        print(f"{'='*60}\n")

        # 创建数据集
        dataset = self._create_dataset()
        train_loader, valid_loader, test_loader = dataset.get_data_loaders()

        # 标准化器 (回归任务)
        self.normalizer = None
        if self.config['dataset']['task'] == 'regression':
            labels = []
            for d in train_loader:
                labels.append(d.y)
            labels = torch.cat(labels)
            self.normalizer = Normalizer(labels)
            print(f"Normalizer - mean: {self.normalizer.mean:.4f}, std: {self.normalizer.std:.4f}")

        # 创建模型
        model = self._create_model()

        # 可选：加载预训练权重
        if 'fine_tune_from' in self.config and self.config['fine_tune_from']:
            model = self._load_pre_trained_weights(model)

        # 计算类别权重
        self.class_weights = None
        if self.use_class_weight and self.config['dataset']['task'] == 'classification':
            all_labels = []
            for d in train_loader:
                all_labels.extend(d.y.cpu().numpy().flatten().tolist())
            all_labels = np.array(all_labels)
            unique, counts = np.unique(all_labels, return_counts=True)
            total = len(all_labels)
            weights = total / (len(unique) * counts)
            self.class_weights = torch.FloatTensor(weights)
            print(f"Class weights: {dict(zip(unique, weights))}")

        # 优化器
        layer_list = []
        for name, param in model.named_parameters():
            if 'pred_head' in name:
                layer_list.append(name)

        params = list(map(lambda x: x[1], list(filter(lambda kv: kv[0] in layer_list, model.named_parameters()))))
        base_params = list(
            map(lambda x: x[1], list(filter(lambda kv: kv[0] not in layer_list, model.named_parameters()))))

        optimizer = torch.optim.Adam(
            [{'params': base_params, 'lr': self.config['init_base_lr']},
             {'params': params}],
            self.config['init_lr'],
            weight_decay=eval(self.config['weight_decay'])
        )

        # 保存检查点
        model_checkpoints_folder = os.path.join(self.writer.log_dir, 'checkpoints')
        _save_config_file(model_checkpoints_folder, self.config)

        # 训练循环
        n_iter = 0
        valid_n_iter = 0
        best_valid_metric = np.inf if self.config['dataset']['task'] == 'regression' else 0
        best_metric_name = 'RMSE' if self.config['dataset']['task'] == 'regression' else 'ROC-AUC'
        patience_counter = 0

        for epoch_counter in range(self.config['epochs']):
            model.train()
            train_loss = 0.0
            train_samples = 0

            for bn, data in enumerate(train_loader):
                optimizer.zero_grad()
                data = data.to(self.device)
                loss = self._step(model, data, n_iter)

                if n_iter % self.config.get('log_every_n_steps', 50) == 0:
                    self.writer.add_scalar('train_loss', loss, global_step=n_iter)
                    print(f"Epoch {epoch_counter}, Batch {bn}, Loss: {loss.item():.4f}")

                loss.backward()
                optimizer.step()
                n_iter += 1
                train_loss += loss.item() * data.y.size(0)
                train_samples += data.y.size(0)

            train_loss /= train_samples

            # 验证
            if epoch_counter % self.config.get('eval_every_n_epochs', 1) == 0:
                valid_loss, valid_metric = self._validate(model, valid_loader)

                print(f"\nEpoch {epoch_counter}: Train Loss={train_loss:.4f}, "
                      f"Valid Loss={valid_loss:.4f}, Valid {best_metric_name}={valid_metric:.4f}")

                self.writer.add_scalar('validation_loss', valid_loss, global_step=valid_n_iter)
                self.writer.add_scalar(f'validation_{best_metric_name.lower()}', valid_metric, global_step=valid_n_iter)
                valid_n_iter += 1

                # 保存最佳模型
                is_best = False
                if self.config['dataset']['task'] == 'regression':
                    if valid_metric < best_valid_metric:
                        best_valid_metric = valid_metric
                        is_best = True
                else:
                    if valid_metric > best_valid_metric:
                        best_valid_metric = valid_metric
                        is_best = True

                if is_best:
                    torch.save(model.state_dict(), os.path.join(model_checkpoints_folder, 'model.pth'))
                    print(f">>> New best {best_metric_name}: {best_valid_metric:.4f}")
                    patience_counter = 0
                else:
                    patience_counter += 1

                # 早停
                if patience_counter >= self.config.get('early_stopping_patience', 15):
                    print(f"Early stopping at epoch {epoch_counter}")
                    break

        # 测试
        print(f"\n{'='*60}")
        print("Final Test Results")
        print(f"{'='*60}")
        test_results = self._test(model, test_loader)

        return test_results

    def _load_pre_trained_weights(self, model):
        """加载预训练权重"""
        try:
            checkpoints_folder = os.path.join('./ckpt', self.config['fine_tune_from'], 'checkpoints')
            state_dict = torch.load(
                os.path.join(checkpoints_folder, 'model.pth'),
                map_location=self.device
            )
            model.load_my_state_dict(state_dict)
            print("Loaded pre-trained model with success.")
        except FileNotFoundError:
            print("Pre-trained weights not found. Training from scratch.")
        return model

    def _validate(self, model, valid_loader):
        """验证"""
        predictions = []
        labels = []
        valid_loss = 0.0
        num_data = 0

        with torch.no_grad():
            model.eval()
            for bn, data in enumerate(valid_loader):
                data = data.to(self.device)
                __, pred = model(data)
                loss = self._step(model, data, bn)

                valid_loss += loss.item() * data.y.size(0)
                num_data += data.y.size(0)

                if self.config['dataset']['task'] == 'regression' and self.normalizer:
                    pred = self.normalizer.denorm(pred)
                    predictions.extend(pred.cpu().detach().numpy().flatten())
                else:
                    pred = F.softmax(pred, dim=-1)
                    predictions.extend(pred.cpu().detach().numpy())
                labels.extend(data.y.cpu().flatten().numpy())

        valid_loss /= num_data
        predictions = np.array(predictions)
        labels = np.array(labels)

        if self.config['dataset']['task'] == 'regression':
            mse = mean_squared_error(labels, predictions)
            rmse = np.sqrt(mse)
            return valid_loss, rmse
        else:
            roc_auc = roc_auc_score(labels, predictions[:, 1])
            return valid_loss, roc_auc

    def _test(self, model, test_loader):
        """测试"""
        model_path = os.path.join(self.writer.log_dir, 'checkpoints', 'model.pth')
        state_dict = torch.load(model_path, map_location=self.device)
        model.load_state_dict(state_dict)
        print("Loaded trained model with success.")

        predictions = []
        labels = []
        test_loss = 0.0
        num_data = 0

        with torch.no_grad():
            model.eval()
            for bn, data in enumerate(test_loader):
                data = data.to(self.device)
                __, pred = model(data)
                loss = self._step(model, data, bn)

                test_loss += loss.item() * data.y.size(0)
                num_data += data.y.size(0)

                if self.config['dataset']['task'] == 'regression' and self.normalizer:
                    pred = self.normalizer.denorm(pred)
                    predictions.extend(pred.cpu().detach().numpy().flatten())
                else:
                    pred = F.softmax(pred, dim=-1)
                    predictions.extend(pred.cpu().detach().numpy())
                labels.extend(data.y.cpu().flatten().numpy())

        test_loss /= num_data
        predictions = np.array(predictions)
        labels = np.array(labels)

        results = {'test_loss': test_loss}

        if self.config['dataset']['task'] == 'regression':
            mse = mean_squared_error(labels, predictions)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(labels, predictions)
            r2 = r2_score(labels, predictions)
            results.update({
                'RMSE': rmse,
                'MAE': mae,
                'R2': r2,
                'predictions': predictions,
                'labels': labels
            })
            print(f"Test Loss: {test_loss:.4f}")
            print(f"Test RMSE: {rmse:.4f}")
            print(f"Test MAE: {mae:.4f}")
            print(f"Test R2: {r2:.4f}")

            # 绘制散点图
            self._plot_regression_results(predictions, labels)

        else:
            roc_auc = roc_auc_score(labels, predictions[:, 1])
            results.update({
                'ROC-AUC': roc_auc,
                'predictions': predictions,
                'labels': labels
            })
            print(f"Test Loss: {test_loss:.4f}")
            print(f"Test ROC-AUC: {roc_auc:.4f}")

            # 绘制ROC曲线和混淆矩阵
            self._plot_classification_results(predictions, labels)

        return results

    def _plot_regression_results(self, predictions, labels):
        """绘制回归结果"""
        plt.figure(figsize=(10, 8))

        # 散点图
        plt.subplot(1, 2, 1)
        plt.scatter(labels, predictions, alpha=0.5)
        plt.plot([labels.min(), labels.max()], [labels.min(), labels.max()], 'r--', lw=2)
        plt.xlabel('True Values')
        plt.ylabel('Predictions')
        plt.title(f'Regression Results\nRMSE: {np.sqrt(mean_squared_error(labels, predictions)):.4f}')

        # 残差图
        plt.subplot(1, 2, 2)
        residuals = predictions - labels
        plt.scatter(predictions, residuals, alpha=0.5)
        plt.axhline(y=0, color='r', linestyle='--', lw=2)
        plt.xlabel('Predictions')
        plt.ylabel('Residuals')
        plt.title('Residual Plot')

        plt.tight_layout()
        plt.savefig(os.path.join(self.writer.log_dir, 'regression_results.png'), dpi=150)
        plt.close()
        print(f"Saved regression plot to {self.writer.log_dir}/regression_results.png")

    def _plot_classification_results(self, predictions, labels):
        """绘制分类结果"""
        plt.figure(figsize=(12, 5))

        # ROC曲线
        plt.subplot(1, 2, 1)
        fpr, tpr, _ = roc_curve(labels, predictions[:, 1])
        roc_auc = roc_auc_score(labels, predictions[:, 1])
        plt.plot(fpr, tpr, 'b-', label=f'ROC curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], 'r--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve')
        plt.legend()

        # 混淆矩阵
        plt.subplot(1, 2, 2)
        pred_labels = (predictions[:, 1] > 0.5).astype(int)
        cm = confusion_matrix(labels, pred_labels)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.title('Confusion Matrix')

        plt.tight_layout()
        plt.savefig(os.path.join(self.writer.log_dir, 'classification_results.png'), dpi=150)
        plt.close()
        print(f"Saved classification plot to {self.writer.log_dir}/classification_results.png")


def run_experiment1(config_path, task_name, dataset_path, target, task_type,
                    experiment_types=['KeCD', 'FullKI'],
                    knowledge_type='feat',
                    fine_tune_from='20250105_1200_zhishi'):
    """
    运行实验1的所有配置

    Args:
        config_path: 配置文件路径
        task_name: 任务名称 (如 'BBBP', 'FreeSolv')
        dataset_path: 数据集路径
        target: 目标列名
        task_type: 'classification' 或 'regression'
        experiment_types: 要运行的实验类型列表
        knowledge_type: 'feat' 或 'rela' (用于 FullKI)
        fine_tune_from: 预训练模型路径
    """
    # 加载配置
    with open(config_path, 'r') as f:
        base_config = yaml.safe_load(f)

    results = {}

    for exp_type in experiment_types:
        print(f"\n{'#'*60}")
        print(f"# Running Experiment: {exp_type}")
        print(f"# Task: {task_name}")
        print(f"# Dataset: {dataset_path}")
        print(f"{'#'*60}")

        # 配置实验
        config = base_config.copy()
        config['task_name'] = task_name
        config['dataset']['data_path'] = dataset_path
        config['dataset']['target'] = target
        config['dataset']['task'] = task_type
        config['fine_tune_from'] = fine_tune_from

        if exp_type == 'FullKI':
            config['knowledge_type'] = knowledge_type

        # 运行实验
        runner = Experiment1Runner(config, experiment_type=exp_type)
        result = runner.train()
        results[exp_type] = result

    # 汇总结果
    print(f"\n{'='*60}")
    print("EXPERIMENT 1 RESULTS SUMMARY")
    print(f"{'='*60}")
    print(f"Task: {task_name} ({task_type})")
    print(f"{'-'*60}")

    for exp_type, result in results.items():
        metric_name = 'RMSE' if task_type == 'regression' else 'ROC-AUC'
        metric_value = result.get(metric_name, result.get('test_loss'))
        print(f"{exp_type:15s}: {metric_name} = {metric_value:.4f}")

    print(f"{'='*60}")

    # 结果分析
    if 'KeCD' in results and 'FullKI' in results:
        metric_name = 'RMSE' if task_type == 'regression' else 'ROC-AUC'
        kecd_metric = results['KeCD'].get(metric_name)
        fullki_metric = results['FullKI'].get(metric_name)

        if task_type == 'regression':
            if kecd_metric <= fullki_metric:
                print(f"\n>>> CONCLUSION: KeCD ({kecd_metric:.4f}) <= FullKI ({fullki_metric:.4f})")
                print(">>> Simplified graph is effective - avoids feature interference")
            else:
                print(f"\n>>> CONCLUSION: KeCD ({kecd_metric:.4f}) > FullKI ({fullki_metric:.4f})")
                print(">>> Full graph performs better - consider revising motivation to emphasize")
                print(">>> 'computational efficiency' or 'generalization' instead of 'avoiding interference'")
        else:
            if kecd_metric >= fullki_metric:
                print(f"\n>>> CONCLUSION: KeCD ({kecd_metric:.4f}) >= FullKI ({fullki_metric:.4f})")
                print(">>> Simplified graph is effective - avoids feature interference")
            else:
                print(f"\n>>> CONCLUSION: KeCD ({kecd_metric:.4f}) < FullKI ({fullki_metric:.4f})")
                print(">>> Full graph performs better - consider revising motivation to emphasize")
                print(">>> 'computational efficiency' or 'generalization' instead of 'avoiding interference'")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Experiment 1: Simplified Graph Necessity Verification')
    parser.add_argument('--config', type=str, default='config_finetune.yaml',
                        help='Path to config file')
    parser.add_argument('--task', type=str, default='BBBP',
                        choices=['BBBP', 'FreeSolv', 'ESOL', 'BACE'],
                        help='Task name')
    parser.add_argument('--dataset', type=str, default='data/bbbp.csv',
                        help='Dataset path')
    parser.add_argument('--target', type=str, default='p_np',
                        help='Target column name')
    parser.add_argument('--task_type', type=str, default='classification',
                        choices=['classification', 'regression'],
                        help='Task type')
    parser.add_argument('--exp_type', type=str, default='FullKI',
                        choices=['KeCD', 'FullKI', 'Both'],
                        help='Experiment type')
    parser.add_argument('--knowledge', type=str, default='feat',
                        choices=['feat', 'rela'],
                        help='Knowledge type for FullKI')
    parser.add_argument('--pretrained', type=str, default='20250105_1200_zhishi',
                        help='Pre-trained model path')
    parser.add_argument('--gpu', type=str, default='cuda:0',
                        help='GPU device')

    args = parser.parse_args()

    # 任务配置
    task_configs = {
        'BBBP': {
            'dataset': 'data/bbbp.csv',
            'target': 'p_np',
            'task_type': 'classification'
        },
        'FreeSolv': {
            'dataset': 'data/freesolv.csv',
            'target': 'freesolv',
            'task_type': 'regression'
        },
        'ESOL': {
            'dataset': 'data/ESOL.csv',
            'target': 'measured log solubility in mols per litre',
            'task_type': 'regression'
        },
        'BACE': {
            'dataset': 'data/bace.csv',
            'target': 'pIC50',
            'task_type': 'regression'
        }
    }

    # 如果指定了 task，使用预定义配置
    if args.task in task_configs:
        task_config = task_configs[args.task]
        dataset_path = task_config['dataset']
        target = task_config['target']
        task_type = task_config['task_type']
    else:
        dataset_path = args.dataset
        target = args.target
        task_type = args.task_type

    # 确定实验类型
    if args.exp_type == 'Both':
        experiment_types = ['KeCD', 'FullKI']
    else:
        experiment_types = [args.exp_type]

    # 运行实验
    results = run_experiment1(
        config_path=args.config,
        task_name=args.task,
        dataset_path=dataset_path,
        target=target,
        task_type=task_type,
        experiment_types=experiment_types,
        knowledge_type=args.knowledge,
        fine_tune_from=args.pretrained
    )

    print("\nExperiment completed!")
