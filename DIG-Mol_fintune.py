import os
import argparse
import json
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
from sklearn.metrics import roc_auc_score, mean_squared_error, mean_absolute_error, precision_recall_curve, auc, r2_score
from sklearn.metrics import roc_curve, auc, confusion_matrix
import seaborn as sns
from dataset.dataset_test import DualGraphDatasetWrapper
from utils.reproducibility import file_sha256, save_run_metadata, seed_run
import matplotlib.pyplot as plt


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


class FineTune(object):
    def __init__(self, dataset, config):
        self.config = config
        self.device = self._get_device()

        current_time = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        dir_name = current_time + '_' + config['task_name'] + '_' + config['dataset']['target']
        log_dir = os.path.join('finetune', dir_name)
        self.writer = SummaryWriter(log_dir=log_dir)

        self.dataset = dataset
        self.use_class_weight = False
        self.class_weights = None
        self.roc_info = None  # 用于存储 ROC 曲线数据

        if config['dataset']['task'] == 'classification':
            # 检查是否启用类别权重
            if config.get('use_class_weight', True):
                self.criterion = None
                self.use_class_weight = True
            else:
                self.criterion = nn.CrossEntropyLoss()
        elif config['dataset']['task'] == 'regression':
            if self.config["task_name"] in ['qm7', 'qm8', 'qm9']:
                self.criterion = nn.L1Loss()
            else:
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
        train_loader, valid_loader, test_loader = self.dataset.get_data_loaders()

        self.normalizer = None

        # 回归任务使用 Z-score 标准化
        if self.config['dataset']['task'] == 'regression':
            labels = []
            for d in train_loader:
                labels.append(d.y)
            labels = torch.cat(labels)
            self.normalizer = Normalizer(labels)
            print(f"Normalizer stats - mean: {self.normalizer.mean:.4f}, std: {self.normalizer.std:.4f}, shape: {labels.shape}")

        if self.config['model_type'] == 'dignn':
            from models.dignn_fintune import DIGNN
            model = DIGNN(self.config['dataset']['task'], **self.config["model"]).to(self.device)
            model = self._load_pre_trained_weights(model)
        elif self.config['model_type'] == 'gin':
            from models.ginet_finetune import GINet
            model = GINet(self.config['dataset']['task'], **self.config["model"]).to(self.device)
            model = self._load_pre_trained_weights(model)
        elif self.config['model_type'] == 'gcn':
            from models.gcn_finetune import GCN
            model = GCN(self.config['dataset']['task'], **self.config["model"]).to(self.device)
            model = self._load_pre_trained_weights(model)

        # 计算类别权重（用于处理类别不平衡）
        self.class_weights = None
        if self.use_class_weight:
            all_labels = []
            for d in train_loader:
                all_labels.extend(d.y.cpu().numpy().flatten().tolist())
            all_labels = np.array(all_labels)
            unique, counts = np.unique(all_labels, return_counts=True)
            weights = np.ones(2)
            weights[unique] = len(all_labels) / (len(unique) * counts)
            self.class_weights = torch.FloatTensor(weights)
            print(f"Class weights: {dict(zip(unique, weights))}")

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
            weight_decay=float(self.config['weight_decay'])
        )

        model_checkpoints_folder = os.path.join(self.writer.log_dir, 'checkpoints')
        save_run_metadata(model_checkpoints_folder, self.config, self.device, {
            **self.dataset.split_info,
            'pretrained_checkpoint': self.pretrained_checkpoint,
            'normalizer': {key: value.item() for key, value in self.normalizer.state_dict().items()}
            if self.normalizer else None,
            'class_weights': self.class_weights.tolist() if self.class_weights is not None else None,
        })

        n_iter = 0
        valid_n_iter = 0
        best_valid_loss = np.inf
        best_valid_rgr = np.inf
        best_valid_cls = -np.inf

        for epoch_counter in range(self.config['epochs']):
            model.train()
            for bn, data in enumerate(train_loader):
                labels = data.y.flatten().cpu().numpy()
                optimizer.zero_grad()
                data = data.to(self.device)
                loss = self._step(model, data, n_iter)

                if n_iter % self.config['log_every_n_steps'] == 0:
                    self.writer.add_scalar('train_loss', loss, global_step=n_iter)
                    print(epoch_counter, bn, loss.item())

                loss.backward()
                optimizer.step()
                n_iter += 1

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

                self.writer.add_scalar('validation_loss', valid_loss, global_step=valid_n_iter)
                valid_n_iter += 1

        self._test(model, test_loader)
        self.writer.close()

    def _load_pre_trained_weights(self, model):
        run = self.config.get('fine_tune_from')
        self.pretrained_checkpoint = None
        verify = self.config.get('require_benchmark_exclusion', False)
        if run in (None, 'None'):
            if verify:
                raise ValueError('Benchmark exclusion verification requires a pretrained checkpoint.')
            return model
        checkpoints_folder = os.path.join('./ckpt', run, 'checkpoints')
        path = os.path.join(checkpoints_folder, 'model.pth')
        if verify:
            with open(os.path.join(checkpoints_folder, 'data_split.json'), encoding='utf-8') as manifest:
                excluded = json.load(manifest)['excluded_benchmarks_sha256']
            if self.dataset.split_info['data_sha256'] not in excluded.values():
                raise ValueError('This benchmark CSV was not registered for exclusion during pretraining.')
        state_dict = torch.load(path, map_location=self.device)
        model.load_my_state_dict(state_dict)
        self.pretrained_checkpoint = {'path': path, 'sha256': file_sha256(path)}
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

            if num_data == 0:
                raise ValueError("验证集无有效数据，请检查数据路径和预处理逻辑")
            valid_loss /= num_data

        model.train()

        labels = np.array(labels)
        predictions = np.array(predictions)

        if self.config['dataset']['task'] == 'regression':
            predictions = np.array(predictions)
            labels = np.array(labels)
            if self.config['task_name'] in ['qm7', 'qm8', 'qm9']:
                mae = mean_absolute_error(labels, predictions)
                print('Validation loss:', valid_loss, 'MAE:', mae)
                return valid_loss, mae
            else:
                mse = mean_squared_error(labels, predictions)
                rmse = np.sqrt(mse)
                print('Validation loss:', valid_loss, 'RMSE:', rmse)
                return valid_loss, rmse

        elif self.config['dataset']['task'] == 'classification':
            predictions = np.array(predictions)
            labels = np.array(labels)
            # 检查是否有多个类别，避免 roc_auc 计算错误
            unique_labels = np.unique(labels)
            if len(unique_labels) > 1:
                roc_auc = roc_auc_score(labels, predictions[:, 1])
                print('Validation loss:', valid_loss, 'ROC AUC:', roc_auc)
                return valid_loss, roc_auc
            else:
                # 如果只有一个类别，使用 loss 作为代理指标（loss越小越好）
                print(f'Warning: Only one class in validation set. Using loss as proxy.')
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
            print("R2 score: ", r2)

            if self.config['task_name'] in ['qm7', 'qm8', 'qm9']:
                self.mae = mean_absolute_error(labels, predictions)
                metric_str = "MAE"
                metric_val = self.mae
                print('Test loss:', test_loss, 'Test MAE:', self.mae)
            else:
                mse = mean_squared_error(labels, predictions)
                self.rmse = np.sqrt(mse)
                metric_str = "RMSE"
                metric_val = self.rmse
                print('Test loss:', test_loss, 'Test RMSE:', self.rmse)

            # 回归结果散点图（所有回归任务）
            plt.figure(figsize=(7, 6))
            plt.scatter(labels, predictions, alpha=0.6, color='#6495ED',
                       edgecolors='b', linewidth=0.5, label='Data points')

            data_min = min(labels.min(), predictions.min())
            data_max = max(labels.max(), predictions.max())
            buffer = (data_max - data_min) * 0.05
            limit_min = data_min - buffer
            limit_max = data_max + buffer

            plt.plot([limit_min, limit_max], [limit_min, limit_max],
                    color='gray', linestyle='--', linewidth=1.5,
                    label='Perfect prediction')

            plt.xlim(limit_min, limit_max)
            plt.ylim(limit_min, limit_max)
            plt.grid(True, which='major', linestyle='-', alpha=0.3)

            text_str = f'$\\mathbf{{{metric_str} = {metric_val:.3f}}}$'
            plt.text(0.05, 0.95, text_str, transform=plt.gca().transAxes,
                    fontsize=12, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))

            target_name = self.config['dataset']['target']
            plt.xlabel(f'True {target_name}', fontsize=12)
            plt.ylabel(f'Predicted {target_name}', fontsize=12)
            plt.title(f'{self.config["task_name"]} Regression Results', fontsize=14)

            save_path = os.path.join(self.writer.log_dir, 'regression_scatter.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Regression plot saved to {save_path}")
            plt.close()

        elif self.config['dataset']['task'] == 'classification':
            predictions = np.array(predictions)
            labels = np.array(labels)
            # ========== 绘制 ROC 曲线 ==========
            # 检查是否有多个类别
            unique_labels = np.unique(labels)
            if len(unique_labels) > 1:
                fpr, tpr, thresholds = roc_curve(labels, predictions[:, 1])
                self.roc_auc = roc_auc_value = roc_auc_score(labels, predictions[:, 1])

                # 存储 ROC 数据用于多任务绘图
                self.roc_info = {
                    'fpr': fpr,
                    'tpr': tpr,
                    'auc': roc_auc_value,
                    'labels': labels,
                    'predictions': predictions[:, 1]
                }

                plt.figure(figsize=(8, 6))
                plt.plot(fpr, tpr, color='#2E86AB', lw=2,
                         label=f'ROC curve (AUC = {roc_auc_value:.4f})')
                plt.plot([0, 1], [0, 1], color='gray', lw=1.5, linestyle='--', label='Random classifier')
                plt.xlim([0.0, 1.0])
                plt.ylim([0.0, 1.05])
                plt.xlabel('False Positive Rate', fontsize=12)
                plt.ylabel('True Positive Rate', fontsize=12)
                plt.title(f'{self.config["task_name"]} ROC Curve', fontsize=14)
                plt.legend(loc='lower right', fontsize=11)
                plt.grid(True, alpha=0.3)

                save_path = os.path.join(self.writer.log_dir, 'roc_curve.png')
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"ROC curve saved to {save_path}")
                plt.close()
            else:
                self.roc_auc = float('nan')
                self.roc_info = None
            print('Test loss:', test_loss, 'Test ROC AUC:', self.roc_auc)

            # ========== 绘制混淆矩阵 ==========
            pred_labels = (predictions[:, 1] > 0.5).astype(int)
            cm = confusion_matrix(labels, pred_labels, labels=[0, 1])

            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                        xticklabels=['Negative', 'Positive'],
                        yticklabels=['Negative', 'Positive'],
                        annot_kws={'size': 16})
            plt.xlabel('Predicted', fontsize=12)
            plt.ylabel('Actual', fontsize=12)
            plt.title(f'{self.config["task_name"]} Confusion Matrix', fontsize=14)

            # 计算 Accuracy, Precision, Recall, F1
            tn, fp, fn, tp = cm.ravel()
            accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

            metric_text = f'Acc: {accuracy:.4f}\nPre: {precision:.4f}\nRec: {recall:.4f}\nF1: {f1:.4f}'
            plt.text(0.65, 0.55, metric_text, transform=plt.gca().transAxes,
                    fontsize=11, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

            save_path = os.path.join(self.writer.log_dir, 'confusion_matrix.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrix saved to {save_path}")
            plt.close()


def main(config):
    seed_run(config.get('seed', 42))
    dataset = DualGraphDatasetWrapper(config['batch_size'], **config['dataset'])
    fine_tune = FineTune(dataset, config)
    fine_tune.train()

    if config['dataset']['task'] == 'classification':
        return fine_tune.roc_auc, fine_tune.writer.log_dir, fine_tune.roc_info
    if config['dataset']['task'] == 'regression':
        if config['task_name'] in ['qm7', 'qm8', 'qm9']:
            return fine_tune.mae, fine_tune.writer.log_dir, None
        else:
            return fine_tune.rmse, fine_tune.writer.log_dir, None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config_finetune.yaml')
    args = parser.parse_args()
    with open(args.config, encoding='utf-8') as source:
        config = yaml.safe_load(source)

    if config['task_name'] == 'BBBP':
        config['dataset']['task'] = 'classification'
        config['dataset']['data_path'] = 'data/bbbp.csv'
        target_list = ["p_np"]
    elif config['task_name'] == 'Tox21':
        config['dataset']['task'] = 'classification'
        config['dataset']['data_path'] = 'data/tox21.csv'
        target_list = [
            "NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER", "NR-ER-LBD",
            "NR-PPAR-gamma", "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53"
        ]
    elif config['task_name'] == 'ClinTox':
        config['dataset']['task'] = 'classification'
        config['dataset']['data_path'] = 'data/clintox.csv'
        target_list = ['CT_TOX', 'FDA_APPROVED']
    elif config['task_name'] == 'HIV':
        config['dataset']['task'] = 'classification'
        config['dataset']['data_path'] = 'data/HIV.csv'
        target_list = ["HIV_active"]
    elif config['task_name'] == 'BACE':
        config['dataset']['task'] = 'classification'
        config['dataset']['data_path'] = 'data/bace.csv'
        target_list = ["Class"]
    elif config['task_name'] == 'SIDER':
        config['dataset']['task'] = 'classification'
        config['dataset']['data_path'] = 'data/sider.csv'
        target_list = [
            "Hepatobiliary disorders", "Metabolism and nutrition disorders", "Product issues",
            "Eye disorders", "Investigations", "Musculoskeletal and connective tissue disorders",
            "Gastrointestinal disorders", "Social circumstances", "Immune system disorders",
            "Reproductive system and breast disorders",
            "Neoplasms benign, malignant and unspecified (incl cysts and polyps)",
            "General disorders and administration site conditions", "Endocrine disorders",
            "Surgical and medical procedures", "Vascular disorders",
            "Blood and lymphatic system disorders", "Skin and subcutaneous tissue disorders",
            "Congenital, familial and genetic disorders", "Infections and infestations",
            "Respiratory, thoracic and mediastinal disorders", "Psychiatric disorders",
            "Renal and urinary disorders", "Pregnancy, puerperium and perinatal conditions",
            "Ear and labyrinth disorders", "Cardiac disorders",
            "Nervous system disorders", "Injury, poisoning and procedural complications"
        ]
    elif config['task_name'] == 'MUV':
        config['dataset']['task'] = 'classification'
        config['dataset']['data_path'] = 'data/muv/muv.csv'
        target_list = [
            'MUV-692', 'MUV-689', 'MUV-846', 'MUV-859', 'MUV-644', 'MUV-548', 'MUV-852',
            'MUV-600', 'MUV-810', 'MUV-712', 'MUV-737', 'MUV-858', 'MUV-713', 'MUV-733',
            'MUV-652', 'MUV-466', 'MUV-832'
        ]
    elif config['task_name'] == 'FreeSolv':
        config['dataset']['task'] = 'regression'
        config['dataset']['data_path'] = 'data/freesolv.csv'
        target_list = ["freesolv"]
    elif config["task_name"] == 'ESOL':
        config['dataset']['task'] = 'regression'
        config['dataset']['data_path'] = 'data/esol.csv'
        target_list = ["logSolubility"]
    elif config["task_name"] == 'Lipo':
        config['dataset']['task'] = 'regression'
        config['dataset']['data_path'] = 'data/lipophilicity.csv'
        target_list = ["exp"]
    elif config["task_name"] == 'qm7':
        config['dataset']['task'] = 'regression'
        config['dataset']['data_path'] = 'data/qm7.csv'
        target_list = ["u0_atom"]
    elif config["task_name"] == 'qm8':
        config['dataset']['task'] = 'regression'
        config['dataset']['data_path'] = 'data/qm8.csv'
        target_list = [
            "E1-CC2", "E2-CC2", "f1-CC2", "f2-CC2", "E1-PBE0", "E2-PBE0",
            "f1-PBE0", "f2-PBE0", "E1-CAM", "E2-CAM", "f1-CAM", "f2-CAM"
        ]
    elif config["task_name"] == 'qm9':
        config['dataset']['task'] = 'regression'
        config['dataset']['data_path'] = 'data/qm9.csv'
        target_list = ['mu', 'alpha', 'homo', 'lumo', 'gap', 'r2', 'zpve', 'cv']
    else:
        raise ValueError('Undefined downstream task!')

    print(config)

    results_list = []
    save_dir = None

    # 用于存储多任务 ROC 曲线数据
    roc_data_list = []

    for target in target_list:
        config['dataset']['target'] = target
        result, log_dir, roc_info = main(config)
        save_dir = log_dir
        results_list.append([target, result])

        # 收集 ROC 数据用于多任务绘图
        if roc_info is not None:
            roc_data_list.append({
                'target': target,
                'fpr': roc_info['fpr'],
                'tpr': roc_info['tpr'],
                'auc': roc_info['auc']
            })

    df = pd.DataFrame(results_list)
    df.to_csv(
        os.path.join(save_dir, '{}_{}_finetune.csv'.format(
            config['fine_tune_from'], config['task_name'])),
        mode='a', index=False, header=False
    )

    # ========== 绘制多任务 ROC 曲线 ==========
    if len(roc_data_list) > 1:
        plt.figure(figsize=(10, 8))

        # 使用颜色映射
        colors = plt.cm.tab20(np.linspace(0, 1, len(roc_data_list)))

        for i, roc_data in enumerate(roc_data_list):
            plt.plot(roc_data['fpr'], roc_data['tpr'], color=colors[i],
                     lw=2, label=f"{roc_data['target']} (AUC = {roc_data['auc']:.4f})")

        plt.plot([0, 1], [0, 1], color='gray', lw=1.5, linestyle='--', label='Random classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title(f'{config["task_name"]} Multi-task ROC Curves', fontsize=14)
        plt.legend(loc='lower right', fontsize=9, ncol=1, bbox_to_anchor=(1.0, 0.0))
        plt.grid(True, alpha=0.3)

        save_path = os.path.join(save_dir, 'multi_task_roc_curves.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Multi-task ROC curves saved to {save_path}")
        plt.close()

        # 计算平均 AUC
        mean_auc = np.mean([d['auc'] for d in roc_data_list])
        print(f"Mean AUC across all tasks: {mean_auc:.4f}")
