"""
实验1便捷运行脚本：简化图必要性验证

使用方法:
    python experiment1_run.py --task BBBP
    python experiment1_run.py --task FreeSolv
    python experiment1_run.py --task BBBP --exp Both
    python experiment1_run.py --task FreeSolv --exp Both
"""

import os
import sys
import argparse

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from experiment1_main import run_experiment1


def main():
    parser = argparse.ArgumentParser(description='Experiment 1: Simplified Graph Necessity Verification')
    parser.add_argument('--task', type=str, default='BBBP',
                        choices=['BBBP', 'FreeSolv'],
                        help='Task name')
    parser.add_argument('--exp', type=str, default='Both',
                        choices=['KeCD', 'FullKI', 'Both'],
                        help='Experiment type: KeCD (current), FullKI (control), Both')
    parser.add_argument('--knowledge', type=str, default='feat',
                        choices=['feat', 'rela'],
                        help='Knowledge type for FullKI: feat (attribute), rela (relation)')
    parser.add_argument('--gpu', type=str, default='cuda:0',
                        help='GPU device')
    parser.add_argument('--pretrained', type=str, default='20250105_1200_zhishi',
                        help='Pre-trained model path')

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
        }
    }

    task_config = task_configs[args.task]
    dataset_path = task_config['dataset']
    target = task_config['target']
    task_type = task_config['task_type']

    # 实验类型
    if args.exp == 'Both':
        experiment_types = ['KeCD', 'FullKI']
    else:
        experiment_types = [args.exp]

    print(f"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    EXPERIMENT 1: SIMPLIFIED GRAPH NECESSITY                  ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Research Question: Why mask atomic hybridization, chirality, aromaticity?   ║
║                                                                              ║
║  Experiments:                                                                 ║
║    1. KeCD (Current): Simplified Graph + Knowledge Injection                ║
║       - G_sim: 114-dim atom features (atomic_num, degree, charge)           ║
║       - + Knowledge: 237-dim (feat) or 232-dim (rela)                       ║
║                                                                              ║
║    2. Full Graph + KI (Control): Original Graph + Knowledge Injection       ║
║       - G_orl: 273-dim atom features (full features)                        ║
║       - + Knowledge: 396-dim (feat) or 391-dim (rela)                       ║
║                                                                              ║
║  Expected Interpretation:                                                   ║
║    If KeCD >= Full Graph+KI: Simplified graph avoids feature interference    ║
║    If KeCD < Full Graph+KI: Revise motivation (efficiency/generalization)    ║
╚══════════════════════════════════════════════════════════════════════════════╝
    """)

    print(f"\n>>> Task: {args.task}")
    print(f">>> Experiment: {', '.join(experiment_types)}")
    print(f">>> Dataset: {dataset_path}")
    print(f">>> Target: {target}")
    print(f">>> Task Type: {task_type}")
    print(f">>> Knowledge Type: {args.knowledge}")
    print(f">>> GPU: {args.gpu}")
    print(f">>> Pre-trained Model: {args.pretrained}")
    print()

    # 运行实验
    results = run_experiment1(
        config_path='config_finetune.yaml',
        task_name=args.task,
        dataset_path=dataset_path,
        target=target,
        task_type=task_type,
        experiment_types=experiment_types,
        knowledge_type=args.knowledge,
        fine_tune_from=args.pretrained
    )

    return results


if __name__ == "__main__":
    main()
