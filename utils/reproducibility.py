import hashlib
import importlib.metadata
import json
import platform
import random
from pathlib import Path

import numpy as np
import torch
import yaml


def seed_run(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def file_sha256(path):
    with open(path, 'rb') as source:
        digest = hashlib.sha256()
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def save_run_metadata(folder, config, device, split_info):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    packages = ('torch', 'torch-geometric', 'torch-scatter', 'torch-sparse',
                'torchvision', 'networkx', 'rdkit', 'numpy',
                'pandas', 'scipy', 'scikit-learn', 'PyYAML', 'tensorboard',
                'matplotlib', 'seaborn')
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    metadata = {
        'seed': config.get('seed', 42),
        'python': platform.python_version(),
        'platform': platform.platform(),
        'packages': versions,
        'device': str(device),
        'cuda': torch.version.cuda,
        'accelerator': torch.cuda.get_device_name(device) if str(device).startswith('cuda') else None,
        'element_tables_sha256': {
            path.name: file_sha256(path)
            for path in (Path(__file__).resolve().parents[1] / 'element').glob('ele_*.pkl')
            if path.name in ('ele_feat.pkl', 'ele_rela.pkl')
        },
        **split_info,
    }
    (folder / 'data_split.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
