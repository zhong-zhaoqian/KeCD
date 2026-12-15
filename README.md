# KeCD

KeCD is a molecular property prediction framework based on knowledge-enhanced graph contrastive learning. During pretraining, it compares a full molecular graph with two simplified views that incorporate elemental attributes or relations. Two momentum teachers track the online encoder. Fine-tuning uses the attribute-augmented graph for molecular classification and regression.

## Quick start

The GitHub source release requires two local data files. Place the reference ZINC15 CSV from the [KCL project](https://github.com/ZJU-Fangyin/KCL) at `KCL-main/data/raw/zinc15_250K_2D.csv` and the benchmark CSV with header `smiles,mu,...` at `data/qm9.csv` before running the default protocol.

Clone the repository and install the dependencies listed in the [reproducibility guide](REPRODUCIBILITY.md#running-the-code). From the project root, run:

```bash
git clone https://github.com/zhong-zhaoqian/KeCD.git
cd KeCD
python DIG-Mol.py --config config.yaml
python DIG-Mol_fintune.py --config config_finetune.yaml
```

The default configuration uses seed `42`, the bundled ZINC15 reference input, and the lipophilicity benchmark. Select a different downstream benchmark with `task_name` in [config_finetune.yaml](config_finetune.yaml). Set `gpu: cpu` in both configurations for CPU execution.

## Data and evaluation

- [data/](data/) contains the downstream molecular benchmark CSVs. The default protocol also uses ZINC15 and QM9.
- [element/](element/) contains the fixed elemental feature and relation tables used to construct the knowledge-augmented views.
- [config.yaml](config.yaml) defines the pretraining run. The pipeline removes duplicate identities and screens the pretraining data against the configured benchmark CSVs.
- Downstream benchmarks use scaffold groups and a target split of 80% training, 10% validation, and 10% test. Each run records its effective settings, data hashes, and split membership.

The [reproducibility guide](REPRODUCIBILITY.md) includes graph preprocessing, hyperparameters, environment versions, leakage controls, and differences between the reference protocol and the historical run.

## Acknowledgments

The implementation builds on [DIG-Mol](https://github.com/ZeXingZ/DIG-Mol) and uses reference data from [KCL](https://github.com/ZJU-Fangyin/KCL).
