# KeCD reproducibility

## Proposed Methods text for the revised evaluation

We parse SMILES with RDKit and discard invalid or empty molecules. For ZINC15 pretraining, we use the canonical non-isomeric SMILES of each molecule as its identity. We exclude identities that occur anywhere in the downstream benchmark CSVs, including rows with missing labels, and keep the first occurrence of each remaining identity. The original SMILES supplies the graph input. This identity rule ignores stereochemistry and isotope labels while retaining tautomer forms and disconnected salt components. Exclusion across pretraining and downstream datasets operates at the molecular identity level. The cleaned pretraining pool is shuffled using the run seed, and the first \(\lfloor 0.10N\rfloor\) rows are assigned to pretraining validation. The remaining rows are used for pretraining. Both pretraining loaders drop the incomplete final batch because NT-Xent in this implementation takes a fixed batch size.

For each downstream endpoint, we discard molecules without a finite label for that endpoint and keep labeled records in source order. We compute Bemis–Murcko scaffolds with chirality disabled and assign whole scaffold groups to approximately 80% training, 10% validation, and 10% test. Acyclic molecules share the empty scaffold group. Groups are sorted by decreasing size, with ties broken by decreasing first retained row index, then assigned greedily against the cumulative 80% and 90% limits. If a requested partition is empty, we move a whole scaffold group and fail if there are too few distinct scaffolds to form the partitions. Replicate labeled rows can remain in the dataset and share a scaffold partition. With fixed data bytes and the same RDKit version, split membership is independent of the training seed. The published split manifest should identify the exact benchmark rows used for each endpoint.

KeCD builds three pretraining views from each SMILES. The full graph uses atomic number, total degree, formal charge, hybridization, and aromaticity, with the atom vector padded to 273 entries. The two simplified graphs use atomic number, total degree, and formal charge, concatenated with either 123 elemental attributes or 118 elemental relations. The supplied attribute table stores a 118-entry elemental identity prefix before the 123-entry attribute block. We verify the prefix and use the attribute block. The simplified bond vector encodes single, double, triple, aromatic, or other bond type. Each chemical bond yields two directed edges, with each edge feature vector including the source atom features. Fine-tuning uses the attribute-augmented simplified graph. The elemental tables are fixed inputs keyed by element symbol and are shared across partitions.

For regression, the training labels supply the mean and sample standard deviation for z-score normalization. We return predictions to the original target scale before computing errors. QM9 HOMO, LUMO, gap and zero-point vibrational energy are first multiplied by 27.211386246 as specified in the loader. For classification, the training labels supply the inverse-frequency class weights. We select the pretraining checkpoint by minimum validation contrastive loss and the fine-tuned checkpoint by maximum validation ROC AUC for classification, minimum MAE for QM datasets, or minimum RMSE for other regression datasets. The classification code uses validation cross-entropy loss for checkpoint selection when the validation set contains a single class. The test partition is evaluated after loading the selected checkpoint.

## Reference configuration

The settings below are for reruns with the revised code. The effective YAML files are saved with each run.

| Setting | Pretraining | Fine-tuning |
| --- | --- | --- |
| Seed | 42 | 42, applied separately before each endpoint |
| Backbone | DIGNN, 5 layers, 300 hidden channels, 512 graph features, mean pooling | Same |
| Dropout | 0.4 | 0.3 |
| Optimizer | Adam, learning rate 0.0005, weight decay 0.0001 | Adam, encoder learning rate 0.0001, prediction head learning rate 0.0005, weight decay 0.000001 |
| Batch size / epochs | 256 / 80 | 64 / 50 |
| Loader workers | 12 | 4 |
| Learning-rate schedule | Fixed initial rate for 10 epochs, then cosine annealing to 0 | Fixed |
| Objective | Cosine NT-Xent, temperature 0.5. Eight loss terms with weight 0.5 each. | Class-weighted cross-entropy, L1 loss for QM targets, MSE for other regression targets |
| Momentum teachers | Two teachers initialized from the online encoder, EMA decay 0.8 after every optimizer step | — |
| Output head | Two linear layers with ReLU, 512 → 512 → 256 | Linear 512 → 256, ReLU, dropout, then linear 256 → 2 logits or 1 scalar |
| Validation frequency | Every epoch | Every epoch |
| Precision and clipping | FP32, no gradient clipping | FP32, no gradient clipping |

Both stages use Adam with betas (0.9, 0.999) and epsilon 0.00000001. Seed 42 initializes Python, NumPy, and PyTorch, including CUDA when available. PyTorch's DataLoader seeds its workers from the seeded process. cuDNN benchmarking is disabled and its deterministic mode is enabled. Bitwise agreement depends on software versions, devices, and GPU reductions. For multiple runs, set `seed` in the YAML for each run and use a distinct pretraining `logtime`. Set `fine_tune_from` to that run name. Record which checkpoints were reused across fine-tuning seeds if reporting variability across runs.

## Running the code

The GitHub source release requires two local data files. Place the reference ZINC15 CSV from the [KCL project](https://github.com/ZJU-Fangyin/KCL) at `KCL-main/data/raw/zinc15_250K_2D.csv` and the benchmark CSV with header `smiles,mu,...` at `data/qm9.csv` before running the default protocol.

Run from the project root. The CPU smoke tests use Python 3.12.6 with PyTorch 2.4.1+cpu, torchvision 0.19.1, PyTorch Geometric 2.7.0, torch-scatter 2.1.2+pt24cpu, torch-sparse 0.6.18+pt24cpu, RDKit 2025.9.1, NumPy 2.2.6, pandas 2.2.2, SciPy 1.14.1, scikit-learn 1.9.1, PyYAML 6.0.2, TensorBoard 2.19.0, Matplotlib 3.9.2, seaborn 0.13.2, and NetworkX 3.3. Use PyTorch, torchvision, torch-scatter, and torch-sparse builds for the same backend. Both configs select CUDA 0 when available. Set `gpu: cpu` to force CPU execution.

The reference configuration uses the ZINC15 CSV under the bundled KCL snapshot. Select a benchmark with `task_name` in `config_finetune.yaml`. The default is `Lipo`.

```text
python DIG-Mol.py --config config.yaml
python DIG-Mol_fintune.py --config config_finetune.yaml
```

To use the archived pretraining input for a revised run, first restore `data/zinc15_250K_new123.csv` with its original header and row order. Use the following pretraining command and the same fine-tuning command above.

```text
python DIG-Mol.py --config config.yaml --data-path data/zinc15_250K_new123.csv
```

The pretraining configuration lists the ten available benchmark CSVs to exclude. Add the actual benchmark CSV to `dataset.exclude_benchmarks` before pretraining when evaluating an additional benchmark. With `require_benchmark_exclusion: true`, fine-tuning checks that the benchmark CSV's SHA-256 appears among the exclusions in the selected pretraining run. The pretraining script requires fresh initialization when benchmark exclusion is enabled so the resulting weights have traceable input data.

In the local preprocessing audit, the bundled ZINC15 input contained 250,000 records. The pipeline removed 5 benchmark overlaps and 442 duplicate records. All records parsed successfully. The 249,553 retained molecules yield 224,598 training and 24,955 validation records before batch trimming. The downstream audit found disjoint scaffold sets for one endpoint in each of the ten bundled benchmarks. FreeSolv retained 513 training, 64 validation, and 65 test records. BBBP retained 1,631 training, 204 validation, and 204 test records.

Pretraining writes to `ckpt/<logtime>/checkpoints/`. Fine-tuning writes to a separate timestamped directory under `finetune/` for each endpoint. Each checkpoint directory includes the effective `config.yaml` and a `data_split.json` with seed, dependency versions, device, SHA-256 hashes of input CSV and knowledge tables, and exact sorted partition membership. Membership values are zero-based records after the CSV header and before molecule or label filtering. Pretraining records counts for invalid, excluded, and duplicate rows. Fine-tuning records the initialization checkpoint hash and the applicable training-only normalization statistics or class weights.

## Historical results and code provenance

- The archived run `ckpt/20250105_1200_zhishi/checkpoints/config.yaml` records temperature **0.1** and references `data/zinc15_250K_new123.csv`. The revised reference config uses **0.5**, the value in the active configuration before the revision. Checkpoints and results should cite their own configs.
- The original pretraining CSV, its subset-generation record, seeds used for the reported results, and the original split manifests were unavailable in the workspace. The earlier reviewer response describes a 249,952-molecule corpus and a largest-scaffold size rule, which cannot be checked against the original input here. Seed 42 and the bundled KCL CSV are documented reference inputs. The bundled CSV's equivalence to the original corpus is unverified.
- The earlier reviewer response describes a three-layer Softplus head. The active fine-tuning implementation uses the two-layer ReLU head documented above. The revised code also fixes the elemental table lookup and makes the two EMA teachers track the encoder that the optimizer updates. Use fresh runs to associate results with this revised protocol.
- Implementation locations are [pretraining](DIG-Mol.py), [fine-tuning](DIG-Mol_fintune.py), [pretraining data preparation](dataset/datasetchange.py), [molecule identity](dataset/molecule_identity.py), [downstream preprocessing and splits](dataset/dataset_test.py), [graph features](dataset/datasets.py), and [run metadata](utils/reproducibility.py).

## Draft response to the reviewer

We have expanded the experimental protocol to specify how we validate SMILES and labels, construct molecular graphs, assign entire scaffold groups to downstream partitions, and screen the pretraining corpus for benchmark overlap. We also describe how training labels determine regression normalization and classification weights, and how validation metrics determine checkpoint selection. The accompanying code and configurations provide the hyperparameters and a reference seed of 42. Each run saves the effective settings, input checksums, software versions, and the exact source records assigned to each split. The archived input and seed records for the historical results are unavailable in the current workspace, so the documentation identifies which settings apply to the revised runs and which historical details remain unverified.
