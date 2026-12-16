# RNALigSite

RNALigSite predicts RNA–small molecule interactions and nucleotide-level binding sites for a given ligand. This release supports two site-training protocols on the ROBIN and Biosensor random splits, using the same backbone and interaction objective.

| Protocol | Site supervision | Interaction and site outputs |
| --- | --- | --- |
| `weak` | Interaction labels only | The interaction ensemble also supplies the site scores. |
| `supervised` | HARIBOSS nucleotide labels after interaction pretraining | An interaction ensemble and a separately selected site checkpoint. |

## Installation

Install Python 3.11 or later. For GPU runs, install the [PyTorch build](https://pytorch.org/get-started/locally/) that matches your CUDA environment. Run the commands below from the repository root.

~~~bash
python -m pip install -r requirements.txt
python main.py --help
~~~

## Data

The preprocessed random splits and their matching HDF5 feature files are included below. The default commands use these files directly.

~~~text
data/
├── dataset/
│   ├── robin/robin_random/
│   │   ├── robin_random_train.csv
│   │   ├── robin_random_valid.csv
│   │   └── robin_random_test.csv
│   ├── biosensor/biosensor_random/
│   │   ├── biosensor_random_train.csv
│   │   ├── biosensor_random_valid.csv
│   │   └── biosensor_random_test.csv
│   └── hariboss/
│       ├── hariboss_train.csv
│       ├── hariboss_valid.csv
│       └── hariboss_test.csv
└── features/
    ├── ERNIE_2D_features.h5
    └── RhoFold_3D_features.h5
~~~

- CSV columns: `rna_sequence`, `sm_smiles` and `h5_indices`. ROBIN and Biosensor require a binary `label` column. HARIBOSS site training and evaluation use `binding_vector`, a JSON array with one binary value per nucleotide. The labels are read from train, validation and test in supervised mode, and from test in weak mode.
- The first entry of `h5_indices` identifies the matching row in both HDF5 files. The keys `s2d_triu` and `c3d_triu` store the row-wise upper triangle, including the diagonal.
- `RhoFold_3D_features.h5` stores RhoFold-derived nucleotide-pair scores under the legacy key `c3d_triu`. The RNA encoder uses these scores as edge weights. The ERNIE-RNA feature file supplies the stem mask used for weakly supervised site evaluation.
- Both protocols add HARIBOSS train as interaction positives and select interaction checkpoints on the selected dataset's validation split. The supervised protocol selects site checkpoints on HARIBOSS validation after removing rows that share a test PDB ID or an exact RNA–SMILES pair.

## Train and evaluate

Run the commands from the repository root. Choose the dataset with `--dataset` and the site-training protocol with `--supervision`. The default protocol is `weak`.

### Weak supervision

~~~bash
python main.py train --dataset robin --supervision weak
python main.py evaluate --dataset robin --supervision weak

python main.py train --dataset biosensor --supervision weak
python main.py evaluate --dataset biosensor --supervision weak
~~~

### Supervised two-stage training

~~~bash
python main.py train --dataset robin --supervision supervised
python main.py evaluate --dataset robin --supervision supervised

python main.py train --dataset biosensor --supervision supervised
python main.py evaluate --dataset biosensor --supervision supervised
~~~

The default device is the first visible CUDA GPU, or CPU when CUDA is unavailable. Use `--device cpu` or `--device cuda:1` to choose explicitly. If your environment cannot start data workers, use `--workers 0`.

For custom data locations, pass `--data-dir` and `--features-dir`. Paths are relative to the working directory. Run training before evaluation, or pass `--checkpoint-dir` to evaluate compatible checkpoints from an existing run of the same protocol. Evaluation supports the original random-split E5 checkpoint filenames.

## Outputs

| Protocol | Default run directory | Checkpoints per run |
| --- | --- | --- |
| Weak | `runs/robin_random/` or `runs/biosensor_random/` | 13 candidates |
| Supervised | `runs/robin_random_supervised/` or `runs/biosensor_random_supervised/` | 13 `best_interaction` and 13 `best_site` checkpoints |

Each run writes `train.log`, `evaluate.log` and `metrics.json` alongside its `checkpoints/` directory. The JSON report contains interaction test metrics, HARIBOSS site test metrics and the selected thresholds. To repeat training, choose a new `--run-dir` and pass it to both commands.

## Experimental protocol

1. Combine the interaction training split with HARIBOSS training pairs as additional positives. Cap the selected interaction dataset's negatives at ten per positive. The interaction stage uses only interaction labels in both protocols.
2. Build the RNA graph using RhoFold-derived edge weights for nucleotide pairs separated by at least 24 positions along the sequence. Encode the ligand with residual GINE layers and fuse the representations with a Transformer. Compute the interaction score from Log-Sum-Exp pooling of the nucleotide scores and an RNA–ligand matching score.
3. Train one candidate per LSE value from 4.0 to 10.0 in steps of 0.5. Keep the best validation average precision checkpoint for each value. Select up to five candidates by validation average precision, and set the interaction threshold by validation F1.
4. **Weak supervision.** Scale and smooth the nucleotide scores, apply the ERNIE-RNA stem mask, reuse the interaction ensemble weights and apply the fixed site threshold of 0.05.
5. **Supervised training.** For each LSE candidate, reload the best interaction checkpoint. Train the separate site head with class-weighted BCE on HARIBOSS train while the backbone stays frozen. Then unfreeze the final Transformer layer and continue training at a lower learning rate for that layer. Select the best site checkpoint by HARIBOSS validation AUPRC (AUC breaks ties) and choose its site threshold by validation F1. Evaluate the site head directly on HARIBOSS test. The interaction ensemble continues to use the original interaction checkpoints.

## Source layout

~~~text
RNALigSite/
├── main.py        # Command-line interface
├── config.py      # Defaults and dataset paths
├── data.py        # Split loading, RNA features and molecular graphs
├── model.py       # RNA and small-molecule model
├── modules.py     # Embeddings and multimodal Transformer
├── train.py       # Shared interaction objective and training loop
├── supervised.py  # Supervised site training and freeze/unfreeze
├── evaluate.py    # Candidate selection and test evaluation
├── metrics.py     # Focal loss, site postprocessing and metrics
├── runtime.py     # Seeding and logging
└── data/          # CSV splits and HDF5 features
~~~
