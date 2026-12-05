# REINVENT4 Finetuning

Finetune a [REINVENT4](https://github.com/MolecularAI/REINVENT4) molecule generator on your own SMILES and a scoring
objective on Tamarind, watch the live curves, compare runs in Experiments, and sample molecules from the trained model.
Open source; fork it to change the training.

## What it trains

REINVENT4 v4.9.34 (the version behind the built-in Tamarind `reinvent-finetune` tool), in the built-in tool's order:

1. **Reinforcement learning** (staged learning) from a base prior against the scoring objective you define in the
   *RL stages* input.
2. **Transfer learning** on your SMILES CSV, starting from the last RL checkpoint. Only the model type `reinvent`
   (de novo) has this stage; `mol2mol`, `libinvent`, `linkinvent` and `pepinvent` run the RL stage only (their training
   CSV is accepted but not used, exactly as in the built-in tool).

Inputs

| Input | Meaning |
|---|---|
| `modelType` | `reinvent` (de novo), `mol2mol` (analogs of your inputs), `libinvent` (R-groups on scaffolds), `linkinvent` (a linker between two warheads), `pepinvent` (masked peptide positions). |
| `priorVariant` | `standard` (ChEMBL) or `pubchem` (not for `pepinvent`). |
| `data`, `smilesCol` | Training CSV with a header row, and the name of its SMILES column. Required for `reinvent`. |
| `rlSmilesFile` | `.smi` input for the RL loop. Required for every model type except `reinvent`. mol2mol: one reference SMILES per row. libinvent: scaffolds with attachment points. linkinvent: warhead pairs separated by `\|`. pepinvent: one masked peptide per row in CHUCKLES notation, `?` marks the positions to design. |
| `stages` | JSON list of RL stages (see below). Empty: the built-in default objective (custom alerts, QED, stereo centers) for `max_steps` steps. |
| `diversityFilter` | Optional JSON object, for example `{"enabled": true, "type": "IdenticalMurckoScaffold", "bucket_size": 25, "minscore": 0.4}`. Types: `IdenticalMurckoScaffold`, `IdenticalTopologicalScaffold`, `ScaffoldSimilarity`, `PenalizeSameSmiles`, `BitBirchDiversityFilter`. |
| `inception`, `inceptionSmilesFile` | Optional JSON object, for example `{"enabled": true, "memory_size": 50, "sample_size": 10}`, and optional seed molecules (`.smi`) for it. |
| `modelFile` | Optional REINVENT4 model file used as the RL agent instead of the base prior (it must match the model type). |

`stages` is a JSON list; each stage is
`{"max_steps": 300, "min_steps": 0, "max_score": 1.0, "termination": "simple", "scoringComponents": [...]}` with
`termination` `simple` or `plateau`. A scoring component is `{"type": "QED", "enabled": true, "weight": 0.6}`, plus
`"transform"` (`none`, `sigmoid`, `double_sigmoid`, `left_step`, `right_step`, `step`, `reverse_sigmoid`,
`exponential_decay`, `symmetric_exponential_decay`) with its `low` / `high` / `k` / `target`, and `"filter": true` for a
hard filter (step transforms only); both apply to the numeric types only, see "Inherited behaviour worth knowing". Allowed types: `QED`, `MolecularWeight`, `SlogP`, `TPSA`, `GraphLength`,
`NumAtomStereoCenters`, `NumRings`, `NumAromaticRings`, `NumAliphaticRings`, `NumRotBond`, `HBondDonors`,
`HBondAcceptors`, `NumHeavyAtoms`, `NumHeteroAtoms`, `Csp3`, `LargestRingSize`, `MolVolume`, `SAScore`,
`RDKitDescriptors` (needs `"descriptor"`), `TanimotoSimilarity` and `PathFPSimilarity` (need `"smiles"`),
`GroupCount` and `MatchingSubstructure` (need `"smarts"`), `custom_alerts` (`"smarts"`, one pattern per line). Command-
executing REINVENT components are refused. A stage ends early when its mean score reaches `max_score`; when a stage
reaches `max_steps` REINVENT ends every remaining stage (upstream behaviour, unchanged).

## Settings (hyperparameters)

| Setting | Type | Default | Meaning |
|---|---|---|---|
| `sigma` | int | 128 | RL reward strength: how far the scoring signal pulls the agent from the prior. |
| `rate` | float | 0.0001 | RL learning rate. Not applied to transfer learning. |
| `batch_size` | int | 100 | Batch size of the RL and transfer-learning stages. |
| `max_steps` | int | 300 | RL steps when no `stages` file is given (legacy). |
| `num_epochs` | int | 50 | Transfer-learning epochs (`reinvent` only). |
| `standardize_smiles` | bool | true | Canonicalize the training SMILES (`reinvent` only). |
| `randomize_smiles` | bool | true | Augment with randomized SMILES orderings (`reinvent` only). |
| `internal_diversity` | bool | false | Report the internal diversity of each epoch's samples (`reinvent` only; it does not deduplicate anything, whatever the built-in tool's label said). |

## What it reports

Live, from REINVENT's own `[responder]` reports (one POST per RL step and per transfer-learning epoch):

* RL: `rl/score` (mean total score of the sampled batch), `rl/nll_agent`, `rl/nll_prior`, `rl/valid_fraction`, `rl/stage`
  and `rl/score/<component>` per scoring component. These are on-policy training-batch numbers, not held-out data.
* Transfer learning (`reinvent`): `train/nll`, `val/nll` (NLL of the held-out 20% of your SMILES), `tl/nll_sampled`, `epoch`.

One step axis runs through the RL stages and then the transfer-learning epochs. Checkpoints: every transfer-learning
epoch that improves `val/nll`; the **best epoch** is registered as the model (objective `val/nll`, min), and
`final/val/nll` is logged at its step. Datasets: the transfer-learning train and validation SMILES are recorded with
`tm.log_dataset`; the split is random and unseeded (see below), so two runs usually score different validation sets.

For the model types without transfer learning there is **no held-out validation**: no `val/nll` exists, the registered
model is the last RL stage checkpoint (the same file the built-in tool shipped), and the run is read from the `rl/*`
curves (training signal only). Experiments cannot rank such runs by `val/nll`.

## Serving the model

`@tm.predictor` (T4, 12Gi): inputs `numDesigns` (molecules per input SMILES, default 100), `inferenceSmilesFile` (`.smi`,
required for conditioned models), and for transformer models `sampleStrat` and `temp`. Output `predictions.csv`:
`SMILES`, `SMILES_state`, `NLL`, plus the columns of the model type (`Input_SMILES`/`Tanimoto` for mol2mol, `Scaffold`/
`R-groups` for libinvent, `Warheads`/`Linker` for linkinvent, `Masked_input_peptide`/`Fillers` and filler columns for
pepinvent). Invalid and duplicate molecules are removed, as in the built-in `reinvent-inference`. The model type and
prior variant are read from `tamarind_sidecar.json` in the model directory (the built-in tool read them from the
model's database row). Models trained by this tool only; sampling from the base priors stays on the built-in
`reinvent` tool.

## Differences from the built-in Tamarind tool

* **Best epoch registered, not the last.** The built-in tool shipped the last transfer-learning epoch. Tracking needs a
  best checkpoint by the objective, so the epoch with the lowest `val/nll` is registered. For the other model types
  nothing changes (last RL stage checkpoint).
* **Transfer learning validates and checkpoints every epoch** (`save_every_n_epochs = 1`, was 2). Needed for a
  `val/nll` per epoch. The weights update is unchanged; each reported epoch also samples 2000 molecules and builds
  REINVENT's report, so epochs cost more wall time.
* **`[responder]` section** added to the generated RL and TL TOML (a local HTTP receiver in `train.py`); nothing else in
  the configuration changes.
* **Forms to files.** `stages`, `diversityFilter` and `inception` were structured form documents; here they are JSON file
  inputs, and the inception seed molecules are a separate `inceptionSmilesFile`. `modelType` and `priorVariant` are
  dropdown inputs, not hyperparameters. `data` is optional at the form level (required in code for `reinvent`).
  `batch_size` is a new hyperparameter (the built-in tool hard-coded 100).
* `sigma` is an `int` setting (the built-in form said number but truncated it to an integer anyway).
* Runtime: L40S, 24Gi, 3 CPUs, `timeout_hours` 16 (the built-in default); the platform maximum is 24.
* Predictor: `numDesigns` is bounded 1 to 100000 (the built-in `reinvent-inference` form had no bounds).
* Not carried: the platform's chemspace visualisation (`chemspace.json`) and the `scoring` and `guided` tasks (they
  belong to the separate `reinvent` tool). A `REINVENT_DEVICE` environment variable (default `cuda:0`) exists for CPU
  tests.

## Inherited behaviour worth knowing

The port does not fix these (they are properties of the built-in tool): the transfer-learning validation split is
random and **unseeded** (a single molecule is used for both training and validation, and a SMILES that repeats in your CSV, or
standardizes to the same molecule as another, can land in both files, so `val/nll` is then not fully held out: deduplicate your CSV
first); RL runs **before** transfer
learning; the RL learning rate `rate` is not used by transfer learning; and for `mol2mol`, `libinvent`, `linkinvent` and
`pepinvent` the training CSV is never trained on. A `transform` or `"filter": true` on
`TanimotoSimilarity`, `PathFPSimilarity`, `GroupCount`, `MatchingSubstructure` or `custom_alerts` is ignored without a warning (the
component is scored as it comes): the built-in form offers no transform for those types and its backend skips them.

## Upstream and licences

Upstream: [MolecularAI/REINVENT4](https://github.com/MolecularAI/REINVENT4) @ `0f075b349ed22015e0406350c6f426701bb0815d`
(tag v4.9, 4.9.34), Apache-2.0, with one patch (`patches/inception_gpu.patch`, two device fixes in the inception memory,
the same patch the built-in image carries). Weights: the REINVENT4 priors, the four standard ones from the v4.5.11 tag
(`MolecularAI/REINVENT4`, Apache-2.0) and the PubChem priors and `pepinvent.prior` from the REINVENT4 prior-model
release, Zenodo record 20701824 (licence field: Apache-2.0); every file is md5-checked at image build.

## Develop locally (CPU, no Docker)

```bash
uv run --python 3.12 --with pytest --with tomli_w \
  --with https://github.com/Tamarind-Bio/tamarind-cli/archive/c8aca7ebf7a488032334caa7f3eb719caeb75183.tar.gz \
  pytest tests -q          # uses a stand-in for the reinvent CLI
# with REINVENT4 installed (python >= 3.11) and a prior, the same tests also run the real thing on CPU:
REINVENT_PRIOR_DIR=/path/to/priors pytest tests -q
python dev/check_conformance.py tamarind_run --objective val/nll:min --require-file tamarind_sidecar.json \
  --require-file reinvent.model --source train.py predictor.py
```

`tm_track.py` and `dev/check_conformance.py` are shared across the Tamarind finetuning repos and identical in each.
