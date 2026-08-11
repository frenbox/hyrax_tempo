# tempo_hyrax — TEMPO evidential classifier, ported to Hyrax

A **validated prototype** that runs the photometry-only TEMPO evidential model
inside the [Hyrax](https://hyrax.readthedocs.io) framework (v0.10). The model
architecture and loss are reused **unchanged** from `../tempo_photometry/`; only
two thin adapter files bridge Hyrax's interface. `../tempo_photometry/` remains
the reference/native pipeline.

## Status: works end-to-end, not yet at parity

`hyrax.train()` runs to completion on a GPU node: checkpoints (validated: 68
tensors, 0 NaN), TensorBoard events, and the fixed train/validate splits all
come out correctly. It is a functional prototype, **not** a full replacement
for the native trainer yet (see Gaps).

## Training on your own machine

This directory is a pip-installable package (`pyproject.toml`). If you already
have the preprocessed data, install it and train — nothing else from the parent
repo is needed:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e /path/to/tempo_hyrax     # editable; drop -e for a normal install

cp src/tempo_hyrax/config_local.toml my_config.toml   # then replace every /path/to/... in it
tempo-hyrax --config my_config.toml --verb train
```

Requires Python ≥ 3.11. Direct dependencies are `hyrax`, `torch`, `numpy`,
`pandas`; Hyrax pulls the rest of the stack (pytorch-ignite, tensorboard,
scikit-learn, mlflow, chromadb, …) — expect a large install. For a specific CUDA
build (or CPU-only), install torch first from the PyTorch index, then this
package. `pip install '.[yaml]'` adds PyYAML, needed only if you also read the
native `../tempo_photometry/` YAML configs.

### Data layout the config expects

Three things, all produced by the preprocessing scripts in the parent repo
(`../preprocessing/`, `../tempo_photometry/compute_event_stats.py`):

| what | where it's named | contents |
|---|---|---|
| per-object light curves | `<any dir>/<obj_id>.npz` | `event_data` array `(N, 5)` = `dt, dt_prev, band_id, logflux, logflux_err`, time-ordered; optional `event_columns` names them explicitly |
| split manifests | `manifest_{train,val}.csv` | columns `filepath` (absolute path to the `.npz`), `label` (int), optionally `object_id` |
| feature stats | `feature_stats_day100.npz` | `mean` / `std`, 4 elements each, over the continuous channels |

`data_location` under `[data_request.train.data]` / `[...validate.data]` points
at the two manifests; the `.npz` files are reached through the `filepath` column,
so they can live anywhere.

## Environment on the cluster (separate from everything else)

Hyrax pulls its own torch (2.13), so it lives in a **dedicated venv**, isolated
from the container-torch `venvs/fusion` used by every other pipeline here:

```
venvs/hyrax     <- hyrax 0.10 + torch 2.13 (this package only)
venvs/fusion    <- container torch 2.9 (fusion / tempo_photometry) -- untouched
```

Requires `pip install -e .` into that venv first (src-layout package — see
"Training on your own machine" above; `import tempo_hyrax` doesn't resolve from
cwd alone). Then:

```bash
SIF=/sw/external/NGC/pytorch_25.10-py3.sif
HVENV=/work/hdd/bcrv/ssharmachaudhary/venvs/hyrax
srun --account=bcrv-delta-gpu --partition=gpuA40x4-interactive \
     --gpus-per-node=1 --cpus-per-task=16 --mem=64G --time=00:30:00 \
  apptainer exec --nv --bind /work,/projects "$SIF" bash -lc "
    source $HVENV/bin/activate
    tempo-hyrax --config /path/to/my_config.toml --verb train"
```

(Hyrax's import is ~2 min and times out on the throttled login node — always run
on a compute node.)

## Files

Standard src-layout package: importable code lives under `src/tempo_hyrax/`,
one-off/reproducibility tooling lives in `scripts/` (not installed, not
importable — run these with `python scripts/<name>.py ...` against an
installed `tempo_hyrax`).

| file | role |
|---|---|
| `src/tempo_hyrax/model.py` | `@hyrax_model TempoEvidential` — wraps `EvidentialClassifier`; EDL loss + bf16 + NaN guard in `train_batch`; flat-tuple `prepare_inputs`; `infer_batch` returns class probabilities + vacuity + predictive entropy concatenated. |
| `src/tempo_hyrax/dataset.py` | `TempoHyraxDataset` (from preprocessed NPZs) and `RawPhotometryHyraxDataset` (straight from a raw `photometry.csv`, no NPZ step) — both `HyraxDataset` subclasses sharing one base class; `get_<field>` getters + custom `collate` (pad / mask / stat-normalize). |
| `src/tempo_hyrax/predict.py` | `TempoPredictor` — classify raw photometry (CSV path or DataFrame) directly against a training run's checkpoint + runtime TOML, outside the Hyrax verb machinery. |
| `src/tempo_hyrax/features.py` | The one definition of the inference feature pipeline (horizon truncation -> `max_len` cap -> stat normalization -> evidential decode), shared by `predict.py` and the serving layer. torch/numpy/pandas only — no hyrax import. |
| `src/tempo_hyrax/serving/bundle.py` | `TempoBundle` — load a deployed bundle directory (bare `EvidentialClassifier` weights + `config.json` + stats) and classify against it. |
| `src/tempo_hyrax/serving/boom_photometry.py` | boom's photometry block (`prv_candidates` / `fp_hists`) -> the flat ZTF table `raw_photometry` expects. |
| `src/tempo_hyrax/serving/app.py` | FastAPI app + `tempo-hyrax-serve` console script — the HTTP API boom calls. |
| `src/tempo_hyrax/raw_photometry.py` | Raw ZTF photometry table -> canonical event array; self-contained port of the reference pipeline's csv-only parsing (no dependency on that repo at runtime). |
| `src/tempo_hyrax/config_local.toml` | Hyrax config template; per-group `[data_request]` points train/validate at fixed manifests. Copy this, replace every `/path/to/...`, and train elsewhere. |
| `src/tempo_hyrax/run_hyrax.py` | imports the adapters (registers them) then runs a Hyrax verb; installed as the `tempo-hyrax` console script. |
| `src/tempo_hyrax/tempo_model.py`, `losses.py`, `uncertainty.py`, `taxonomy.py`, `utils.py` | reused verbatim from `../tempo_photometry/`. |
| `pyproject.toml` | packaging + dependencies; src-layout (`package-dir = {"" = "src"}`); installs the `tempo-hyrax` console script. |
| `scripts/build_local_dataset.py` | raw `photometry.csv` export -> local NPZs + manifests (csv_only mode; works around a `photometry_mode` bug in the reference preprocessing script). |
| `scripts/evaluate_local.py` | accuracy/recall/confusion matrix for a checkpoint against a manifest split — Hyrax's own `test`/`infer` verbs don't compute classification metrics. |
| `scripts/run_train_and_infer.py` | template chaining `hyrax.train()` -> `hyrax.infer()`, with predictions decoded out of Hyrax's `ResultDataset` into a CSV. |

## Serving: the HTTP API boom calls

boom's Rust API cannot load a TEMPO checkpoint itself — it is a PyTorch
transformer, not an ONNX graph — so it runs this package as a sidecar and
forwards the photometry it has already gathered. boom's side of the contract is
`src/enrichment/models/hyrax.rs` (`classify_with_service`), pointed here by
`TEMPO_SERVICE_URL` (default `http://tempo-inference:8500`).

```bash
pip install 'tempo-hyrax[serve]'                 # or --no-deps + fastapi/uvicorn
TEMPO_BUNDLE_DIR=/models/tempo tempo-hyrax-serve # 0.0.0.0:8500
```

A **bundle directory** is what gets deployed — the checkpoint, the
hyperparameters it was trained under, and the normalization stats it needs:

```
<bundle>/best_evidential.pt        bare EvidentialClassifier state_dict
<bundle>/config.json               hyperparameters; `stats_file` names the stats
<bundle>/feature_stats_day100.npz  mean/std over the 4 continuous channels
```

| endpoint | purpose |
|---|---|
| `POST /classify` | one object per request |
| `GET /health` | container healthcheck — 503 until the bundle is loaded; reports the loaded taxonomy and class names |

There is no model-list endpoint: this service serves exactly one bundle, and boom
lists models from its own static `HYRAX_MODELS` table. `/health` already reports
which taxonomy and classes got loaded.

`/classify` takes boom's photometry block **unchanged**, so the Rust side never
reshapes a light curve; the ZTF-table conversion happens here, next to the code
that defines the shape it wants. `metadata` is accepted and ignored — TEMPO is
photometry-only — and `include_forced_photometry` is opt-in because forced
photometry re-measures the same epochs and so changes what the model sees.

```jsonc
// POST /classify
{"object_id": "ZTF18abcdefg",
 "photometry": {"prv_candidates": [{"jd": ..., "magpsf": ..., "sigmapsf": ..., "fid": 1}]},
 "metadata": {...}, "model": "tempo_evidential", "include_forced_photometry": false}

// 200
{"object_id": "ZTF18abcdefg", "n_events_used": 40,
 "classes": {"AGN_like": 0.19, "CCSN": 0.19, "CV_Nova": 0.21, "SN_Ia": 0.17, "Stellar": 0.25},
 "pred_class": "Stellar", "pred_confidence": 0.25,
 "vacuity": 0.57, "predictive_entropy": 1.60, "model": "tempo_evidential"}
```

The service labels its own classes, so boom never pairs a bare score vector with
class names it holds separately and cannot mislabel them. Errors use FastAPI's
`{"detail": ...}`, which boom forwards verbatim: **400** wrong `model`, **422**
no usable photometry, **500** inference failure, **503** bundle not loaded.

Configuration: `TEMPO_BUNDLE_DIR`, `TEMPO_MODEL_ID`, `TEMPO_DEVICE`,
`TEMPO_HOST`, `TEMPO_PORT`, `TEMPO_LOG_LEVEL`.

### Running it in Docker, alongside boom

`Dockerfile` + `docker-compose.yaml` here build the sidecar and attach it to the
network boom's compose project already creates, so boom reaches it at the
hostname its `default_url` expects. boom starts first — it owns the network:

```bash
cd <boom> && make dev                    # api :4000, frontend :5173
cd <hyrax_tempo>                         # then, in another shell
TEMPO_BUNDLE_DIR=/path/to/model_bundle/run docker compose up --build
```

`TEMPO_BUNDLE_DIR` is a host path to a bundle directory (the three files above);
it is bind-mounted read-only at `/models/tempo` rather than baked into the image,
since weights are large, are not in git, and version independently of this code.
Other knobs: `TEMPO_HOST_PORT` (default 8500, for curling the sidecar directly —
boom does not use it), `TEMPO_DEVICE`, `BOOM_NETWORK` (default `boom_boom`; set
it to match `docker network ls` if boom is checked out in a differently-named
directory, since compose derives the network name from the project directory).

The image installs CPU-only torch: the CUDA wheels are ~2 GB and this service
does single-object inference on request. For GPU, swap the extra index in the
Dockerfile for the matching cuXX one and give the container a device.

Two things worth knowing before the button works end to end:

- boom must be run with `BOOM_BABAMUL__ENABLED=true`. The classify route lives
  under the `/babamul` scope, which `src/bin/api.rs` only mounts when that flag
  is set — otherwise the endpoint does not exist at all.
- boom's compose already has a service named `tempo`. That is **Grafana Tempo**,
  the tracing backend, and has nothing to do with this model. This service is
  `tempo-inference`.

**Serving does not import hyrax.** `model.TempoEvidential` is decorated with
`@hyrax_model`, so importing it drags in the whole training stack
(pytorch-ignite, tensorboard, mlflow, chromadb, …) and a ~2 min import that
inference has no use for. `serving/` reaches only `features`, `tempo_model`,
`raw_photometry`, `uncertainty` and `taxonomy`, all of which import just
torch/numpy/pandas — so a serving image can install this package with `--no-deps`
plus torch/numpy/pandas/fastapi/uvicorn. It also builds a bare
`EvidentialClassifier` rather than a `TempoEvidential`, because deployed bundles
are bare state_dicts (`encoder.*`, `global_mlp.*`, `head.*`) with no `model.`
key prefix.

## Hyrax interface contracts (learned from source — undocumented)

These four cost one training iteration each to discover; recorded so the next
person doesn't re-derive them:

1. **Samples come from `get_<field>(idx)` getters, not `__getitem__`.** Hyrax
   auto-discovers `get_*` methods as the available fields and builds each sample
   as `{field: get_field(idx)}` (`data_provider.resolve_data`).
2. **Getters must return numpy / basic types.** Hyrax's `DataCache` raises on
   `torch.Tensor`. We return numpy and re-tensorize inside `collate`.
3. **`collate` returns the flat fields dict — no `{"data": ...}` wrapper.** Hyrax
   stores the return at `batch_dict[<dataset_name>]` (our group's dataset key is
   literally `data`), so wrapping double-nests to `data["data"]["events"]`.
4. **`prepare_inputs` returns a flat tuple of numpy arrays**; Hyrax does
   `torch.from_numpy(x).to(device)` on each element
   (`pytorch_ignite._inner_loop`), so multi-tensor input
   `(events, pad_mask, globals, labels)` works. `train_batch` unpacks the same
   order.
5. `dev_mode = true` in `[general]` lets custom `[model.*]` / `[data_set.*]`
   config sections exist without being registered as Hyrax defaults.

## Fixed splits (kept, not fraction-split)

Hyrax's default is to fraction-split one dataset. We instead use per-group
`[data_request.{train,validate}.data]` with a `data_location` pointing at the
existing stratified manifests, and `TempoHyraxDataset.__init__(config,
data_location)` loads that group's manifest — so the splits match the native
pipeline exactly. `test` / `infer` would add a third group the same way.

## Gaps vs the native trainer (deliberately not ported)

Hyrax owns the training loop, so features that lived in
`../tempo_photometry/train.py` are not (yet) re-expressed here:

- **EMA** — no Hyrax hook; low cost for TEMPO (native run always selected the raw
  model over EMA).
- **LR warmup + cosine schedule** — would go through Hyrax's `[scheduler]` config
  or a `self.scheduler` on the model; currently plain AdamW, no schedule.
- **Weighted / oversampling sampler** — Hyrax owns the DataLoader; the native
  run's class balancing (`use_weighted_sampler` + `oversample`) is NOT active
  here. This is the most result-relevant gap for the imbalanced classes.
- **Checkpoint selection / early stopping** — Hyrax's own, not the native
  `patience` / best-val logic.
- **Evaluation** — no ROC/PR/AUC equivalent of `../tempo_photometry/evaluate.py`
  wired to Hyrax outputs yet.

Because of these (especially the sampler), Hyrax-trained metrics are **not**
directly comparable to the native tempo run yet. Closing the sampler + schedule
gaps is the next step if this graduates from prototype to production.
