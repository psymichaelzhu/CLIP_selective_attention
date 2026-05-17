# CLIP Selective Attention

A computational pipeline that quantifies how CLIP vision transformers allocate attention across multi-item visual displays, using stimulus sets drawn from standardized affective image databases.

---

## Overview

Each trial places multiple images into a composite display — either a side-by-side pairwise layout or a 3×3 grid — and passes the composite as a single image into a CLIP ViT model. Three metrics are extracted per position per trial: cosine similarity between the composite embedding and precomputed reference embeddings, a single-layer attention map, and a cross-layer attention rollout. Results are saved as per-trial CSVs for downstream analysis.

---

## Repository Structure

```
configs/
    experiments.yml     # experiment registry (dataset × model × setup × task)
    models.yml          # CLIP model definitions
    dataset.yml         # dataset registry
    setups.yml          # reusable layout and metric configurations

script/
    generate_design_matrix.py   # generate trial lists and split into sessions
    validate_attention.py       # visualize attention overlays for sanity checking
    prepare_embedding_cache.py  # precompute item and semi-composite embeddings
    run_session.py              # main experiment loop; outputs per-session CSVs

    helper/
        general.py                   # config loading, image loading, device handling
        extract_clip.py              # model loading, attention capture, rollout
        generate_composite_image.py  # composite and semi-composite image construction
        img_preprocess.py            # image squaring utilities (padding / stretching)

experiment/
    {experiment_id}/
        design_matrix/      # per-session trial CSVs
        embedding_cache/    # precomputed item and semi-composite embeddings
        experiment_data/    # output metric CSVs

data/
    {dataset_name}/
        Image/              # preprocessed square images
        subset.yml          # item lists per subset

run_pipeline_prepare.py     # runs steps 1–3 for all experiments
run_pipeline.py             # runs all four steps including run_session
```

---

## Datasets

| `dataset_id` | Dataset | Description |
|---|---|---|
| `Doasisfull` | OASIS | Open Affective Standardized Image Set |
| `Demomadridfull` | EmoMadrid | Madrid affective picture set |
| `Dnapsbasicfull` | NAPS (basic) | Nencki Affective Picture System, basic scenes |
| `Dnapshumanfull` | NAPS (human) | Nencki Affective Picture System, human scenes |

---

## Models

All models are CLIP ViTs loaded via [open_clip](https://github.com/mlfoundations/open_clip).

| `model_id` | Architecture | Pretrained weights |
|---|---|---|
| `Mb32laion2b` | ViT-B/32 | laion2b_s34b_b79k |
| `Mb32datacomp` | ViT-B/32 | datacomp_xl_s13b_b90k |
| `Mb32openai` | ViT-B/32 | openai |
| `Mb16laion2b` | ViT-B/16 | laion2b_s34b_b88k |
| `Mb16datacomp` | ViT-B/16 | datacomp_xl_s13b_b90k |
| `Mb16openai` | ViT-B/16 | openai |
| `Ml14laion2b` | ViT-L/14 | laion2b_s32b_b82k |
| `Ml14datacomp` | ViT-L/14 | datacomp_xl_s13b_b90k |
| `Ml14openai` | ViT-L/14 | openai |
| `Mh14laion2b` | ViT-H/14 | laion2b_s32b_b79k |
| `Ml16siglip` | ViT-L/16-SigLIP-256 | webli |
| `Mb16siglip` | ViT-B/16-SigLIP-256 | webli |

---

## Tasks

**Pairwise** — two images placed side by side (positions 1 and 2). All ordered pairs are generated, yielding N×(N−1) trials for N items.

**Grid** — up to nine images placed in a 3×3 layout (positions 1–9). Trials are randomly sampled with 4–9 items per trial.

---

## Layout Configurations

Composite image size is determined by `item_patchN` and `padding_patchN`, expressed in ViT patch units. Item boundaries are aligned to patch boundaries so that per-position patch indices can be computed exactly.

| `setup_id` prefix | `item_patchN` | `padding_patchN` | Notes |
|---|---|---|---|
| `SI5P1` | 5 | 1 | Small item footprint |
| `SI8P1` | 8 | 1 | Larger item footprint |
| `SNatural` | null | null | Items fill the model's native input resolution |

---

## Metrics

Three metrics are computed per position per trial from a single CLIP forward pass.

**`cosine_similarity` (variant: `semi`)** — dot product between the normalized composite embedding and the precomputed normalized embedding of a semi-composite image (one item placed at one position, all other slots blank). Measures how much the composite representation is pulled toward each individual item.

**`attention_map`** — CLS-to-patch attention weights from a single transformer layer (specified as a relative depth: 0.0 = first block, 1.0 = last block), reduced across heads (mean or max), then averaged over the patch indices belonging to each position.

**`attention_rollout`** — attention rollout following Abnar & Zuidema (2020): per-layer head reduction, residual addition, row normalization, and matrix multiplication across all layers. The resulting CLS row is averaged over each position's patch indices.

Default configuration used across all current experiments:

```yaml
- metric: cosine_similarity
  variant: semi

- metric: attention_map
  variant: 100_mean_cls
  layer: 1.0
  head_reduction: mean
  query_token_index: 0
  summary: [mean]

- metric: attention_rollout
  variant: 070_max_cls
  head_reduction: max
  discard_ratio: 0.70
  query_token_index: 0
  summary: [mean]
```

---

## Output Format

Each session produces a CSV at `experiment/{experiment_id}/experiment_data/{session_id}.csv` in long format:

| Column | Description |
|---|---|
| `trial_id` | Trial index within the full design |
| `metric` | Metric name (`cosine_similarity`, `attention_map`, `attention_rollout`) |
| `variant` | Variant string from the metric config |
| `value1` … `valueN` | Per-position values (N = 2 for pairwise, 9 for grid) |

---

## Pipeline

### Step 1 — Generate design matrix

```bash
python script/generate_design_matrix.py --experiment_id <experiment_id>
```

Generates trial lists and splits them into session CSVs under `experiment/{experiment_id}/design_matrix/`. Writes `session_ids` back into `configs/experiments.yml`.

### Step 2 — Validate attention

```bash
python script/validate_attention.py --experiment_id <experiment_id> --session_id 0
```

Runs CLIP on the first few trials and saves a figure showing the composite image alongside attention map and rollout overlays. Saved to `experiment/{experiment_id}/validate_attention_s0.png`.

### Step 3 — Prepare embedding cache

```bash
python script/prepare_embedding_cache.py --experiment_id <experiment_id>
```

Precomputes normalized embeddings for all individual items and all (item, position) semi-composites. Cached to `experiment/{experiment_id}/embedding_cache/`.

### Step 4 — Run session

```bash
python script/run_session.py --experiment_id <experiment_id> --session_id 0
```

Processes all trials in a session batch by batch. Supports resuming: already-completed trials are skipped on restart.

### Run all steps at once

```bash
# Steps 1–3 only
python run_pipeline_prepare.py

# Steps 1–4
python run_pipeline.py
```

Both scripts iterate over all experiment IDs listed in `configs/experiments.yml`.

---

## Adding a New Experiment

1. Add image files to `data/{dataset_name}/Image/` and create `data/{dataset_name}/subset.yml`.
2. Register the dataset in `configs/dataset.yml` if not already present.
3. Register the model in `configs/models.yml` if not already present.
4. Add or reuse a setup in `configs/setups.yml`.
5. Add an entry to `configs/experiments.yml` with the appropriate `dataset_id`, `model_id`, `setup_id`, and `task`.
6. Run the pipeline.
