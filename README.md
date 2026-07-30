# Line Encoder — SSGT-Net for Floor Plan Segmentation

A sparse-convolutional, graph-transformer network (**SSGT-Net**: Sparse-Stem Graph Transformer Net) that segments raster floor plan images into structural and functional classes (walls, doors, windows, rooms, kitchens, bathrooms), then reconstructs clean vector-like room geometry and individual room instances via a rule-based post-processing pipeline.

## Overview

Floor plans are mostly empty space — the informative pixels (walls, doors, windows, room fills) form a sparse subset of the full raster grid. This project exploits that sparsity end-to-end:

1. **Sparse CNN stem** ([src/model.py](src/model.py)) extracts local features only at non-background pixel locations using [`spconv`](https://github.com/traveller59/spconv), avoiding dense convolution over empty canvas.
2. **Dual-Graph Transformer** ([src/graph_model.py](src/graph_model.py)) builds a k-NN graph over the sparse points and reasons jointly about two aspects of a floor plan: *primal* (structural: walls/doors/windows) and *dual* (spatial: rooms/kitchen/bathroom) topology, then fuses them for a refined per-pixel classification.
3. **Post-processing** ([src/post_processing.py](src/post_processing.py)) denoises the raw semantic prediction, snaps room polygons to orthogonal (rectangular/L-shaped) boundaries, and separates rooms into individual instances via connected components + watershed.

The model is trained as dense semantic segmentation over a sparse point set (not object detection/instance segmentation directly) — instance separation is recovered afterward in post-processing.

## Architecture

### 1. Sparse U-Net Stem (`SparseUNetStem`, [src/model.py](src/model.py))

A 4-level encoder-decoder over `spconv.SparseConvTensor`:

- **Stem**: 3×3 sparse conv → `base_channels` (default 32).
- **Encoder**: 3 downsampling stages (`SparseConv2d`, stride 2) doubling channels each time (32→64→128→256), each followed by a `SparseBasicBlock`.
- **Decoder**: 3 upsampling stages using `SparseInverseConv2d` (which exactly inverts the encoder's sparsity pattern via `indice_key` matching) with skip connections concatenated from the corresponding encoder level.
- Output: per-point feature tensor at the original (finest) sparsity level, `base_channels` wide.

**`SparseBasicBlock`** is the core building block and is where the domain-specific inductive bias lives:
- A standard 3×3 conv + BN + ReLU.
- Three parallel specialized convolutions applied to that output and summed:
  - `conv_h` (1×7) and `conv_v` (7×1) — asymmetric kernels tuned to pick up long, thin **horizontal/vertical wall lines**.
  - `conv_d` — a 3×3 conv with **dilation=4**, expanding the receptive field to capture **room-scale/global context** (area boundaries) without adding parameters.
- A second 3×3 conv + BN, then a residual add with the (optionally downsampled) identity, then ReLU.

This lets one block simultaneously extract thin line structure (walls) and broad area context (rooms) from the same sparse features.

### 2. Dual-Graph Transformer (`DualGraphTransformer`, [src/graph_model.py](src/graph_model.py))

Takes the sparse stem features + their (batch, y, x) indices and:

1. **Bottleneck**: linear projection to `hidden_channels`.
2. **Point sampling**: if the point count exceeds `max_nodes` (default 40,000), a random subset is sampled for graph reasoning to bound memory/compute; the rest fall back to the bottleneck-only prediction (see step 5).
3. **Graph construction**: `torch_geometric.nn.knn_graph` builds a k-nearest-neighbor graph (`k_neighbors=4` in `SSGTNet`) over the sampled points' (y, x) coordinates, respecting batch boundaries.
4. **Initial ("primal/dual") soft split**: a `semantic_head` produces initial per-class logits → softmax probabilities are grouped into:
   - **Primal weight** = P(Wall) + P(Door) + P(Window) — structural classes.
   - **Dual weight** = P(Room) + P(Kitchen) [+ P(Bathroom) in the loss's overlap term] — spatial/functional classes.
   
   Point features are scaled by each weight to form `primal_features` and `dual_features` — the same features, but soft-masked toward "this point matters for structure" vs. "this point matters for room layout."
5. **Graph convolution**: `SAGEConv` (GraphSAGE) is applied separately to `primal_features` and `dual_features` over the shared k-NN graph, then concatenated and passed through a third `SAGEConv` (`fusion_conv`) to produce refined, context-aware point features.
6. **Final classification**: a linear `final_classifier` maps fused features to `out_classes` logits. For points that were sampled, this is the refined prediction; for unsampled points, the model falls back to the bottleneck-only `semantic_head` prediction so every point still gets a label.

The network returns **both** `final_logits` (graph-refined) and `initial_logits` (pre-graph, bottleneck-only) — the latter is used as an auxiliary supervision signal and to compute the primal/dual overlap penalty.

### 3. Classes

7 semantic classes, remapped from a richer original label set ([src/data_utils.py](src/data_utils.py) `CLASS_MAPPING`):

| ID | Class | Original label(s) |
|----|-------|--------------------|
| 0 | Background | (unlabeled) |
| 1 | Room + Miscellaneous | 1, 2, 5, 6, 10 |
| 2 | Wall | 7 |
| 3 | Door | 8 |
| 4 | Window | 9 |
| 5 | Kitchen | 3 |
| 6 | Bathroom | 4 |

`FloorPlanDataset` only keeps samples that contain **both** a kitchen and a bathroom instance, to ensure every training example exercises all functional classes.

### 4. Loss (`SSGTLoss`, [src/loss.py](src/loss.py))

A weighted combination of four terms:

```
total = λ_final · (Focal(final) + λ_dice · Dice(final))
      + λ_initial · Focal(initial)
      + λ_overlap · mean(primal_prob · dual_prob)
```

- **Focal loss** (γ=2, per-class `alpha` weights) — down-weights easy background/room pixels, focuses gradient on hard/rare classes (doors, windows are weighted 10×, walls/kitchen/bathroom 5×, room 1×, background 0.1×).
- **Dice loss** — encourages spatially coherent, non-fragmented shapes (important for thin classes like doors/windows).
- **Auxiliary initial loss** — supervises the pre-graph bottleneck prediction directly, so the primal/dual split in step 4 above is meaningful even before the graph layers converge.
- **Topological overlap penalty** — explicitly penalizes points being confidently classified as *both* structural (wall/door/window) and spatial (room/kitchen/bathroom) simultaneously, pushing the primal/dual split toward a clean partition.

Defaults: `lambda_final=1.0, lambda_initial=0.5, lambda_overlap=0.1, lambda_dice=0.5`.

## Data Pipeline ([src/data_utils.py](src/data_utils.py))

`FloorPlanDataset` expects a directory (default `dataset/`, **excluded from this repo** — see below) laid out as:

```
dataset/
├── images/                   # fp_XXXX.png — RGB floor plan renders
├── instance_masks/           # fp_XXXX.png — per-pixel instance ID masks
└── instance_metadata.json    # {"fp_XXXX.png": {"<instance_id>": <original_class_id>, ...}, ...}
```

Per sample:
1. Image resized to 512×512, normalized to [0, 1].
2. Instance mask resized with **nearest-neighbor** (to preserve discrete IDs) and remapped instance-by-instance to the 7 semantic classes via `CLASS_MAPPING`.
3. **Sparsification**: all foreground pixels are kept; background pixels are randomly subsampled to `max(num_fg, 20000)` to keep the background/foreground ratio bounded while still teaching the model what background looks like.
4. Returns sparse `coords` (N×2, y/x), `features` (N×3, RGB), and `labels` (N,) for just those sampled points.

`sparse_collate_fn` batches variable-length point sets by prepending a batch index column to `coords` (`[batch_idx, y, x]`) and concatenating along the point dimension — the standard pattern for sparse-tensor batching.

## Post-Processing Pipeline ([src/post_processing.py](src/post_processing.py))

Raw per-pixel predictions are noisy at boundaries and rarely perfectly rectangular. `run_post_processing(semantic_mask_dense)` runs, in order:

1. **`remove_semantic_islands`** — removes small disconnected blobs (<1200 px, excluding wall/door/window) via connected components, then fills the resulting holes using a distance-transform nearest-fill (explicitly never fills from wall pixels, to avoid corrupting wall geometry).
2. **`majority_vote_in_enclosed_rooms`** — for small regions (<8000 px) fully enclosed by boundary classes (background/wall/door/window), replaces all pixels with the majority non-boundary class — cleans up speckled room interiors.
3. **`fill_interior_background`** — flood-fills from the four image corners to find *exterior* background, then reclassifies any *interior* background (holes not connected to the outside) as Room — floor plans shouldn't have interior "void" pixels.
4. **`approximate_orthogonal_polygons`** (kitchen/bathroom only) — contour-extracts each region, simplifies it via `cv2.approxPolyDP`, and either:
   - **Two-edge projection**: for small regions, finds two adjacent near-orthogonal long edges and projects a perfect rectangle from them, or
   - **`orthogonalize_polygon`**: a general fallback that snaps every polygon edge to horizontal/vertical (supports L-shapes, not just rectangles).
   
   Vacated space is filled with Room (if adjacent to a room region) or Wall otherwise; the routine also protects other functional regions from being overwritten ("sovereignty" check).
5. **`extract_individual_rooms_watershed`** — separates the single "Room" semantic class into individual room *instances*: kitchen/bathroom blobs become instances directly via connected components; the generic Room class is split using a distance-transform + watershed on regions not adjacent to walls/doors, so two rooms touching along a doorway aren't merged into one instance.
6. **`merge_small_instances`** — absorbs any instance smaller than 1000 px into its largest dilated neighbor, cleaning up watershed over-segmentation.

Output includes both raw masks (`rect_semantic`, `room_instances`) and RGB visualizations (`viz_denoised`, `viz_rect`, `viz_semantic`, `viz_instances`) for each stage.

## Repository Layout

```
line_encoder/
├── src/
│   ├── model.py               # SparseUNetStem, SparseBasicBlock (sparse CNN backbone)
│   ├── graph_model.py          # DualGraphTransformer (k-NN graph + SAGEConv reasoning)
│   ├── ssgt_net.py             # SSGTNet — wires stem + graph transformer together
│   ├── loss.py                 # FocalLoss, DiceLoss, SSGTLoss (combined objective)
│   ├── data_utils.py           # FloorPlanDataset, sparse_collate_fn
│   ├── post_processing.py      # FloorPlanPostProcessor — denoise/rectify/instance pipeline
│   ├── train.py                # Minimal single-batch overfit smoke test
│   ├── train_full.py           # Full training loop: CLI args, checkpoint resume, mIoU eval
│   ├── train_kaggle.py         # Kaggle-environment variant of the training loop
│   ├── inference.py            # Basic checkpoint inference + GT/prediction visualization
│   ├── inference_refined.py    # Inference + full post-processing pipeline visualization
│   ├── inference_external.py   # Inference on arbitrary external images (no ground truth)
│   ├── analyze_room_areas.py   # Dataset stat script: kitchen/bathroom pixel-area distribution
│   ├── test_model.py, test_ssgt_net.py, test_data_loader.py  # Component smoke tests
│   └── inference_results*/     # Saved visualization outputs from the scripts above
├── check_points.py             # Quick script: avg/min/max points-per-image after sparsification
├── safe_visualizer_v5.py       # Standalone instance-colored visualization of raw dataset labels
├── dataset/                    # Training data (images, masks, metadata) — gitignored, not in repo
└── checkpoints/                # Saved model weights (.pth) — gitignored, not in repo
```

> **Note:** `dataset/` and `checkpoints/` (and `src/checkpoints/`) are excluded via `.gitignore` due to size — they contain the raw training data and trained model weights (`.pth` files, tens of MB each) respectively. To reproduce, supply your own floor plan dataset in the layout described above and train from scratch.

## Usage

### Train

```bash
# Full training run with CLI args, validation split, mIoU tracking, checkpoint resume
python src/train_full.py \
    --data_dir /path/to/dataset \
    --batch_size 32 \
    --epochs 30 \
    --lr 0.001 \
    --save_dir checkpoints \
    --resume   # optional: resumes from checkpoints/best_model.pth if present

# Quick smoke test (overfits a single 2-sample batch for 5 iterations)
python src/train.py
```

Training saves the best-validation-loss checkpoint to `<save_dir>/best_model.pth` (full dict: model + optimizer state + epoch + val_loss + mIoU) and a periodic raw `state_dict` snapshot every 10 epochs.

### Inference

```bash
# On held-out dataset samples, with ground-truth comparison
python src/inference.py --checkpoint checkpoints/best_model.pth --num_samples 10

# Same, but with the full post-processing pipeline visualized stage-by-stage
python src/inference_refined.py --checkpoint checkpoints/best_model.pth --num_samples 10 \
    --image_ids fp_0001,fp_0002   # optional: target specific images instead of random sampling

# On arbitrary external images (no ground truth), full pipeline
python src/inference_external.py --checkpoint checkpoints/best_model.pth \
    --input_dir /path/to/images --output_dir inference_results_external
```

## Dependencies

Not currently pinned in a `requirements.txt`. Core stack, inferred from imports:

- `torch`
- [`spconv`](https://github.com/traveller59/spconv) (`spconv.pytorch`) — sparse convolutions; requires a matching CUDA build (e.g. `spconv-cu120`)
- [`torch_geometric`](https://pytorch-geometric.readthedocs.io/) — `SAGEConv`, `knn_graph`
- `opencv-python` (`cv2`) — post-processing (connected components, contours, watershed)
- `scipy` — `distance_transform_edt`
- `numpy`, `Pillow`, `matplotlib`

## Known Limitations / Rough Edges

- No pinned dependency manifest — versions of `spconv`/`torch_geometric` must be CUDA/torch-ABI compatible, which can be finicky to set up.
- `train.py` and `train_kaggle.py` are lighter-weight/experimental variants of `train_full.py` (different defaults, no resume logic, no periodic checkpointing) — `train_full.py` is the canonical training entry point.
- Point sampling in `DualGraphTransformer` (`max_nodes=40000`) is a random subset with no importance weighting — very large/dense floor plans have unsampled points fall back to non-graph-refined predictions.
- `safe_visualizer_v5.py` still contains hardcoded Windows paths (`D:/Sagar/AI/BIM/...`) from an earlier environment and needs path updates before use.
