# MotionX

**Motion Deblurring through Exposure Decomposition**

MotionX predicts a piecewise RGB appearance representation from a blurred image and reads out a single restored image at the exposure center. This repository packages the K=8, 15,000-update model, its training objective, a portable training entry point, and full-resolution inference and evaluation.

## Fixed checkpoint

Use the existing `model_15000.pt`. Model weights, pretrained backbone files, image datasets and credentials are intentionally excluded from Git.

```text
step: 15000
segments: 8
coefficient_mode: independent
perceptual_weight: 0.25
sha256: cab309799a50f69c0f3f50ad5ce1a50898debbd82544ff71bcb24fc6dd5c2598
```

The inference loader verifies this checksum, loads all three trained components strictly, and checks the frozen VAE against the checkpoint's recorded asset hashes. Renaming another checkpoint does not make it compatible with this release.

## Environment

Use the validated Python 3.11 / PyTorch 2.8 CUDA environment from the experiments when available. The dependency file is a bootstrap specification, not a certified replacement for that environment. The installed diffusion library must expose both FLUX.2 model classes.

```bash
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python scripts/check_environment.py
python scripts/check_release.py
python -m unittest discover -s tests -v
```

`docs/RELEASE.md` records the checks performed during packaging and the remaining GPU verification requirements.

## Inference

Supply an image manifest containing a `rows` list. Each row has `id`, `blurry`, and optionally `hq`, `shape`, `blurry_sha256` and `hq_sha256`. Paths are resolved against `--data-root`; absolute paths are also accepted. Existing visual-comparison manifests use this format.

```json
{
  "rows": [
    {"id": "scene/image", "blurry": "blurry/image.png", "hq": "sharp/image.png"}
  ]
}
```

For folders with identical relative filenames, create a manifest with:

```bash
python scripts/prepare_pairs.py --blurry /data/blurry --hq /data/sharp --output pairs.json
```

Run eight independent GPU shards, with two CPU image-loading workers per shard:

```bash
python -m motionx.infer \
  --checkpoint /models/model_15000.pt \
  --backbone /models/backbone \
  --manifest /data/pairs.json \
  --data-root /data \
  --output outputs/gopro \
  --devices 0,1,2,3,4,5,6,7 \
  --batch 32
```

Inference retains native image resolution. Right/bottom reflection padding to multiples of 32 is removed after inference. CUDA OOM halves the batch and persists the successful ceiling. Batch-one OOM stops with an error; no image is silently skipped, resized or tiled. Repeating the same command reuses checksummed completed outputs. Both floating-point arrays and PNG previews are saved.

For the existing visual machine, the fixed checkpoint is under `/workspace/motionx_visual_v1/weights/motionx/model_15000.pt`. Use the backbone location recorded in its `selection.json`, and pass `/workspace/motionx_visual_v1` as the data root when using its existing manifests. No running job is modified by this repository.

## Evaluation

Use floating-point predictions for metrics; PNGs are display previews. LPIPS uses AlexNet. GoPro/HIDE use RGB rounded-uint8 PSNR and the recorded 3D Gaussian SSIM operator. RealBlur uses intensity correction, ECC alignment, and masked PSNR/SSIM. Perceptual metrics use full-resolution floating-point tensors.

Supply the existing learned DISTS weight file with SHA256 `f5e65c96230b7f6ca995691647d482237e4cab8a50c5c4a5784f219ef0748218`. Its VGG feature extractor and LPIPS backbone weights are separate dependencies.

```bash
torchrun --standalone --nproc_per_node=8 -m motionx.evaluate \
  --manifest /data/pairs.json \
  --data-root /data \
  --predictions outputs/gopro \
  --dataset gopro \
  --dists-weights /models/dists_weights.pt \
  --output metrics/gopro
```

Supported dataset labels are `gopro`, `hide`, `realblur_j`, `realblur_r` and `blurscope`. A manifest must identify the actual evaluation split; labels do not validate split membership or synthesize ground truth.

## Training

The portable training entry point starts from the same pretrained backbone family and a fresh representation head. It implements the recorded architecture, loss, indexed crop sampling, AdamW settings and sample budget. Refactoring the runtime does not guarantee bitwise replay of the historical distributed run. The supplied 15K checkpoint remains the reference for the recorded results.

Training requires raw GoPro subframes, not just blurry/sharp pairs. Supply the train directories containing scene folders and the frame-count metadata.

```bash
torchrun --standalone --nproc_per_node=8 -m motionx.train \
  --config configs/motionx_15k.json \
  --backbone /models/backbone \
  --pairs-train /data/GOPRO_Large/train \
  --subframes-train /data/GOPRO_Large_subframes/train \
  --output runs/motionx
```

Append `--resume` to resume a checkpoint generated by this portable trainer. It does not reinterpret historical optimizer formats. Training saves model, optimizer, scheduler and all rank RNG states every 500 updates. The training command never opens test targets and does not automatically select checkpoints on test results.

| Updates | Crop | Per-GPU microbatch | Accumulation | GPUs | Global batch |
|---|---:|---:|---:|---:|---:|
| 0–3750 | 256 | 8 | 2 | 8 | 128 |
| 3750–7500 | 384 | 4 | 2 | 8 | 64 |
| 7500–15000 | 512 | 2 | 2 | 8 | 32 |

The first 12,500 updates use 250-step linear warmup and cosine decay from 1e-4 to 1e-5. Updates 12,500–15,000 retain the optimizer and use fixed 1e-5. The VAE is frozen; its decoder still transmits input gradients. VGG-LPIPS is used for training, Alex-LPIPS for evaluation.

Newly trained weights are distinct artifacts. For a newly trained 15K checkpoint, explicitly pass its full SHA256 using `--checkpoint-sha256`. The default remains the historical release hash. Keep these new-run scores separate from the recorded results below.

## Recorded 15K results

These are previously supplied experiment records, not results of running the cleaned repository. No domain adaptation was used for these rows.

| Dataset | Images | PSNR | SSIM | Alex-LPIPS | DISTS |
|---|---:|---:|---:|---:|---:|
| GoPro | 1111 | 29.32411 | 0.919269 | 0.098413 | 0.049520 |
| HIDE | 2025 | 27.23719 | 0.882635 | 0.125438 | 0.062099 |
| RealBlur-J | 980 | 28.76009 | 0.865950 | 0.126292 | 0.087883 |
| RealBlur-R | 980 | 36.09139 | 0.953617 | 0.060116 | 0.083218 |

The GoPro total includes the 99 development images used during checkpoint selection. The remaining 1012 images have PSNR 29.3066285, SSIM 0.9192008, Alex-LPIPS 0.0984338 and DISTS 0.0496128. Do not describe the full 1111-image score as an untouched holdout result.

## Private repository

```bash
bash scripts/publish_private.sh
```

The publisher uses your GitHub login and creates `OWNER/MotionX` as a private repository. An optional `OWNER/REPOSITORY` argument changes its destination. It refuses to push to a public repository and never uses force-push. Weights, data and outputs remain local.

A private repository URL is visible only to authorized collaborators. Grant access through the repository's **Settings → Collaborators**, then share the printed URL. Possessing the URL alone does not grant access. See `docs/GITHUB.md` for the publishing workflow.

## Source and licenses

Third-party source notices and license conditions are retained in `NOTICE` and `licenses/`. Renamed interfaces and refactored packaging do not change the provenance or license of those components. See `docs/SOURCE_PROVENANCE.json` for file-level records.
