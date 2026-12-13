<div align="center">

# Generative Traffic Video Forecasting with Paired Future Descriptions via Parameter-Efficient World Model Adaptation

[Jungyoon Lee](https://jungyoon-lee.github.io/), [Doeon Kim](https://kimdoeon.github.io/), [Seong-heum Kim](https://scholar.google.com/citations?user=Hw6lYIcAAAAJ)<br>
Soongsil University

[ECCV 2026 Workshop](https://www.aicitychallenge.org/2026-workshop/) · AI City Challenge 2026, Track 5 · Oral · Runner-up

[AI City Challenge](https://www.aicitychallenge.org/) · [Track 5](https://www.aicitychallenge.org/2026-track5/) · [Weights](model/) · [Citation](#citation)

</div>

## Task

Each Track 5 case gives *K* observed frames of a traffic scene, two separate
descriptions of what the target pedestrian and the vehicle do in the next event
phase, and a horizon *N*. The system must render exactly *N* future frames.

<p align="center">
  <img src="assets/wts_near_miss.gif" width="100%" alt="WTS validation event 20230714_44_CY8_T1, overhead and vehicle views: two seconds of observed frames, then four seconds of ground-truth future as the pedestrian crosses in front of the turning vehicle">
</p>

**WTS `20230714_44_CY8_T1` (validation), overhead and vehicle views.** The
observed frames end where the annotated *action* phase begins; the rest is the
ground-truth future that a model has to generate from those frames and the two
descriptions of that phase:

| | Target-phase descriptions (model input) |
|---|---|
| Pedestrian | "… He noticed the vehicle and had a line of sight focused on his crossing destination. … the pedestrian moved slowly, preparing to cross immediately in front of or behind the moving vehicle. …" |
| Vehicle | "The vehicle, positioned diagonally to the left in front of the pedestrian, is in close proximity to them. The pedestrian is visible within the vehicle's field of view. The vehicle is currently turning right at a speed of 15 km/h. …" |

<p align="center">
  <img src="assets/bdd_near_miss.gif" width="576" alt="BDD_PC_5K validation clip video5729, front dashcam: two seconds of observed frames, then four seconds of ground-truth future as a pedestrian crosses directly in front of the braking vehicle">
</p>

**BDD_PC_5K `video5729` (validation), front dashcam.** The observed frames end
where the annotated *judgement* phase begins:

| | Target-phase descriptions (model input) |
|---|---|
| Pedestrian | "… He is standing diagonally to the left in front of the vehicle, his body perpendicular to it and facing towards the right. He is closely watching the vehicle and is aware of its presence. … He is about to cross and is moving slowly. …" |
| Vehicle | "The vehicle is currently decelerating, moving diagonally to the right in front of a pedestrian. It is positioned near the pedestrian and has a clear view of them. The vehicle is about to avoid a collision with emergency braking. Its speed is 5km/h. …" |

<sub>Both clips are dataset ground truth from the validation splits; no model
output is shown. WTS © Woven by Toyota, Inc.; the BDD_PC_5K video comes from
BDD100K (© 2018 The Regents of the University of California). Shown for
demonstration only.</sub>

## Results

Official evaluation server. The Final Score averages six normalized terms:
2.5·PSNR, 100·SSIM, 100·(1 − LPIPS), 100·CLIP-S, 100 − FID and 100 − FVD/5.
The full-test score is the second highest of the twelve teams in the July 24,
2026 post-deadline Public leaderboard snapshot.

| Test split | PSNR ↑ | SSIM ↑ | LPIPS ↓ | CLIP-S ↑ | FID ↓ | FVD ↓ | Final ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Public 50% subset | 19.0545 | 0.6146 | 0.2649 | 0.9391 | 27.6316 | 22.1615 | 74.0750 |
| Full test set | 19.7271 | 0.6300 | 0.2487 | 0.9384 | 21.1641 | 19.4627 | **76.0385** |

Controlled comparison on 240 held-out BDD_PC_5K validation cases, which the
submitted model never saw in training. Every arm uses the same inference
settings and changes one factor. These metrics come from public
implementations, so they are not comparable with the server values above.

| Arm | PSNR ↑ | SSIM ↑ | LPIPS ↓ | CLIP-I ↑ | FID ↓ |
|---|---:|---:|---:|---:|---:|
| Cosmos3-Super, frozen | 15.5831 | 0.5222 | 0.4370 | 0.9103 | 18.661 |
| + generation-path LoRA (submitted) | 16.5564 | 0.5589 | 0.3932 | 0.9313 | 13.685 |
| *Adapted model, conditioning text varied:* | | | | | |
| Descriptions shuffled across cases | 16.4247 | 0.5562 | 0.3979 | 0.9278 | 14.125 |
| Both descriptions removed | 16.4513 | 0.5562 | 0.3954 | 0.9309 | 13.510 |
| Pedestrian description only | 16.5042 | 0.5572 | 0.3944 | 0.9309 | 13.674 |
| Vehicle description only | 16.5259 | 0.5576 | 0.3940 | 0.9305 | 13.533 |
| Both descriptions (submitted) | 16.5564 | 0.5589 | 0.3932 | 0.9313 | 13.685 |

Paired over the 240 cases, the adapter raises PSNR by 0.9734 (95% CI
[0.7951, 1.1516]) and is better in 78.8% of cases. The true descriptions beat
another case's descriptions by 0.1317 PSNR (95% CI [0.0698, 0.1936]).

## Method

- **Backbone.** The public NVIDIA Cosmos3-Super world model stays frozen (64B
  parameters).
- **Adapter.** A rank-16 LoRA sits only in the attention projections of the
  generation expert (`q/k/v/o_proj_moe_gen`): 39.85M trainable parameters,
  0.062% of the backbone.
- **Data.** 15,673 phase-level clips: WTS train+val overhead (2,609) and vehicle
  view (913), and BDD_PC_5K train front dashcam (12,151). Each clip is 165
  frames at 16 fps and 1280×720, and the target phase starts at frame 45.
- **Text.** The official pedestrian and vehicle descriptions go into a fixed
  prompt wrapper without rewriting.
- **Inference.** 8 sampling steps, guidance 3.0, seed 0, one sample per case.

## Reproduce

### Layout

```
cosmos/       NVIDIA Cosmos at the pinned revisions below, with our 5-file change applied
cosmos.patch  that change on its own, for reading
model/        the trained LoRA adapter
prepare/      WTS / BDD_PC_5K -> training clip builders
scripts/      training, inference, verification
config/       training config
```

Pinned revisions:
[NVIDIA/cosmos@335392c](https://github.com/NVIDIA/cosmos/tree/335392ca873a374ef1ceef6477e2c2c983eebee8) ·
[NVIDIA/cosmos-framework@411d25b](https://github.com/NVIDIA/cosmos-framework/tree/411d25b2e35bc441126f48c44a4b93e1c0564274)

We added exactly two things to Cosmos: model-only checkpoint saving during
training (`checkpoint/dcp.py`, `trainer/__init__.py`), and LoRA adapter loading
at inference (`inference/*.py`).

### Requirements

Inference peaked at 124,260 MiB of GPU memory, so it needs an H200-class card.
Training needs 8 of them.

Tested on: 8x NVIDIA H200, driver 580.126.16, Python 3.13, PyTorch 2.10.0+cu130,
transformers 4.57.6, safetensors 0.7.0, FFmpeg 7.0.2.

`ffmpeg` and `ffprobe` must be on `PATH` — the data builders shell out to them.

### Setup

```bash
sudo apt-get install -y --no-install-recommends curl ffmpeg git-lfs libx11-dev wget

cd cosmos/packages/cosmos3
uv sync --all-extras --group=cu130-train
source .venv/bin/activate
export LD_LIBRARY_PATH=
```

Then fetch the exact model revisions used by the submission and convert the
base checkpoint to DCP format. Both training and inference read DCP, not the
raw Hugging Face release:

```bash
# Run from cosmos/packages/cosmos3.
mkdir -p examples/checkpoints/hf/Cosmos3-Super examples/checkpoints/wan22_vae

hf download nvidia/Cosmos3-Super \
  --revision 0b900a087112c48d82f001804da8ba25e6969397 \
  --local-dir examples/checkpoints/hf/Cosmos3-Super

hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth \
  --revision 921dbaf3f1674a56f47e83fb80a34bac8a8f203e \
  --local-dir examples/checkpoints/wan22_vae

python -m cosmos_framework.scripts.convert_model_to_dcp \
  -o examples/checkpoints/Cosmos3-Super \
  --checkpoint-path examples/checkpoints/hf/Cosmos3-Super

# Return to the repository root for all remaining commands.
cd ../../..

sha256sum -c CHECKSUMS.sha256
```

Run the remaining commands from the repository root.

`train.sh` refuses to start if `$BASE_CHECKPOINT/model/.metadata` is missing,
which is the signal that the DCP conversion has not been run. The DCP files
are derived from the pinned Hugging Face snapshot and are not redistributed.

### Weights

`model/c3super1680_lora.safetensors` — 79.8 MB, LoRA rank 16 / alpha 32, 512
tensors, included in this repository. Its SHA-256 digest is recorded in
`CHECKSUMS.sha256`.

### Inference

The test root is the official Track 5 test set, one directory per case:

```
$WTS_TEST_ROOT/<case>/caption.json       # needs "frame length" and "event_phase"
$WTS_TEST_ROOT/<case>/input/0.png
$WTS_TEST_ROOT/<case>/input/1.png
...
$WTS_TEST_ROOT/<case>/input/<K-1>.png    # contiguous observed-history frames
```

```bash
export AICITY_ROOT="$(pwd)"

python scripts/run_infer.py \
  --test-root $WTS_TEST_ROOT \
  --checkpoint cosmos/packages/cosmos3/examples/checkpoints/Cosmos3-Super \
  --config-file config/train.yaml \
  --adapter-path model/c3super1680_lora.safetensors \
  --output-dir outputs/pred \
  --gpus 0,1,2,3,4,5,6,7 \
  --batch-size 1 \
  --num-steps 8 --guidance 3.0 --seed 0

python scripts/verify.py --test-root $WTS_TEST_ROOT --zip outputs/pred/submission_prediction.zip
```

Writes exactly the requested `N` frames per case as
`prediction/<case>/0.png ... <N-1>.png`. The submitted run took 27 minutes for
all 71 cases across 8 GPUs. `verify.py` checks the case set, contiguous names,
frame counts, and the resolution of every PNG.

### Data

WTS and BDD_PC_5K are obtained from the challenge organizers under their own
terms; see the official [Track 5 page](https://www.aicitychallenge.org/2026-track5/)
and [dataset-access page](https://www.aicitychallenge.org/ai-city-challenge-dataset-access/).
Apart from the short demonstration clips in `assets/`, this repository contains no challenge data.

Set the three variables below to the dataset directories themselves (not their
parent directory):

```bash
export WTS_ROOT=/path/to/WTS
export BDD_CAPTION_ROOT=/path/to/BDD_PC_5K/caption
export BDD_VIDEO_ROOT=/path/to/bdd_pc_5k/videos
```

The builders expect the official layouts unchanged. WTS train and validation
are both used; only BDD_PC_5K train is used by the submitted model:

```
$WTS_ROOT/caption/{train,val}/**/{overhead_view,vehicle_view}/*_caption.json
$WTS_ROOT/video/{train,val}/**/{overhead_view,vehicle_view}/*.mp4

$BDD_CAPTION_ROOT/train/*_caption.json
$BDD_VIDEO_ROOT/train/<video file named in the caption>
```

A WTS caption at `caption/train/<scenario>/overhead_view/x_caption.json`
resolves its videos from `video/train/<scenario>/overhead_view/`, so the two
trees must stay parallel.

### Training

```bash
python -m prepare.wts --legacy-v1 --wts-root $WTS_ROOT --output-root data/wts
python -m prepare.bdd --legacy-v1 --caption-root $BDD_CAPTION_ROOT \
                      --video-root $BDD_VIDEO_ROOT --output-root data/bdd --splits train

bash scripts/train.sh
```

Preparation transcodes every phase to a 165-frame clip, so it is I/O bound and
slow. Both builders skip clips that already exist, so an interrupted run can be
restarted with the same command; each writes a manifest under
`<output-root>/manifests/`. A complete build used by the submission must produce
exactly these training manifests:

```text
data/wts/train/video_dataset_file.jsonl   3,522 rows
data/bdd/train/video_dataset_file.jsonl  12,151 rows
```

Check them before training:

```bash
wc -l data/wts/train/video_dataset_file.jsonl \
      data/bdd/train/video_dataset_file.jsonl
```

`train.sh` reads those two files and then runs 1,680 iterations on 8 GPUs. The
BDD_PC_5K validation split is not required and is not read by `train.sh`.

All hyperparameters sit at the top of `scripts/train.sh`, with defaults matching
the submitted run. Extract the adapter from a checkpoint with
`python scripts/export_lora.py --checkpoint <iter_000001680> --output lora.safetensors`.

### Method details

Each phase becomes a 165-frame, 16 fps, 1280x720 clip whose first 45 frames are
context. Every clip yields 19 windows of length 93 to 165, which varies the
prediction horizon seen during training. WTS train+val contributes 3,522 clips
and BDD_PC_5K train contributes 12,151.

The submitted `--legacy-v1` preprocessing starts every training window at clip
frame zero. Consequently, a short visual condition comes from the beginning of
the 45-frame pre-target history, whereas inference retains the most recent
compatible observations. This alignment limitation is preserved here so the
released recipe matches iteration 1,680; it should be corrected in future
training runs.

LoRA is injected only into the generation-path attention projections
(`q_proj_moe_gen`, `k_proj_moe_gen`, `v_proj_moe_gen`, `o_proj_moe_gen`).
Context length is sampled during training over `{0, 1, 5, 8, 10, 12}` latent
frames, exposing the model to variable context lengths also encountered at test
time. Prompts are generated deterministically from the official pedestrian and
vehicle captions, with no manual editing.

AdamW, lr 5e-4, betas (0.9, 0.95), weight decay 0, 50 warmup steps, CFG dropout
0.05, FSDP with context-parallel degree 2, max packed sequence length 45,056,
1,680 iterations.

This submission does not use PhysicalAI AV, a separate Reasoner/Grounder, manual
prompt rewriting, test-set annotations, seed ensembling, or post-processing
selected on the test set.

## Citation

```bibtex
@inproceedings{lee2026generative,
  title     = {Generative Traffic Video Forecasting with Paired Future Descriptions via Parameter-Efficient World Model Adaptation},
  author    = {Lee, Jungyoon and Kim, Doeon and Kim, Seong-heum},
  booktitle = {Proceedings of the European Conference on Computer Vision (ECCV) Workshops},
  year      = {2026}
}
```

## License

Our code is MIT (`LICENSE`). `cosmos/` comes from NVIDIA under OpenMDW-1.1
(`NOTICE`, `cosmos/packages/cosmos3/LICENSE`).

The clips in `assets/` are short excerpts of WTS (© Woven by Toyota, Inc.) and
BDD100K (© 2018 The Regents of the University of California) videos, shown for
demonstration only. They are not covered by the MIT license.
