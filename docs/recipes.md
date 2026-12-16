# Setup and model recipes

Use Linux with the reviewed software versions or an equivalent isolated environment.
Python is 3.12.10, ROCm is 7.2.1 and Torch is 2.14.1+rocm7.2. Package inventories
are in [configs/environments](../configs/environments/). These record the executed
environments; rebuilding them on a fresh worker still needs validation.

## Storage and sources

Choose persistent model/data storage and a disposable work directory. Do not
place them inside this Git checkout.

```bash
export PROJECT=/path/to/robotics-worldmodels
export WORK_ROOT=/path/to/spikes/worldmodels
export MODELS_ROOT=/path/to/models/worldmodels
export DATA_ROOT=/path/to/data/worldmodels
python3 "$PROJECT/tools/stage_runtime.py" --work-root "$WORK_ROOT" \
  --models-root "$MODELS_ROOT" --data-root "$DATA_ROOT" --fetch
```

The staging tool copies the harness, links persistent storage and clones the
three locked upstream sources. Existing conflicting files or source revisions
stop preparation. It applies the recorded MILE and Cosmos patches in those
external checkouts. Upstream license files remain there.

The [environment setup helper](../harness/prepare_env.sh) assembles the recorded
base and overlays without changing host Python or drivers:

```bash
bash "$PROJECT/harness/prepare_env.sh" "$WORK_ROOT" "$PROJECT"
```

This helper is a packaging recipe, not a newly validated clean-machine build.
ROCm wheel availability, Transformer Engine bindings and the native Cosmos
package bootstrap must be checked before allocating a GPU. The `fam` overlay
name is retained for the shared dependency directory used by the original
harness; it contains packages, not vendored policy-model source.

## Model and input assets

Acquire assets using the instructions at each locked publisher source. Keep
credentials in the worker's Hugging Face credential store. Cosmos requires
model access approval. Do not put tokens in commands or repository files.

| Model | Required persistent location | Publisher reference |
|---|---|---|
| Vista | `models/vista/vista.safetensors` | [OpenDriveLab/Vista](https://huggingface.co/OpenDriveLab/Vista) |
| MILE | `models/mile/mile.ckpt` | [Publisher v1.0 release](https://github.com/wayveai/mile/releases/tag/v1.0) |
| Cosmos | `models/cosmos-predict2.5-2b` and its native Hugging Face cache | [nvidia/Cosmos-Predict2.5-2B](https://huggingface.co/nvidia/Cosmos-Predict2.5-2B) |

The [asset manifest](../configs/assets.json) records the observed Cosmos weight
revision and available SHA-256 checksums. The pinned Cosmos registry also
resolves its text encoder, tokenizer and auxiliary model files; those must be
available in persistent cache before execution. The manifest is not a complete
hash inventory of every auxiliary cache file.

Place the supplied MILE `mile_driving_in_imagination.gif` under `inputs/` and
Cosmos's `urban_freeway_front_wide_120fov.mp4` there as
`urban_freeway_front_wide.mp4`. Download the nine publisher multiview example
files from `assets/multiview/` at the locked Cosmos commit into
`inputs/cosmos-multiview/`: the JSON request, text prompt and seven videos.
For the one-step smoke, save a copy of the supplied JSON as
`urban_freeway-smoke.json` with `num_steps=1`. The benchmark helper creates its
own request and resolves input paths from that directory.

## Vista

The native IMG example uses batch one, 25 frames, a 1024×576 image, one
conditioning frame, seed 23 and one sampling round. Benchmarks use 10 or 50
denoising steps with low-VRAM mode disabled. The first urban-freeway video frame
is the observation. The harness selects the publisher's native SDPA VAE attention
implementation because the available xformers backend rejects its FP32,
head-dimension-512 input. It checks checkpoint keys and finite output samples.

The benchmark includes conditioning, VAE encode/decode, denoising and configured
device transfers. Input image file decoding and output serialization are outside
the clock. The 25-frame rate includes the conditioning slot; the result metadata also
reports the rate for the other 24 frame slots. Neither rate measures robot
control frequency.

## Cosmos

The native Auto Multiview example uses batch one, seven 1280×720 views, 29 frames
per view, seed 0, guidance 3 and context-parallel size one. Sampling profiles
use one or 35 denoising steps. Full learned checkpoints are enabled with
`COSMOS_SMOKE=0`; guardrails are disabled in this bounded publisher example.
The text encoder is not replicated across GPUs because only one GPU is used.

The source patch skips NVIDIA-specific affinity/L2 hints on HIP, selects native
Qwen SDPA paths and disables exhaustive convolution benchmarking. MIOpen uses
FAST find mode. The optional replicated-text branch is present in the historical
patch but inactive in the reviewed single-rank path. Native state loading stays
enabled. The timing boundary is `generate_from_batch`, including conditioning,
VAE encode/decode and denoising on a resident prepared video/text batch.

## MILE

The native `observe_and_imagine` call uses six repeated frames from the publisher
demo GIF and predicts six BEV/action states with seed 23 and FP32 parameters.
Its speed, route, GPS and action inputs are diagnostic values, with nominal
camera geometry. This is a model-execution check, not a recorded driving rollout.

The patch defers an unused CARLA-related import and replaces the removed
`np.bool` alias with `np.bool_`. It leaves model arithmetic unchanged. The two
benchmark boundaries either start with preprocessed observations or include
native `PreProcess`. Both exclude image I/O, checkpoint loading and rendering.

## Execute sequentially

Inspect allocations and run one GPU job at a time. The launchers target the
selected isolated environment and expose one GPU. Allow enough runtime for the
35-step Cosmos case.

```bash
bash "$WORK_ROOT/gpu.sh" "$WORK_ROOT" vista
bash "$WORK_ROOT/bench_gpu.sh" "$WORK_ROOT" vista-10
bash "$WORK_ROOT/bench_gpu.sh" "$WORK_ROOT" vista-50
bash "$WORK_ROOT/bench_gpu.sh" "$WORK_ROOT" mile
bash "$WORK_ROOT/bench_gpu.sh" "$WORK_ROOT" cosmos-1
bash "$WORK_ROOT/bench_gpu.sh" "$WORK_ROOT" cosmos-35
```

The benchmark synchronizes the GPU at both request boundaries, resets mutable
inputs outside timing and rejects compilation during measured calls. It records
raw timing and telemetry only in WORK_ROOT. Reviewed results in Git omit raw
samples, per-job logs, hostnames and server storage paths.
