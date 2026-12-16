# Driving world models on AMD GPUs

Reference inference and benchmark recipes for Vista, Cosmos Predict2.5 Auto
Multiview and MILE. These models predict future driving observations or latent
environment states. Robot action and driving-policy inference, serving and
fine-tuning are maintained in
[robotics-policies](https://github.com/jackhan-amd/robotics-policies).
Physics-engine work is in
[robotics-simulators](https://github.com/jackhan-amd/robotics-simulators).

## Reviewed MI300X results

The measurements below used one visible AMD Instinct MI300X (`gfx942`), ROCm
PyTorch 2.14.1 and HIP 7.2.53211. They time resident native model calls after
warmup. Model loading, file decoding and output serialization are excluded;
[the recipes](docs/recipes.md) describe the remaining boundaries.

| Model and profile | Output per request | Mean latency | Throughput |
|---|---|---:|---:|
| MILE, model only | Six imagined BEV/action states | 58.10 ms | 103.26 future states/s |
| MILE, with native preprocessing | Six imagined BEV/action states | 58.34 ms | 102.84 future states/s |
| Vista, 10 denoising steps | 25 frames, 1024×576 | 18.58 s | 1.345 decoded frames/s |
| Vista, 50 denoising steps | 25 frames, 1024×576 | 62.27 s | 0.401 decoded frames/s |
| Cosmos, one denoising step | Seven views × 29 frames, 1280×720 | 63.41 s | 3.201 decoded view-frames/s |
| Cosmos, 35 denoising steps | Seven views × 29 frames, 1280×720 | 1431.57 s | 0.142 decoded view-frames/s |

MILE uses a repeated publisher demo image with diagnostic vehicle inputs.
Vista conditions on the first frame of the publisher's urban-freeway clip;
Cosmos uses its native seven-camera example. The different inputs, output types
and sampling profiles do not support a model-quality ranking. One-step Cosmos
is an execution profile, with no claim of representative video quality.

[Reviewed result metadata](configs/reviewed-results.json) contains parameters,
sample counts, ranges, memory observations and hashes of the original result
files. MILE has 172 or 173 measured requests depending on the timing boundary.
Each video profile has three measured requests, so its P95 is unreported.
No driving-quality or closed-loop evaluation was performed.

## Actual output captures

These are unedited frames from the accepted native model outputs. The Cosmos
captures come from the one-step smoke, rather than the 35-step timing case.
They illustrate execution and are not a visual-quality benchmark.

| Vista, frame 12 | Cosmos, frame 12 |
|---|---|
| ![Vista generated driving frame](assets/screenshots/vista-frame-12.png) | ![Cosmos native generated frame](assets/screenshots/cosmos-frame-12.png) |

[Additional captures and provenance](docs/captures.md) include frame 24.

## Run the reference harness

Start with [setup and model recipes](docs/recipes.md). Source code is acquired
at locked commits into disposable storage; weights and input data remain in
persistent directories outside this checkout. The staged harness accepts a
work-root argument and uses `models` and `inputs` links within that root.

The harness uses portable storage paths. Local syntax, metadata and publication
checks cover the packaged layout.
A fresh environment installation and GPU replay of the packaged layout remain
unreviewed; the historical MI300X measurements above retain their original scope.

## Next integration

[Closed-loop integration](docs/closed-loop.md) defines the policy-to-environment
boundary. The current measurements cover standalone world-model inference.
Action-conditioned feedback and policy rollouts have no local result yet.

## Licensing

Our orchestration code uses [MIT](LICENSE). Upstream source notices are retained
under [licenses](licenses/); weights, example media and generated outputs retain
their applicable publisher terms. See [LICENSES.md](LICENSES.md).
