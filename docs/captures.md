# Output captures

The images are actual outputs from the accepted native model smokes. They were
copied without pixel editing. Vista shows individual generated frames; Cosmos
shows frames decoded from its one-step native output video. These are separate
from the three-request timing runs.

| Model | Frame 12 | Frame 24 |
|---|---|---|
| Vista | ![Vista frame 12](../assets/screenshots/vista-frame-12.png) | ![Vista frame 24](../assets/screenshots/vista-frame-24.png) |
| Cosmos, one step | ![Cosmos frame 12](../assets/screenshots/cosmos-frame-12.png) | ![Cosmos frame 24](../assets/screenshots/cosmos-frame-24.png) |

The [capture helper](../harness/capture_outputs.py) decodes existing video frames
and writes their SHA-256 hashes. It neither renders a replacement scene nor
measures image quality. Rendering and capture are outside benchmark timing.
