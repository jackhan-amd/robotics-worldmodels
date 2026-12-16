# External licenses

The repository's MIT license covers its own orchestration and documentation.
It does not relicense external source, weights or data. Model implementations
are acquired into separate, pinned Git checkouts.

| Project | Retained source notice | Locked source |
|---|---|---|
| Vista | [Apache-2.0](licenses/vista-LICENSE) | [OpenDriveLab/Vista](https://github.com/OpenDriveLab/Vista/tree/cc9821b4253ca7987c32757613d2fc2448fa9f5d) |
| MILE | [Publisher license](licenses/mile-LICENSE) | [wayveai/mile](https://github.com/wayveai/mile/tree/c8b245c7e83ae487d1263758436fd76b80b0cf54) |
| Cosmos Predict2.5 | [Apache-2.0](licenses/cosmos-LICENSE) | [nvidia-cosmos/cosmos-predict2.5](https://github.com/nvidia-cosmos/cosmos-predict2.5/tree/102f0328d5269c12a177c557b72983e28ade8569) |

The patches modify MILE's Python compatibility imports and Cosmos's runtime
backend selection. Their upstream notices remain intact in the external
checkouts; copies above are retained verbatim. The harness calls publisher
implementations instead of vendoring them.

Check each model card and release for weight terms. Cosmos model access and its
NVIDIA model terms are separate from the source-code license. MILE's pretrained
weights and demonstration media also retain their publisher terms. The input
videos come from the pinned Cosmos example assets. Screenshots are generated
outputs conditioned on that media and are documented in
[capture provenance](docs/captures.md); the repository MIT license does not grant
additional rights to those inputs or model assets.

ROCm, PyTorch, xformers, Transformer Engine and the other environment packages
retain their respective licenses in their installed distributions. No package,
shared-library binary, model checkpoint or dataset payload is redistributed.
