# GLM-5.3 Flash for Gufo

Run Z.ai's **GLM-5.3-Flash** (320B total, 18B active; hybrid KDA linear
attention and DSA sparse attention, mHC, 288-expert MoE, native MTP, vision) on
a single AMD Strix Halo with 128 GB of unified memory.

This is a [Gufo](https://github.com/gufo-org/gufo) source extension. Like the
DeepSeek V4.1 Flash extension, it keeps the dense weights resident and can
stream routed experts from the SSD through a bounded cache.

> [!WARNING]
> Planning stage: nothing runs yet. See
> [docs/models/glm-5.3-flash/PLAN.md](docs/models/glm-5.3-flash/PLAN.md).

## Model files

[`unsloth/GLM-5.3-Flash-GGUF`](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF):

| Build | Size | Mode |
| --- | ---: | --- |
| `UD-Q2_K_XL` | 101.2 GiB | resident (development) |
| `UD-Q3_K_XL` | 137.4 GiB | dense resident, experts streamed (target) |
| `mmproj-BF16.gguf` | 1.1 GiB | vision |
