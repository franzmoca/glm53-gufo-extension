# HIP quantized matrix kernels

Copied from the DeepSeek V4.1 Flash extension's `kernels/rocm/mmq/` at
`ds41-gufo-extension` 0.7.0 (`235c69c`), with every `ds41`/`DS41` symbol,
macro and file name renamed to `glm53`/`GLM53` so both extensions link into
one Gufo build. Those kernels derive from llama.cpp commit
`5c0e9468378eba6bf3cc1989ff5d62fbbe4d9e3a` (MIT, The ggml authors),
originally under `ggml/src/ggml-cuda/`, and carry the DS4 adapter changes
([LICENSE.ds4](../../../LICENSE.ds4)).

Changes for GLM-5.3 Flash: the run-time typed matvecs
(`glm53_mmq_dense_vec_typed`, `glm53_mmq_grouped_vec_typed`,
`glm53_mmq_moe_vec_typed`) also dispatch Q3_K and IQ4_XS, which the
`UD-Q2_K_XL` and `UD-Q3_K_XL` builds use.

`glm53flash.mmvq_typed` checks every weight type those builds use, dense and
routed, against Gufo's CPU dequantization.
