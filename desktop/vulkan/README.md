# Vulkan implementation notes

This directory contains the research kernels, CPU references and C++ integration excerpts for the desktop experiment. The statistical replay and the CPU KV check can run without a GPU. Building the entire decoder requires a compatible XTLLM runtime, its Vulkan helpers, a converted model, the original indexer tensors, the request preparation logic and the matching speculative decoder. Those components and the experimental prompts are outside this snapshot.

## CPU check

From the repository root, with NumPy installed, run the following command.

```sh
python -B desktop/vulkan/kv_check.py
```

The check compares the binary layout against an independently decoded numerical reference and checks online attention against a dense computation. It covers FP8 rounding, mixed page boundaries, empty selections and the switch to top-k attention at 2,049 positions. It does not dispatch Vulkan.

## Shader interfaces

Compile a variant for each listed definition with Vulkan 1.3 semantics. Use a 64-lane subgroup with subgroup arithmetic and shuffle support. The C++ call sequence and buffer bindings are in [sparse.hpp](sparse.hpp).

| Source | Definitions, one per variant | Operation |
|---|---|---|
| [ix.comp](ix.comp) | `IX_NORM`, `IX_PROJ`, `IX_QUANT`, `IX_SCORE` | Apply the trained sparse indexer and score retained positions |
| [select.comp](select.comp) | `RAD0`, `RADH`, `RADD`, `COUNT`, `PREFIX`, `EMIT` | Find the kth score by radix passes and collect 2,048 positions, breaking ties by index |
| [kv.comp](kv.comp) | `XSTORE`, `XREAD`, `XREDUCE` | Write one row, read selected rows in place and combine partial attention sums |

For example, compile one variant with a Vulkan SDK installation.

```sh
glslangValidator -V --target-env vulkan1.3 -S comp -DXREAD=1 -o XREAD.spv desktop/vulkan/kv.comp
```

A KV page covers 64 consecutive positions. The low bit of the page-table entry chooses the representation. Clear that bit to obtain the byte offset. Each attention layer stores 512 bytes per FP8 row or 320 bytes per packed row. The packed row has 256 bytes of 4-bit codes and 64 bytes of group metadata. Both representations also require 16 bytes of scales and a 132-byte learned index for each retained position. The eight attention layers share the precision policy. Thus a layout with *H* FP8 pages, *L* packed pages and *N* reserved positions requires the following KV and index bytes.

```text
N = 64 × (H + L)
bytes = 8 × [64 × (512H + 320L) + 148N]
```

## Integration points

1. For each of the eight attention layers, add device buffers for indexer weights, index keys and KV scales. Include [sparse.hpp](sparse.hpp) inside the runtime namespace after its device and layer types. Initialize one sparse context and call its layer function in model order.
2. Replace the original cache and attention dispatches with `Sparse::attention`. Use a storage write-to-read barrier between dependent stages. Keep the index populated below 2,048 positions even if those positions do not require selection yet. At larger lengths, compute sparse scores over the retained keys only.
3. [run.hpp](run.hpp), [resize.hpp](resize.hpp) and [nano_local.cpp](nano_local.cpp) show how the single-token test allocates buffers, resets expert tags, restores recurrent state and times each phase. [tests.hpp](tests.hpp) contains the GPU comparison routines used with that host.
4. [fast_budget.hpp](fast_budget.hpp) is the **separate** speculative-decoder allocation control. In this published listing the upstream per-layer target array is a parameter. Its 28 entries must sum to 2,884. The diagnostic preserves the fast decoder's short attention path.

For indexer inspection, [ix_pack.py](ix_pack.py) accepts a local consolidated checkpoint through the `NANO_CHECKPOINT` environment variable. [ix_check.py](ix_check.py) implements an independent NumPy projection and scoring reference. The path lookup is adapted for portability. Run both from a disposable copy of this directory with NumPy and the compatible checkpoint available. They write binary model-derived tensors next to the scripts. Do not include those generated weights in a public release.

Sparse indexer layers are numbered 5, 12, 21, 30, 39, 48, 57 and 64 in the consolidated checkpoint. The GPU comparison expects dumps from the host routines. The current directory does not contain model weights, GPU dumps or the upstream runtime.
