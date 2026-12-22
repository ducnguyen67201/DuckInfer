# Qwen2 CPU projection precision

Select one mode at model load for `generate-tokens` or `serve`. The mode applies to attention Q/K/V/output projections, MLP gate/up/down and the vocabulary head. The default remains FP32. Every other mode requires Qwen2 and selects CPU for `--device auto`. Explicit incompatible devices and model families fail.

```sh
./build/duckinfer generate-tokens --model "$MODEL" 5 9707 11 --device cpu --quantization w8a8 --temperature 0
./build/duckinfer serve --model "$MODEL" --quantization w4a16
```

| `--quantization` | Stored weights | Projection input | Dot accumulator |
| --- | --- | --- | --- |
| `fp32` or `w32a32` | FP32 | FP32 | FP32 |
| `fp16` or `w16a16` | FP16 | FP16 | FP32 |
| `bf16` | BF16 | BF16 | FP32 |
| `int8` or `w8a32` | INT8 | FP32 | FP32 |
| `w8a16` | INT8 | FP16 | FP32 |
| `w8a8` | INT8 | INT8 | INT32 |
| `int4` or `w4a32` | INT4 | FP32 | FP32 |
| `w4a16` | INT4 | FP16 | FP32 |
| `w4a8` | INT4 | INT8 | INT32 |
| `fp8` | E4M3FN | E4M3FN | FP32 |
| `fp64` | FP64 | FP64 | FP64 |

## Precision boundaries

The decoder keeps its FP32 residual stream, attention scores, normalization, KV cache and sampler. Projection inputs start as FP32, are converted once per token per matrix and are reused for all output rows. Projection results return to FP32. FP64 widens the source values and adds bias in double precision before returning FP32. It cannot recover precision already lost in a checkpoint or an earlier layer.

[Mixed projections](/src/model/cpu/mixed_projection.cpp) use portable CPU arithmetic. FP16, BF16 and FP8 operands are widened as they are consumed for FP32 computation. [Floating-point conversions](/src/model/cpu/projection_float.cpp) use nearest-even rounding. FP8 uses one FP32 scale per weight row and per activation row, with maximum magnitude 448. This is software FP8. Hardware acceleration is unverified.

INT8 weights use a scale per output row. INT4 uses a scale per 32 columns. W8A8 and W4A8 compute one dynamic INT8 scale per token from the input row. Each integer dot product uses INT32 and applies scales in FP32. Very wide INT8 rows split before an INT32 partial sum could overflow. Zero groups produce zero codes.

## Checkpoint and storage

The loader accepts floating BF16, FP16 and FP32 tensors. Packing happens at startup and leaves files unchanged. The checkpoint reader rejects non-null `quantization_config`, `quantization` and `compression_config` metadata. A file containing packed codes needs its own reader even if its filename ends in `.safetensors`.

[WeightMatrix](/src/model/cpu/weight_matrix.cpp) selects the representation and reads one group at a time. The [INT8 and INT4 quantizers](/src/model/cpu/weight_quantization.cpp) divide each group’s maximum absolute value by the positive code limit and round to the nearest signed code. Zero groups use zero codes. Each INT4 row begins on a byte boundary with the first value in the low nibble. The last nibble is padded for odd widths. The loader uses one group of float scratch space.

Tied embeddings share the vocabulary matrix and expand only requested rows. Untied input embeddings stay FP32. Non-default serving modes skip the extra macOS Metal copy. The [INT8 and INT4 kernels with FP32 inputs](/src/model/cpu/packed_dot.cpp) use NEON on ARM64 and scalar code elsewhere. Both prompt and cached decode batches use the selected mode.

GGUF, AWQ, GPTQ, MLX and prequantized FP8 checkpoints are unsupported. CUDA and Metal have no new projection modes.

## Local measurements for [issue 80](https://github.com/ducnguyen67201/DuckInfer/issues/80)

Base `9b1366cb160387ec1a79276dd4028dfda02d17a7` with local CPU precision changes. Apple M4 Max, macOS arm64, AppleClang 17 Release, Accelerate for FP32 multi-row projections and NEON for INT8 and INT4 with FP32 inputs. [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) BF16 with tied vocabulary.

| Mode | Weight payload (bytes) | Peak RSS (MiB) | First token (ms) | Cached ms/token | Token agreement |
| --- | ---: | ---: | ---: | ---: | ---: |
| fp32 | 1,976,131,072 | 2,832.6 | 104.4 | 230.8 | 20/20 |
| fp16 | 988,208,640 | 1,890.1 | 833.2 | 247.7 | 20/20 |
| bf16 | 988,208,640 | 1,890.6 | 824.6 | 243.0 | 20/20 |
| int8 | 496,071,680 | 1,421.4 | 148.7 | 43.8 | 16/20 |
| w8a16 | 496,071,680 | 1,421.1 | 807.5 | 239.3 | 16/20 |
| w8a8 | 496,071,680 | 1,421.4 | 26.6 | 8.1 | 13/20 |
| int4 | 309,011,968 | 1,244.6 | 157.5 | 47.3 | 16/20 |
| w4a16 | 309,011,968 | 1,245.1 | 702.1 | 209.0 | 16/20 |
| w4a8 | 309,011,968 | 1,245.2 | 531.4 | 159.1 | 13/20 |
| fp8 | 496,071,680 | 1,421.1 | 1383.9 | 412.9 | 12/20 |
| fp64 | 3,951,975,936 | 4,717.1 | 826.8 | 243.6 | 20/20 |

Weight payload comes from the checkpoint shapes. Count tied weights once and each bias or normalization parameter at four bytes. For a row of width W, FP16/BF16 use 2W bytes, FP32 uses 4W and FP64 uses 8W. INT8 and FP8 use W + 4 bytes. INT4 uses ceil(W/2) + 4 × ceil(W/32). Peak RSS includes loading and is measured with macOS `/usr/bin/time -l`.

One process per mode, one three-token warmup, then four fixed prompts of 2, 2, 4 and 9 tokens from [the benchmark](/scripts/benchmark-weights.cpp). Greedy sampling with checkpoint defaults except temperature zero. First-token time averages four calls from starting generation through the first sample. Cached decode averages the next 16 tokens. Timings exclude loading and HTTP. The benchmark predates single-row BLAS support and used scalar dot products for one FP32 row. The results include the effect of SIMD. Runs are short and may include local background activity.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build --target duckinfer duckinfer_benchmark_weights
MODEL="$HOME/Library/Caches/DuckInfer/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775"
for mode in fp32 fp16 bf16 int8 w8a16 w8a8 int4 w4a16 w4a8 fp8 fp64; do
  /usr/bin/time -l ./build/duckinfer_benchmark_weights "$MODEL" "$mode"
done
```

Each output line gives mode, first-token milliseconds, total subsequent milliseconds and generated IDs. Compare IDs at the same position within each independent continuation.

| Prompt | FP32 IDs | INT8 IDs | INT4 IDs |
| --- | --- | --- | --- |
| 1 | 358 1079 264 48948 304 | Same | 358 1079 264 19342 4377 |
| 2 | 315 279 3146 374 264 | Same | 315 279 3146 374 279 |
| 3 | 17 3837 43288 66394 34187 | 17 9370 104552 105318 102021 | 17 3837 43288 66394 2130 |
| 4 | 9707 0 2585 646 358 | Same | Same |

An early mismatch changes later context. This small agreement check cannot establish task accuracy or a quality threshold. No tolerance was agreed. The pinned 1.5B checkpoint was unavailable locally. Linux, Windows, accelerator execution and larger workloads remain unverified.
