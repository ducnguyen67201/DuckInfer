# CPU weight quantization

Choose a weight format once per model load. These examples use an existing local Qwen2 checkpoint.

```sh
./build/duckinfer generate-tokens --model "$MODEL" 5 9707 11 --device cpu --quantization int8 --temperature 0
./build/duckinfer serve --model "$MODEL" --quantization int4
```

| Selection | Status | Storage and execution |
| --- | --- | --- |
| Omitted or `fp32` | Existing default | Floating SafeTensors expanded to FP32. Existing Qwen2 and Llama device rules apply. |
| `int8` | Implemented for Qwen2 CPU | Signed bytes from −127 to 127, one FP32 scale per output row |
| `int4` | Implemented for Qwen2 CPU | Signed codes from −7 to 7, two per byte, one FP32 scale per group of up to 32 columns |
| GGUF, AWQ, GPTQ, MLX, FP8, other widths | Unsupported | Require format-specific metadata, weight readers and kernels |
| Packed Llama, CUDA or Metal | Unsupported | Explicit incompatible combinations fail. Auto selects CPU for both packed modes. |

The loader accepts floating BF16, FP16 and FP32 tensors. Packing happens at startup and leaves files unchanged. The checkpoint reader rejects non-null `quantization_config`, `quantization` and `compression_config` metadata. A file containing packed codes needs its own reader even if its filename ends in `.safetensors`.

[WeightMatrix](/src/model/cpu/weight_matrix.cpp) divides each group’s maximum absolute value by the positive code limit and rounds to the nearest signed code. Zero groups use zero codes. Each INT4 row begins on a byte boundary with the first value in the low nibble. The last nibble is padded for odd widths. The loader uses one group of float scratch space.

Attention Q/K/V/output, MLP gate/up/down and the vocabulary projection use the selected format. Tied models share one packed embedding and vocabulary matrix. Lookup expands only requested rows. An untied input embedding stays FP32. Packed serving skips the extra macOS Metal embedding copy. Biases, normalization, activations, accumulation and KV storage stay FP32. The packed kernel uses ARM64 NEON where available and portable scalar code elsewhere. It accumulates each group before applying its scale. Both prompt and cached decode batches use this path.

Adding another DuckInfer format requires its own packing, row lookup and dot product tests. The current CLI names describe DuckInfer’s in-memory layouts only.

## Local measurements for [issue 80](https://github.com/ducnguyen67201/DuckInfer/issues/80)

Base `bf66380705949309394cd4b868eac0341c64e37a` with the quantization changes in this branch. Apple M4 Max, macOS arm64, AppleClang 17 Release, Accelerate for FP32 multi-row projections and NEON for packed projections. [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) BF16 with tied vocabulary.

| Mode | Weight payload (bytes) | Peak RSS (MiB) | First token (ms) | Cached ms/token | Token agreement |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 1,976,131,072 | 2,832.4 | 104.5 | 233.0 | 20/20 |
| INT8 | 496,071,680 | 1,421.2 | 153.2 | 45.5 | 16/20 |
| INT4 | 309,011,968 | 1,244.6 | 159.0 | 47.7 | 16/20 |

Payload is calculated from SafeTensors shapes. Count each vector at four bytes per element and each matrix row of width W at 4W, W + 4 or ceil(W/2) + 4 × ceil(W/32) bytes respectively. Count tied weights once. This excludes runtime allocations and allocator overhead. Peak process RSS from macOS `/usr/bin/time -l` includes checkpoint loading.

One process per mode, one three-token warmup, then four fixed prompts of 2, 2, 4 and 9 tokens from [the benchmark](/scripts/benchmark-weights.cpp). Greedy sampling with checkpoint defaults except temperature zero. First-token time averages four calls from starting generation through the first sample. Cached decode averages the next 16 tokens. Timings exclude loading and HTTP. FP32 uses the existing scalar single-row dot product. These results compare current implementations and include the effect of SIMD. The nine-token prompt took 107 ms in FP32 and 312/320 ms in INT8/INT4, driving the mean first-token regression.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build --target duckinfer duckinfer_benchmark_weights
MODEL="$HOME/Library/Caches/DuckInfer/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775"
for mode in fp32 int8 int4; do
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
