# Native model architecture support

**Status** · Design agreed on December 5, 2026 · Qwen2 and TinyLlama CPU CLI verified locally on Apple silicon · Windows, Linux, and GPU work tracked below

[System overview](/docs/architecture/README.md) · [C++ model checkpoints](/docs/architecture/cpp-module-design.md#model-checkpoints) · [Editable diagram](/docs/architecture/model-architecture-support.json)

![The checkpoint library reads config and SafeTensors from a pinned model snapshot. Invalid inputs produce load errors. Validated tensors and typed config go to the CPU decoder factory, which builds a decoder for ModelRunner.](/docs/architecture/model-architecture-support.svg)

## Decision

DuckInfer loads original Hugging Face checkpoints into its native C++ runtime. The registry uses the config’s `model_type` to select a family parser. The parsed config gives the decoder its layer count, dimensions, and supported options. Family code binds named SafeTensors weights and selects the layer implementation that matches the architecture.

Duc asked to record this design in Codex on December 5, 2026. The agreed scope covers native checkpoint construction, architecture dispatch, decoder and request ownership, and the first compatibility cases. The first local implementation adds typed Qwen2 dispatch, CPU compatibility checks before weight loading, and greedy CPU generation. [Nonstreaming HTTP chat](/docs/architecture/cpp-module-design.md#http-chat-generation) uses the same runner as the CLI. Native execution is tracked in [#14](https://github.com/ducnguyen67201/DuckInfer/issues/14), with WebSocket token streaming in [#5](https://github.com/ducnguyen67201/DuckInfer/issues/5) and [#15](https://github.com/ducnguyen67201/DuckInfer/issues/15).

A family implementation serves multiple compatible checkpoints. Qwen2.5-0.5B and Qwen2.5-1.5B both select Qwen2, and their configs build 24 and 28 decoder blocks respectively. Each loaded instance has its own trained weights. Configuration describes supported parameters, while compiled family code supplies the executable graph. [0.5B config](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/config.json) · [1.5B config](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/config.json)

A universal block with switches for every architecture would accumulate interactions between attention, normalization, and weight layouts. Family decoders keep those rules together and share numerical kernels where their behavior matches. GGUF conversion or an external inference runtime would add a separate execution path. The selected path uses the existing Hugging Face snapshot cache and lets DuckInfer own and verify the forward pass.

## Startup and execution contract

| Stage | Owner | Contract |
| --- | --- | --- |
| Read the device selection | Execution caller | The CLI defaults to `--device auto`. Check explicit device availability before loading the checkpoint. |
| Resolve the source | Checkpoint loader | Accept a local directory or Hugging Face model ID. Use one selected revision for config and weights. Reuse the cached revision. |
| Parse and check the config | Checkpoint catalog and execution caller | Resolve `model_type` into typed family config. Resolve a compatible inference device before opening or downloading weights. Checkpoint inspection uses family schema validation alone. |
| Read and validate weights | Checkpoint loader and family handler | Verify required tensor names, shapes, and dtypes from file metadata. Apply the family’s tensor naming, bias, and tied-weight rules. Publish a downloaded snapshot after validation. The first CPU milestones use a single `model.safetensors` file. |
| Build the decoder | Decoder factory | Select the implementation for the requested device and checkpoint family. Bind embeddings, the configured number of blocks, final normalization, and output projection. Own the prepared weights or hold their backing storage for the decoder’s lifetime. |
| Run a request | `ModelRunner` and `DecoderRequest` | Share immutable prepared weights. Each request owns its position and block table lease. Complete prefix pages can be shared. Prefill consumes the prompt and returns the last position’s logits. Decode appends tokens to that request’s cache. |

The config check applies to the revision actually used, including a winning revision selected during concurrent cache publication. Report an unknown family, an unsupported backend option, and an invalid tensor or weight format as distinct errors. Treat Hub config and weight files as data and select execution code from the compiled catalog. [Checkpoint registry](/model-catalog/model_registry.cpp) · [Download and cache implementation](/src/model/hugging_face_checkpoint.cpp)

## C++ boundaries

![ModelRunner uses Checkpoint to build a DecoderModel. Qwen2Model and LlamaModel implement DecoderModel, which creates a DecoderRequest per request.](/docs/architecture/native-decoder-class-diagram.svg)

Duc approved this class diagram in Codex on December 5, 2026. The approved scope covers the checkpoint handoff, shared decoder interface, Qwen2 and Llama constructors, and per-request state. [Editable class diagram](/docs/architecture/native-decoder-class-diagram.json)

Keep family config parsing and tensor validation in `duckinfer_checkpoint`. Add family-specific fields to typed configs and expose common inspection metadata through `Checkpoint`. Preserve the existing Qwen2 `inspect-checkpoint` output. The CPU execution target owns backend preflight and decoder construction, and passes preflight to the loader as a caller-supplied check.

The first two-family milestone uses these interfaces:

```cpp
using FamilyConfig = std::variant<Qwen2Config, LlamaConfig>;
using Tensors = std::span<const TensorView>;

class Qwen2Model final : public DecoderModel {
public:
    Qwen2Model(const Qwen2Config& config, Tensors tensors);
    DecoderLimits limits() const override;
    std::unique_ptr<DecoderRequest> start_request() const override;
};

class LlamaModel final : public DecoderModel {
public:
    LlamaModel(const LlamaConfig& config, Tensors tensors);
    DecoderLimits limits() const override;
    std::unique_ptr<DecoderRequest> start_request() const override;
};

void require_cpu_support(const FamilyConfig& config);
std::unique_ptr<DecoderModel> make_cpu_decoder(const Checkpoint& checkpoint);
```

The CPU factory visits the typed config and calls the matching overload. The constructors build the block instances and bind their tensors. `TensorView` borrows file data from `Checkpoint`, so a decoder that retains those views must also retain the owner. The initial CPU path prepares owned weights. A request’s mutable state belongs to `DecoderRequest`. The factory selects the family at startup.

To add a family, register its parser and tensor validator under its `model_type`, add its config to `FamilyConfig`, and add a CPU preflight and factory overload. The decoder and request implement the family’s forward pass and cache behavior. A new checkpoint within a supported family uses the same path when its options and tensor format match.

### Decoder execution

![The startup factory selects a decoder by model family and device. ModelRunner creates one DecoderRequest per generation, and the request owns its KV cache. CPU and CUDA use the shared dense layer order and their own projection kernels. The Qwen2 and Llama adapters supply the same dense input types to the shared CUDA constructor.](/docs/architecture/decoder-execution-class-diagram.svg)

[Editable decoder execution diagram](/docs/architecture/decoder-execution-class-diagram.json)

#### Decoder device selection

Duc approved device selection in Codex on December 6, 2026. The approved scope covers selecting the decoder at startup by device and checkpoint family, keeping the existing model and request interfaces, and preparing for device-resident weights and per-request KV caches on CUDA and Metal. [Device-selection issue #44](https://github.com/ducnguyen67201/DuckInfer/issues/44)

In the December 6, 2026 Codex discussion, Duc approved automatic device selection with GPU preference and CPU fallback. `serve` and `generate-tokens` default to `--device auto`. As soon as the checkpoint config is available, `resolve_decoder_device(config, requested)` chooses `cuda:0` when CUDA is built in, an NVIDIA device is visible, and its decoder supports the checkpoint. Otherwise the resolver validates the CPU path and selects it. An explicit device requires both an available backend and a supported checkpoint. The engine prints the resolved device after preparing the model. [Device resolution](/src/engine/execution/model_runner.cpp) · [CUDA build instructions](/docs/build.md#build-with-cuda)

The CPU decoder selects its projection kernel inside `cpu::project()`. On macOS the separate tensor upload path can prepare a Metal embedding buffer during startup while the selected CPU decoder handles generation. [Model runner](/src/engine/execution/model_runner.cpp) · [Tensor storage](/docs/architecture/cpp-module-design.md#tensor-storage)

#### Shared dense decoder layer

Duc approved the shared dense decoder layer in Codex on December 6, 2026. The approved scope covers the common forward order and coarse CPU and CUDA operations. Qwen2 and Llama keep their family config and weight bindings. At approval, CPU ran both families and the CUDA path was specific to Qwen2.

**Status** · Implemented in the working tree. `forward_dense_layer(input, operations)` applies the same six steps to each backend. Each backend manages its own weights, activations, kernels, and per-request KV cache. The operation boundaries allow each backend to fuse its kernels where appropriate. This keeps the layer order in one place while preserving device-local data. [Shared layer implementation](/src/model/dense_layer.hpp) · [CPU layer](/src/model/cpu/dense_layer.cpp) · [CUDA decoder](/src/model/cuda/cuda_dense_decoder_model.cpp)

**Verification** · During the refactor, all 16 runnable CTest tests passed on macOS and on Ubuntu 24.04 ARM64 with CUDA 12.8 enabled. The pinned Qwen2 checkpoint reproduced the CPU token IDs `[271, 40, 1079]` on macOS. The [CUDA paging checks](/docs/build.md#verify-cuda-kv-paging) cover synthetic CPU comparisons and a real Qwen checkpoint against the earlier CUDA implementation. [Qwen2 CPU baseline](/docs/architecture/model-architecture-support.md#qwen2-cpu-baseline)

#### CPU prefill projections

Duc approved CPU prefill projections in Codex on December 5, 2026. The approved scope covers choosing the linear kernel inside the shared CPU projection for a single request.

**Status** · Implemented. Verified on Apple silicon with Accelerate enabled and disabled, and in an Ubuntu 24.04 ARM64 container with OpenBLAS enabled and disabled. The Windows x64 OpenBLAS projection passed a cross-build and link check. The native Windows CI job is ready to run the decoder fixture.

The CPU decoder passes the prompt rows to each layer during prefill. During single-request decode it passes one token row. [CPU decode batching](/docs/architecture/cpp-module-design.md#cpu-decode-batching) uses the same projection for rows from multiple requests. The shared projection uses a single FP32 `cblas_sgemm` call when there are multiple rows and the dimensions fit BLAS. CMake enables that path with Apple Accelerate on macOS or OpenBLAS on Linux and Windows when it finds the corresponding library. Each output row receives the optional bias. Single-row calls, dimensions outside the BLAS path, and builds without either library use portable dot products. [Projection implementation](/src/model/cpu/cpu_ops.cpp)

#### CPU tiled attention

On December 8, 2026, Duc approved implementing FlashAttention-style tiling for the CPU decoder. The shared Qwen2 and Llama layer takes up to four neighboring queries and visits its request’s keys and values in tiles of up to 64 positions. Each query tracks a running maximum, softmax denominator, and weighted value sum. The fixed score buffer replaces the previous buffer sized to the visible context. RoPE, grouped-query head mapping, and the causal limit use each request’s own sequence positions. [CPU implementation](/src/model/cpu/dense_layer.cpp) · [FlashAttention paper](https://arxiv.org/abs/2205.14135) · [Attention optimization issue #81](https://github.com/ducnguyen67201/DuckInfer/issues/81)

The tiled kernel resolves KV spans through the request’s block table and limits each tile to a single page. Its online softmax accumulates across page boundaries. [CPU working KV pages](/docs/architecture/cpp-module-design.md#cpu-working-kv-pages)

Local verification on macOS arm64 with Accelerate compared full prefill, chunked prefill, and token-by-token decode for Qwen2 and Llama fixtures against scalar reference logits across tile boundaries. A pinned Qwen2.5-0.5B-Instruct checkpoint also reproduced the same greedy HTTP stream output as the previous kernel.

#### CUDA prefill and decode

The optional CUDA decoder for compatible Qwen2 and Llama checkpoints uploads weights once. Each request maps its engine-issued block handles to GPU addresses, including any [read-only prefix pages](/docs/architecture/cpp-module-design.md#kv-prefix-cache). During prefill it passes the prompt rows through the shared dense layer. cuBLAS handles the linear projections. CUDA kernels handle embedding, RMSNorm, RoPE, causal grouped-query attention, SwiGLU, and residuals. Each subsequent decode step appends one token’s keys and values and attends over the valid cache prefix. Each forward pass copies input token IDs to the GPU and returns only the last row’s logits to the host sampler. [CUDA decoder](/src/model/cuda/cuda_dense_decoder_model.cpp) · [CUDA working KV pages](/docs/architecture/cpp-module-design.md#cuda-working-kv-pages)

The CUDA decoder uses FP32 throughout. Before paging, the shared decoder compiled and linked on Ubuntu 24.04 ARM64 with CUDA 12.8. Small Qwen2 and Llama fixtures verified tensor binding, CPU fallback, and the error when CUDA was explicitly requested on a host without an NVIDIA GPU. Before the engine took over block management, the paged decoder on a Tesla T4 passed both synthetic family fixtures and matched the contiguous CUDA implementation on a mixed-length Qwen2.5-0.5B-Instruct workload. [CUDA verification commands](/docs/build.md#verify-cuda-kv-paging)

##### Shared CUDA decoder construction

Duc approved shared CUDA decoder construction in Codex on December 6, 2026. The approved scope covers moving `DenseDecoderConfig` and `DenseModelTensors` out of the CPU namespace, binding checkpoint tensors in the family adapters, and constructing one CUDA decoder from those shared inputs. The dense decoder covers RMSNorm, standard RoPE, and SwiGLU. Tensor bindings can include Q/K/V biases for Qwen2 or leave them empty for Llama.

**Status** · Implemented in the working tree. The factory selects the family adapter to check config options and bind named weights. It passes the shared config, bound tensor views, and device ordinal to `CudaDenseDecoderModel`. The CUDA backend checks its own device availability and dense execution limits. A compatible new family can supply the same inputs through its adapter and qualify for CUDA after prefill and cached decode verification. A family with different block operations can use a separate decoder and reuse applicable CUDA kernels. [Shared decoder inputs](/src/model/dense_decoder_config.hpp) · [CUDA constructor](/src/model/cuda/cuda_dense_decoder_model.hpp)

## Milestones and verification

| Work | What it verifies |
| --- | --- |
| [Qwen2 CPU baseline · #14](https://github.com/ducnguyen67201/DuckInfer/issues/14) | Pin Qwen2.5-0.5B-Instruct and use it as the regression reference for prefill and cached decode. |
| [Llama family · #38](https://github.com/ducnguyen67201/DuckInfer/issues/38) | Implemented locally. The pinned TinyLlama checkpoint exercises Llama’s bias-free projections and separate output head. Qwen2 and Llama share the dense CPU execution path for RMSNorm, standard RoPE, grouped-query attention, and SwiGLU. |
| [Qwen2 checkpoint reuse · #39](https://github.com/ducnguyen67201/DuckInfer/issues/39) | Run [DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B/blob/ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562/config.json) through Qwen2 with its untied output head. Verify execution and cache reuse at the pinned revision. |
| [Native DeepSeek V2 · #40](https://github.com/ducnguyen67201/DuckInfer/issues/40) | Add indexed SafeTensors loading and establish measured memory use, then verify latent attention, YaRN scaling, and expert routing. Run the full [pinned V2-Lite checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite-Chat/blob/85864749cd611b4353ce1decdb286193298f64c7/config.json) after those prerequisites. |

GPT-2 is an example of a separate family. Its learned positions, LayerNorm, fused QKV layout, and GELU show where a family implementation differs. TinyLlama is the second-family checkpoint identified in #38. [GPT-2 implementation](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/gpt2/modeling_gpt2.py)

For each CPU milestone, record the checkpoint revision, hardware, execution dtype, reference version, prompt IDs, and generated IDs. Match the pinned Transformers reference for prefill and two cached decode steps. Compare last-position logits against a recorded tolerance when the test harness exposes them. Exercise cache reuse, request isolation, missing required tensors, and an unsupported CPU config that fails before a weight request. Preserve checkpoint inspection for a valid config outside the CPU decoder’s supported subset.

## Platform roadmap

CPU remains the reference for backend parity. The first Windows target is native x64 with MSVC and vcpkg. The first Linux target is Ubuntu 24.04 x86-64 using the existing Linux CI lane. Both use the same CPU decoder and checkpoint cache. Run the small decoder fixture in CI and record a separate full-checkpoint generation smoke run on each platform. [Windows CPU #41](https://github.com/ducnguyen67201/DuckInfer/issues/41) · [Linux CPU #42](https://github.com/ducnguyen67201/DuckInfer/issues/42)

**Metal on Apple silicon.** Extend the existing tensor upload path to run one complete prefill and two cached decode steps on the GPU. Place the weights and request KV state on the device. Check greedy IDs and logits against the CPU reference for the pinned Qwen2 checkpoint. Record the device, dtype, and parity tolerance. [Metal tensor upload #12](https://github.com/ducnguyen67201/DuckInfer/issues/12)

**CUDA on NVIDIA GPUs.** Compare the pinned Qwen2 and TinyLlama checkpoints with the CPU reference on Linux and Windows. Record GPU, driver, toolkit, dtype, and logits tolerance. [CUDA upload #25](https://github.com/ducnguyen67201/DuckInfer/issues/25) · [Windows CUDA upload #26](https://github.com/ducnguyen67201/DuckInfer/issues/26)

## Qwen2 CPU baseline

The first CPU decoder supports full attention, standard RoPE, default head width, and SiLU in a single-file Qwen2 checkpoint. It uses FP32 prepared weights and supports tied and separate output projections.

On Apple silicon, `generate-tokens` was verified with the [original BF16 checkpoint at revision `7ae5576`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775). With prompt `[9707]`, CPU FP32 eager execution in Transformers 4.57.3 and PyTorch 2.14.0 matched DuckInfer’s `[271, 40, 1079]` for prefill and two cached steps. The largest absolute difference across the logits at those steps was below `7.5e-4`.

```sh
./build/duckinfer generate-tokens --model Qwen/Qwen2.5-0.5B-Instruct 3 9707 --device cpu --temperature 0 --repetition-penalty 1
ctest --test-dir build --output-on-failure -R 'native_cpu_decoder|hugging_face_checkpoint'
```

## TinyLlama CPU verification

On Apple silicon, the [pinned TinyLlama checkpoint at revision `fe8a4ea`](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0/tree/fe8a4ea1ffedaf415f4da2f062534de366a451e6) inspected as 22 blocks and 201 tensors, with a separate output head. CPU FP32 eager execution in Transformers 4.57.3 and PyTorch 2.14.0 matched DuckInfer’s `[29991, 13, 13]` across prefill and two cached decode steps. The largest absolute difference across all logits was below `1.2e-4`. The initial Llama CPU path supports bias-free dense blocks and standard, unscaled RoPE.

```sh
./build/duckinfer generate-tokens --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 3 1 15043 3186 --device cpu
```

For a pinned local run, pass the downloaded snapshot directory with `--model`. The normal model-ID path reuses the pinned revision in DuckInfer’s cache.
