# Native model architecture support

**Status** · Design agreed on December 5, 2026 · Qwen2 and TinyLlama CPU CLI verified locally on Apple silicon · Windows, Linux, and GPU work tracked below

[System overview](/docs/architecture/README.md) · [C++ model checkpoints](/docs/architecture/cpp-module-design.md#model-checkpoints) · [Editable diagram](/docs/architecture/model-architecture-support.json)

![The checkpoint library reads config and SafeTensors from a pinned model snapshot. Invalid inputs produce load errors. Validated tensors and typed config go to the CPU decoder factory, which builds a decoder for ModelRunner.](/docs/architecture/model-architecture-support.svg)

## Decision

DuckInfer loads original Hugging Face checkpoints into its native C++ runtime. The registry uses the config’s `model_type` to select a family parser. The parsed config gives the decoder its layer count, dimensions, and supported options. Family code binds named SafeTensors weights and defines the order of normalization, attention, residuals, and feed-forward operations.

Duc asked to record this design in Codex on December 5, 2026. The agreed scope covers native checkpoint construction, architecture dispatch, decoder and request ownership, and the first compatibility cases. The first local implementation adds typed Qwen2 dispatch, CPU compatibility checks before weight loading, and greedy CPU generation. [Nonstreaming HTTP chat](/docs/architecture/cpp-module-design.md#http-chat-generation) uses the same runner as the CLI. Native execution is tracked in [#14](https://github.com/ducnguyen67201/DuckInfer/issues/14), with WebSocket token streaming in [#5](https://github.com/ducnguyen67201/DuckInfer/issues/5) and [#15](https://github.com/ducnguyen67201/DuckInfer/issues/15).

A family implementation serves multiple compatible checkpoints. Qwen2.5-0.5B and Qwen2.5-1.5B both select Qwen2, and their configs build 24 and 28 decoder blocks respectively. Each loaded instance has its own trained weights. Configuration describes supported parameters, while compiled family code supplies the executable graph. [0.5B config](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/config.json) · [1.5B config](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/config.json)

A universal block with switches for every architecture would accumulate interactions between attention, normalization, and weight layouts. Family decoders keep those rules together and share numerical kernels where their behavior matches. GGUF conversion or an external inference runtime would add a separate execution path. The selected path uses the existing Hugging Face snapshot cache and lets DuckInfer own and verify the forward pass.

## Startup and execution contract

| Stage | Owner | Contract |
| --- | --- | --- |
| Resolve the source | Checkpoint loader | Accept a local directory or Hugging Face model ID. Use one selected revision for config and weights. Reuse the cached revision. |
| Parse and check the config | Checkpoint catalog and execution caller | Resolve `model_type` into typed family config. Before a remote weight request or local weight open, run the caller’s optional backend capability check. Checkpoint inspection uses family schema validation alone. |
| Read and validate weights | Checkpoint loader and family handler | Verify required tensor names, shapes, and dtypes from file metadata. Apply the family’s tensor naming, bias, and tied-weight rules. Publish a downloaded snapshot after validation. The first CPU milestones use a single `model.safetensors` file. |
| Build the decoder | CPU execution target | Select the constructor once. Bind embeddings, the configured number of blocks, final normalization, and output projection. Own the prepared weights or hold their backing storage for the decoder’s lifetime. |
| Run a request | `ModelRunner` and `DecoderRequest` | Share immutable prepared weights. Each request owns its token position and per-layer KV cache. Prefill consumes the prompt and returns the last position’s logits. Decode appends tokens to that request’s cache. |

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

**CUDA on NVIDIA GPUs.** Add the optional tensor upload backend on Linux and verify that same upload path on native Windows. Follow with device-resident prefill and cached decode on Linux, then run the equivalent generation check on native Windows. Record GPU, driver, toolkit, and dtype for each verified setup. [CUDA upload #25](https://github.com/ducnguyen67201/DuckInfer/issues/25) · [Windows CUDA upload #26](https://github.com/ducnguyen67201/DuckInfer/issues/26)

Metal and CUDA are future full-inference backends. They can reuse the checkpoint validation and `DecoderModel` request contract, with backend-specific kernels, prepared weights, and request cache storage. Build the CPU path without requiring a GPU SDK.

## Qwen2 CPU baseline

The first CPU decoder supports full attention, standard RoPE, default head width, and SiLU in a single-file Qwen2 checkpoint. It uses FP32 prepared weights and supports tied and separate output projections.

On Apple silicon, `generate-tokens` was verified with the [original BF16 checkpoint at revision `7ae5576`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775). With prompt `[9707]`, CPU FP32 eager execution in Transformers 4.57.3 and PyTorch 2.14.0 matched DuckInfer’s `[271, 40, 1079]` for prefill and two cached steps. The largest absolute difference across the logits at those steps was below `7.5e-4`.

```sh
./build/duckinfer generate-tokens --model Qwen/Qwen2.5-0.5B-Instruct 3 9707 --temperature 0 --repetition-penalty 1
ctest --test-dir build --output-on-failure -R 'native_cpu_decoder|hugging_face_checkpoint'
```

## TinyLlama CPU verification

On Apple silicon, the [pinned TinyLlama checkpoint at revision `fe8a4ea`](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0/tree/fe8a4ea1ffedaf415f4da2f062534de366a451e6) inspected as 22 blocks and 201 tensors, with a separate output head. CPU FP32 eager execution in Transformers 4.57.3 and PyTorch 2.14.0 matched DuckInfer’s `[29991, 13, 13]` across prefill and two cached decode steps. The largest absolute difference across all logits was below `1.2e-4`. The initial Llama CPU path supports bias-free dense blocks and standard, unscaled RoPE.

```sh
./build/duckinfer generate-tokens --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 3 1 15043 3186
```

For a pinned local run, pass the downloaded snapshot directory with `--model`. The normal model-ID path reuses the pinned revision in DuckInfer’s cache.
