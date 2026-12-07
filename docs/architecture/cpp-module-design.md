# DuckInfer C++ module design

[Back to the system overview](/docs/architecture/README.md#system-overview) · [Editable diagram source](/docs/architecture/cpp-module-design.json)

**Status** · CPU and CUDA generation for HTTP chat with JSON and SSE responses · Up to five active HTTP chat generations per engine · Fixed replies on WebSocket `/generate`. `duckinfer serve` starts the engine in a separate process and opens the loopback gateway. [Run the server](/README.md#run-the-server) · [HTTP chat completions](/README.md#http-chat-completions)

![Proposed C++ class structure. Gateway handles the client side and uses a RequestStreamRouter to deliver replies. Engine coordinates inference using a Scheduler to choose work and a ModelRunner to execute it.](/docs/architecture/cpp-module-design.svg)

The arrows show the intended dependencies within each process. The [concurrent HTTP chat diagram](#concurrent-http-chat-streams) details the current gateway and engine scheduling path.

## Gateway process

[`GatewayEndpoint`](/src/gateway/gateway_endpoint.hpp) accepts client connections for both WebSocket `/generate` and HTTP `POST /v1/chat/completions`. On `/generate`, the gateway validates each JSON request and registers it with [`RequestStreamRouter`](/src/gateway/request_stream_router.hpp) before submission. The router associates the engine request ID with its WebSocket connection and client request ID. It removes the mapping when the request completes or the socket closes.

[`EngineClient`](/src/gateway/engine_client.hpp) reuses a ZMQ DEALER socket on the engine worker thread. The gateway forwards `Delta` and `Finished` to the original WebSocket with the client request ID. WebSocket writes are queued in order per connection.

### HTTP chat generation

![The gateway tokenizes an HTTP chat request, sends prompt IDs to the engine over ZeroMQ, and returns decoded text as one JSON reply or as server-sent events.](/docs/architecture/http-chat-generation.svg)

[`ChatCompletionsHandler`](/src/gateway/chat_completions_handler.hpp) validates `messages`, renders the served model’s `chat_template`, and encodes the prompt. The gateway assigns an internal request ID, such as `chat-1`, and submits it with the prompt token IDs and output token budget over loopback ZMQ. The worker posts events to the gateway I/O thread. The handler formats the JSON reply or SSE events for `GatewayEndpoint` to write to the client. The diagram’s source links point to the implementation before the handler files were renamed. [Editable request flow](/docs/architecture/http-chat-generation.json) · [HTTP entry point #34](https://github.com/ducnguyen67201/DuckInfer/issues/34)

For `stream: true`, the gateway detokenizes each update with the request’s decoder state, which buffers partial UTF-8 characters. It sends `text/event-stream` on the original HTTP connection. Each completion chunk uses the same public completion ID and creation time. [HTTP streaming issue #65](https://github.com/ducnguyen67201/DuckInfer/issues/65)

The gateway computes usage from the size of the encoded prompt and the generated token IDs in the final engine reply. JSON replies always include these totals on success. Streams send them when the client requests `stream_options.include_usage`. [Request options and usage fields](/README.md#http-chat-completions)

The engine owns the prepared decoder for the server’s lifetime. The gateway loads the model’s tokenizer and template once at startup.

#### Concurrent HTTP chat streams

![Two HTTP clients illustrate overlapping requests. One ZeroMQ connection carries generation commands, cancellations, and replies. The engine rotates through active requests, each with its own working KV buffers and access to the shared prompt prefix cache.](/docs/architecture/concurrent-http-chat-architecture.svg)

On December 7, 2026, Duc approved the two-stream design in the Codex discussion for [issue #78](https://github.com/ducnguyen67201/DuckInfer/issues/78). That approval covered two active generations, alternating individual decode turns, routing by the existing request ID, and request-scoped cancellation. Alternating turns lets the second stream produce output while the first is active and reuses the decoder’s single-request operations. [Rendered architecture](/docs/architecture/concurrent-http-chat-architecture.svg) · [Editable architecture](/docs/architecture/concurrent-http-chat-architecture.json)

The current implementation sets the limit to five active HTTP chat generations per engine. A single decode turn still advances one request. Running tokens from multiple requests in one model step is the [continuous batching follow-up](https://github.com/ducnguyen67201/DuckInfer/issues/9).

The gateway queues up to 64 waiting requests. One worker-owned DEALER socket carries generation commands and replies for all active requests through the engine’s ROUTER socket. The worker checks each request’s token sequence and routes events by internal request ID. An SSE disconnect or an active generation timeout sends a cancellation command on that connection. The engine matches the cancellation using the ROUTER identity and request ID together. [Gateway worker](/src/gateway/engine_worker.cpp) · [Engine endpoint](/src/engine/engine.cpp)

The engine endpoint passes generation and cancellation commands to `GenerationManager`. The manager owns the active requests, prefills each admitted request, and advances one decode step per turn in round-robin order. Each generation owns its sampler, token position, output IDs, and working KV buffers. Completion, failure, or cancellation releases that state. Valid snapshots from prefill can stay in the shared [prompt prefix cache](#kv-prefix-cache). `ModelRunner::generate()` uses the same generation state to run one request to completion for the CLI.

The two-stream overlap and disconnect checks passed on macOS arm64 with the CPU backend and the pinned Qwen2.5-0.5B-Instruct checkpoint. Verification on CUDA, Linux, and Windows is pending. [Reproduce the checks](/CONTRIBUTING.md#verify-overlapping-http-chat-streams)

## Engine process

`Engine` owns the `EngineEndpoint`, which binds a ZMQ ROUTER socket. The ZMQ routing identity selects the destination connection. The request ID ties the reply to its request. At startup, `ModelRunner` gets its decoder from the device factory. By default the engine selects CUDA for a compatible Qwen2 or Llama checkpoint when CUDA is available, and the CPU decoder otherwise. [Decoder device selection](/docs/architecture/model-architecture-support.md#decoder-device-selection) · [`@/src/engine/engine.hpp`](/src/engine/engine.hpp) · [`@/src/engine/model_runner.hpp`](/src/engine/model_runner.hpp)

### KV prefix cache

On December 6, 2026, Duc agreed in the Codex discussion on one prefix cache manager per serving engine for its selected model and device. CPU and CUDA share matching, accounting, and eviction. The manager controls snapshot retention, and each decoder defines its snapshot layout and allocates storage on its selected device. This lets both backends restore into their existing contiguous request buffers. A paged design would require attention to read block tables, and a host offload tier would add transfers between the GPU and CPU.

`ModelRunner` looks up the longest exact prefix of complete 16-token blocks. It restores matching keys and values into the request’s private layer buffers and prefills the remaining suffix. At least the final prompt token runs through prefill to produce its logits, and the sampler receives the full prompt. CUDA capture and restore use device-to-device copies on the selected GPU. The restore finishes before the decoder advances its position, and the lease keeps the snapshot alive until the copy completes. [Snapshot interface](/src/model/cacheable_decoder_request.hpp) · [CUDA implementation](/src/model/cuda/cuda_dense_decoder_model.cpp)

After prefill succeeds, the engine retains immutable prompt blocks for later requests. The manager indexes each block by its parent and exact token IDs and checks the generation of each block ID when resolving a slot. The payload budget covers retained snapshots in the selected backend’s memory. Each active request allocates its own working buffers for prefill and decode. The CPU chat fixture passed on macOS arm64. The same fixture can exercise CUDA on a Linux host with an NVIDIA GPU. [Cache manager](/src/engine/kv_cache/kv_cache_manager.hpp) · [Cache settings and logs](/README.md#kv-prefix-cache) · [CUDA fixture](/docs/build.md#verify-cuda-prefix-reuse) · [Logging issue #74](https://github.com/ducnguyen67201/DuckInfer/issues/74)

### Token selection

![DuckInfer applies checkpoint sampling defaults and request overrides to the engine defaults. ModelRunner passes the resolved settings and prompt to a request-local sampler, which selects IDs from decoder logits and tracks token history.](/docs/architecture/token-sampling.svg)

At model startup, `Checkpoint` reads supported sampling fields from the optional `generation_config.json` beside `config.json`. Hugging Face metadata comes from the same pinned revision as the weights. `ModelRunner` retains the model defaults after checkpoint release. At generation time it applies CLI or HTTP overrides field by field. The HTTP gateway forwards only the provided options over loopback ZMQ with the prompt IDs and token budget, including explicit values that disable inherited filters.

The runner creates one `TokenSampler` per request. The decoder produces logits. The sampler applies repetition penalty to distinct token IDs seen in the prompt and output, selects the next token, and tracks its own random state. [Editable sampling diagram](/docs/architecture/token-sampling.json) · [Sampling options](/README.md#token-sampling)

## Model checkpoints

The [native model architecture support spec](/docs/architecture/model-architecture-support.md) defines how the checkpoint loader hands off to execution and how to add a decoder family.

`Checkpoint` reads `model_type` from a local `config.json`. The model catalog lists supported types and their handlers in `MODEL_REGISTRY`. The registry is compiled into DuckInfer and rejects unsupported types before opening the weight file. [`@/model-catalog/model_registry.cpp`](/model-catalog/model_registry.cpp)

To support another model type, implement its `read_config` and `validate_weights` callbacks in a model-specific folder under `src/model/`. Add the handler source to the `duckinfer_checkpoint` target and register the callbacks under its `model_type` in `MODEL_REGISTRY`. The Qwen2 and Llama handlers validate their own config schemas and tensor bindings. [`@/CMakeLists.txt`](/CMakeLists.txt) · [`@/src/model/qwen2/qwen2_checkpoint.cpp`](/src/model/qwen2/qwen2_checkpoint.cpp) · [`@/src/model/llama/llama_checkpoint.cpp`](/src/model/llama/llama_checkpoint.cpp)

`Checkpoint` owns the host buffer for one `model.safetensors` file. Tensor views expose names, shapes, and bytes in their stored BF16, FP16, or FP32 type. [Checkpoint loading issue](https://github.com/ducnguyen67201/DuckInfer/issues/11)

`inspect-checkpoint` accepts an existing directory or a public Hugging Face `owner/model` ID. For a model ID, DuckInfer resolves `main` to a commit on the first run. It checks `config.json` before fetching weights from that same commit. The download is staged and validated before DuckInfer publishes the snapshot. Subsequent runs reuse the selected revision, even if `main` has moved. [Download and cache issue](https://github.com/ducnguyen67201/DuckInfer/issues/17)

The cache defaults to `~/Library/Caches/DuckInfer` on macOS, `$XDG_CACHE_HOME/duckinfer` or `~/.cache/duckinfer` on Linux, and `%LOCALAPPDATA%\DuckInfer\Cache` on Windows. To pass a missing relative local path in `owner/model` form, start it with `./`. [Manage cached models and override the cache location](/README.md#manage-cached-models)

The checkpoint and tokenizer loaders share the cache module for revision lookup and snapshot publication. The same module serves `models list` and `models remove`. [`@/src/model/checkpoint_cache.hpp`](/src/model/checkpoint_cache.hpp)

The model adapter passes the normalization kind and config epsilon to the CPU decoder. During construction, `build_norm()` selects the CPU kernel and prepares the scale and any bias from checkpoint tensors. The decoder calls the prepared operation wherever the architecture requires normalization. Qwen2 and Llama use RMSNorm at their attention and feed-forward inputs and before the output projection. The builder also supports LayerNorm for future model adapters. [`@/src/model/cpu/normalization.cpp`](/src/model/cpu/normalization.cpp)

The CPU and CUDA decoders for Qwen2 and Llama call `forward_dense_layer`. The family adapters handle config checks and weight bindings. Both adapters can supply the shared config and tensors to `CudaDenseDecoderModel`. Each decoder holds its prepared weights and supplies the operations for its device. Each request owns its KV state on that device. [Shared dense decoder layer design](/docs/architecture/model-architecture-support.md#shared-dense-decoder-layer)

Host loading was verified on macOS with Qwen2.5-0.5B-Instruct in BF16 and with FP16, FP32, and mixed-dtype fixtures. [Verify checkpoint loading](/CONTRIBUTING.md#verify-checkpoint-loading)

## Tokenizer

`Tokenizer` loads a Hugging Face `tokenizer.json` into process memory through the Hugging Face Tokenizers Rust library. The C++ interface exposes raw-text `encode` and `decode`. The library applies the vocabulary, pre-tokenization rules, and decoder defined by the file. Tokenization uses the CPU. [`@/src/tokenizer/tokenizer.hpp`](/src/tokenizer/tokenizer.hpp) · [Issue #13](https://github.com/ducnguyen67201/DuckInfer/issues/13)

`tokenize` accepts a directory or a public Hugging Face model ID with a compatible `tokenizer.json`. A Hub tokenizer shares the same revision cache as its checkpoint. DuckInfer backfills missing files from that revision whether the tokenizer or weights were downloaded first. A cached tokenizer also works for model architectures outside the checkpoint registry. [Inspect tokenization](/README.md#inspect-tokenization)

## Tensor storage

`ExecutionBackend` prepares a `BackendTensor` from a checkpoint `TensorView`. The tensor carries its shape, dtype, and logical byte size. `MetalBackend` copies the host bytes into an owned shared Metal buffer on macOS. Readback uses a GPU copy into a second shared buffer and waits for completion before returning the tensor bytes. [`@/src/backend/execution_backend.hpp`](/src/backend/execution_backend.hpp) · [`@/src/backend/metal_backend.cpp`](/src/backend/metal_backend.cpp) · [Issue #12](https://github.com/ducnguyen67201/DuckInfer/issues/12)

`serve --model` resolves a local directory or Hugging Face model ID through the same checkpoint loader as `inspect-checkpoint`. The engine prepares the selected decoder, releases the host checkpoint, and signals readiness before the gateway starts. On macOS, it also holds the Metal embedding tensor until shutdown. [Run the server](/README.md#run-the-server) · [Decoder device selection](/docs/architecture/model-architecture-support.md#decoder-device-selection)

## Cross-platform local startup

The launcher starts the engine with a system-assigned loopback ZeroMQ port. When a model is selected, startup waits for device validation and model preparation. After the engine reports readiness, the launcher passes its resolved address to the gateway. It terminates and reaps the child on shutdown. [`@/src/server/engine_process.cpp`](/src/server/engine_process.cpp)

The default transport uses loopback TCP on macOS, Linux, and Windows. This avoids creating a temporary socket directory and lets the OS choose a free port. Direct filesystem-backed IPC remains available on ZeroMQ builds that support it. [Issue #4](https://github.com/ducnguyen67201/DuckInfer/issues/4) · [ZeroMQ local TCP addresses](https://libzmq.readthedocs.io/en/latest/zmq_tcp.html#assigning-a-local-address-to-a-socket)

### Internal IPC smoke check

On a host with ZeroMQ IPC support, start the engine from the repository root in one terminal.

```sh
./build/duckinfer engine ipc:///tmp/duckinfer-quickstart.sock
```

Wait for `Engine ready`, then send a request from a second terminal in the same directory.

```sh
./build/duckinfer gateway ipc:///tmp/duckinfer-quickstart.sock request-1 "Hello"
```

Check that the gateway prints this reply.

```text
request-1 DuckInfer engine reply
```

Press Ctrl+C in the engine terminal to stop it.

## Typed requests at process boundaries

The gateway and engine exchange version 1 JSON messages over local ZeroMQ. The engine uses the ZeroMQ routing identity to reply to the originating connection and echoes the `request_id` to identify the request. An `EngineRequestId` is 1–256 bytes. Each JSON payload is limited to 64 KiB. [`@/src/protocol/messages.hpp`](/src/protocol/messages.hpp) · [`@/src/protocol/messages.cpp`](/src/protocol/messages.cpp)

| Request | Reply |
| --- | --- |
| `Submit` carries a text prompt. | The placeholder path replies with `Delta` followed by `Finished`. |
| `Generate` carries a nonempty array of unsigned 32-bit prompt `token_ids`, a `max_new_tokens` budget from 1 to 128, optional `sampling` overrides, and an optional `stream` flag. | With `stream: true`, each non-EOS token produces a `GeneratedToken` with a one-based `seq` and a `token_id` before the terminal result. `Generated` contains the completed batch of new token IDs and `reached_eos`. `GenerationFailure` contains a diagnostic `message` and an `invalid_request` flag. True identifies invalid generation input. False covers an unavailable decoder or an engine failure. |
| `CancelGeneration` carries the request ID of an active HTTP generation. The gateway sends it when an active SSE client disconnects or a submitted generation times out. | One-way command. The engine releases the matching generation if it is still active. |

Malformed wire payloads are logged and discarded during decoding. These examples show a streaming request, one token update, the two possible terminal replies, and a cancellation for another request.

```jsonl
{"version":1,"type":"generate","request_id":"req-42","token_ids":[14990],"max_new_tokens":1,"sampling":{"temperature":0},"stream":true}
{"version":1,"type":"generated_token","request_id":"req-42","seq":1,"token_id":3837}
{"version":1,"type":"generated","request_id":"req-42","token_ids":[3837],"reached_eos":false}
{"version":1,"type":"generation_failure","request_id":"req-42","invalid_request":false,"message":"The engine has no loaded model"}
{"version":1,"type":"cancel_generation","request_id":"req-43"}
```

HTTP `POST /v1/chat/completions` sends `Generate` through the gateway worker. A nonstreaming request returns a `chat.completion` JSON object with the complete text in `choices[0].message.content`. A streaming request returns `data:` events with `chat.completion.chunk` objects and text in `choices[0].delta.content`. Both paths report `finish_reason` as `stop` at EOS and `length` at the token limit. A successful stream ends with `data: [DONE]`. The gateway returns a JSON error if generation fails before the stream starts, or an SSE data frame with an `error` object if it fails after the headers. WebSocket `/generate` still uses `Submit` for fixed replies. [OpenAI Chat Completions streaming events](https://developers.openai.com/api/reference/resources/chat/subresources/completions/streaming-events/)

The WebSocket API uses `ClientRequestId` for the ID supplied by the client. Its planned cancellation path will validate that ID and use the connection’s `RequestStreamRouter` entry to find the associated `EngineRequestId`.
