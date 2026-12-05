# DuckInfer C++ module design

[Back to the system overview](/docs/architecture/README.md#system-overview) · [Editable diagram source](/docs/architecture/cpp-module-design.json)

**Status** · CPU generation for nonstreaming HTTP chat · Fixed replies on WebSocket `/generate`. `duckinfer serve` starts the engine in a separate process and opens the loopback gateway. [Run the server](/README.md#run-the-server) · [HTTP chat completions](/README.md#http-chat-completions)

![Proposed C++ class structure. Gateway handles the client side and uses a RequestStreamRouter to deliver replies. Engine coordinates inference using a Scheduler to choose work and a ModelRunner to execute it.](/docs/architecture/cpp-module-design.svg)

The arrows show the intended dependencies within each process. Scheduling and real-token streaming are planned.

## Gateway process

[`WebSocketEndpoint`](/src/gateway/websocket_endpoint.hpp) owns the connections on `/generate`. The gateway validates each JSON request and registers it with [`RequestStreamRouter`](/src/gateway/request_stream_router.hpp) before submission. The router associates the engine request ID with its WebSocket connection and client request ID. It removes the mapping when the request completes or the socket closes.

[`EngineClient`](/src/gateway/engine_client.hpp) reuses a ZMQ DEALER socket on the engine worker thread. The gateway forwards `Delta` and `Finished` to the original WebSocket with the client request ID. WebSocket writes are queued in order per connection.

### HTTP chat generation

![The gateway validates and tokenizes a chat request, sends prompt IDs over loopback ZMQ, and decodes the generated IDs from the engine.](/docs/architecture/http-chat-generation.svg)

[`ChatCompletions`](/src/gateway/chat_completions.hpp) validates `messages`, renders the served model’s `chat_template`, and encodes the prompt. The gateway worker submits token IDs and a token budget over loopback ZMQ. The engine calls the same `ModelRunner::generate()` used by the CLI. The worker posts the generated IDs back to the gateway I/O thread, where the tokenizer decodes the IDs into one HTTP reply. [Editable request flow](/docs/architecture/http-chat-generation.json) · [HTTP entry point #34](https://github.com/ducnguyen67201/DuckInfer/issues/34)

The engine owns the prepared decoder for the server’s lifetime. Each HTTP request gets its own token position and KV cache. The gateway loads the model’s tokenizer and template once at startup. Verified with the pinned Qwen2 checkpoint on Apple silicon.

## Engine process

`Engine` owns the `EngineEndpoint`, which binds a ZMQ ROUTER socket. The ZMQ routing identity selects the destination connection. The request ID ties the reply to its request. Server startup creates a CPU `ModelRunner` for the selected checkpoint. The HTTP and CLI paths use the native Qwen2 or Llama decoder for prefill and decode. [`@/src/engine/engine.hpp`](/src/engine/engine.hpp) · [`@/src/engine/model_runner.hpp`](/src/engine/model_runner.hpp)

### Token selection

![DuckInfer applies checkpoint sampling defaults and request overrides to the engine defaults. ModelRunner passes the resolved settings and prompt to a request-local sampler, which selects IDs from decoder logits and tracks token history.](/docs/architecture/token-sampling.svg)

At model startup, `Checkpoint` reads supported sampling fields from the optional `generation_config.json` beside `config.json`. Hugging Face metadata comes from the same pinned revision as the weights. `ModelRunner` retains the model defaults after checkpoint release. At generation time it applies caller overrides field by field. The CLI and HTTP request wiring is in later slices of the stack.

The runner creates one `TokenSampler` per request. The decoder produces logits. The sampler applies repetition penalty to distinct token IDs seen in the prompt and output, selects the next token, and tracks its own random state. [Editable sampling diagram](/docs/architecture/token-sampling.json) · [Sampling options](/README.md#token-sampling)

## Model checkpoints

`Checkpoint` reads `model_type` from a local `config.json`. The compiled `MODEL_REGISTRY` selects a family-specific config and tensor validator. The checkpoint library supports inspection of Qwen2 and Llama checkpoints and rejects unsupported types before opening the weight file. [`@/model-catalog/model_registry.cpp`](/model-catalog/model_registry.cpp)

To support another model type, implement its `read_config` and `validate_weights` callbacks in a model-specific folder under `src/model/`. Add the handler source to the `duckinfer_checkpoint` target and register the callbacks under its `model_type` in `MODEL_REGISTRY`. Each handler validates the config and binds named tensors and shapes. A caller can also supply a config check that runs before weights open or download. [`@/CMakeLists.txt`](/CMakeLists.txt) · [`@/src/model/qwen2/qwen2_checkpoint.cpp`](/src/model/qwen2/qwen2_checkpoint.cpp) · [`@/src/model/llama/llama_checkpoint.cpp`](/src/model/llama/llama_checkpoint.cpp)

`Checkpoint` owns the host buffer for one `model.safetensors` file. Tensor views expose names, shapes, and bytes in their stored BF16, FP16, or FP32 type. [Checkpoint loading issue](https://github.com/ducnguyen67201/DuckInfer/issues/11)

`inspect-checkpoint` accepts an existing directory or a public Hugging Face `owner/model` ID. For a model ID, DuckInfer resolves `main` to a commit on the first run. It checks `config.json` before fetching weights from that same commit. The download is staged and validated before DuckInfer publishes the snapshot. Subsequent runs reuse the selected revision, even if `main` has moved. [Download and cache issue](https://github.com/ducnguyen67201/DuckInfer/issues/17)

The cache defaults to `~/Library/Caches/DuckInfer` on macOS, `$XDG_CACHE_HOME/duckinfer` or `~/.cache/duckinfer` on Linux, and `%LOCALAPPDATA%\DuckInfer\Cache` on Windows. To pass a missing relative local path in `owner/model` form, start it with `./`. [Manage cached models and override the cache location](/README.md#manage-cached-models)

The checkpoint and tokenizer loaders share the cache module for revision lookup and snapshot publication. The same module serves `models list` and `models remove`. [`@/src/model/checkpoint_cache.hpp`](/src/model/checkpoint_cache.hpp)

The model adapter passes the normalization kind and config epsilon to the CPU decoder. During construction, `build_norm()` selects the CPU kernel and prepares the scale and any bias from checkpoint tensors. The decoder calls the prepared operation wherever the architecture requires normalization. Qwen2 and Llama use RMSNorm at their attention and feed-forward inputs and before the output projection. The builder also supports LayerNorm for future model adapters. [`@/src/model/cpu/normalization.cpp`](/src/model/cpu/normalization.cpp)

Host loading was verified on macOS with Qwen2.5-0.5B-Instruct in BF16 and with FP16, FP32, and mixed-dtype fixtures. [Verify checkpoint loading](/CONTRIBUTING.md#verify-checkpoint-loading)

## CPU decoder families

Qwen2 and Llama bind their checkpoint's tensors in separate model adapters. Both use one CPU decoder for standard rotary position embeddings, grouped-query attention, RMSNorm, and SwiGLU. Qwen2 provides query, key, and value biases. The supported Llama path uses bias-free projections. The decoder holds shared weights and gives each request its own position and KV cache. [`@/src/model/decoder_model.hpp`](/src/model/decoder_model.hpp) · [`@/src/model/cpu/dense_decoder.cpp`](/src/model/cpu/dense_decoder.cpp)

The CPU `ModelRunner` selects a decoder from the typed checkpoint configuration. It opens a fresh request, runs prompt prefill, and appends the highest-scoring token on each step until it reaches the token budget or EOS. The macOS engine startup probe uses the existing Metal embedding upload. [`@/src/engine/model_runner.cpp`](/src/engine/model_runner.cpp)

## Tokenizer

`Tokenizer` loads a Hugging Face `tokenizer.json` into process memory through the Hugging Face Tokenizers Rust library. The C++ interface exposes raw-text `encode` and `decode`. The library applies the vocabulary, pre-tokenization rules, and decoder defined by the file. Tokenization uses the CPU. [`@/src/tokenizer/tokenizer.hpp`](/src/tokenizer/tokenizer.hpp) · [Issue #13](https://github.com/ducnguyen67201/DuckInfer/issues/13)

`tokenize` accepts a directory or a public Hugging Face model ID with a compatible `tokenizer.json`. A Hub tokenizer shares the same revision cache as its checkpoint. DuckInfer backfills missing files from that revision whether the tokenizer or weights were downloaded first. A cached tokenizer also works for model architectures outside the checkpoint registry. [Inspect tokenization](/README.md#inspect-tokenization)

## Tensor storage

`ExecutionBackend` prepares a `BackendTensor` from a checkpoint `TensorView`. The tensor carries its shape, dtype, and logical byte size. `MetalBackend` copies the host bytes into an owned shared Metal buffer on macOS. Readback uses a GPU copy into a second shared buffer and waits for completion before returning the tensor bytes. [`@/src/backend/execution_backend.hpp`](/src/backend/execution_backend.hpp) · [`@/src/backend/metal_backend.cpp`](/src/backend/metal_backend.cpp) · [Issue #12](https://github.com/ducnguyen67201/DuckInfer/issues/12)

On macOS, `serve --model` resolves a local directory or Hugging Face model ID through the same checkpoint loader as `inspect-checkpoint`. The engine prepares `model.embed_tokens.weight`, releases the host checkpoint, and holds the Metal tensor until shutdown. The gateway opens after engine readiness. CPU and CUDA backends are planned. [Run the server](/README.md#run-the-server)

## Cross-platform local startup

The launcher starts the engine with a system-assigned loopback ZeroMQ port. When a model is selected, startup waits for checkpoint loading and the Metal allocation. After the engine reports readiness, the launcher passes its resolved address to the gateway. It terminates and reaps the child on shutdown. [`@/src/server/engine_process.cpp`](/src/server/engine_process.cpp)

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
| `Generate` carries a nonempty array of unsigned 32-bit prompt `token_ids`, a `max_new_tokens` budget from 1 to 128, and optional `sampling` overrides. | The engine sends one terminal result. `Generated` contains the completed batch of new token IDs and `reached_eos`. `GenerationFailure` contains a diagnostic `message` and an `invalid_request` flag. True identifies invalid generation input. False covers an unavailable decoder or an engine failure. |

Malformed wire payloads are logged and discarded during decoding. These examples show the request payload and the two possible terminal reply payloads.

```jsonl
{"version":1,"type":"generate","request_id":"req-42","token_ids":[14990],"max_new_tokens":3,"sampling":{"temperature":0}}
{"version":1,"type":"generated","request_id":"req-42","token_ids":[3837,35946,104133],"reached_eos":false}
{"version":1,"type":"generation_failure","request_id":"req-42","invalid_request":false,"message":"The engine has no loaded model"}
```

HTTP `POST /v1/chat/completions` sends `Generate` through the gateway worker. The gateway decodes the completed token batch into `choices[0].message.content` in a single `chat.completion` JSON response. It reports `finish_reason` as `stop` when the engine reaches EOS and `length` when it reaches the token budget. HTTP accepts `stream` omitted or set to `false`. WebSocket `/generate` still uses `Submit` for fixed replies.

OpenAI-style HTTP streaming uses server-sent events with `data:` lines carrying `chat.completion.chunk` JSON objects. [OpenAI Chat Completions streaming events](https://developers.openai.com/api/reference/resources/chat/subresources/completions/streaming-events/)

The WebSocket API uses a distinct type for the ID supplied by the client. The planned cancellation path will use the same ID mapping.

```cpp
struct ClientRequestId {
    std::string value;
};

struct EngineRequestId {
    std::string value;
};

struct Cancel {
    EngineRequestId request_id;
};
```

1. `WebSocketEndpoint` validates the incoming cancel message and reads its `ClientRequestId`.
2. `RequestStreamRouter` looks up the request using the current connection and that client ID. If it finds an active request, it builds a `Cancel` with the corresponding `EngineRequestId` for `EngineClient` to send.
3. `EngineEndpoint` decodes and validates the wire message before passing the typed command to `Scheduler`.

Use the same pattern for `Submit`. Decode at the receiving endpoint and carry typed values through scheduling and model execution.
