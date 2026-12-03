# DuckInfer C++ module design

[Back to the system overview](/docs/architecture/README.md#system-overview) · [Editable diagram source](/docs/architecture/cpp-module-design.json)

**Status — WebSocket serving with fixed replies.** `duckinfer serve` starts the engine in a separate process and opens `/generate`. [Run the server](/README.md#run-the-server)

![Proposed C++ class structure. Gateway handles the client side and uses a RequestStreamRouter to deliver replies. Engine coordinates inference using a Scheduler to choose work and a ModelRunner to execute it.](/docs/architecture/cpp-module-design.svg)

The arrows show the intended dependencies within each process. Scheduling and model inference are planned.

## Gateway process

[`WebSocketEndpoint`](/src/gateway/websocket_endpoint.hpp) owns the connections on `/generate`. The gateway validates each JSON request and registers it with [`RequestStreamRouter`](/src/gateway/request_stream_router.hpp) before submission. The router associates the engine request ID with its WebSocket connection and client request ID. It removes the mapping when the request completes or the socket closes.

[`EngineClient`](/src/gateway/engine_client.hpp) reuses a ZMQ DEALER socket on the engine worker thread. The gateway forwards `Delta` and `Finished` to the original WebSocket with the client request ID. WebSocket writes are queued in order per connection.

## Engine process

`Engine` owns the `EngineEndpoint`, which binds a ZMQ ROUTER socket. The ZMQ routing identity selects the destination connection. The request ID identifies which request the reply belongs to. `Scheduler` and `ModelRunner` are class placeholders for the components that will choose and execute inference work. [`@/src/engine/engine.hpp`](/src/engine/engine.hpp)

## Local model checkpoint

`Checkpoint` reads `model_type` from a local `config.json`. The model catalog lists supported types and their handlers in `MODEL_REGISTRY`. The registry is compiled into DuckInfer and rejects unsupported types before opening the weight file. [`@/model-catalog/model_registry.cpp`](/model-catalog/model_registry.cpp)

To support another model type, implement its `read_config` and `validate_weights` callbacks in a model-specific folder under `src/model/`. Add the handler source to the `duckinfer_checkpoint` target and register the callbacks under its `model_type` in `MODEL_REGISTRY`. The Qwen2 handler validates its config and checks tensor names and shapes after `SafetensorsFile` reads the weights. [`@/CMakeLists.txt`](/CMakeLists.txt) · [`@/src/model/qwen2/qwen2_checkpoint.cpp`](/src/model/qwen2/qwen2_checkpoint.cpp)

`Checkpoint` owns the host buffer for one `model.safetensors` file. Tensor views expose names, shapes, and bytes in their stored BF16, FP16, or FP32 type. Fetch the checkpoint files before calling `inspect-checkpoint`. [Checkpoint loading issue](https://github.com/ducnguyen67201/DuckInfer/issues/11)

Host loading was verified on macOS with Qwen2.5-0.5B-Instruct in BF16 and with FP16, FP32, and mixed-dtype fixtures. [Verify checkpoint loading](/CONTRIBUTING.md#verify-checkpoint-loading)

## Cross-platform local startup

The launcher starts the engine with a system-assigned loopback ZeroMQ port. After the engine binds, the launcher passes its resolved address to the gateway. It terminates and reaps the child on shutdown. [`@/src/server/engine_process.cpp`](/src/server/engine_process.cpp)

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

The IPC protocol uses `EngineRequestId` on versioned JSON messages. Each `Submit` produces a `Delta` and a `Finished` with the same ID. The ID must be 1–256 bytes and each JSON message is limited to 64 KiB. [`@/src/protocol/messages.hpp`](/src/protocol/messages.hpp)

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
