# DuckInfer C++ module design

[Back to the system overview](/docs/architecture/README.md#system-overview) · [Editable diagram source](/docs/architecture/cpp-module-design.json)

**Status — local IPC implemented.** The CLI runs the gateway client and engine in separate processes. The engine sends a fixed reply over ZMQ. Start the engine with `--print-submit` to show each decoded request in its terminal.

![Proposed C++ class structure. Gateway handles the client side and uses a RequestStreamRouter to deliver replies. Engine coordinates inference using a Scheduler to choose work and a ModelRunner to execute it.](/docs/architecture/cpp-module-design.svg)

The arrows show planned dependencies within each process. WebSocket routing, scheduling, and model inference are planned.

## Gateway process

`Gateway` sends the CLI request through `EngineClient`, which opens a ZMQ DEALER socket. It checks the request ID and sequence on the reply and uses one timeout for sending and receiving. `WebSocketEndpoint` and `RequestStreamRouter` are class placeholders for the client-facing path. [`@/src/gateway/gateway.hpp`](/src/gateway/gateway.hpp)

The CLI turns positional arguments into named fields for the engine address, typed request, and timeout. [`@/src/cli/arguments.hpp`](/src/cli/arguments.hpp)

## Engine process

`Engine` owns the `EngineEndpoint`, which binds a ZMQ ROUTER socket. The ZMQ routing identity selects the destination connection. The request ID identifies which request the reply belongs to. `Scheduler` and `ModelRunner` are class placeholders for the components that will choose and execute inference work. [`@/src/engine/engine.hpp`](/src/engine/engine.hpp)

The CLI passes the socket address to each process. `EngineClient` and `EngineEndpoint` use the shared transport validator so both ends require a concrete `ipc://` address. [`@/src/transport/ipc_address.hpp`](/src/transport/ipc_address.hpp)

## Typed requests at process boundaries

The IPC protocol uses `EngineRequestId` on versioned JSON messages. Each `Submit` produces a `Delta` and a `Finished` with the same ID. The ID must be 1–256 bytes and each JSON message is limited to 64 KiB. [`@/src/protocol/messages.hpp`](/src/protocol/messages.hpp)

The eventual WebSocket API will use a distinct type for the ID supplied by the client. The cancellation sketch shows how that ID maps to an engine request.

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
