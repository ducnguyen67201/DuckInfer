# DuckInfer C++ module design

[Back to the system overview](README.md#system-overview) · [Editable diagram source](cpp-module-design.json)

**Status — class scaffold.** CMake compiles both modules into the starter executable, which prints `DuckInfer`. The diagram shows the intended collaboration between the classes. [Current entry point](../../src/main.cpp)

![Proposed C++ class structure. Gateway handles the client side and uses a RequestStreamRouter to deliver replies. Engine coordinates inference using a Scheduler to choose work and a ModelRunner to execute it.](cpp-module-design.svg)

The arrows show planned dependencies within each process. The scaffold establishes which class owns each collaborator. Request handling and inference are planned.

## Gateway process

`Gateway` owns placeholders for `WebSocketEndpoint`, `RequestStreamRouter`, and `EngineClient`. They will handle client connections, match replies to clients, and exchange messages with the engine, respectively. [Gateway header](../../src/gateway/gateway.hpp)

## Engine process

`Engine` owns placeholders for `Scheduler` and `ModelRunner`. The scheduler will choose what work runs next, and the runner will execute it. [Engine header](../../src/engine/engine.hpp)

## Typed requests at process boundaries

Use a distinct C++ type for the ID supplied by the client and the ID assigned by the server. This sketch uses strings for both IDs.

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
