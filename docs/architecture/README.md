# DuckInfer architecture

1. [System overview](#system-overview) follows a request through the serving system.
2. [C++ module design](/docs/architecture/cpp-module-design.md) zooms into the gateway and engine processes to show their proposed classes.
3. [Concurrent HTTP chat streams](/docs/architecture/cpp-module-design.md#concurrent-http-chat-streams) shows how the gateway routes overlapping replies and how the engine schedules generation.
4. [Model architecture support](/docs/architecture/model-architecture-support.md) specifies how a checkpoint becomes a native decoder. The [decoder execution diagram](/docs/architecture/model-architecture-support.md#decoder-execution) covers device selection, the shared layer, CPU and CUDA projections, and the shared CUDA constructor for compatible model families.
5. [Token selection](/docs/architecture/cpp-module-design.md#token-selection) shows the sampling configuration and request history.

## System overview

This diagram shows the proposed Phase 1 serving architecture for one Apple GPU, from a WebSocket client through the ZMQ process boundary to the scheduler and custom Metal backend. The C++20 stack for the server, runtime, and benchmark tools was approved in the project discussion on December 2, 2026. The [WebSocket gateway and local ZMQ connection](/docs/architecture/cpp-module-design.md#gateway-process) serve fixed replies. [Native CPU generation](/docs/architecture/model-architecture-support.md) runs through the CLI and [HTTP chat](/docs/architecture/cpp-module-design.md#http-chat-generation), which supports JSON and overlapping server-sent event streams. [Continuous batching](https://github.com/ducnguyen67201/DuckInfer/issues/9) and model-generated WebSocket streams are planned. The [gateway and engine startup design](/docs/architecture/cpp-module-design.md#cross-platform-local-startup) targets macOS, Linux, and Windows.

![DuckInfer Phase 1 architecture. The client connects to a WebSocket gateway, which uses ZMQ to reach the engine. The scheduler manages KV capacity and dispatches model steps to the Metal backend. A separate benchmark runner can replay requests against DuckInfer and a reference server.](/docs/architecture/system-overview.svg)

**Zoom into either process** to see its proposed C++ classes. [Gateway process](/docs/architecture/cpp-module-design.md#gateway-process) · [Engine process](/docs/architecture/cpp-module-design.md#engine-process)

[Editable diagram source](/docs/architecture/system-overview.json)

vLLM V1 informed the frontend–engine split, the use of ZMQ between processes, and where scheduling and KV-cache management live. DuckInfer’s design uses a WebSocket `/generate` endpoint and a C++ model runner with custom Metal kernels. [vLLM V1 process architecture](https://docs.vllm.ai/en/stable/design/arch_overview/#v1-process-architecture)
