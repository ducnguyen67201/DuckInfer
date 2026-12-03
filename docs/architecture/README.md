# DuckInfer architecture

1. [System overview](#system-overview) follows a request through the serving system.
2. [C++ module design](/docs/architecture/cpp-module-design.md) zooms into the gateway and engine processes to show their proposed classes.

## System overview

This diagram shows the proposed Phase 1 serving architecture for one Apple GPU, from a WebSocket client through the ZMQ process boundary to the scheduler and custom Metal backend. The C++20 stack for the server, runtime, and benchmark tools was approved in the project discussion on December 2, 2026. The [local ZMQ connection](/docs/architecture/cpp-module-design.md#gateway-process) is implemented. WebSocket serving and model inference are planned.

![DuckInfer Phase 1 architecture. The client connects to a WebSocket gateway, which uses ZMQ to reach the engine. The scheduler manages KV capacity and dispatches model steps to the Metal backend. A separate benchmark runner can replay requests against DuckInfer and a reference server.](/docs/architecture/system-overview.svg)

**Zoom into either process** to see its proposed C++ classes. [Gateway process](/docs/architecture/cpp-module-design.md#gateway-process) · [Engine process](/docs/architecture/cpp-module-design.md#engine-process)

[Editable diagram source](/docs/architecture/system-overview.json)

vLLM V1 informed the frontend–engine split, the use of ZMQ between processes, and where scheduling and KV-cache management live. DuckInfer’s design uses a WebSocket `/generate` endpoint and a C++ model runner with custom Metal kernels. [vLLM V1 process architecture](https://docs.vllm.ai/en/stable/design/arch_overview/#v1-process-architecture)
