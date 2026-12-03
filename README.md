# ![DuckInfer](/docs/assets/duckinfer-banner.png)

<p align="center"><strong>LLM inference and serving in C++</strong></p>

<p align="center">
  <a href="/CMakeLists.txt"><img src="https://img.shields.io/badge/C%2B%2B-20-118979" alt="C++20"></a>
  <a href="https://github.com/ducnguyen67201/DuckInfer/actions/workflows/ci.yml"><img src="https://github.com/ducnguyen67201/DuckInfer/actions/workflows/ci.yml/badge.svg?event=pull_request" alt="CI status"></a>
  <img src="https://img.shields.io/badge/status-early%20development-b57614" alt="Status: early development">
</p>

<p align="center"><a href="/docs/architecture/README.md">System overview</a> · <a href="/CONTRIBUTING.md">Contributing</a></p>

## Description

DuckInfer is a C++ inference engine built to make pretrained language models easy to serve.

## Quick start

Build with CMake 3.20+, a C++20 compiler, Boost headers, cppzmq, libuv, and nlohmann/json.

On macOS, install the libraries with Homebrew.

```sh
brew install boost cppzmq libuv nlohmann-json
```

On Ubuntu, install the development packages.

```sh
sudo apt-get install cppzmq-dev libboost-dev libuv1-dev nlohmann-json3-dev pkg-config
```

For Windows, see the [Windows build instructions](/docs/build.md).

```sh
cmake -S . -B build
cmake --build build
```

### Run the server

```sh
./build/duckinfer serve
```

Wait for `Gateway ready`. In Postman, open a WebSocket connection to `ws://127.0.0.1:8080/generate` and send this JSON message. [Postman WebSocket guide](https://learning.postman.com/docs/use/send-requests/protocols/websocket/work-with-websocket-messages)

```json
{"type":"generate","request_id":"request-1","prompt":"Hello"}
```

The current build sends the fixed text `DuckInfer engine reply` in a `delta` message, followed by `finished`. Both carry `request-1`. Press Ctrl+C to stop DuckInfer.

## Documentation

- [System overview](/docs/architecture/README.md)
- [C++ module design](/docs/architecture/cpp-module-design.md)
- [Verify checkpoint loading](/CONTRIBUTING.md#verify-checkpoint-loading)
- [Contributing](/CONTRIBUTING.md)

## License

DuckInfer's original code and documentation are all rights reserved. See the [copyright notice](/LICENSE) and [third-party notices](/THIRD_PARTY_NOTICES).

## Acknowledgements

<!-- Credit third-party libraries and contributions here as the project grows. -->
