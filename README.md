# ![DuckInfer](/docs/assets/duckinfer-banner.png)

<p align="center"><strong>LLM inference and serving in C++</strong></p>

<p align="center">
  <a href="/CMakeLists.txt"><img src="https://img.shields.io/badge/C%2B%2B-20-118979" alt="C++20"></a>
  <a href="https://github.com/ducnguyen67201/DuckInfer/actions/workflows/ci.yml"><img src="https://github.com/ducnguyen67201/DuckInfer/actions/workflows/ci.yml/badge.svg?event=pull_request" alt="CI status"></a>
  <img src="https://img.shields.io/badge/status-early%20development-b57614" alt="Status: early development">
</p>

<p align="center"><a href="/docs/architecture/README.md">System overview</a> · <a href="/CONTRIBUTING.md">Contributing</a></p>

## Description

DuckInfer is a from-scratch engine for serving pretrained language models. The first target is a single Apple GPU with a custom Metal backend.

The gateway and engine communicate over local ZeroMQ. The WebSocket API, model execution, and benchmark runner are planned.

## Quick start

Build with CMake 3.20+, a C++20 compiler, cppzmq, and nlohmann/json.

On macOS, install the libraries with Homebrew.

```sh
brew install cppzmq nlohmann-json
```

On Ubuntu, install the development packages.

```sh
sudo apt-get install cppzmq-dev nlohmann-json3-dev pkg-config
```

```sh
cmake -S . -B build
cmake --build build
```

### Run the IPC round trip

Start the engine from the repository root in one terminal.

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

## Documentation

- [System overview](/docs/architecture/README.md)
- [C++ module design](/docs/architecture/cpp-module-design.md)
- [Contributing](/CONTRIBUTING.md)

## License

DuckInfer's original code and documentation are all rights reserved. See the [copyright notice](/LICENSE) and [third-party notices](/THIRD_PARTY_NOTICES).

## Acknowledgements

<!-- Credit third-party libraries and contributions here as the project grows. -->
