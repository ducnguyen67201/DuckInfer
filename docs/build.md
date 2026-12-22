# Platform builds

## Build on Windows

Install MSVC and the Windows SDK through Visual Studio or the standalone Microsoft C++ Build Tools. Open an x64 Developer PowerShell with CMake and vcpkg available. Install [Rust and Cargo](https://rustup.rs/) with the MSVC toolchain for the same architecture as your C++ build. Set `VCPKG_ROOT` to your vcpkg checkout and run these commands from the DuckInfer repository root. [Microsoft's command-line build tools guide](https://learn.microsoft.com/en-us/cpp/build/building-on-the-command-line?view=msvc-170) · [Microsoft's vcpkg setup guide](https://learn.microsoft.com/en-us/vcpkg/get_started/get-started)

The Windows examples use the Visual Studio 2022 generator. For Visual Studio 2026 or its Build Tools, use `-G "Visual Studio 18 2026"` with CMake 4.2 or newer. [CMake generator documentation](https://cmake.org/cmake/help/v4.2/generator/Visual%20Studio%2018%202026.html)

```powershell
& "$env:VCPKG_ROOT/vcpkg.exe" install --triplet x64-windows boost-beast cppzmq curl libuv nlohmann-json
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 "-DCMAKE_TOOLCHAIN_FILE=$env:VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake" -DVCPKG_TARGET_TRIPLET=x64-windows
cmake --build build --config Release
.\build\Release\duckinfer.exe serve
```

To accelerate FP32 CPU prefill and decode, optionally install OpenBLAS with the same vcpkg triplet as the other dependencies, then rerun the CMake configure and build commands above.

```powershell
& "$env:VCPKG_ROOT/vcpkg.exe" install --triplet x64-windows openblas
```

The Windows CI job uses the Visual Studio 2026 toolchain on the `windows-2025` runner. It checks that CMake selected OpenBLAS and runs the native prefill and cached decode fixture. The Windows x64 projection passed a cross-build and link check. Full-checkpoint Windows verification is tracked in [#41](https://github.com/ducnguyen67201/DuckInfer/issues/41).

## Build with CUDA

Install the NVIDIA driver and CUDA Toolkit 12 or newer on a Linux or Windows machine with an NVIDIA GPU. Use a host compiler supported by the installed toolkit. Set `CMAKE_CUDA_ARCHITECTURES` to your GPU’s compute capability without the decimal. The commands below use `86` for an example Ampere GPU. [NVIDIA compute capabilities](https://developer.nvidia.com/cuda-gpus)

On Linux, install the C++ and Rust dependencies from the [quick start](/README.md#quick-start), then run:

```sh
cmake -S . -B build-cuda -DDUCKINFER_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-cuda
./build-cuda/duckinfer serve --model Qwen/Qwen2.5-0.5B-Instruct --device cuda:0
```

On Windows, install the dependencies above and use a Visual Studio developer PowerShell:

```powershell
cmake -S . -B build-cuda -G "Visual Studio 17 2022" -A x64 "-DCMAKE_TOOLCHAIN_FILE=$env:VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake" -DVCPKG_TARGET_TRIPLET=x64-windows -DDUCKINFER_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-cuda --config Release
.\build-cuda\Release\duckinfer.exe serve --model Qwen/Qwen2.5-0.5B-Instruct --device cuda:0
```

The shared CUDA decoder accepts compatible Qwen2 and Llama checkpoints with full attention, standard RoPE, default head width, and a SwiGLU MLP using SiLU. Each family adapter checks its own config and binds its tensors. The decoder stores weights, activations, and the request’s KV cache in FP32 on the GPU. Plan for roughly four bytes per parameter for device weights, plus KV cache and working memory.

For token-ID input, run generation directly:

```sh
./build-cuda/duckinfer generate-tokens --model Qwen/Qwen2.5-0.5B-Instruct 3 9707 --device cuda:0 --temperature 0 --repetition-penalty 1
```

The build option defaults to off. With CUDA enabled, `--device auto` selects the first visible NVIDIA device for a compatible checkpoint. Use `--device cuda:N` to select a particular visible device index or `--device cpu` to select the CPU decoder. Linux paging tests passed on a Tesla T4. A native Windows CUDA build remains unverified. [CUDA implementation](/docs/architecture/model-architecture-support.md#cuda-prefill-and-decode)

### CUDA working KV budget

The CUDA decoder uses up to the lesser of 2,048 MiB and half the free device memory measured after loading model weights for its working KV pool. Set `DUCKINFER_CUDA_KV_CACHE_MIB` to a positive integer to override the default. The effective budget is capped by free VRAM, rounded down to complete 16-token pages, and limited by the model context and engine concurrency. Slabs grow on demand. Retained prefixes share that pool. Leave room for activations, device tables and CUDA and cuBLAS workspaces when choosing an override. [CUDA working KV design](/docs/architecture/cpp-module-design.md#cuda-working-kv-pages)

### Verify CUDA KV paging

The [engine-owned block manager](/docs/architecture/cpp-module-design.md#working-kv-admission), shared prefix pages and [local execution steps](/docs/architecture/cpp-module-design.md#local-step-execution) still need NVIDIA verification. The following results cover the earlier decoder-owned pool.

On December 13, 2026, the CUDA kernel and native decoder fixtures passed on Ubuntu 24.04 x86-64 with an NVIDIA Tesla T4, driver 580.82.07 and CUDA 13.0.88. The native fixture compared synthetic Qwen2 and Llama checkpoints against CPU. A separate FP32 comparison used the same pinned Qwen2.5-0.5B-Instruct checkpoint on the paged and contiguous CUDA builds. Greedy IDs and logits matched at every generation step, and both builds streamed identical text for each prompt.

The mixed-length run measured aggregate serving throughput and sampled whole-device VRAM. It did not isolate working KV allocations. Separate checks remain for Compute Sanitizer, HTTP cancellation and HTTP prefix reuse on CUDA.

Build with `BUILD_TESTING=ON` and run the native fixture on an NVIDIA GPU. The fixture checks planned prefill and decode, rejects duplicate results and compares greedy tokens with standalone generation. It creates two-layer Qwen2 and Llama checkpoints with grouped-query attention. It compares FP32 logits with CPU to an absolute tolerance of `2e-5` and checks greedy token IDs after full prefill, chunked prefill, and token-by-token decode at 15, 16, 17, 31, 32, and 33 tokens. It also checks shared page identity, private tails, capacity limits and reader logits after the producer retires and its private page is reused. Pass the visible CUDA device index after the flag. [Native decoder fixture](/tests/native_cpu_decoder_test.cpp)

```sh
ctest --test-dir build-cuda -R '^cuda_paged_attention$' --output-on-failure
./build-cuda/duckinfer_native_cpu_decoder_test --test-cuda-paging 0
compute-sanitizer --tool memcheck --error-exitcode 1 \
  ./build-cuda/duckinfer_native_cpu_decoder_test --test-cuda-paging 0
```

The CTest case compares the paged CUDA kernel with the contiguous CUDA kernel using nonsequential physical page IDs. It skips on a host without a usable CUDA device. [CUDA kernel fixture](/tests/cuda_paged_attention_test.cpp)

For a multi-configuration Windows build, use `build-cuda\Release\duckinfer_native_cpu_decoder_test.exe`. To exercise HTTP cancellation on Linux, use a local copy of the pinned Qwen2.5-0.5B-Instruct checkpoint containing tokenizer files. The fixture compares overlapping streams with standalone generation and checks that the surviving stream still matches after the other client disconnects. [Pinned checkpoint](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775)

```sh
python3 tests/chat_cpu_roundtrip_test.py build-cuda/duckinfer \
  --cuda-paging-model /path/to/qwen2.5-0.5b-instruct
```

Use the pinned contiguous CUDA build at `72b7255` for mixed-length performance comparisons on the same GPU. Keep the checkpoint, precision, prompts, output budgets, and prefix settings fixed. Record first-token latency, decode throughput, and KV payload bytes in use, leased, and allocated separately from total process VRAM. [Contiguous CUDA baseline](https://github.com/ducnguyen67201/DuckInfer/tree/72b7255) · [NVIDIA Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/)

### Verify CUDA prefix reuse

After building on Linux, run the local chat fixture with Python and a visible CUDA device. The fixture creates a small checkpoint locally and exercises JSON and SSE responses.

```sh
python3 tests/chat_cpu_roundtrip_test.py build-cuda/duckinfer build-cuda/duckinfer_native_cpu_decoder_test --prefix-cache-device cuda:0
```

The fixture sends two pairs of 17-token prompts. In each pair, the first request misses and the second reports `cached_prompt_tokens=16` and `hit_pct=94.1`. The fixture passed on CPU on macOS arm64. Both shared-page decoder and HTTP prefix checks remain unverified on NVIDIA hardware. [Cache settings and logs](/README.md#kv-prefix-cache)
