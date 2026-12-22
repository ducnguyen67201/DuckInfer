# Contributing to DuckInfer

## Write code people can follow

- Use names that say what the value represents or what the function does. Prefer `prompt_token_count`, `reserve_kv_capacity`, and `release_finished_requests`.
- Give each function one clear job. Keep related steps together so a reader can follow the flow in order. Prefer a straightforward loop and explicit branches when they make the code easier to read.
- Extract a helper when its name explains a domain rule, it contains logic shared by real callers, or it isolates a dependency such as a GPU API. Keep a simple operation near its caller when that makes it easier to understand.
- Make ownership and units clear at interfaces. In the inference path, distinguish token counts, bytes, and time.
- Use names and control flow to explain routine code. Reserve comments for library-level contracts that callers need to know, such as when they can reuse a buffer. Put design rationale in the [architecture docs](/docs/architecture/README.md).

### State machines

- Give each lifecycle its own small file beside the component that owns it. Keep the state type, legal moves and checked updates together. Keep queue order, storage and I/O in the caller.
- List legal moves in one pure `can_transition(from, to)` function. Use an exhaustive switch over a scoped enum in C++ or a transition table in JavaScript.
- Keep state writes in one checked transition method. Validate before changing queues, reservations or output. Handle duplicate events explicitly and keep repeated notifications from changing a revision twice. Cleanup paths must stay safe without throwing.
- Test allowed and rejected moves, cancellation and late results. A reused slot needs a fresh request identity. See [chat requests](/src/engine/scheduling/request_lifecycle.hpp), [video jobs](/src/engine/media/job_lifecycle.hpp) and [browser replies](/ui/chat-state.mjs).

## Keep responsibilities clear

Follow the boundaries in the [system overview](/docs/architecture/README.md). The scheduler chooses which requests and tokens to run. The model runner executes that plan and returns results. The gateway delivers those results to the right client. Within one component, start with concrete types and introduce an interface when it serves a real boundary, such as CPU and Metal implementations of the same model step.

### Module layout

- Group files by responsibility. Keep a component’s header, implementation, [state machine](#state-machines) and private helpers together. Use the existing module when it already owns the behavior.
- Keep the subsystem entry point and coordination code at its root. Give a distinct responsibility its own directory when it spans several files. Name the directory for the work it does.
- In [the engine](/src/engine/engine.cpp), keep the request loop at the root. Put queue and request state in [scheduling](/src/engine/scheduling/scheduler.hpp), the runner and step types in [execution](/src/engine/execution/model_runner.hpp), page and prefix management in [kv_cache](/src/engine/kv_cache/kv_block_manager.hpp), and video job management in [media](/src/engine/media/media_job_manager.hpp).
- When moving files, update includes, header guards, build targets, tests and live documentation links together. Preserve source references pinned to historical commits.

## Before submitting a change

- Keep the change focused and update any affected docs alongside it. Follow the documentation rules in [`@/AGENTS.md`](/AGENTS.md).
- Format changed C++ files using the root [`@/.clang-format`](/.clang-format), taken from [llama.cpp’s configuration](https://github.com/ggml-org/llama.cpp/blob/master/.clang-format). Check the current executable with `clang-format --dry-run --Werror src/main.cpp`. On macOS with Xcode, use `xcrun clang-format` if needed.
- Run the build and relevant checks. For inference changes, describe how you verified the output. Include the measured workload and setup when claiming a performance improvement.
- In review, trace one input through the change. Check that the names, ownership, and boundaries make it easy to explain what happens and where work can fail.

## Track implementation work

Start the [Implementation task template](/.github/ISSUE_TEMPLATE/implementation.md) with the current behavior and the intended outcome. Link to the specific design section, code, or prior issue a contributor should read first. Add the scope, acceptance checks, and any prerequisite issues. With GitHub CLI authenticated, run this from the repository root using a Markdown file for the issue body.

```sh
./scripts/create-issue.sh "Issue title" path/to/issue.md
```

Pass `-` as the second argument to read the body from standard input. The script opens the issue in DuckInfer and prints its URL.

By default, the script assigns one label using the first matching title rule below. It matches whole words and ignores capitalization.

1. `documentation` for titles starting with `doc`, `docs`, `document`, `documentation`, or `README`, or a documentation edit such as `Update the README` or `Fix docs`.
2. `bug` for titles starting with `bug`, `bugfix`, `crash`, `fix`, or `regression`.
3. `question` for titles starting with `question`, `how`, or `why`, or ending in a question mark.
4. `enhancement` for other titles, including routine implementation work.

To override the inferred label, append one `--label NAME` for each label you want. Use the exact label names from DuckInfer and quote names containing spaces. The script checks every label against the repository before creating the issue.

```sh
./scripts/create-issue.sh "Fix model loading" path/to/issue.md --label bug --label "help wanted"
```

## Pull request checks

The [GitHub Actions workflow](/.github/workflows/ci.yml) runs when a pull request opens, reopens, or receives a new commit. It lints Markdown links, checks source formatting, builds the program with Clang, runs the C++ tests and `clang-tidy`, and launches the executable. Review `clang-tidy` warnings in the job log.

After building, run the same C++ tests locally. The checkpoint and chat tests use small fixtures and run offline.

```sh
ctest --test-dir build --output-on-failure
```

With a multi-config generator such as Visual Studio, add `-C Release` or select the configuration you built.

## Verify overlapping HTTP chat streams

Start the server in one terminal and wait for `Gateway ready`.

```sh
./build/duckinfer serve --model Qwen/Qwen2.5-0.5B-Instruct --device cpu
```

Prepare the two requests below in separate terminals. Start A first. When its first nonempty `delta.content` appears, run B.

```sh
curl -NsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen2.5-0.5B-Instruct","messages":[{"role":"user","content":"Print the integers from 1 through 300, in order, one per line. Keep counting."}],"stream":true,"temperature":0,"repetition_penalty":1,"max_tokens":128}'
```

```sh
curl -NsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen2.5-0.5B-Instruct","messages":[{"role":"user","content":"List twenty fruits with a short description of each."}],"stream":true,"temperature":0,"repetition_penalty":1,"max_tokens":64}'
```

B should emit text before A emits its chunk with a `finish_reason`. Each stream should keep its own completion ID and end with one `data: [DONE]`. The server should log both requests as admitted under the same engine PID.

Run each request on its own with the same greedy settings. Compare its ordered `delta.content` chunks with the overlapping run.

Repeat the run and press Ctrl+C in A’s terminal after both streams emit text. Check that the engine logs `Chat cancelled` for A’s request ID while B reaches `data: [DONE]`.

For the same check in the browser, use the prompts above in separate chats. After both replies start, switch back to A and select **Stop reply**, press **Esc**, or delete A’s chat. B should keep streaming. [Browser setup](/README.md#browser-chat) · [Concurrent stream design](/docs/architecture/cpp-module-design.md#concurrent-http-chat-streams)

## Verify CPU decode batching

Point the HTTP round-trip test at a local [Qwen2.5-0.5B-Instruct checkpoint with tokenizer files](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775). The test starts a CPU server on a free loopback port, sends B after A starts streaming, and checks for a successful model forward listing both request IDs. It compares each stream's ordered text chunks and finish reason with its standalone result, checks for one terminal event and `[DONE]` per stream, and disconnects A in a second overlapping run while B completes.

```sh
python3 tests/chat_cpu_roundtrip_test.py ./build/duckinfer \
  --decode-batching-model /path/to/qwen2.5-0.5b-instruct
```

For the two-slot admission check, make a temporary source copy, set `MAX_ACTIVE_GENERATIONS` to `2` in [`@/src/protocol/messages.hpp`](/src/protocol/messages.hpp), and build that copy. Point the same command at the two-slot binary and add `--check-two-slot-admission`. It submits C after B yields text and before the test sees B complete. The engine trace must show B completing, C entering the engine, and A completing, in that order. [CPU decode batching design](/docs/architecture/cpp-module-design.md#cpu-decode-batching)

## Verify the CPU memory budget

Use the [batching test checkpoint](#verify-cpu-decode-batching) to check waiting, prefix reuse, HTTP 400 for oversized requests and recovery after cancellation in a [five-page pool](/docs/architecture/cpp-module-design.md#cpu-memory-budget).

```sh
python3 tests/chat_cpu_roundtrip_test.py ./build/duckinfer --cpu-memory-model /path/to/qwen2.5-0.5b-instruct
```

## Verify checkpoint loading

After building DuckInfer, run the following commands from the repository root in a POSIX shell. The verifier compares DuckInfer's config metadata and tensor samples with Python SafeTensors. The pinned Qwen2.5-0.5B-Instruct weights are about 988 MB. [Checkpoint files](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775)

```sh
qwen_checkpoint=build/checkpoints/qwen2.5-0.5b-instruct
qwen_source=https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/7ae557604adf67be50417f59c2c2f167def9a775
mkdir -p "$qwen_checkpoint"
curl -fL "$qwen_source/config.json?download=true" -o "$qwen_checkpoint/config.json"
curl -fL "$qwen_source/model.safetensors?download=true" -o "$qwen_checkpoint/model.safetensors"

python3 -m venv build/checkpoint-verify
build/checkpoint-verify/bin/python -m pip install safetensors==0.8.0
build/checkpoint-verify/bin/python scripts/verify-checkpoint.py build/duckinfer "$qwen_checkpoint"
```

For this checkpoint, expect `Verified 12 config fields and 290 tensors against Python SafeTensors.` To see the inspector's JSON directly, run `./build/duckinfer inspect-checkpoint "$qwen_checkpoint"`.

## Lint Markdown links

Use `/` at the start of repository link and image destinations. GitHub resolves these paths from the current branch's root. When the label shows a path, write it as `@/path`. Keep same-page headings as `#heading`. [GitHub relative links](https://docs.github.com/en/get-started/writing-on-github/getting-started-with-writing-and-formatting-on-github/basic-writing-and-formatting-syntax#relative-links)

```md
[`@/src/gateway/gateway.hpp`](/src/gateway/gateway.hpp)
```

From the repository root, run the lint check in a Python environment with `markdown-it-py` installed.

```sh
python3 -m pip install markdown-it-py
python3 scripts/lint-markdown-links.py
```

## Run static analysis

Run `clang-tidy` on changed C++ source files. The root [`@/.clang-tidy`](/.clang-tidy) follows [llama.cpp’s grouped-check setup](https://github.com/ggml-org/llama.cpp/blob/master/.clang-tidy) and covers bugs, readability, static analysis, performance, and portability. Review readability warnings in context. Use `clang-format` for formatting.

From the repository root, configure with a Makefiles or Ninja generator to export the compiler commands, then point `clang-tidy` at the build directory.

```sh
cmake -S . -B build -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
clang-tidy -p build src/main.cpp
```

On macOS, Homebrew provides `clang-tidy` in its `llvm` formula. If it is outside your `PATH`, use `"$(brew --prefix llvm)/bin/clang-tidy" -p build src/main.cpp` for the second command.

References include the [llama.cpp contributor guide](https://github.com/ggml-org/llama.cpp/blob/master/CONTRIBUTING.md#coding-guidelines) and the [C++ Core Guidelines](https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines).
