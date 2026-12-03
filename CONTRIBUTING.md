# Contributing to DuckInfer

## Write code people can follow

- Use names that say what the value represents or what the function does. Prefer `prompt_token_count`, `reserve_kv_capacity`, and `release_finished_requests`.
- Give each function one clear job. Keep related steps together so a reader can follow the flow in order. Prefer a straightforward loop and explicit branches when they make the code easier to read.
- Extract a helper when its name explains a domain rule, it contains logic shared by real callers, or it isolates a dependency such as a GPU API. Keep a simple operation near its caller when that makes it easier to understand.
- Make ownership and units clear at interfaces. In the inference path, distinguish token counts, bytes, and time.
- Use names and control flow to explain routine code. Reserve comments for library-level contracts that callers need to know, such as when they can reuse a buffer. Put design rationale in the [architecture docs](/docs/architecture/README.md).

## Keep responsibilities clear

Follow the boundaries in the [system overview](/docs/architecture/README.md). The scheduler chooses which requests and tokens to run. The model runner executes that plan and returns results. The gateway delivers those results to the right client. Within one component, start with concrete types and introduce an interface when it serves a real boundary, such as CPU and Metal implementations of the same model step.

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

## Pull request checks

The [GitHub Actions workflow](/.github/workflows/ci.yml) runs when a pull request opens, reopens, or receives a new commit. It lints Markdown links, checks source formatting, builds the program with Clang, runs `clang-tidy` against the CMake compilation database, and launches the executable. The build checks C++ types. Review `clang-tidy` warnings in the job log.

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
