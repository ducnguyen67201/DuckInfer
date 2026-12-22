# DuckInfer repository instructions

## Where to look

- [`@/README.md`](/README.md) is the entry point. Keep the project summary, current capabilities, and shortest verified build and run example there.
- Start with the [system overview](/docs/architecture/README.md) for the full request path. See the [C++ module design](/docs/architecture/cpp-module-design.md) for the proposed classes and their responsibilities.
- Use code, build and test results, and Git to verify project status. Check the remote branch before describing a local change as published. Use Git history for routine changes.
- When asked to open a DuckInfer issue, look for an existing issue first, then use the [issue script](/scripts/create-issue.sh) with the [implementation template](/.github/ISSUE_TEMPLATE/implementation.md) headings.

## C++ readability

- Follow the [module layout rules](/CONTRIBUTING.md#module-layout) when adding or moving files. Put new code in the module that owns its behavior and keep each [state machine](/CONTRIBUTING.md#state-machines) beside its owner.
- Prioritize code a maintainer can read. Follow the guidance on names, control flow, and abstraction in [CONTRIBUTING.md](/CONTRIBUTING.md#write-code-people-can-follow).
- Format changed C++ files with `clang-format -i <files>`. The root [`@/.clang-format`](/.clang-format) defines the project style. On macOS with Xcode, use `xcrun clang-format` if the command is unavailable directly.
- Verify formatting with `clang-format --dry-run --Werror <files>` before submitting changes.

## Keep docs current

- Update the affected docs in the same change as an interface, command, supported platform, or architectural change. Keep instructions in one place and link to them from elsewhere.
- Keep short build instructions in the README. Add `docs/build.md` when supported platforms need separate instructions, and link it from the README.
- Link to repository files and images using destinations that start with `/`. Use `@/path` as the label when showing a file path. Run the [Markdown link check](/CONTRIBUTING.md#lint-markdown-links).
- Name architecture files after their subject in kebab-case. Give each diagram's JSON and SVG the same base name and set reading order in the architecture README.
- Edit architecture diagrams in place. Regenerate the SVG from its JSON and include both in the same change. Check the README links and keep generated viewers, previews, and local build files out of commits.
- Label capabilities as planned or implemented. State which platforms and backends have been verified. Run changed commands where possible and name any platforms still untested.
- For a major design decision, record its date, status, rationale, alternatives, and a link to the relevant issue or pull request when available. Keep the note with the related architecture docs.
- When publishing benchmark numbers, record the commit, hardware, model and precision, workload, and reproduction command.

References: [llama.cpp quick start and build guide](https://github.com/ggml-org/llama.cpp#quick-start) and [Kubernetes enhancement proposals](https://github.com/kubernetes/enhancements/blob/master/keps/sig-architecture/0000-kep-process/README.md).
