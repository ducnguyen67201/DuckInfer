# DuckInfer chat design system

The header keeps the model ID and **New chat** action visible. On narrow screens, the model field moves below the wordmark. The empty chat shows the DuckInfer mascot alongside starter prompts. Sending a message replaces the prompts and mascot with the transcript. The composer stays below the transcript.

## Tokens

The [CSS tokens](/ui/design-tokens.css) are the source of truth. Keep the [JSON export](/ui/design-tokens.json) in sync when editing them. The export groups shared values and each theme separately, with the CSS custom property names minus the leading dashes. The browser follows the system light or dark preference.

| Group | CSS convention | Use |
| --- | --- | --- |
| Surfaces and text | `color-canvas`, `color-surface`, `color-message-user`, `color-line` | Warm paper and sage surfaces with fine dividers |
| Interactive states | `color-primary`, `color-on-primary`, `color-focus`, `color-control-line` | Pine actions with contrasting labels, keyboard focus, and input boundaries |
| Request states | `color-streaming`, `color-success`, `color-error` | Rust for active generation, green for completion, and red for failure. Keep the status visible in text. |
| Typography | `font-display`, `font-ui`, `font-mono` | Serif headings, system type for prose and controls, and monospace for model IDs, status, and API paths |
| Layout and shape | `space-1` through `space-7`, `content-width`, `transcript-width`, `control-min`, `radius-small` | Shared spacing, narrower transcript measure, at least 44 pixels for controls, and square-edged panels |

## Components and preview

Start the [browser chat server](/README.md#browser-chat) to preview the [chat page](/ui/browser_chat.html) with model output. Starter prompts fill the draft so it can be edited before sending.

After submission, the status reads **Waiting for reply**. The first text delta switches it to **Receiving reply**, and the stream appends text to the assistant message as it arrives. The browser requests up to 128 tokens per reply and shows **Token limit reached** when the API stops at that budget. Send is available again when generation finishes. Failed requests show an error near the composer and restore the draft for retry. The live status region announces state changes without announcing every text delta.

The [UI server](/ui/serve.py) serves the page and its local stylesheets. The [mascot artwork](/ui/duck-mascot.css) is a WebP cutout derived from the [repository banner](/docs/assets/duckinfer-banner.png). The page uses system fonts and loads no external assets.
