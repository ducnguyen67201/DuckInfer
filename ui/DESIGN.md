# DuckInfer chat design system

The header keeps the model ID and **New chat** action visible. On narrow screens, the model field moves below the wordmark. The chat list shows which conversation is selected and which chats are waiting or streaming. Each chat has its own draft, model ID, and message history in page memory. New chats start with the selected chat’s model ID. The empty chat shows the DuckInfer mascot alongside starter prompts. The composer stays below the transcript.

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

After submission, the chat shows **Waiting for reply**. The first text delta switches it to **Receiving reply**. A reply can continue streaming while another chat is selected. Each chat accepts one request at a time. The browser requests up to 128 tokens per reply and shows **Token limit reached** when the API stops at that budget. Failed requests show an error near the composer and restore the draft for retry. The live status region announces state changes without announcing every text delta.

Stopping a reply keeps any partial text in the chat history. If cancellation arrives before the first text delta, the composer restores the submitted message when the draft is empty. Deleting a chat clears its history and draft, then selects another chat or opens an empty one. When either action stops an active reply, the browser aborts that request and the UI server closes the matching upstream connection. [Browser controls](/README.md#browser-chat)

The [UI server](/ui/serve.py) serves the page, the [reply state machine](/ui/chat-state.mjs) and local stylesheets. The [mascot artwork](/ui/duck-mascot.css) is a WebP cutout derived from the [repository banner](/docs/assets/duckinfer-banner.png). The page uses system fonts and loads no external assets.
