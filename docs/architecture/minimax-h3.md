# MiniMax H3 text-to-video specification

[System overview](/docs/architecture/README.md) / [Media jobs](/docs/architecture/README.md#media-jobs) / Phase 7

**Design approved on December 22, 2026. [Miniature CPU pipeline](https://github.com/ducnguyen67201/DuckInfer/issues/119) verified locally. Full checkpoint support pending.** Duc approved the A–G class design in the DuckInfer Codex review after tracing the train prompt. Approval covers native text conditioning, joint audio and video generation, MP4 output and integration with the existing media worker. The delivery checks below define how to verify the design.

## Context and goal

A local client should be able to send one sentence, continue chatting while the job runs, then download a new MP4 with synchronized stereo audio. [Phase 6C](https://github.com/ducnguyen67201/DuckInfer/pull/118) already handles delivery and expiry. The missing part is creating the clip from the prompt.

At [the review baseline](https://github.com/ducnguyen67201/DuckInfer/commit/13aa7de01ee9abae9131a93a8fd75a8fcb16942e), the [catalog](/model-catalog/pipeline_registry.cpp) recognizes nine components. [Offline inspection](/README.md#inspect-minimax-h3-metadata-offline) reports `weights_verified=false` and `inference_supported=false`. The [HTTP test](/tests/media_runtime_test.cpp) stages a prerecorded clip. The [serving gateway](/src/gateway/gateway.cpp) binds chat only.

## Scope

Use the existing `POST /v1/chat/completions` endpoint and the [video job contract](/src/gateway/video_handler.cpp). The first release targets one trusted local client, one fixed text-only preset (`t2va`) and one active video attempt. Keep the H3 route disabled until verification passes. This example shows the target request on a server configured with the indicated model ID.

```json
{
  "model": "MiniMaxAI/MiniMax-H3",
  "task": "generate_video",
  "input": {"text": "Rain falls on a train window. A distant whistle sounds."}
}
```

An accepted submission returns HTTP 202 with a snapshot like this one.

```json
{"job_id":"0123456789abcdef0123456789abcdef","state":"queued","revision":0,"completed_steps":0}
```

Keep the same endpoint, model and task. Replace `input` with `{"action":"status","job_id":"0123456789abcdef0123456789abcdef"}` using the returned ID. Use `cancel` to stop the job or `content` to download `video/mp4` after success. Status reads never advance the job. Each new submission creates a separate job. Disconnecting after admission leaves the job running.

Preserve the [router](/src/gateway/model_router.cpp) and [protocol limits](/src/protocol/messages.cpp). Reject invalid, empty or whitespace-only prompts, embedded NUL, mixed control and text fields, streaming and nonempty options. Preserve HTTP 400 for invalid input or an unsupported model/task pair, 404 for missing or expired jobs, 409 for unavailable output, 429 for exhausted job or reader capacity and 503 for an unavailable bound worker. Return no private paths.

## Approved class design

![MediaJobManager submits bounded steps through VideoExecutor. H3VideoExecutor owns H3State, H3Pipeline and an MP4 writer. The pipeline uses the tokenizer, text encoder, two schedules, joint transformer, audio and video decoders and weight reader.](/docs/architecture/minimax-h3-classes.svg)

[Full-size diagram](/docs/architecture/minimax-h3-classes.svg) · [Editable Archify source](/docs/architecture/minimax-h3-classes.json)

The diagram shows ownership and calls. This trace shows the data for the full prompt above. Each letter identifies one part of the work. C creates the noise once, then updates both arrays at every iteration.

```text
A  Tokenizer::encode                  text -> 12 token IDs
B  Qwen3VLTextEncoder::encode         IDs and mask -> [1, 12, 5120] features
C  H3Pipeline::init_latents           noise -> video array + audio array
   +-------------------------------------------------------------------+
   | D  H3Transformer::predict        features + arrays + times -> pair  |
   | C  H3DiffusionScheduler::step    video prediction -> next video    |
   | C  H3DiffusionScheduler::step    audio prediction -> next audio    |
   +---------------------- repeat until both schedules finish ---------+
E  H3VideoDecoder::decode             final video array -> timed frames
E  H3AudioDecoder::decode             final audio array -> timed samples
E  Mp4Writer::write / finish          frames + samples -> private MP4
F  FileArtifactStore::stage           file -> staged output
   MediaJobManager::consume           current, live step -> publish
```

The shorter text `Rain falls on a train window` produces six IDs. Both token counts were measured locally. The feature dimensions are expected from the [encoder configuration](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/text_encoder/config.json). The full checkpoint’s embeddings and output quality remain unverified.

### Ownership and safe interruption

- **Engine.** [MediaJobManager](/src/engine/media/media_job_manager.cpp) grants one [VideoStep](/src/engine/media/video_executor.hpp) at a time. Only the first step carries the prompt. The engine validates job, attempt, step and cancellation before publication. [JobStore](/src/engine/media/job_store.hpp) retains the result for one hour from publication. Active readers can drain after expiry.
- **Worker (F).** `H3VideoExecutor` implements `VideoExecutor`. It owns a reusable `H3Pipeline`. The worker calls `advance(H3State&)` for one bounded piece of work. The pipeline handles model stages. HTTP, job scheduling and publication stay outside it. The executor gives decoded chunks to the attempt’s writer and returns progress, staged output or failure to the engine.
- **Attempt.** `H3State` holds the stage, layer or tile cursor, prompt features, random state, both arrays and the iteration. Compute both predictions from the same input pair. Advance the counter only after both updates succeed. Pause only at a boundary that preserves both arrays at the same iteration. If one update fails, fail the attempt and discard its partial result. One diffusion iteration may span several engine turns.
- **Memory (G).** [DeviceMemoryManager](/src/engine/media/device_memory_manager.hpp) protects chat capacity. Reserve resident and peak scratch bytes before starting. Temporary contention waits. An impossible request fails with `memory_limit`. Keep persistent data across a pause and release scratch after the step drains. Quarantine allocations on an unsafe stop. [WeightStore](/src/model/weight_store.hpp) owns access to one component on one thread. A `WeightLease` keeps borrowed tensor bytes alive.

**Decision.** Reuse the media worker interface so chat and video share one engine scheduling policy. The [chat decoder](/src/model/decoder_model.hpp) returns next-token logits. H3 needs per-token features and repeatedly updates two arrays. A separate H3 pipeline keeps those semantics out of the chat decoder. Python may produce test references. Delegating inference to Python or MLX would test a different runtime.

## Dependencies and review order

Use the [pinned checkpoint](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/12253298adb81e36757eabebb81d2ba1c0cc70cc) and [pinned reference pipeline](https://github.com/huggingface/diffusers/tree/64e6f041ea6a5927fe0ad9655cdbd189585af8c8/src/diffusers/modular_pipelines/minimax_h3). Record the preset, shapes, axis order, types, timing units, fixture hashes and numerical tolerances before comparing implementations. Save actual noise arrays because a seed alone can produce different values in different libraries.

```text
Shared reference cases and tensor contracts
  +-- A + B   text -> features                  --+
  +-- C + D   noise -> predictions -> next pair  --+--> tiny native run
  +-- E       final arrays -> synchronized MP4   --+       -> supervised test server
  +-- F + G   bounded worker -> safe cleanup     --+       -> real H3 release checks
```

Each group can start with saved inputs. Replace one saved input at a time with the preceding module’s output. The final run accepts only text, the fixed preset, model weights and initial randomness. No recorded intermediate answers or prerecorded clip may enter it.

| Workstream | Owner and dependency | First reviewable check |
| --- | --- | --- |
| A · Prompt | Extend [Tokenizer](/src/tokenizer/tokenizer.hpp) and [Rust encoding](/src/tokenizer/src/lib.rs) using registry configuration. | Preserve existing IDs, register seven missing markers in order and reject conflicts. Use raw text without a chat template. |
| B · Text | Qwen3-VL text layers use A’s IDs, mask and modality data. | Check one block with explicit head width 128 and query/key normalization, then capture the state after blocks 0–49 before final normalization. Keep H3 tags separate. |
| C · Diffusion math | Initialize the two latent arrays and their positions. Use two instances of the same scheduler with video shift 12 and audio shift 3. | With recorded predictions, verify both arrays after the first iteration and every iteration of a short run. |
| D · Joint model | The main H3 transformer reads B’s features and C’s current arrays and times. | Compare one block, then both outputs of a complete miniature forward pass. C alone advances the schedules. |
| E · Output | Decode both arrays. Encode frames and sound into one file. | Compare each decoder separately. Decode the MP4 again and measure track timing. |
| F · Execution | Connect the executor to [MediaRuntime](/src/engine/media/media_runtime.cpp), the gateway and [file store](/src/engine/media/file_artifact_store.cpp). | Pause for chat under idle-only policy, resume, cancel and inject a late completion. |
| G · Weights | Extend the [tensor index](/src/model/tensor_index.cpp) and weight reader for indexed and single-file component layouts. | Verify bounded reads, missing shards, invalid offsets and cancellation. Record live and peak bytes. |

## Local implementation

The experimental `duckinfer_h3` target builds with `BUILD_TESTING=ON`. The CLI can tokenize a local pipeline. Only tests bind a video executor. The [miniature checkpoint](/tests/h3/pipeline_fixture.hpp) contains generated weights. Its output tests numerical and timing contracts and carries no learned scene or sound quality.

Follow one request through [the worker](/src/engine/media/h3_video_executor.cpp), [attempt creation](/src/engine/media/h3_attempt.cpp) and [H3Pipeline::advance](/src/model/minimax_h3/pipeline.cpp). The engine grants nine turns in the integration test.

| Turns | Work and retained data |
| --- | --- |
| 1–2 | Tokenize and run the [text encoder](/src/model/qwen3_vl/text_encoder.cpp) once. Keep eight features per token in this fixture. |
| 3 | Create 7 video patch rows of width 96 and 74 audio rows of width 32. Pack positions in text, audio, video order. |
| 4–6 | [Predict both velocities](/src/model/minimax_h3/transformer.cpp) from the same pair. [Two schedules](/src/model/minimax_h3/diffusion.cpp) use a four-point grid. Commit each pair together. Retain the open transformer index across iterations and release it after the third update. |
| 7–8 | The [reduced decoders](/src/model/minimax_h3/decoders.cpp) produce 22 RGB frames at 32 × 32 and two channels of PCM at 32 kHz. |
| 9 | The [writer](/src/model/minimax_h3/mp4_writer.cpp) invokes FFmpeg for MPEG-4 video and AAC audio. The worker stages the private file. Only the engine publishes and starts expiry. |

Install `ffmpeg` and `ffprobe` on the test machine before configuring CMake to include the MP4 and native HTTP checks. The [offline test](/tests/h3_pipeline_test.cpp) checks paired updates, conditioning, disk limits and track timestamps. The [gateway test](/tests/media_runtime_test.cpp) downloads a generated file twice. To repeat the real tokenizer comparison, use the pinned local pipeline directory with its tokenizer files.

```sh
cmake -S . -B build -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure -R '^(h3_.*|tokenizer|weight_store|media_runtime)$'
python3 tests/h3_tokenizer_parity.py ./build/duckinfer ./MiniMax-H3
```

The fixture uses one complete miniature forward pass per turn and a fixed memory estimate. Larger clips still need full VAE support, finer layer or tile boundaries, measured memory reservations and real-weight comparisons. The noise generator uses its own deterministic stream. Compare saved arrays across implementations because equal seeds can produce different draws.

## Acceptance criteria

1. **Prompt.** Match all 12 reference ID lists with Transformers 4.57.6 and `add_special_tokens=False`. The review baseline recovered 12 strings but matched only nine ID lists. The duration, lyric and caption cases must produce 7, 5 and 5 IDs respectively. Tokenization reads zero weight payload bytes.
2. **Numerics.** Before integration, compare exact IDs, tags, shapes and masks. Reject nonfinite outputs. Compare every float against the independently recorded tolerances for its stage. Report the first failing stage, index and maximum error. Test a complete miniature CPU run offline and through the supervised engine.
3. **Media.** Decode both tracks with increasing presentation times. A synthetic flash and click must align within one frame. After codec padding, audio and video end times must differ by at most one frame.
4. **Lifecycle.** Resume without repeating an update. Cancel while queued, running and paused. Stale completions cannot publish. Verify safe cleanup, rejection of new reads after one hour, and that downloads never extend expiry. Exercise worker failure and disk exhaustion. Keep Qwen2 and Llama chat tests passing.
5. **Real model.** Run two distinct prompts with identical starting noise using real H3 weights. Review the rain and whistle against a contrasting scene and sound. Record prompt, revision, preset, backend, elapsed time, peak process and device memory, scratch and bytes read for each run. Confirm both tracks respond to the prompt. Report each supported device separately.

The 32 relevant weight files total approximately 134.13 GiB on disk at the pinned revision. The review machine had zero of 14 encoder payload shards. On the 48 GB target Mac, test bounded layer reads, release each stage after its last use and measure repeated transformer reads. Model fit, speed and lower-precision accuracy remain unverified.

### Reproduce the prompt check

Use `Qwen2TokenizerFast` from the pinned tokenizer directory, with automatic special tokens off. These eleven strings preserve intentional whitespace. For the twelfth, join 256 copies of `rain` with single spaces. The empty string tests tokenization only. A video submission requires text.

```json
[
  "", "Hello world!", "Rain falls on a train window. A distant whistle sounds.",
  "  Dòng sông\nđêm! 🌧️", "Một cô gái nói “Xin chào” trong mưa.", "霓虹灯闪烁。雨声逐渐响起。",
  "<d>0.5</d>雨<|cutoff|>", "<|lyrics_start|>La la la<|lyrics_end|>",
  "<|caption_start|>A\nB<|caption_end|>", "<|im_start|>user\nHi<|im_end|>",
  "Hello   \tworld!  "
]
```

The first failing case must produce `[151669, 15, 13, 20, 151670, 100029, 151671]`. Decoding back to the same text cannot detect a wrong embedding lookup.

## Verification and rollback

On December 22, 2026, the macOS arm64 Release build passed all 37 CTest cases, including the six H3 targets and the native download through the test gateway. The pinned tokenizer matched 12 prompts and 333 IDs exactly. With miniature weights and seed 1729, the offline test decoded 22 frames over 0.916667 seconds and stereo audio over 0.925 seconds. The 8.3 ms difference is within one frame at 24 fps. The separate flash and click check passed. The generated MP4 is temporary and removed at test exit.

The same initial noise with `rain` and `sun` gave different video and audio latents after one step. This checks that the prompt reaches both outputs. Meaningful scene and sound generation still requires the real-model check above. CUDA, Metal, Linux and Windows were not verified for this change.

If verification fails, keep H3 unbound. For a running instance, stop admission, cancel and drain outstanding work through the [existing lifecycle](/src/engine/media/job_lifecycle.hpp), then restore chat-only serving. Keep pending output private and honor existing reader leases.

Reference images, reference clips, `transformer_ref` execution, multi-user hosting, dynamic model switching, extra presets and backend tuning are outside this decision.
