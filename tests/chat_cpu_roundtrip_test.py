"""Exercise JSON and SSE chat completions through the loopback HTTP route."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from functools import partial
import http.client
from http import HTTPStatus
import json
import os
from pathlib import Path
from queue import Queue
import re
import signal
import subprocess
import sys
import tempfile
from threading import Event, Thread
import time


PREFIX_CACHE_MIB = "DUCKINFER_KV_PREFIX_CACHE_MIB"
ESCAPED_TOKEN_PIECE = 'unknown"\\\n'


def chat_body(model, prompt, budget, **settings):
    return {
        "model": str(model),
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": budget,
        **settings,
    }


@contextmanager
def post_chat(port, body, *, on_submit=None, timeout=8, path="/v1/chat/completions"):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        connection.request(
            "POST", path, json.dumps(body), {"Content-Type": "application/json"}
        )
        if on_submit is not None:
            on_submit()
        with connection.getresponse() as response:
            yield response
    finally:
        connection.close()


def complete(port, model, prompt, budget, **settings):
    with post_chat(port, chat_body(model, prompt, budget, **settings)) as response:
        return response.status, json.load(response)


def read_sse_event(response):
    line = response.readline()
    assert line.startswith(b"data: "), line
    assert response.readline() == b"\n", line
    return line[len(b"data: "):].rstrip(b"\n")


def check_sse_headers(response):
    assert response.status == HTTPStatus.OK, response.status
    assert response.getheader("Content-Type") == "text/event-stream", response.headers
    assert response.chunked, response.headers


def read_sse_completion(response, model, prefix=(), *, usage=None):
    events = list(prefix)
    while (event := read_sse_event(response)) != b"[DONE]":
        events.append(json.loads(event))
    assert response.read() == b"", "The stream sent data after [DONE]"
    assert len(events) >= (2 if usage is None else 3), events

    completion_id = events[0]["id"]
    assert completion_id.startswith("chatcmpl-"), events[0]
    for event in events:
        assert event["object"] == "chat.completion.chunk" and event["model"] == str(model), event
        assert event["id"] == completion_id and event["created"] == events[0]["created"], event
    if usage is None:
        assert all("usage" not in event for event in events), events
    else:
        usage_event = events.pop()
        assert usage_event["choices"] == [] and usage_event["usage"] == usage, usage_event
        assert all(event["usage"] is None for event in events), events
    assert all(len(event["choices"]) == 1 for event in events), events
    choices = [event["choices"][0] for event in events]
    assert choices[0]["delta"]["role"] == "assistant", choices
    assert all(choice["index"] == 0 and choice["finish_reason"] is None for choice in choices[:-1]), choices
    assert choices[-1]["index"] == 0 and choices[-1]["finish_reason"] in ("stop", "length"), choices
    chunks = [choice["delta"]["content"] for choice in choices if "content" in choice["delta"]]
    return completion_id, chunks, choices[-1]["finish_reason"]


def check_sse_completion(response, model, text, finish_reason, prefix=(), *, usage=None):
    _, chunks, reason = read_sse_completion(response, model, prefix, usage=usage)
    assert reason == finish_reason and "".join(chunks) == text, (chunks, reason)


def read_through_first_text(response):
    check_sse_headers(response)
    prefix = []
    while True:
        raw = read_sse_event(response)
        assert raw != b"[DONE]", "The stream ended before yielding text"
        event = json.loads(raw)
        choice, = event["choices"]
        assert choice["finish_reason"] is None, "The stream finished before yielding text"
        prefix.append(event)
        if choice["delta"].get("content"):
            return prefix


def check_rejected_routes(port, model):
    video = {"model": str(model), "task": "generate_video", "input": {"text": "Hello"}, "stream": True}
    for request, field in (
        (video, "task"),
        (dict(video, model="MiniMaxAI/MiniMax-H3"), "model"),
        (chat_body("unserved", "Hello", 1), "model"),
    ):
        with post_chat(port, request) as response:
            assert response.status == HTTPStatus.BAD_REQUEST, (request, response.status)
            assert response.getheader("Content-Type") == "application/json", response.headers
            error = json.load(response)["error"]
            assert error["type"] == "invalid_request_error" and field in error["message"], error


def check_missing_tokenizer(port, model):
    status, reply = complete(port, model, "Hello", 1, stream=True)
    assert status == HTTPStatus.SERVICE_UNAVAILABLE and reply["error"]["type"] == "server_error", reply
    # A known route checks availability before the handler validates chat options.
    status, reply = complete(port, model, "Hello", 1, tools=[])
    assert status == HTTPStatus.SERVICE_UNAVAILABLE, reply
    # Only the configured chat route is unavailable. Invalid routes must still return 400.
    check_rejected_routes(port, model)


def check_unified_generation(port, model):
    check_rejected_routes(port, model)
    status, reply = complete(port, model, "Hello", 1, tools=[])
    assert status == HTTPStatus.BAD_REQUEST and "tools" in reply["error"]["message"], reply
    flat = chat_body(model, "Hello", 2, temperature=0)
    status, expected = complete(port, model, "Hello", 2, temperature=0)
    assert status == HTTPStatus.OK, expected
    task = {
        "model": str(model),
        "task": "chat",
        "input": {"text": "Hello"},
        "options": {"max_tokens": 2, "temperature": 0},
    }
    with post_chat(port, task, path="/v1/generate") as response:
        assert response.status == HTTPStatus.NOT_FOUND, response.status

    for request in (dict(flat, task="chat"), task, dict(task, input={"messages": flat["messages"]})):
        with post_chat(port, request) as response:
            assert response.status == HTTPStatus.OK, response.status
            reply = json.load(response)
            for field in ("model", "object", "choices", "usage"):
                assert reply[field] == expected[field], reply

    usage = {"include_usage": True}
    streaming = dict(task, stream=True, options=dict(task["options"], stream_options=usage))
    with post_chat(port, streaming) as response:
        check_sse_headers(response)
        choice, = expected["choices"]
        check_sse_completion(response, model, choice["message"]["content"],
                             choice["finish_reason"], usage=expected["usage"])

    with post_chat(port, {"model": str(model), "max_tokens": 2}) as response:
        assert response.status == HTTPStatus.BAD_REQUEST, response.status
        error = json.load(response)["error"]["message"]
        assert "messages" in error and "input" in error, error

    for request in (dict(flat, task="generate_image"), dict(streaming, task="generate_video"),
                    dict(task, task="generate_audio")):
        with post_chat(port, request) as response:
            assert response.status == HTTPStatus.BAD_REQUEST, response.status
            assert "task" in json.load(response)["error"]["message"]


def check_replies(port, model):
    length_request = chat_body(model, "Hello", 2, temperature=0)
    length_request["messages"].insert(0, {"role": "system", "content": "Hello"})
    stop_request = chat_body(model, "Stop", 2, temperature=0)
    cases = (
        (length_request, "Hello Hello", "length", 2, 2),
        (stop_request, "", "stop", 1, 1),
    )
    for request, text, reason, prompt_tokens, completion_tokens in cases:
        with post_chat(port, request) as response:
            assert response.status == HTTPStatus.OK, response.status
            payload = json.load(response)
        assert payload["object"] == "chat.completion" and payload["model"] == str(model), payload
        choice, = payload["choices"]
        assert choice["message"] == {"role": "assistant", "content": text}, payload
        assert choice["finish_reason"] == reason, payload
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
        assert payload["usage"] == usage, payload
        with post_chat(port, {**request, "stream": True, "stream_options": {"include_usage": True}}) as response:
            check_sse_headers(response)
            check_sse_completion(response, model, text, reason, usage=usage)

    invalid_requests = (
        chat_body(model, "Hello", 8),
        chat_body(model, "Hello", 8, stream=True, stream_options={"include_usage": True}),
        chat_body(model, "Hello", 1, stream="true"),
        chat_body(model, "Hello", 1, stream_options={"include_usage": True}),
        chat_body(model, "Hello", 1, stream=True, stream_options=[]),
        chat_body(model, "Hello", 1, stream=True, stream_options={"include_usage": 1}),
        chat_body(model, "Hello", 1, stream=True, stream_options={"unexpected": True}),
    )
    for request in invalid_requests:
        with post_chat(port, request) as response:
            assert response.status == HTTPStatus.BAD_REQUEST and response.getheader("Content-Type") == "application/json"
            payload = json.load(response)
            assert payload["error"]["type"] == "invalid_request_error" and "usage" not in payload, payload

    status, payload = complete(port, model, "Hello", 1, stream=False, temperature=0)
    assert status == HTTPStatus.OK and payload["choices"][0]["message"]["content"] == "Hello", payload


def check_prefix_cache_replies(port, model, *, extended=False):
    # Each warmed prompt ends in a different token than its cold counterpart.
    # Without the restored prefix, that final token would produce a different result.
    cases = (
        ("Hello", "Stop", "Hello Hello", "length", False),
        ("Stop", "Hello", "", "stop", True),
    )
    for prefix_token, warm_suffix, text, finish_reason, stream_cold in cases:
        prefix = " ".join([prefix_token] * 16)
        for suffix, stream in ((prefix_token, stream_cold), (warm_suffix, not stream_cold)):
            prompt = f"{prefix} {suffix}"
            if stream:
                with post_chat(port, chat_body(model, prompt, 2, stream=True, temperature=0)) as response:
                    check_sse_headers(response)
                    check_sse_completion(response, model, text, finish_reason)
            else:
                status, payload = complete(port, model, prompt, 2, temperature=0)
                assert status == HTTPStatus.OK, payload
                choice, = payload["choices"]
                assert choice["message"] == {"role": "assistant", "content": text}, payload
                assert choice["finish_reason"] == finish_reason, payload

    if extended:
        prompt = " ".join(["Hello"] * 32 + ["Stop"])
        with post_chat(port, chat_body(model, prompt, 2, stream=True, temperature=0)) as response:
            check_sse_headers(response)
            check_sse_completion(response, model, "Hello Hello", "length")

        unknown_prefix = " ".join(["unlisted"] * 16 + ["Hello"])
        status, payload = complete(port, model, unknown_prefix, 1, temperature=0)
        assert status == HTTPStatus.OK, payload
        choice, = payload["choices"]
        assert choice["message"] == {"role": "assistant", "content": ESCAPED_TOKEN_PIECE}, payload
        assert choice["finish_reason"] == "length", payload


def check_endpoint(command, ready_pattern, check, *, env=None, on_log=None, stderr=subprocess.STDOUT):
    with subprocess.Popen(
        command, stdout=subprocess.PIPE,
        stderr=stderr, text=True, start_new_session=True, env=env,
    ) as server:
        logs = []
        port = Queue()

        def read_logs():
            for line in server.stdout:
                logs.append(line)
                if on_log is not None:
                    on_log(line)
                ready = re.search(ready_pattern, line)
                if ready:
                    port.put(int(ready[1]))
            port.put(None)

        reader = Thread(target=read_logs, daemon=True)
        reader.start()
        try:
            selected = port.get(timeout=15)
            assert selected is not None, "Server exited before reporting readiness"
            check(selected)
        except Exception:
            sys.stderr.writelines(logs)
            raise
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGKILL)
                    server.wait()
            reader.join(timeout=1)
        return logs


def check_server(binary, model, check=check_replies, *, env=None, device=None, log_kv_cache=True, verbose=False,
                 on_log=None, memory_options=()):
    command = [binary, "serve", "--port", "0", "--model", model, *memory_options]
    if device is not None:
        command.extend(["--device", device])
    if not log_kv_cache:
        command.extend(["-L", "false"])
    if verbose:
        command.append("-v")
    return check_endpoint(
        command,
        r"ws://127\.0\.0\.1:(\d+)/generate",
        lambda port: check(port, model),
        env=env,
        on_log=on_log,
    )


def check_prefix_cache_logs(logs, expected):
    summaries = [line for line in logs if "KV prefix cache" in line]
    request_ids = set()
    observed = []
    for line in summaries:
        match = re.fullmatch(
            r"\(Engine pid=\d+\) INFO: KV prefix cache request_id=(chat-\d+) status=(disabled|miss|hit) "
            r"prompt_tokens=(\d+) cached_prompt_tokens=(\d+) hit_pct=(n/a|\d+\.\d)\n", line,
        )
        assert match, line
        request_id, status, prompt_length, cached_length, hit_pct = match.groups()
        assert request_id not in request_ids, summaries
        request_ids.add(request_id)
        observed.append((status, int(prompt_length), int(cached_length), hit_pct))

    assert observed == expected, summaries
    return summaries


def check_cache_memory_logs(logs, summaries):
    # One layer, one KV head, and two FP32 values per key or value row.
    block_tokens = 16
    block_bytes = block_tokens * 2 * 2 * 4
    budget_bytes = 64 * 1024 * 1024
    expected = []
    for summary, block_count in zip(summaries, (1, 1, 2, 2, 3, 4)):
        origin, request_id, hit_pct = re.fullmatch(
            r"(\(Engine pid=\d+\)) INFO: KV prefix cache request_id=(chat-\d+) .* hit_pct=(n/a|\d+\.\d)\n",
            summary,
        ).groups()
        expected.extend([
            summary,
            f"{origin} INFO: KV cache memory request_id={request_id} resident_blocks={block_count} "
            f"resident_bytes={block_count * block_bytes} budget_bytes={budget_bytes} block_tokens={block_tokens} "
            f"hit_pct={hit_pct}\n",
        ])
    observed = [line for line in logs if "KV prefix cache" in line or "KV cache memory" in line]
    assert observed == expected, observed


def check_cpu_ram_logs(logs):
    assert not any("\x1b" in line for line in logs), logs
    startup, *completed = [line for line in logs if "INFO: CPU RAM " in line]
    assert logs.index(startup) < next(i for i, line in enumerate(logs) if "Gateway ready" in line)
    assert "startup engine_rss=" in startup and "available=" in startup and "inference_budget=" in startup, startup
    assert "working_kv=0 B/" in startup and "prefix_kv=0 B/64.0 MiB" in startup, startup
    capacity = int(re.search(r"max_pages=(\d+)", startup)[1])
    assert not any("resident_bytes=" in line or "runtime_estimate=" in line for line in logs), logs
    assert len(completed) == 4, completed
    for i, (line, prefix_blocks) in enumerate(zip(completed, (1, 1, 2, 2)), 1):
        assert f"request_id=chat-{i} " in line and re.search(r"engine_rss=(?:[\d.]+ \w+|n/a) ", line), line
        # One page per distinct full prefix stays in the pool. Each 17-token prompt needs one private tail.
        admitted, prefilled = [item for item in logs if f"CPU KV request_id=chat-{i} " in item
                               and "phase=decode" not in item]
        assert logs.index(admitted) < logs.index(prefilled) < logs.index(line), logs
        assert "phase=admitted" in admitted and f"working_in_use=0 B pages=0/{capacity}" in admitted, admitted
        assert "phase=prefilled" in prefilled and f"working_in_use=512 B pages=2/{capacity}" in prefilled, prefilled
        assert f"{200 // capacity}% [" in prefilled and "] reserved_pages=2" in prefilled, prefilled
        assert f"prefix_kv={prefix_blocks * 256} B/64.0 MiB" in prefilled, prefilled
        assert f"prefix_idle={(prefix_blocks - 1) * 256} B " in prefilled, prefilled
        assert f"working_kv={(prefix_blocks + 1) * 256} B/" in line and "working_in_use=0 B " in line, line
        assert f"prefix_kv={prefix_blocks * 256} B/64.0 MiB" in line, line
        assert f"prefix_idle={prefix_blocks * 256} B " in line, line
        assert f"hit_pct={0.0 if i % 2 else 94.1}" in line, line


def check_memory_colors(binary, model):
    sys.dont_write_bytecode = True
    from cli_usage_test import read_terminal

    def chat(port):
        status, data = complete(port, model, "Hello", 1, temperature=0)
        assert status == HTTPStatus.OK, data

    for no_color in ("", "1"):
        env = dict(os.environ, TERM="xterm", NO_COLOR=no_color)
        master, slave = os.openpty()
        with os.fdopen(master, "rb") as reader, ThreadPoolExecutor(max_workers=1) as executor:
            with os.fdopen(slave, "wb") as terminal:
                captured = executor.submit(read_terminal, reader.fileno())
                check_endpoint([binary, "serve", "--model", model, "--device", "cpu", "--port", "0"],
                               r"ws://127\.0\.0\.1:(\d+)/generate", chat, env=env, stderr=terminal)
            output = captured.result()
        for label, color in ((b"Engine RAM", b"36"), (b"Working KV", b"32"), (b"Prefix cache", b"35")):
            start = b"" if no_color else b"\x1b[" + color + b"m"
            assert output.count(start + label) == 4, output
        assert (b"\x1b" not in output) == bool(no_color), output
        assert b"chat-1 prefilled" in output and b"chat-1 completed" in output, output


def wait_for_fixture_status(port, expected):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        with post_chat(port, {"fixture_action": "status"}) as response:
            assert response.status == HTTPStatus.OK
            if json.load(response)["status"] == expected:
                return
        time.sleep(0.02)
    raise AssertionError(f"The stream fixture never became {expected}")


def check_gated_stream(port):
    model = "test-model"
    usage_request = chat_body(model, "Hello", 2, stream=True, stream_options={"include_usage": True})
    task_request = {
        "model": model, "task": "chat", "input": {"text": "Hello"}, "stream": True,
        "options": {"max_tokens": 2, "stream_options": {"include_usage": True}},
    }
    for request in (task_request, usage_request):
        with post_chat(port, request) as response:
            check_sse_headers(response)
            assert json.loads(read_sse_event(response))["usage"] is None
            assert json.loads(read_sse_event(response))["usage"] is None
            wait_for_fixture_status(port, "waiting")
        wait_for_fixture_status(port, "cancelled")

    with post_chat(port, usage_request) as response:
        check_sse_headers(response)
        assert json.loads(read_sse_event(response))["usage"] is None
        assert json.loads(read_sse_event(response))["usage"] is None
        with post_chat(port, {"fixture_action": "fail"}) as control:
            assert control.status == HTTPStatus.OK
            control.read()
        error = json.loads(read_sse_event(response))
        assert error["error"]["message"] == "Gated generation failed" and "usage" not in error, error
        assert response.read() == b"", "The failed stream sent data after its error"

    opt_out = chat_body(model, "Hello", 2, stream=True, stream_options={"include_usage": False})
    with post_chat(port, opt_out) as response:
        check_sse_headers(response)
        role = json.loads(read_sse_event(response))
        text = json.loads(read_sse_event(response))
        assert text["choices"][0]["delta"]["content"] == "Hi!", text
        # The fixture cannot finish until this request. A completion buffered until EOS would time out above.
        with post_chat(port, {"fixture_action": "finish"}) as control:
            assert control.status == HTTPStatus.OK
            control.read()
        check_sse_completion(response, model, "Hi!", "length", [role, text])


def write_chat_model(fixture_writer, model, *, unknown_piece="[UNK]"):
    subprocess.run([fixture_writer, "--write-chat-fixture", model], check=True, timeout=10)
    (model / "tokenizer.json").write_text(json.dumps({
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "model": {"type": "WordLevel", "vocab": {"Hello": 0, "Stop": 1, unknown_piece: 2},
                  "unk_token": unknown_piece},
    }), encoding="utf-8")
    (model / "tokenizer_config.json").write_text(json.dumps({
        "chat_template": "{% for message in messages %}{{ message.content }} {% endfor %}",
    }), encoding="utf-8")


def check_cached_route(binary, fixture_writer, cache):
    # The HTTP client uses a Hub ID even though the engine opens a local revision.
    model = "test-owner/tiny-qwen"
    repo = cache / "models--test-owner--tiny-qwen"
    revision = "a" * 40
    snapshot = repo / "snapshots" / revision
    snapshot.mkdir(parents=True)
    write_chat_model(fixture_writer, snapshot)
    (repo / "main").write_text(revision, encoding="ascii")
    (snapshot / ".generation_config_missing").touch()

    before = set(cache.rglob("*"))
    logs = check_server(binary, model, check_unified_generation, device="cpu",
                        env={**os.environ, "DUCKINFER_CACHE_DIR": str(cache)})
    assert sum("Chat admitted" in line for line in logs) == 5, logs
    assert set(cache.rglob("*")) == before, "Serving requests created unexpected model cache entries"


def check_prefix_cache(binary, fixture_writer, model, device, *, extended=False):
    model.mkdir()
    write_chat_model(fixture_writer, model, unknown_piece=ESCAPED_TOKEN_PIECE if extended else "[UNK]")
    config_path = model / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["max_position_embeddings"] = 64
    config_path.write_text(json.dumps(config), encoding="utf-8")
    default_env = os.environ.copy()
    default_env.pop(PREFIX_CACHE_MIB, None)
    if extended:
        # Split the 17-token suffix into 7 + 7 + 3, including after a 16-token prefix hit.
        default_env["DUCKINFER_PREFILL_CHUNK_TOKENS"] = "7"
    expected = [
        ("miss", 17, 0, "0.0"),
        ("hit", 17, 16, "94.1"),
        ("miss", 17, 0, "0.0"),
        ("hit", 17, 16, "94.1"),
    ]
    enabled_logs = check_server(
        binary, model, partial(check_prefix_cache_replies, extended=extended),
        env=default_env, device=device, verbose=True,
    )
    assert not any("KV cache block" in line or "KV cache token" in line for line in enabled_logs), enabled_logs
    if extended:
        assert any("prefill_chunk_tokens=7 " in line for line in enabled_logs), enabled_logs
        expected.extend([("hit", 33, 16, "48.5"), ("miss", 17, 0, "0.0")])
    summaries = check_prefix_cache_logs(enabled_logs, expected)
    assert sum("KV cache memory" in line for line in enabled_logs) == len(summaries), enabled_logs
    if extended:
        check_cache_memory_logs(enabled_logs, summaries)
        check_cpu_ram_logs(check_server(binary, model, check_prefix_cache_replies, env=default_env, device=device))
        quiet_logs = check_server(
            binary, model, check_prefix_cache_replies,
            env=default_env, device=device, log_kv_cache=False, verbose=True,
        )
        assert not any("KV prefix cache" in line or "KV cache " in line for line in quiet_logs), quiet_logs
        assert sum("CPU RAM startup" in line for line in quiet_logs) == 1, quiet_logs
        assert not any("CPU RAM request_id=" in line or "CPU KV " in line for line in quiet_logs), quiet_logs
    return summaries


def check_decode_overlap(binary, model, *, device, two_slots=False):
    requests = [
        chat_body(model, "Print the integers from 1 through 300, in order, one per line. Keep counting.",
                  128, stream=True, temperature=0, repetition_penalty=1),
        chat_body(model, "List twenty fruits with a short description of each.",
                  12 if device == "cpu" else 32, stream=True, temperature=0, repetition_penalty=1),
    ]
    if two_slots:
        requests.append(chat_body(model, "Write a short haiku about a sparrow.",
                                  8, stream=True, temperature=0, repetition_penalty=1))

    b_finished = Event()

    def observe_log(line):
        if line.endswith("Chat completed request_id=chat-2\n"):
            b_finished.set()

    def check_c_submission():
        assert not b_finished.is_set(), "B finished before the client submitted C"

    def check_streams(port, model):
        with post_chat(port, requests[0]) as a:
            a_prefix = read_through_first_text(a)
            with post_chat(port, requests[1]) as b:
                b_prefix = read_through_first_text(b)
                if two_slots:
                    with post_chat(port, requests[2], on_submit=check_c_submission) as c:
                        check_sse_headers(c)
                        c_result = read_sse_completion(c, model)
                b_result = read_sse_completion(b, model, b_prefix)
            a_result = read_sse_completion(a, model, a_prefix)

        results = [a_result, b_result]
        if two_slots:
            results.append(c_result)
        assert len({result[0] for result in results}) == len(requests), results
        for request, (_, chunks, reason) in zip(requests, results):
            with post_chat(port, request) as response:
                check_sse_headers(response)
                _, solo_chunks, solo_reason = read_sse_completion(response, model)
                assert (chunks, reason) == (solo_chunks, solo_reason), (chunks, solo_chunks)

        with ExitStack() as keep_b_open:
            with post_chat(port, requests[0]) as a:
                read_through_first_text(a)
                b = keep_b_open.enter_context(post_chat(port, requests[1]))
                b_prefix = read_through_first_text(b)
            _, chunks, reason = read_sse_completion(b, model, b_prefix)
            assert (chunks, reason) == b_result[1:], (chunks, reason)

    logs = check_server(binary, model, check_streams, device=device, verbose=True, on_log=observe_log)
    lifecycle = {}
    first_batch = None
    for index, line in enumerate(logs):
        if batch := re.fullmatch(r"\(Engine pid=\d+\) INFO: CPU decode batch size=(\d+) request_ids=(.+)\n", line):
            request_ids = batch[2].split(",")
            assert int(batch[1]) == len(request_ids) == len(set(request_ids)), line
            if first_batch is None and {"chat-1", "chat-2"}.issubset(request_ids):
                first_batch = index
        if event := re.fullmatch(r"\(Engine pid=\d+\) INFO: Chat (\w+) request_id=(chat-\d+)\n", line):
            lifecycle[(event[2], event[1])] = index

    a_end = lifecycle["chat-1", "completed"]
    b_end = lifecycle["chat-2", "completed"]
    b_admission = lifecycle["chat-2", "admitted"]
    if device == "cpu":
        assert first_batch is not None, "A and B never shared a model forward"
        assert b_admission < first_batch < min(a_end, b_end), logs[first_batch]
        sys.stdout.write(logs[first_batch])
    else:
        assert b_admission < a_end, "B was admitted after A finished"
        sys.stdout.writelines(logs[index] for index in (b_admission, a_end))

    if two_slots:
        c_start = lifecycle["chat-3", "admitted"]
        assert b_end < c_start < a_end, [(index, logs[index].strip()) for index in (b_end, c_start, a_end)]
        sys.stdout.writelines(logs[index] for index in (b_end, c_start, a_end))

    cancel_a = f"chat-{2 * len(requests) + 1}"
    cancel_b = f"chat-{2 * len(requests) + 2}"
    a_cancel = lifecycle[cancel_a, "cancelled"]
    assert a_cancel < lifecycle[cancel_b, "completed"] and (cancel_a, "completed") not in lifecycle, lifecycle
    sys.stdout.writelines(logs[index] for index in (a_cancel, lifecycle[cancel_b, "completed"]))


def check_cpu_memory(binary, model):
    # Qwen2.5-0.5B holds five 384 KiB pages in 2 MiB. Each request fits alone.
    def check_requests(port, model):
        prompt = "Count from one to one hundred."
        long = chat_body(model, prompt, 32, stream=True, temperature=0)
        with post_chat(port, long) as first:
            prefix = read_through_first_text(first)
            # This request has to wait for the entire first generation on the CPU.
            with post_chat(port, chat_body(model, prompt, 4, temperature=0), timeout=60) as response:
                waiting = json.load(response)
                assert response.status == HTTPStatus.OK, waiting
            read_sse_completion(first, model, prefix)

        status, error = complete(port, model, prompt, 128, temperature=0)
        assert status == HTTPStatus.BAD_REQUEST and "CPU working KV pages" in str(error), error
        with post_chat(port, long) as cancelled:
            read_through_first_text(cancelled)
        status, later = complete(port, model, prompt, 4, temperature=0)
        assert status == HTTPStatus.OK and later["choices"] == waiting["choices"], later

    logs = check_server(binary, model, check_requests, device="cpu", verbose=True,
                        env={**os.environ, PREFIX_CACHE_MIB: "1"},
                        memory_options=("--memory-utilization", "0.60", "--cpu-kv-cache-mib", "2"))
    [startup] = [line for line in logs if "CPU memory " in line]
    assert all(value in startup for value in ("utilization=0.6 ", "max_pages=5 ", "allocated_pages=0 ",
                                               "prefix_growth=0B ", "prefix_cap=1048576B ",
                                               "prefix_index_estimate=512B ", "binding=manual ")), startup

    def event(part):
        return next(index for index, line in enumerate(logs) if part in line)

    assert event("admitted request_id=chat-2") < event("completed request_id=chat-1") < event(
        "KV prefix cache request_id=chat-2 status=hit"), logs
    [admission] = [line for line in logs if "CPU KV request_id=chat-2 phase=admitted" in line]
    assert "reserved_pages=5" in admission and "working_in_use=0 B" not in admission, admission
    assert event("completed request_id=chat-1") < event("CPU KV request_id=chat-2 phase=prefilled"), logs
    assert not any("CPU KV request_id=chat-3 phase=prefilled" in line for line in logs), logs
    assert event("cancelled request_id=chat-4") < event("KV prefix cache request_id=chat-5"), logs
    sys.stdout.write(startup)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("fixture_writer", nargs="?")
    parser.add_argument("gated_server", nargs="?")
    parser.add_argument("--prefix-cache-device", help="Run only the prefix cache test on cpu or cuda[:index].")
    overlap = parser.add_mutually_exclusive_group()
    overlap.add_argument("--cpu-memory-model", help="Test a 2 MiB working KV pool with local Qwen2.5-0.5B-Instruct.")
    overlap.add_argument("--decode-batching-model", help="Use a local Qwen2.5-0.5B-Instruct checkpoint to test CPU batching.")
    overlap.add_argument("--cuda-paging-model", help="Use a local Qwen2.5-0.5B-Instruct checkpoint to test CUDA streaming and cancellation.")
    parser.add_argument("--check-two-slot-admission", action="store_true", help="Also verify queue admission with a two-slot build.")
    args = parser.parse_args()
    if args.check_two_slot_admission and args.decode_batching_model is None:
        parser.error("--check-two-slot-admission requires --decode-batching-model")
    if args.cpu_memory_model:
        check_cpu_memory(args.binary, str(Path(args.cpu_memory_model).resolve()))
        return
    model_path = args.decode_batching_model or args.cuda_paging_model
    if model_path is not None:
        device = "cpu" if args.decode_batching_model is not None else "cuda:0"
        check_decode_overlap(args.binary, str(Path(model_path).resolve()), device=device,
                             two_slots=args.check_two_slot_admission)
        return
    if args.fixture_writer is None:
        parser.error("fixture_writer is required for checkpoint fixture tests")
    if args.prefix_cache_device is not None:
        if not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", args.prefix_cache_device):
            parser.error("--prefix-cache-device must be cpu or cuda[:index]")
    elif args.gated_server is None:
        parser.error("gated_server is required for the full test")

    with tempfile.TemporaryDirectory(prefix="duckinfer-chat-roundtrip-") as directory:
        model = Path(directory)
        prefix_model = model / "prefix-cache"
        if args.prefix_cache_device is not None:
            summaries = check_prefix_cache(args.binary, args.fixture_writer, prefix_model, args.prefix_cache_device)
            sys.stdout.writelines(summaries)
            return

        write_chat_model(args.fixture_writer, model)
        for mode in ("fp16", "bf16", "int8", "w8a16", "w8a8", "int4", "w4a16", "w4a8", "fp8", "fp64"):
            logs = check_server(args.binary, model, memory_options=("--quantization", mode))
            assert any(f"Weight quantization: {mode}" in line for line in logs), logs
        # Force the startup record across multiple 256-byte reads without changing the snapshot.
        long_model_id = str(model) + "/." * 128
        logs = check_server(args.binary, long_model_id, check_unified_generation)
        routes = [line for line in logs if "POST http://" in line]
        assert len(routes) == 1 and "/v1/chat/completions" in routes[0], routes
        # Only the four valid JSON chats and one valid stream should reach the engine.
        assert sum("Chat admitted" in line for line in logs) == 5, logs
        check_memory_colors(args.binary, model)
        disabled_logs = check_server(
            args.binary, model, env={**os.environ, PREFIX_CACHE_MIB: "0"}, device="cpu", verbose=True,
        )
        check_prefix_cache_logs(disabled_logs, [("disabled", length, 0, "n/a") for length in (2, 2, 1, 1, 1)])
        assert not any("KV cache " in line for line in disabled_logs), disabled_logs
        assert sum("phase=prefilled" in line for line in disabled_logs) == 5, disabled_logs
        ram_logs = [line for line in disabled_logs if "CPU RAM request_id=" in line]
        assert len(ram_logs) == 5 and all("prefix_kv=disabled hit_pct=n/a" in line for line in ram_logs), ram_logs

        (model / "tokenizer.json").unlink()
        logs = check_server(args.binary, model, check_missing_tokenizer)
        assert not any("Chat admitted" in line for line in logs), logs

        check_cached_route(args.binary, args.fixture_writer, model / "cache")
        check_prefix_cache(args.binary, args.fixture_writer, prefix_model, "cpu", extended=True)

        gated_fixture = model / "gated"
        gated_fixture.mkdir()
        check_endpoint(
            [args.gated_server, "--serve-stream-fixture", gated_fixture],
            r"Stream fixture listening on (\d+)",
            check_gated_stream,
        )


if __name__ == "__main__":
    main()
