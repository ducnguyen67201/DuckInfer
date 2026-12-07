"""Exercise JSON and SSE chat completions through the loopback HTTP route."""

import argparse
from contextlib import contextmanager
from functools import partial
import http.client
from http import HTTPStatus
import json
import math
import os
from pathlib import Path
from queue import Queue
import re
import signal
import subprocess
import sys
import tempfile
from threading import Thread
import time


PREFIX_CACHE_MIB = "DUCKINFER_KV_PREFIX_CACHE_MIB"
ESCAPED_TOKEN_PIECE = 'unknown"\\\n'
CACHE_TOKEN_LOG_PREFIX = "INFO: KV cache token "


def chat_body(model, prompt, budget, **settings):
    return {
        "model": str(model),
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": budget,
        **settings,
    }


@contextmanager
def post_chat(port, body):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=8)
    try:
        connection.request(
            "POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"}
        )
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


def check_sse_completion(response, model, text, finish_reason, prefix=(), *, usage=None):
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
    assert choices[-1]["index"] == 0 and choices[-1]["finish_reason"] == finish_reason, choices
    assert "".join(choice["delta"].get("content", "") for choice in choices) == text, choices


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


def check_prefix_cache_replies(port, model, *, check_layout=False):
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

    if check_layout:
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


def check_endpoint(command, ready_pattern, check, *, env=None):
    with subprocess.Popen(
        command, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, start_new_session=True, env=env,
    ) as server:
        logs = []
        port = Queue()

        def read_logs():
            for line in server.stdout:
                logs.append(line)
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


def check_server(binary, model, check=check_replies, *, env=None, device=None, log_cache_layout=False):
    command = [binary, "serve", "--port", "0", "--model", model]
    if device is not None:
        command.extend(["--device", device])
    if log_cache_layout:
        command.append("-L")
    return check_endpoint(
        command,
        r"ws://127\.0\.0\.1:(\d+)/generate",
        lambda port: check(port, model),
        env=env,
    )


def check_prefix_cache_logs(logs, expected):
    summaries = [line for line in logs if "KV prefix cache" in line]
    request_ids = set()
    observed = []
    for line in summaries:
        match = re.fullmatch(
            r"INFO: KV prefix cache request_id=(chat-\d+) status=(disabled|miss|hit) "
            r"prompt_tokens=(\d+) cached_prompt_tokens=(\d+) hit_pct=(n/a|\d+\.\d)\n", line,
        )
        assert match, line
        request_id, status, prompt_length, cached_length, hit_pct = match.groups()
        assert request_id not in request_ids, summaries
        request_ids.add(request_id)
        observed.append((status, int(prompt_length), int(cached_length), hit_pct))

    assert observed == expected, summaries
    return summaries


def is_cache_layout_line(line):
    return any(label in line for label in ("KV cache memory", "KV cache block", "KV cache token"))


def expect_log_line(logs, expected):
    actual = next(logs, None)
    assert actual == expected, (expected, actual)


def check_cache_token_row(line, request_id, handle, offset, token_id):
    assert line is not None and line.startswith(CACHE_TOKEN_LOG_PREFIX), line
    row = json.loads(line[len(CACHE_TOKEN_LOG_PREFIX):])
    pieces = ("Hello", "Stop", ESCAPED_TOKEN_PIECE)
    metadata = {
        "request_id": request_id, "handle": handle, "offset": offset,
        "token_id": token_id, "piece": pieces[token_id], "layer": 0,
    }
    assert row.keys() == metadata.keys() | {"key", "value"}, row
    for field, value in metadata.items():
        assert type(row[field]) is type(value) and row[field] == value, row

    # The fixture projects zero keys and copies the RMS-normalized token embedding as its value.
    scale = 1 / math.sqrt(0.5 + 1e-6)
    values = ((scale, 0), (0, scale), (-scale, 0))
    for field, expected in (("key", (0, 0)), ("value", values[token_id])):
        vector = row[field]
        assert isinstance(vector, list) and len(vector) == 2, row
        for actual, reference in zip(vector, expected):
            assert type(actual) in (int, float) and math.isfinite(actual), row
            assert math.isclose(actual, reference, rel_tol=1e-5, abs_tol=1e-7), row


def check_cache_layout_logs(logs, summaries):
    # One layer, one KV head, and two FP32 values per key or value row.
    block_tokens = 16
    block_bytes = block_tokens * 2 * 2 * 4
    budget_bytes = 64 * 1024 * 1024
    blocks = [("0:1", "none", 0), ("1:1", "none", 1), ("2:1", "0:1", 0), ("3:1", "none", 2)]
    observed = iter(line for line in logs if "KV prefix cache" in line or is_cache_layout_line(line))
    for summary, block_count in zip(summaries, (1, 1, 2, 2, 3, 4)):
        request_id = re.search(r"request_id=(chat-\d+) ", summary)[1]
        expect_log_line(observed, summary)
        expect_log_line(
            observed,
            f"INFO: KV cache memory request_id={request_id} resident_blocks={block_count} "
            f"resident_bytes={block_count * block_bytes} budget_bytes={budget_bytes} block_tokens={block_tokens}\n",
        )
        for handle, parent, token_id in blocks[:block_count]:
            expect_log_line(
                observed,
                f"INFO: KV cache block request_id={request_id} handle={handle} "
                f"parent={parent} tokens={block_tokens} bytes={block_bytes}\n",
            )
            for offset in range(block_tokens):
                check_cache_token_row(next(observed, None), request_id, handle, offset, token_id)

    extra = next(observed, None)
    assert extra is None, extra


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
    with post_chat(port, usage_request) as response:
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


def check_prefix_cache(binary, fixture_writer, model, device, *, check_layout=False):
    model.mkdir()
    write_chat_model(fixture_writer, model, unknown_piece=ESCAPED_TOKEN_PIECE if check_layout else "[UNK]")
    config_path = model / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["max_position_embeddings"] = 64
    config_path.write_text(json.dumps(config), encoding="utf-8")
    default_env = os.environ.copy()
    default_env.pop(PREFIX_CACHE_MIB, None)
    enabled_logs = check_server(binary, model, check_prefix_cache_replies, env=default_env, device=device)
    assert not any(is_cache_layout_line(line) for line in enabled_logs), enabled_logs
    expected = [
        ("miss", 17, 0, "0.0"),
        ("hit", 17, 16, "94.1"),
        ("miss", 17, 0, "0.0"),
        ("hit", 17, 16, "94.1"),
    ]
    summaries = check_prefix_cache_logs(enabled_logs, expected)
    if check_layout:
        layout_logs = check_server(
            binary, model, partial(check_prefix_cache_replies, check_layout=True),
            env=default_env, device=device, log_cache_layout=True,
        )
        layout_summaries = check_prefix_cache_logs(
            layout_logs, [*expected, ("hit", 33, 16, "48.5"), ("miss", 17, 0, "0.0")],
        )
        check_cache_layout_logs(layout_logs, layout_summaries)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("fixture_writer")
    parser.add_argument("gated_server", nargs="?")
    parser.add_argument("--prefix-cache-device", help="Run only the prefix cache test on cpu or cuda[:index].")
    args = parser.parse_args()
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
        disabled_logs = check_server(args.binary, model, env={**os.environ, PREFIX_CACHE_MIB: "0"}, device="cpu")
        check_prefix_cache_logs(disabled_logs, [("disabled", length, 0, "n/a") for length in (2, 2, 1, 1, 1)])
        check_prefix_cache(args.binary, args.fixture_writer, prefix_model, "cpu", check_layout=True)

        gated_fixture = model / "gated"
        gated_fixture.mkdir()
        check_endpoint(
            [args.gated_server, "--serve-stream-fixture", gated_fixture],
            r"Stream fixture listening on (\d+)",
            check_gated_stream,
        )


if __name__ == "__main__":
    main()
