"""Exercise JSON and SSE chat completions through the loopback HTTP route."""

from contextlib import contextmanager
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
from threading import Thread
import time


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


def check_sse_completion(response, model, text, finish_reason, prefix=()):
    events = list(prefix)
    while (event := read_sse_event(response)) != b"[DONE]":
        events.append(json.loads(event))
    assert response.read() == b"", "The stream sent data after [DONE]"
    assert len(events) >= 2, events

    completion_id = events[0]["id"]
    assert completion_id.startswith("chatcmpl-"), events[0]
    for event in events:
        assert event["object"] == "chat.completion.chunk" and event["model"] == str(model), event
        assert event["id"] == completion_id and event["created"] == events[0]["created"], event
    choices = [event["choices"][0] for event in events]
    assert choices[0]["delta"]["role"] == "assistant", choices
    assert all(choice["index"] == 0 and choice["finish_reason"] is None for choice in choices[:-1]), choices
    assert choices[-1]["index"] == 0 and choices[-1]["finish_reason"] == finish_reason, choices
    assert "".join(choice["delta"].get("content", "") for choice in choices) == text, choices


def check_replies(port, model):
    status, payload = complete(port, model, "Hello", 2, temperature=0)
    assert status == HTTPStatus.OK, payload
    assert payload["object"] == "chat.completion" and payload["model"] == str(model), payload
    choice, = payload["choices"]
    assert choice["message"] == {"role": "assistant", "content": "Hello Hello"}, payload
    assert choice["finish_reason"] == "length", payload

    status, error = complete(port, model, "Hello", 8)
    assert status == HTTPStatus.BAD_REQUEST and error["error"]["type"] == "invalid_request_error", error

    status, payload = complete(port, model, "Stop", 2)
    assert status == HTTPStatus.OK, payload
    choice, = payload["choices"]
    assert choice["message"]["content"] == "" and choice["finish_reason"] == "stop", payload

    status, error = complete(port, model, "Hello", 1, stream="true")
    assert status == HTTPStatus.BAD_REQUEST and error["error"]["type"] == "invalid_request_error", error

    with post_chat(port, chat_body(model, "Hello", 2, stream=True, temperature=0)) as response:
        check_sse_headers(response)
        check_sse_completion(response, model, "Hello Hello", "length")

    with post_chat(port, chat_body(model, "Stop", 2, stream=True, temperature=0)) as response:
        check_sse_headers(response)
        check_sse_completion(response, model, "", "stop")

    with post_chat(port, chat_body(model, "Hello", 8, stream=True)) as response:
        assert response.status == HTTPStatus.BAD_REQUEST and response.getheader("Content-Type") == "application/json"
        assert json.load(response)["error"]["type"] == "invalid_request_error"

    status, payload = complete(port, model, "Hello", 1, stream=False, temperature=0)
    assert status == HTTPStatus.OK and payload["choices"][0]["message"]["content"] == "Hello", payload


def check_endpoint(command, ready_pattern, check):
    with subprocess.Popen(
        command, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, start_new_session=True,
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


def check_server(binary, model, check=check_replies):
    check_endpoint(
        [binary, "serve", "--port", "0", "--model", model],
        r"ws://127\.0\.0\.1:(\d+)/generate",
        lambda port: check(port, model),
    )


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
    abandoned = http.client.HTTPConnection("127.0.0.1", port, timeout=8)
    try:
        abandoned.request(
            "POST", "/v1/chat/completions", json.dumps(chat_body(model, "Hello", 1, stream=True)),
            {"Content-Type": "application/json"},
        )
        wait_for_fixture_status(port, "waiting")
    finally:
        abandoned.close()
    wait_for_fixture_status(port, "cancelled")

    with post_chat(port, chat_body(model, "Hello", 2, stream=True)) as response:
        check_sse_headers(response)
        role = json.loads(read_sse_event(response))
        text = json.loads(read_sse_event(response))
        assert text["choices"][0]["delta"]["content"] == "Hi!", text
        # The fixture cannot finish until this request. A completion buffered until EOS would time out above.
        with post_chat(port, {"fixture_action": "finish"}) as control:
            assert control.status == HTTPStatus.OK
            control.read()
        check_sse_completion(response, model, "Hi!", "length", [role, text])


def write_chat_model(fixture_writer, model):
    subprocess.run([fixture_writer, "--write-chat-fixture", model], check=True, timeout=10)
    (model / "tokenizer.json").write_text(json.dumps({
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "model": {"type": "WordLevel", "vocab": {"Hello": 0, "Stop": 1, "[UNK]": 2},
                  "unk_token": "[UNK]"},
    }), encoding="utf-8")
    (model / "tokenizer_config.json").write_text(json.dumps({
        "chat_template": "{% for message in messages %}{{ message.content }} {% endfor %}",
    }), encoding="utf-8")


def main():
    binary, fixture_writer, gated_server = sys.argv[1:]
    with tempfile.TemporaryDirectory(prefix="duckinfer-chat-cpu-") as directory:
        model = Path(directory)
        write_chat_model(fixture_writer, model)
        check_server(binary, model)
        gated_fixture = model / "gated"
        gated_fixture.mkdir()
        check_endpoint(
            [gated_server, "--serve-stream-fixture", gated_fixture],
            r"Stream fixture listening on (\d+)",
            check_gated_stream,
        )


if __name__ == "__main__":
    main()
