"""Exercise native token generation through the nonstreaming loopback HTTP route."""

import http.client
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


def complete(port, model, prompt, budget, **settings):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=8)
    try:
        body = json.dumps({
            "model": str(model),
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": budget,
            **settings,
        })
        connection.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        response = connection.getresponse()
        return response.status, json.load(response)
    finally:
        connection.close()


def check_replies(port, model):
    status, payload = complete(port, model, "Hello", 2, temperature=0)
    assert status == 200, payload
    assert payload["object"] == "chat.completion" and payload["model"] == str(model), payload
    choice, = payload["choices"]
    assert choice["message"] == {"role": "assistant", "content": "Hello Hello"}, payload
    assert choice["finish_reason"] == "length", payload

    status, error = complete(port, model, "Hello", 8)
    assert status == 400 and error["error"]["type"] == "invalid_request_error", error

    status, payload = complete(port, model, "Stop", 2)
    assert status == 200, payload
    choice, = payload["choices"]
    assert choice["message"]["content"] == "" and choice["finish_reason"] == "stop", payload

    status, error = complete(port, model, "Hello", 1, stream=True)
    assert status == 400 and error["error"]["type"] == "invalid_request_error", error


def check_server(binary, model, check=check_replies):
    with subprocess.Popen(
        [binary, "serve", "--port", "0", "--model", model], stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, start_new_session=True,
    ) as server:
        logs = []
        port = Queue()

        def read_logs():
            for line in server.stdout:
                logs.append(line)
                ready = re.search(r"ws://127\.0\.0\.1:(\d+)/generate", line)
                if ready:
                    port.put(int(ready[1]))
            port.put(None)

        reader = Thread(target=read_logs, daemon=True)
        reader.start()
        try:
            selected = port.get(timeout=15)
            assert selected is not None, "Server exited before reporting readiness"
            check(selected, model)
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
    binary, fixture_writer = sys.argv[1:]
    with tempfile.TemporaryDirectory(prefix="duckinfer-chat-cpu-") as directory:
        model = Path(directory)
        write_chat_model(fixture_writer, model)
        check_server(binary, model)


if __name__ == "__main__":
    main()
