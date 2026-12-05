"""Compare CLI and HTTP generation and verify prepared weight lifetime."""

from functools import partial
from http import HTTPStatus
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True

from chat_cpu_roundtrip_test import check_server, complete, write_chat_model


def cli_generate(binary, model, flags):
    result = subprocess.run(
        [binary, "generate-tokens", "--model", model, "1", "0", "--seed", "2", *flags],
        capture_output=True, text=True, check=True, timeout=10,
    )
    return json.loads(result.stdout)["token_ids"]


def check_parity(binary, port, model):
    cases = (
        ([], {}, [1], "", "stop"),
        (["--temperature", "0", "--repetition-penalty", "1"],
         {"temperature": 0, "repetition_penalty": 1}, [0], "Hello", "length"),
    )
    for flags, options, tokens, text, reason in cases:
        assert cli_generate(binary, model, flags) == tokens
        status, reply = complete(port, model, "Hello", 1, seed=2, **options)
        assert status == HTTPStatus.OK, reply
        choice, = reply["choices"]
        assert choice["message"]["content"] == text, reply
        assert choice["finish_reason"] == reason, reply

    (model / "model.safetensors").rename(model / "original-weights.safetensors")
    status, reply = complete(port, model, "Hello", 1, temperature=0)
    assert status == HTTPStatus.OK, reply
    choice, = reply["choices"]
    assert choice["message"]["content"] == "Hello", reply


def main():
    binary, fixture_writer = sys.argv[1:]
    with TemporaryDirectory(prefix="duckinfer-generation-parity-") as directory:
        model = Path(directory)
        write_chat_model(fixture_writer, model)
        (model / "generation_config.json").write_text(json.dumps({
            "do_sample": True,
            "temperature": 100.0,
            "top_k": 2,
            "top_p": 0.99,
            "repetition_penalty": 1.1,
        }), encoding="utf-8")
        check_server(binary, model, partial(check_parity, binary))


if __name__ == "__main__":
    main()
