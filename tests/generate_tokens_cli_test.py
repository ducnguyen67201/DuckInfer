"""Exercise native CLI generation with a checkpoint fixture."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def generate(binary, arguments):
    result = subprocess.run(
        [binary, "generate-tokens", *arguments], capture_output=True, text=True, check=True,
    )
    return json.loads(result.stdout)["token_ids"]


def check_invalid(binary, arguments, diagnostic):
    result = subprocess.run(
        [binary, "generate-tokens", *arguments], capture_output=True, text=True,
    )
    assert result.returncode != 0 and diagnostic in result.stderr, result


def main():
    binary, fixture = sys.argv[1:]
    with TemporaryDirectory(prefix="duckinfer-generate-tokens-") as directory:
        model = Path(directory)
        subprocess.run([fixture, "--write-chat-fixture", model], check=True)
        assert generate(binary, ["--model", model, "2", "0"]) == [0, 0]
        assert generate(binary, [model, "2", "0"]) == [0, 0]
        check_invalid(binary, ["--model"], "--model expects")
        check_invalid(binary, ["--model", model, "0", "0"], "max-new-tokens")
        check_invalid(binary, [model, "2", "not-a-token"], "token-id")

        (model / "generation_config.json").write_text(
            json.dumps({"do_sample": True, "temperature": 100.0, "top_k": 2,
                        "top_p": 0.99, "repetition_penalty": 1.1}),
            encoding="utf-8",
        )
        args = ["--model", model, "1", "0", "--seed", "2"]
        assert generate(binary, args) == [1]
        assert generate(binary, [*args, "--temperature", "0"]) == [0]
        assert generate(binary, [*args, "--top-k", "1"]) == [0]
        check_invalid(binary, [*args, "--min-p", "1.1"], "min_p must")
        check_invalid(binary, [*args, "--repetition-penalty", "0"], "repetition_penalty must")


if __name__ == "__main__":
    main()
