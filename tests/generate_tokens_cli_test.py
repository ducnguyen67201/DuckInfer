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


if __name__ == "__main__":
    main()
