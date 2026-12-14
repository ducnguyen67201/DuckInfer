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
        cpu = [model, "2", "0", "--device", "cpu"]
        for options, fraction in (([], "0.8"), (["--memory-utilization", "0.60", "--cpu-kv-cache-mib", "1"], "0.6")):
            result = subprocess.run([binary, "generate-tokens", *cpu, *options], capture_output=True,
                                    text=True, check=True)
            assert json.loads(result.stdout) == {"token_ids": [0, 0]}, result
            assert result.stderr.count("CPU memory ") == 1 and f"utilization={fraction} " in result.stderr, result
            assert "prefix_growth=0B " in result.stderr and "allocated_pages=0 " in result.stderr, result
            assert ("manual_cap=1048576B " in result.stderr) == bool(options), result
        check_invalid(binary, [*cpu, "--memory-utilization", "nan"], "--memory-utilization")
        check_invalid(binary, [*cpu, "--cpu-kv-cache-mib", "0"], "--cpu-kv-cache-mib")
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
