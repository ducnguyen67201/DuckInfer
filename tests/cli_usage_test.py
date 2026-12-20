"""Check human and machine CLI output with pipes and terminals."""

from concurrent.futures import ThreadPoolExecutor
import errno
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import tty


STYLE = re.compile(rb"\x1b\[[0-9;]*m")
EMPHASIZED_TEXT = re.compile(rb"\x1b\[[0-9;]*m([^\x1b]+)\x1b\[0m")
GENERATE_TOKENS_SYNOPSIS = (
    b"duckinfer generate-tokens --model <directory | owner/model> <max-new-tokens> "
    b"<token-id> [token-id ...] [--device <auto | cpu | cuda[:index] | metal[:index]>] [--quantization <fp32 | fp16 | bf16 | int8 | w8a16 | w8a8 | int4 | w4a16 | w4a8 | fp8 | fp64>] [CPU memory options] [sampling options]\n"
)
USAGE = b"Usage: " + GENERATE_TOKENS_SYNOPSIS
MODEL_ID = "example/Tiny"


def read_terminal(descriptor):
    output = bytearray()
    while True:
        try:
            chunk = os.read(descriptor, 4096)
        except OSError as error:
            if error.errno != errno.EIO:
                raise
            # Linux signals that the slave closed with EIO, while macOS returns EOF.
            break
        if not chunk:
            break
        output.extend(chunk)
    return bytes(output)


def run_command(command, env, terminal=None):
    streams = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE}
    if terminal is None:
        return subprocess.run(command, env=env, timeout=5, **streams)

    master_fd, slave_fd = os.openpty()
    with os.fdopen(master_fd, "rb") as master, ThreadPoolExecutor(max_workers=1) as reader:
        with os.fdopen(slave_fd, "wb") as slave:
            tty.setraw(slave.fileno())
            output = reader.submit(read_terminal, master.fileno())
            streams[terminal] = slave
            result = subprocess.run(command, env=env, timeout=5, **streams)
        setattr(result, terminal, output.result())
    return result


def other_stream(stream):
    return "stderr" if stream == "stdout" else "stdout"


def read_output(result, stream, status):
    other = getattr(result, other_stream(stream))
    if status == 0 and stream == "stdout" and other and result.args[1:2] == ["generate-tokens"]:
        assert other.startswith(b"CPU memory ") and b"max_pages=" in other and other.count(b"\n") == 1, result
    else:
        assert other == b"", result
    assert result.returncode == status, result
    return getattr(result, stream)


def assert_emphasis(styled, plain, emphasized):
    styles = STYLE.findall(styled)
    assert styles and styles[0] != b"\x1b[0m" and styles[-1] == b"\x1b[0m", styled
    assert STYLE.sub(b"", styled) == plain, styled
    spans = EMPHASIZED_TEXT.findall(styled)
    assert all(any(label in span for span in spans) for label in emphasized), styled


def check_presentation(command, env, stream, status, emphasized):
    plain = read_output(run_command(command, env), stream, status)
    assert plain and b"\x1b" not in plain, plain

    opposite_terminal = run_command(command, env, terminal=other_stream(stream))
    assert read_output(opposite_terminal, stream, status) == plain, opposite_terminal

    with tempfile.TemporaryFile() as redirected:
        streams = {stream: redirected, other_stream(stream): subprocess.PIPE}
        result = subprocess.run(command, env=env, timeout=5, **streams)
        assert read_output(result, stream, status) is None, result
        redirected.seek(0)
        assert redirected.read() == plain, result

    styled = read_output(run_command(command, env, terminal=stream), stream, status)
    assert_emphasis(styled, plain, emphasized)

    empty_no_color = run_command(command, dict(env, NO_COLOR=""), terminal=stream)
    assert read_output(empty_no_color, stream, status) == styled, empty_no_color
    for settings in ({"NO_COLOR": "1"}, {"NO_COLOR": "0"}, {"TERM": "dumb"}):
        fallback = run_command(command, {**env, **settings}, terminal=stream)
        assert read_output(fallback, stream, status) == plain, fallback

    return plain


def read_machine_output(command, env):
    piped = read_output(run_command(command, env), "stdout", 0)
    terminal = read_output(run_command(command, env, terminal="stdout"), "stdout", 0)
    assert b"\x1b" not in piped and terminal == piped, (piped, terminal)
    return piped


def check_machine_output(binary, fixture, env):
    with tempfile.TemporaryDirectory(prefix="duckinfer-cli-usage-") as directory:
        model = Path(directory)
        subprocess.run([fixture, "--write-chat-fixture", model], check=True, timeout=5)
        command = [binary, "generate-tokens"]
        for model_args in ([model], ["--model", model]):
            output = read_machine_output([*command, *model_args, "1", "0"], env)
            assert output == b'{"token_ids":[0]}\n', output

        inspected = read_machine_output([binary, "inspect-checkpoint", model], env)
        assert json.loads(inspected)["config"]["model_type"] == "qwen2", inspected

        # Metadata mode must bypass the valid decoder in this folder.
        metadata = [binary, "inspect-checkpoint", "--metadata-only"]
        assert b"model_index.json" in read_output(run_command([*metadata, model], env), "stderr", 1)
        assert b"--metadata-only" in read_output(run_command(metadata, env), "stderr", 1)

        (model / "tokenizer.json").write_text(json.dumps({
            "pre_tokenizer": {"type": "WhitespaceSplit"},
            "model": {"type": "WordLevel", "vocab": {"Hello": 0, "[UNK]": 1}, "unk_token": "[UNK]"},
        }), encoding="utf-8")
        tokenize = [binary, "tokenize", model, "Hello"]
        tokenized = read_machine_output(tokenize, env)
        assert tokenized == b'{"decoded_text":"Hello","token_ids":[0]}\n', tokenized
        decoded = read_machine_output([*tokenize, "--decode"], env)
        assert decoded == b"Hello\n", decoded

    with tempfile.TemporaryDirectory(prefix="duckinfer-cli-llama-") as directory:
        model = Path(directory)
        subprocess.run([fixture, "--write-llama-fixture", model], check=True, timeout=5)
        inspected = read_machine_output([binary, "inspect-checkpoint", model], env)
        assert json.loads(inspected)["config"]["model_type"] == "llama", inspected


def check_local_tokenizers(binary, env):
    with tempfile.TemporaryDirectory(prefix="duckinfer-h3-tokenizer-") as directory:
        root = Path(directory)
        model = root / MODEL_ID
        vocab = model / "tokenizer"
        vocab.mkdir(parents=True)
        index = model / "model_index.json"
        index.write_text(json.dumps({
            "_class_name": "MiniMaxH3ModularPipeline",
            "_blocks_class_name": "MiniMaxH3Blocks",
            "tokenizer": ["transformers", "Qwen2TokenizerFast", {"subfolder": "tokenizer"}],
        }), encoding="utf-8")
        (vocab / "tokenizer_config.json").write_text(json.dumps({
            "tokenizer_class": "Qwen2Tokenizer",
            "additional_special_tokens": [
                "<d>", "</d>", "<|cutoff|>", "<|lyrics_start|>", "<|lyrics_end|>",
                "<|caption_start|>", "<|caption_end|>",
            ],
        }), encoding="utf-8")
        (vocab / "tokenizer.json").write_text(json.dumps({
            "model": {"type": "WordLevel", "vocab": {"Hello": 0, "[UNK]": 1}, "unk_token": "[UNK]"},
        }), encoding="utf-8")
        # Tokenization needs just these three files. Full inspection still requires every component.
        command = [binary, "tokenize", model]
        result = json.loads(read_machine_output([*command, "<d>Hello</d>"], env))
        assert result["token_ids"] == [2, 0, 3], result
        assert read_machine_output([*command, "Hello", "--decode"], env) == b"Hello\n"
        invalid = run_command([*command, "<|video_pad|>"], env)
        assert b"text-only" in read_output(invalid, "stderr", 1), invalid
        incomplete = run_command([binary, "inspect-checkpoint", "--metadata-only", model], env)
        assert b"text_encoder" in read_output(incomplete, "stderr", 1), incomplete
        removed = run_command([binary, "tokenize", "--h3-prompt", model, "Hello"], env)
        assert read_output(removed, "stderr", 1).startswith(b"Usage:"), removed

        # A local owner/repo must win even with a valid root tokenizer and a broken index.
        (model / "tokenizer.json").write_text(json.dumps({
            "model": {"type": "WordLevel", "vocab": {"[UNK]": 0, "--decode": 1}, "unk_token": "[UNK]"},
        }), encoding="utf-8")
        cache = root / "cache"
        offline = dict(env, DUCKINFER_CACHE_DIR=str(cache), https_proxy="http://127.0.0.1:1", no_proxy="")

        def local(*args):
            return subprocess.run(
                [Path(binary).resolve(), "tokenize", MODEL_ID, *args],
                cwd=root, env=offline, capture_output=True, timeout=5,
            )

        selected = json.loads(read_output(local("<d>Hello</d>"), "stdout", 0))
        assert selected == result, selected
        index.write_text("{", encoding="utf-8")
        assert b"model_index.json" in read_output(local("Hello"), "stderr", 1)

        # Only a missing index permits ordinary tokenization, independent of decoder support.
        index.unlink()
        assert json.loads(read_output(local("--decode"), "stdout", 0))["token_ids"] == [1]
        (model / "config.json").write_text('{"model_type":"unrelated"}', encoding="utf-8")
        assert read_output(local("--decode", "--decode"), "stdout", 0) == b"--decode\n"
        assert not cache.exists(), "Local tokenization entered the Hub download path"


def check_pipeline_metadata(binary, fixture, env):
    command = [Path(binary).resolve(), "inspect-checkpoint", "--metadata-only"]
    with tempfile.TemporaryDirectory(prefix="duckinfer-cli-h3-") as directory:
        model = Path(directory)
        subprocess.run([fixture, "--write-h3-fixture", model], check=True, timeout=5)
        index = json.loads((model / "model_index.json").read_text(encoding="utf-8"))
        report = json.loads(read_machine_output([*command, model], env))
        assert report["pipeline"] == "MiniMaxH3ModularPipeline", report
        assert report["weights_verified"] is False, report
        assert report["inference_supported"] is False, report

        configs = {
            "text_encoder": "config.json",
            "tokenizer": "tokenizer_config.json",
            "processor": "preprocessor_config.json",
            "vae": "config.json",
            "audio_vae": "config.json",
            "transformer": "config.json",
            "transformer_ref": "config.json",
            "scheduler": "scheduler_config.json",
            "audio_scheduler": "scheduler_config.json",
        }
        assert report["components"].keys() == configs.keys(), report
        for name, filename in configs.items():
            library, class_name, options = index[name]
            expected = {
                "library": library,
                "class": class_name,
                "config": f"{options['subfolder']}/{filename}",
            }
            assert report["components"][name] == expected, (name, report)

        # An empty argument must fail even if the current directory is a valid snapshot.
        empty = subprocess.run([*command, ""], cwd=model, env=env, capture_output=True, timeout=5)
        assert read_output(empty, "stderr", 1), empty


def write_cached_model(cache):
    revision = "0123456789abcdef0123456789abcdef01234567"
    model = cache / ("models--" + MODEL_ID.replace("/", "--"))
    snapshot = model / "snapshots" / revision
    snapshot.mkdir(parents=True)
    (model / "main").write_text(revision, encoding="ascii")
    (snapshot / "config.json").write_text("{}", encoding="ascii")
    (snapshot / "model.safetensors").write_bytes(b"weights")
    return model


def remove_cached_model(binary, cache, env, terminal):
    model = write_cached_model(cache)
    result = run_command([binary, "models", "remove", MODEL_ID], dict(env, DUCKINFER_CACHE_DIR=str(cache)), terminal)
    assert result.returncode == 0 and not model.exists(), result
    return result


def progress_boundaries(stderr):
    assert stderr.startswith(b"\r") and stderr.endswith(b"\n"), stderr
    # Intermediate redraws depend on the duration of the removal.
    frames = stderr.split(b"\r")
    assert len(frames) >= 3 and b"(complete)" in frames[-1], stderr
    return b"\r" + frames[1] + b"\r" + frames[-1]


def check_models(binary, env):
    with tempfile.TemporaryDirectory(prefix="duckinfer-cli-models-") as directory:
        root = Path(directory)
        cache = root / "list"
        listing_env = dict(env, DUCKINFER_CACHE_DIR=str(cache))
        command = [binary, "models", "list"]
        empty = check_presentation(command, listing_env, "stdout", 0, (b"No cached models.",))
        assert empty == b"No cached models.\n", empty

        write_cached_model(cache)
        listed = check_presentation(command, listing_env, "stdout", 0, (b"Cached models", MODEL_ID.encode()))
        assert listed.startswith(b"Cached models (1)\n"), listed

        plain = remove_cached_model(binary, root / "plain", dict(env, NO_COLOR="1"), "stderr")
        confirmation = remove_cached_model(binary, root / "confirmation", env, "stdout")
        progress = remove_cached_model(binary, root / "progress", env, "stderr")
        assert plain.stdout == progress.stdout == f"Removed cached model {MODEL_ID}.\n".encode(), plain
        assert b"\x1b" not in plain.stderr and b"\x1b" not in confirmation.stderr, (plain, confirmation)
        assert_emphasis(confirmation.stdout, plain.stdout, (b"Removed cached model",))
        assert_emphasis(progress_boundaries(progress.stderr), progress_boundaries(plain.stderr), (b"Removing",))


def main():
    binary, fixture, pipeline_fixture = sys.argv[1:]
    env = dict(os.environ, TERM="xterm-256color")
    env.pop("NO_COLOR", None)

    banner = check_presentation([binary], env, "stdout", 0, (b"DuckInfer",))
    assert banner == b"DuckInfer\n", banner
    help_text = check_presentation(
        [binary, "--help"], env, "stdout", 0,
        (b"Usage:", b"Sampling options", b"generate-tokens", b"--temperature", b"--repetition-penalty"),
    )
    assert help_text.startswith(b"Usage:\n") and b"  " + GENERATE_TOKENS_SYNOPSIS in help_text, help_text
    assert b"--h3-prompt" not in help_text, help_text
    assert b"[-L [true | false] | --log-kv-cache [true | false]]" in help_text, help_text
    assert b"[-v | --verbose]" in help_text, help_text
    assert (
        b"-L, --log-kv-cache [true | false]  Print KV cache summaries to stderr. Enabled by default." in help_text
    ), help_text
    assert b"pass the model as the first positional argument" in help_text, help_text
    unknown = check_presentation([binary, "unknown-command"], env, "stderr", 1, (b"Usage:",))
    assert unknown == help_text, unknown

    command = [binary, "generate-tokens"]
    usage = check_presentation([*command, "hello"], env, "stderr", 1, (b"Usage:", b"generate-tokens", b"--model"))
    assert usage == USAGE, usage
    named = run_command([*command, "--model", "local-model", "1"], env)
    assert read_output(named, "stderr", 1) == USAGE, named
    missing = b"--model expects <directory | owner/model>"
    assert check_presentation([*command, "--model"], env, "stderr", 1, (missing,)) == missing + b"\n"

    check_models(binary, env)
    check_machine_output(binary, fixture, env)
    check_pipeline_metadata(binary, pipeline_fixture, env)
    check_local_tokenizers(binary, env)


if __name__ == "__main__":
    main()
