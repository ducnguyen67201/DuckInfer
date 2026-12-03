"""Compare DuckInfer's checkpoint inspection with Python SafeTensors."""

import argparse
import json
import math
from pathlib import Path
import struct
import subprocess


CONFIG_FIELDS = (
    "model_type",
    "torch_dtype",
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "vocab_size",
    "max_position_embeddings",
    "rms_norm_eps",
    "rope_theta",
    "tie_word_embeddings",
)

SAMPLE_FORMATS = {
    "BF16": struct.Struct("<H"),
    "F16": struct.Struct("<e"),
    "F32": struct.Struct("<f"),
}


def sample_values(data, dtype):
    sample_format = SAMPLE_FORMATS[dtype]
    count = len(data) // sample_format.size
    if count == 0:
        return []

    values = []
    for index in (0, count // 2, count - 1):
        value, = sample_format.unpack_from(data, index * sample_format.size)
        if dtype == "BF16":
            value, = struct.unpack("<f", struct.pack("<I", value << 16))
        values.append(value if math.isfinite(value) else None)
    return values


def verify(report, config, weights):
    for field in CONFIG_FIELDS:
        if report["config"][field] != config[field]:
            raise ValueError(f"Config field {field} differs from the checkpoint")

    tensors = report["tensors"]
    reported = {tensor["name"]: tensor for tensor in tensors}
    if len(reported) != len(tensors):
        raise ValueError("DuckInfer returned duplicate tensor names")

    missing = weights.keys() - reported.keys()
    if missing:
        raise ValueError(f"DuckInfer missed tensor {min(missing)}")
    extra = reported.keys() - weights.keys()
    if extra:
        raise ValueError(f"DuckInfer returned unexpected tensor {min(extra)}")

    for name, reference in weights.items():
        tensor = reported[name]
        if tensor["shape"] != reference["shape"] or tensor["dtype"] != reference["dtype"]:
            raise ValueError(f"Tensor {name} has a different shape or data type")
        if reference["dtype"] not in SAMPLE_FORMATS:
            raise ValueError(f"The reference check cannot sample {reference['dtype']} tensor {name}")
        if tensor["samples"] != sample_values(reference["data"], reference["dtype"]):
            raise ValueError(f"Tensor {name} has different sampled values")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path, help="path to the DuckInfer executable")
    parser.add_argument("checkpoint", type=Path, help="local checkpoint directory")
    arguments = parser.parse_args()

    try:
        from safetensors import SafetensorError, deserialize
    except ImportError:
        parser.exit(1, "Install safetensors with python -m pip install safetensors\n")

    try:
        output = subprocess.check_output(
            [str(arguments.executable.resolve()), "inspect-checkpoint", str(arguments.checkpoint)],
            text=True,
        )
        report = json.loads(output)
        config = json.loads((arguments.checkpoint / "config.json").read_text(encoding="utf-8"))
        weights = dict(deserialize((arguments.checkpoint / "model.safetensors").read_bytes()))
        verify(report, config, weights)
    except (OSError, subprocess.CalledProcessError, ValueError, KeyError, SafetensorError) as error:
        parser.exit(1, f"Checkpoint verification failed: {error}\n")

    print(f"Verified {len(CONFIG_FIELDS)} config fields and {len(weights)} tensors against Python SafeTensors.")


if __name__ == "__main__":
    main()
