"""Compare a local H3 pipeline to Qwen2TokenizerFast 4.57.6 with add_special_tokens=False."""

import json
from pathlib import Path
import subprocess
import sys


# MiniMaxAI/MiniMax-H3 at 12253298adb81e36757eabebb81d2ba1c0cc70cc.
CASES = [
    ("", []),
    ("Hello world!", [9707, 1879, 0]),
    ("Rain falls on a train window. A distant whistle sounds.",
     [59039, 17066, 389, 264, 5426, 3241, 13, 362, 28727, 39549, 10362, 13]),
    ("  Dòng sông\nđêm! 🌧️", [220, 422, 63775, 134782, 198, 50996, 38830, 0, 11162, 234, 100, 30543]),
    ("Một cô gái nói “Xin chào” trong mưa.",
     [44, 94313, 128434, 129826, 128339, 1036, 55, 258, 139548, 854, 69086, 136733, 13]),
    ("霓虹灯闪烁。雨声逐渐响起。", [119097, 101522, 100183, 111823, 1773, 100029, 70074, 104052, 109669, 1773]),
    ("<d>0.5</d>雨<|cutoff|>", [151669, 15, 13, 20, 151670, 100029, 151671]),
    ("<|lyrics_start|>La la la<|lyrics_end|>", [151672, 8747, 1187, 1187, 151673]),
    ("<|caption_start|>A\nB<|caption_end|>", [151674, 32, 198, 33, 151675]),
    ("<|im_start|>user\nHi<|im_end|>", [151644, 872, 198, 13048, 151645]),
    ("Hello   \tworld!  ", [9707, 262, 76508, 0, 256]),
    (" ".join(["rain"] * 256), [29093] + [11174] * 255),
]


def main():
    binary, root = sys.argv[1:]
    root = Path(root).resolve(strict=True)
    for case, (text, expected) in enumerate(CASES, start=1):
        result = json.loads(subprocess.check_output([binary, "tokenize", root, text]))
        actual = result["token_ids"]
        if actual != expected:
            for index, (got, wanted) in enumerate(zip(actual, expected)):
                if got != wanted:
                    raise AssertionError(f"Case {case}, ID {index}: got {got}, expected {wanted}")
            raise AssertionError(f"Case {case}: got {len(actual)} IDs, expected {len(expected)}")
        if result["decoded_text"] != text:
            raise AssertionError(f"Case {case}: decoding changed the original text")
    print(f"Matched {len(CASES)} H3 prompts, {sum(len(ids) for _, ids in CASES)} IDs and decoded text")


if __name__ == "__main__":
    main()
