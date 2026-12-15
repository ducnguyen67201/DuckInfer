#include "tokenizer/tokenizer.hpp"

#include "checkpoint_fixture.hpp"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace fs = std::filesystem;
using duckinfer::model::Tokenizer;
using duckinfer::test::expect;
using duckinfer::test::TemporaryDirectory;
using duckinfer::test::write_file;
using std::string_view_literals::operator""sv;

constexpr std::string_view BPE_JSON = R"json(
{
    "version": "1.0",
    "pre_tokenizer": {
        "type": "ByteLevel",
        "add_prefix_space": false,
        "trim_offsets": false,
        "use_regex": false
    },
    "decoder": {
        "type": "ByteLevel",
        "add_prefix_space": false,
        "trim_offsets": false,
        "use_regex": false
    },
    "model": {
        "type": "BPE",
        "vocab": {"a": 0, "b": 1, "c": 2, "ab": 3, "bc": 4, "abc": 5, "\u00c3": 6, "\u00a9": 7, "\u0100": 8},
        "merges": [["b", "c"], ["a", "b"], ["a", "bc"]]
    }
}
)json";

constexpr std::string_view WORDPIECE_JSON = R"json(
{
    "version": "1.0",
    "added_tokens": [
        {"id": 4, "content": "[SEP]", "single_word": false, "lstrip": false, "rstrip": false,
         "normalized": false, "special": true}
    ],
    "pre_tokenizer": {"type": "Whitespace"},
    "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": false},
    "model": {
        "type": "WordPiece",
        "unk_token": "[UNK]",
        "continuing_subword_prefix": "##",
        "max_input_chars_per_word": 100,
        "vocab": {"[UNK]": 0, "low": 1, "##er": 2, "caf\u00e9": 3, "[SEP]": 4}
    }
}
)json";

template <typename Action>
void expect_runtime_error(const Action & action, std::string_view diagnostic) {
    try {
        action();
    } catch (const std::runtime_error & error) {
        expect(
            std::string_view(error.what()).find(diagnostic) != std::string_view::npos,
            "Unexpected tokenizer diagnostic: " + std::string(error.what())
        );
        return;
    }
    throw std::runtime_error("Expected a tokenizer exception");
}

void test_bpe(const fs::path & fixture) {
    write_file(fixture, BPE_JSON);
    const Tokenizer tokenizer(fixture);

    expect(
        tokenizer.encode("ab") == std::vector<std::uint32_t>{ 3 },
        "BPE encoded ab to the wrong ID"
    );
    expect(
        tokenizer.encode("abc") == std::vector<std::uint32_t>{ 5 },
        "BPE applied the wrong merge order"
    );

    constexpr auto                   BYTES = "abc\0\xc3\xa9"sv;
    const std::vector<std::uint32_t> ids{ 5, 8, 6, 7 };
    expect(tokenizer.encode(BYTES) == ids, "BPE encoded the NUL or UTF-8 bytes incorrectly");
    expect(tokenizer.decode(ids) == BYTES, "BPE did not reconstruct the NUL and UTF-8 bytes");

    auto stream      = tokenizer.start_decode_stream();
    auto independent = tokenizer.start_decode_stream();
    expect(stream.push(5) == "abc", "The prefix was not emitted immediately");
    expect(stream.push(8) == "\0"sv, "Streaming omitted the NUL byte");
    expect(stream.push(6).empty(), "Streaming emitted an incomplete UTF-8 character");
    expect(independent.push(1) == "b", "Decode streams shared buffered tokens");
    expect(stream.push(7) == "\xc3\xa9", "Streaming did not join the UTF-8 bytes");
    expect(stream.finish().empty(), "Finishing repeated bytes already emitted");

    auto partial = Tokenizer(fixture).start_decode_stream();
    expect(partial.push(0) == "a", "The stream did not retain its tokenizer");
    expect(partial.push(6).empty(), "Streaming emitted an incomplete final byte");
    const auto decoded = tokenizer.decode(std::array<std::uint32_t, 2>{ 0, 6 });
    expect(partial.finish() == decoded.substr(1), "Finishing changed the incomplete UTF-8 bytes");

    expect(tokenizer.encode({}).empty(), "An empty prompt returned token IDs");
    expect(tokenizer.decode({}).empty(), "An empty token list returned text");
    expect_runtime_error(
        [&tokenizer] {
            static_cast<void>(tokenizer.encode("\xff"sv));
        },
        "Could not encode text"
    );
}

void test_wordpiece(const fs::path & fixture) {
    write_file(fixture, WORDPIECE_JSON);
    const Tokenizer                  tokenizer(fixture);
    const std::vector<std::uint32_t> ids{ 1, 2, 3 };
    constexpr auto                   PROMPT = "lower caf\xc3\xa9"sv;

    expect(tokenizer.encode(PROMPT) == ids, "WordPiece encoded the prompt to the wrong IDs");
    expect(tokenizer.decode(ids) == PROMPT, "WordPiece did not reconstruct the prompt");
    expect(
        tokenizer.encode("missing") == std::vector<std::uint32_t>{ 0 },
        "WordPiece did not use the unknown token"
    );
    expect(
        tokenizer.decode(std::array<std::uint32_t, 1>{ 4 }) == "[SEP]",
        "The decoder skipped a special token"
    );

    auto stream = tokenizer.start_decode_stream();
    expect(stream.push(1) == "low", "The initial WordPiece was changed");
    expect(stream.push(2) == "er", "Streaming lost the preceding WordPiece context");
    expect(stream.push(3) == " caf\xc3\xa9", "Streaming omitted the word boundary");
    expect(stream.finish().empty(), "Finishing repeated the last WordPiece");
}

void test_invalid_files(const fs::path & directory) {
    expect_runtime_error(
        [&directory] {
            static_cast<void>(Tokenizer(directory / "missing.json"));
        },
        "Could not open tokenizer file"
    );

    const auto malformed = directory / "malformed.json";
    write_file(malformed, R"({"model":)");
    expect_runtime_error(
        [&malformed] {
            static_cast<void>(Tokenizer(malformed));
        },
        "Could not load tokenizer file"
    );
}

}  // namespace

int main() {
    try {
        const TemporaryDirectory directory;
        test_bpe(directory.path() / "bpe.json");
        test_wordpiece(directory.path() / "wordpiece.json");
        test_invalid_files(directory.path());
        return EXIT_SUCCESS;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
