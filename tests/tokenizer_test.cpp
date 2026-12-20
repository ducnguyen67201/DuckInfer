#include "tokenizer/tokenizer.hpp"

#include "checkpoint_fixture.hpp"
#include "model/model_config.hpp"
#include "tokenizer/h3_prompt.hpp"
#include "tokenizer/tokenizer_registry.hpp"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace fs = std::filesystem;
using duckinfer::model::load_prompt_encoder;
using duckinfer::model::local_tokenization_config;
using duckinfer::model::Tokenizer;
using Json = nlohmann::json;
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

Json h3_index() {
    return Json::parse(R"({
        "_class_name":"MiniMaxH3ModularPipeline",
        "_blocks_class_name":"MiniMaxH3Blocks",
        "tokenizer":["transformers","Qwen2TokenizerFast",{"subfolder":"tokenizer"}]
    })");
}

Json h3_settings() {
    return Json::parse(R"({
        "tokenizer_class":"Qwen2Tokenizer",
        "additional_special_tokens":["<d>","</d>","<|cutoff|>","<|lyrics_start|>","<|lyrics_end|>","<|caption_start|>","<|caption_end|>"],
        "chat_template":"unused"
    })");
}

void write_h3_tokenizer(const fs::path & root) {
    fs::create_directories(root / "tokenizer");
    write_file(root / "model_index.json", h3_index().dump());
    write_file(root / "tokenizer/tokenizer_config.json", h3_settings().dump());
    write_file(root / "tokenizer/tokenizer.json", BPE_JSON);
}

void test_h3_prompt(const fs::path & root) {
    write_h3_tokenizer(root);
    const auto prompt =
        "<d>abc</d><|cutoff|><|lyrics_start|><|lyrics_end|><|caption_start|><|caption_end|>"sv;
    const std::vector<std::uint32_t> expected{ 9, 5, 10, 11, 12, 13, 14, 15 };
    const auto plain    = load_prompt_encoder(local_tokenization_config(root / "tokenizer"));
    const auto original = plain.encode(prompt);
    expect(original != expected, "Plain tokenizer applied H3 markers");

    // Only the vocabulary remains by the time the profile is loaded.
    const auto config = local_tokenization_config(root);
    fs::remove(root / "model_index.json");
    fs::remove(root / "tokenizer/tokenizer_config.json");
    const auto encoder = load_prompt_encoder(config);
    expect(encoder.encode(prompt) == expected, "H3 special token order changed");
    expect(encoder.decode(expected) == prompt, "H3 markers did not round trip");
    expect(encoder.encode("").empty(), "Empty H3 input produced tokens");
    expect_runtime_error(
        [&] {
            encoder.encode("<|image_pad|>");
        },
        "text-only"
    );

    const auto after = load_prompt_encoder(local_tokenization_config(root / "tokenizer"));
    expect(
        plain.encode(prompt) == original && after.encode(prompt) == original,
        "H3 markers leaked into plain tokenizers"
    );
}

// A second pipeline shares the H3 vocabulary but prepares a caption instead of raw text.
std::vector<std::uint32_t> encode_caption(const Tokenizer & tokenizer, std::string_view prompt) {
    return tokenizer.encode("<|caption_start|>" + std::string(prompt));
}

void test_registered_prompt_policy(const fs::path & root) {
    using namespace duckinfer::model;
    write_h3_tokenizer(root);
    const auto &       h3 = resolve_pipeline("MiniMaxH3ModularPipeline");
    const TextProfile  caption{ "test-caption" };
    const PipelineSpec pipelines[] = {
        { "TestCaptionPipeline", h3.blocks_class_name, h3.components, caption },
        { "InspectOnly", h3.blocks_class_name, h3.components },
    };
    const TokenizerHandler handlers[] = {
        { caption, load_h3_prompt_tokenizer, encode_caption },
    };
    auto index           = h3_index();
    index["_class_name"] = "TestCaptionPipeline";
    write_file(root / "model_index.json", index.dump());

    const auto config  = local_tokenization_config(root, pipelines);
    const auto encoder = load_prompt_encoder(config, handlers);
    const auto ids     = encoder.encode("abc");
    expect(ids == std::vector<std::uint32_t>{ 14, 5 }, "Caption policy did not prepend its marker");
    expect(encoder.decode(ids) == "<|caption_start|>abc", "Caption vocabulary differs from H3");

    // Neither the test pipeline nor its handler is present in the built-in registries.
    expect_runtime_error(
        [&] {
            local_tokenization_config(root);
        },
        "unsupported pipeline"
    );
    expect_runtime_error(
        [&] {
            load_prompt_encoder(config);
        },
        "Unsupported text profile"
    );
    index["_class_name"] = "InspectOnly";
    write_file(root / "model_index.json", index.dump());
    expect_runtime_error(
        [&] {
            local_tokenization_config(root, pipelines);
        },
        "Tokenization is unsupported"
    );
}

void test_pipeline_errors(const fs::path & root) {
    write_h3_tokenizer(root);
    // A usable root tokenizer must never mask a rejected pipeline.
    write_file(root / "tokenizer.json", BPE_JSON);
    const auto index    = root / "model_index.json";
    const auto settings = root / "tokenizer/tokenizer_config.json";
    const auto vocab    = root / "tokenizer/tokenizer.json";
    const auto load     = [&] {
        load_prompt_encoder(local_tokenization_config(root));
    };

    write_file(index, "{");
    expect_runtime_error(load, "Invalid JSON");
    auto invalid           = h3_index();
    invalid["_class_name"] = "Unknown";
    write_file(index, invalid.dump());
    expect_runtime_error(load, "unsupported pipeline");
    invalid                              = h3_index();
    invalid["tokenizer"][2]["subfolder"] = "../tokenizer";
    write_file(index, invalid.dump());
    expect_runtime_error(load, "subfolder");
    fs::resize_file(index, (1U << 20U) + 1);
    expect_runtime_error(load, "size limit");
    write_file(index, h3_index().dump());

    for (const auto & markers : { Json::array(), Json("wrong"), Json::array({ false }) }) {
        auto config                         = h3_settings();
        config["additional_special_tokens"] = markers;
        write_file(settings, config.dump());
        expect_runtime_error(load, "additional_special_tokens");
    }
    auto   config  = h3_settings();
    auto & markers = config["additional_special_tokens"];
    std::swap(markers[0], markers[1]);
    write_file(settings, config.dump());
    expect_runtime_error(load, "ordered H3");
    config = h3_settings();
    config["additional_special_tokens"].insert(config["additional_special_tokens"].begin(), "<d>");
    write_file(settings, config.dump());
    expect_runtime_error(load, "duplicate");
    config                    = h3_settings();
    config["tokenizer_class"] = "Wrong";
    write_file(settings, config.dump());
    expect_runtime_error(load, "tokenizer_class");
    write_file(settings, h3_settings().dump());
    const auto resolved = local_tokenization_config(root);
    fs::resize_file(vocab, (32U << 20U) + 1);
    expect_runtime_error(
        [&] {
            load_prompt_encoder(resolved);
        },
        "size limit"
    );
    write_file(vocab, BPE_JSON);
#ifndef _WIN32
    for (const auto & file : { index, settings, vocab }) {
        const auto original = root / "original.json";
        fs::rename(file, original);
        fs::create_symlink(original, file);
        expect_runtime_error(load, "without symlinks");
        fs::remove(file);
        fs::rename(original, file);
    }
    fs::rename(root / "tokenizer", root / "outside");
    fs::create_directory_symlink(root / "outside", root / "tokenizer");
    expect_runtime_error(load, "without symlinks");
    fs::remove(index);
    fs::create_symlink(root / "missing", index);
    expect_runtime_error(load, "without symlinks");
#endif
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
        test_h3_prompt(directory.path() / "h3");
        test_registered_prompt_policy(directory.path() / "caption");
        test_pipeline_errors(directory.path() / "errors");
        test_invalid_files(directory.path());
        return EXIT_SUCCESS;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
