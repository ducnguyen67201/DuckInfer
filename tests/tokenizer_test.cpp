#include "tokenizer/tokenizer.hpp"

#include "checkpoint_fixture.hpp"
#include "h3/tokenizer_fixture.hpp"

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
using duckinfer::test::Json;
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

void test_miniature_prompts(const fs::path & directory) {
    h3_fixture::write_tokenizer(directory);
    const Tokenizer tokenizer(directory / "tokenizer.json");
    expect(
        tokenizer.encode("rain sun unknown") == std::vector<std::uint32_t>{ 1, 2, 0 },
        "Unexpected miniature prompt IDs"
    );
}

// Keep just the words needed by the marker cases and the final pre-existing added ID.
Json pipeline_vocabulary() {
    return Json::parse(R"json({
        "pre_tokenizer": {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":true},
        "decoder": {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},
        "model": {
            "type":"WordLevel", "unk_token":"[UNK]",
            "vocab":{
                "[UNK]":0, ".":13, "0":15, "5":20, "A":32, "B":33, "\u010a":198,
                "user":872, "\u0120la":1187, "La":8747, "Hi":13048, "\u00e9\u013d\u00a8":100029,
                "<|im_start|>":151644, "<|im_end|>":151645, "</think>":151668
            }
        },
        "added_tokens":[
            {"id":151644,"content":"<|im_start|>","special":true,"normalized":false,
             "single_word":false,"lstrip":false,"rstrip":false},
            {"id":151645,"content":"<|im_end|>","special":true,"normalized":false,
             "single_word":false,"lstrip":false,"rstrip":false},
            {"id":151668,"content":"</think>","special":false,"normalized":false,
             "single_word":false,"lstrip":false,"rstrip":false}
        ]
    })json");
}

Json pipeline_config(const Json & vocab) {
    auto config = Json::parse(R"json({
        "tokenizer_class":"Qwen2Tokenizer",
        "additional_special_tokens":["<|im_start|>","<|im_end|>","<d>","</d>","<|cutoff|>",
            "<|lyrics_start|>","<|lyrics_end|>","<|caption_start|>","<|caption_end|>"]
    })json");
    for (const auto & entry : vocab.at("added_tokens")) {
        auto       token = entry;
        const auto id    = token.at("id").dump();
        token.erase("id");
        config["added_tokens_decoder"][id] = token;
    }
    return config;
}

Json pipeline_index() {
    return Json::parse(R"json({
        "_class_name":"MiniMaxH3ModularPipeline", "_blocks_class_name":"MiniMaxH3Blocks",
        "tokenizer":["transformers","Qwen2TokenizerFast",{"subfolder":"tokenizer"}]
    })json");
}

void test_pipeline_tokens(const fs::path & root) {
    const auto directory = root / "tokenizer";
    fs::create_directories(directory);
    auto       vocab  = pipeline_vocabulary();
    const auto config = pipeline_config(vocab);
    write_file(root / "model_index.json", pipeline_index().dump());
    write_file(directory / "tokenizer.json", vocab.dump());
    write_file(directory / "tokenizer_config.json", config.dump());

    const auto tokenizer = Tokenizer::from_pipeline(root);
    const auto check     = [&](std::string_view text, const std::vector<std::uint32_t> & ids) {
        expect(
            tokenizer.encode(text) == ids,
            "Unexpected pipeline token IDs for " + std::string(text)
        );
        expect(tokenizer.decode(ids) == text, "Pipeline decode changed text");
    };
    check("", {});
    check("<d>0.5</d>\xe9\x9b\xa8<|cutoff|>", { 151669, 15, 13, 20, 151670, 100029, 151671 });
    check("<|lyrics_start|>La la la<|lyrics_end|>", { 151672, 8747, 1187, 1187, 151673 });
    check("<|caption_start|>A\nB<|caption_end|>", { 151674, 32, 198, 33, 151675 });
    check("<|im_start|>user\nHi<|im_end|>", { 151644, 872, 198, 13048, 151645 });
    const Tokenizer plain(directory / "tokenizer.json");
    expect(
        plain.encode("<d>") != std::vector<std::uint32_t>{ 151669 },
        "File-only load added a marker"
    );

    auto marker       = vocab.at("added_tokens").at(0);
    marker["id"]      = 151669;
    marker["content"] = "<d>";
    vocab["added_tokens"].push_back(marker);
    vocab["model"]["vocab"]["<d>"] = 151669;
    write_file(directory / "tokenizer.json", vocab.dump());
    const auto partial = Tokenizer::from_pipeline(root);
    expect(
        partial.encode("<d></d>") == std::vector<std::uint32_t>{ 151669, 151670 },
        "Re-registering an existing marker shifted IDs"
    );
}

void test_pipeline_conflicts(const fs::path & root) {
    const auto directory = root / "tokenizer";
    fs::create_directories(directory);
    const auto index  = pipeline_index();
    const auto vocab  = pipeline_vocabulary();
    const auto config = pipeline_config(vocab);
    write_file(root / "model_index.json", index.dump());
    write_file(directory / "tokenizer_config.json", config.dump());
    const auto reject = [&](const fs::path & path, const Json & data, std::string_view diagnostic) {
        write_file(path, data.dump());
        expect_runtime_error(
            [&] {
                static_cast<void>(Tokenizer::from_pipeline(root));
            },
            diagnostic
        );
    };
    auto bad                     = vocab;
    bad["added_tokens"][0]["id"] = 151645;
    reject(directory / "tokenizer.json", bad, "Conflicting tokenizer entry");
    bad = vocab;
    bad["added_tokens"].push_back(vocab.at("added_tokens").at(0));
    reject(directory / "tokenizer.json", bad, "Duplicate added token ID");
    bad                            = vocab;
    bad["model"]["vocab"]["other"] = 151669;
    reject(directory / "tokenizer.json", bad, "Conflicting tokenizer entry");
    bad                          = vocab;
    bad["model"]["vocab"]["<d>"] = 12;
    reject(directory / "tokenizer.json", bad, "Conflicting tokenizer entry");
    write_file(directory / "tokenizer.json", vocab.dump());

    bad                                              = config;
    bad["added_tokens_decoder"]["151644"]["content"] = "wrong";
    reject(directory / "tokenizer_config.json", bad, "Conflicting tokenizer entry");
    bad                                 = config;
    bad["additional_special_tokens"][2] = "</d>";
    reject(directory / "tokenizer_config.json", bad, "out-of-order");
    bad                                 = config;
    bad["additional_special_tokens"][0] = "<d>";
    reject(directory / "tokenizer_config.json", bad, "Duplicate additional special token");
    bad                    = config;
    bad["tokenizer_class"] = "Other";
    reject(directory / "tokenizer_config.json", bad, "expected tokenizer_class");
    write_file(directory / "tokenizer_config.json", config.dump());

    bad                              = index;
    bad["tokenizer"][2]["subfolder"] = "../other";
    reject(root / "model_index.json", bad, "invalid tokenizer options");
    bad                = index;
    bad["_class_name"] = "Other";
    reject(root / "model_index.json", bad, "unsupported pipeline");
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
        test_miniature_prompts(directory.path() / "miniature");
        test_pipeline_tokens(directory.path() / "pipeline");
        test_pipeline_conflicts(directory.path() / "conflicts");
        test_invalid_files(directory.path());
        return EXIT_SUCCESS;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
