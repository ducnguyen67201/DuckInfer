#include "gateway/chat_completions.hpp"

#include "checkpoint_fixture.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

using duckinfer::ChatCompletions;
using duckinfer::test::expect;
using duckinfer::test::Json;
using duckinfer::test::TemporaryDirectory;
using duckinfer::test::write_file;

constexpr std::string_view TINY_TOKENIZER = R"json({
    "pre_tokenizer": {"type": "WhitespaceSplit"},
    "model": {
        "type": "WordLevel",
        "vocab": {"[UNK]": 0, "user": 1, "assistant": 2, "Hello": 3, "Hi!": 4},
        "unk_token": "[UNK]"
    }
})json";

constexpr std::string_view TINY_TEMPLATE =
    "{% for message in messages %}{{ message.role }} {{ message.content }} {% endfor %}"
    "{% if add_generation_prompt %}assistant{% endif %}";

constexpr std::string_view TINY_REQUEST = R"json({
    "model": "test-model",
    "messages": [{"role":"user","content":"Hello"}, {"role":"assistant","content":"Hi!"}]
})json";

void test_chat_completions(const std::filesystem::path & fixture) {
    write_file(fixture / "tokenizer.json", TINY_TOKENIZER);
    write_file(fixture / "tokenizer_config.json",
               Json{
                   { "chat_template", TINY_TEMPLATE },
    }
                   .dump());

    unsigned int    calls = 0;
    ChatCompletions chat("test-model", fixture, [&calls](std::span<const std::uint32_t> ids) -> std::string {
        constexpr std::array<std::uint32_t, 5> EXPECTED{ 1, 3, 2, 4, 2 };
        expect(std::ranges::equal(ids, EXPECTED), "Unexpected token IDs at the generation boundary");
        ++calls;
        return "Fixed reply";
    });

    const auto response = chat.reply(TINY_REQUEST);
    expect(response.status == 200 && calls == 1, "The valid chat request did not reach generation");
    const auto payload = Json::parse(response.body);
    expect(payload.at("object") == "chat.completion", "Unexpected response object type");
    expect(payload.at("model") == "test-model", "The response carries the wrong model");
    const auto & message = payload.at("choices").at(0).at("message");
    expect(message.at("role") == "assistant" && message.at("content") == "Fixed reply", "Unexpected reply message");
    expect(Json::parse(chat.reply(TINY_REQUEST).body).at("id") != payload.at("id"), "Completion IDs were reused");

    constexpr std::array<std::string_view, 7> INVALID_REQUESTS{
        "{",
        R"({"model":"test-model","messages":[]})",
        R"({"model":"wrong-model","messages":[{"role":"user","content":"Hello"}]})",
        R"({"model":"test-model","messages":[{"role":"user","content":[]}]})",
        R"({"model":"test-model","messages":[{"role":"tool","content":"Hello"}]})",
        R"({"model":"test-model","messages":[{"role":"user","content":"Hello"}],"stream":true})",
        R"({"model":"test-model","messages":[{"role":"user","content":"Hello"}],"tools":[]})",
    };
    for (const auto request : INVALID_REQUESTS) {
        const auto invalid = chat.reply(request);
        expect(invalid.status == 400, "Invalid chat input did not return HTTP 400");
        expect(Json::parse(invalid.body).at("error").at("message").is_string(), "Missing JSON error message");
    }
    expect(calls == 2, "Invalid chat input reached generation");
}

void test_mistral_boundary_tokens(const std::filesystem::path & fixture) {
    constexpr std::string_view TOKENIZER = R"json({
        "added_tokens": [
            {"id":1,"content":"<s>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
            {"id":2,"content":"</s>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
            {"id":3,"content":"[INST]","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":false},
            {"id":4,"content":"[/INST]","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":false}
        ],
        "pre_tokenizer": {"type":"WhitespaceSplit"},
        "model": {
            "type":"WordLevel",
            "vocab":{"[UNK]":0,"<s>":1,"</s>":2,"[INST]":3,"[/INST]":4,"Hello":5,"Hi!":6,"Again":7},
            "unk_token":"[UNK]"
        }
    })json";
    constexpr std::string_view TEMPLATE =
        "{{ bos_token }}{% for message in messages %}"
        "{% if message.role == 'user' %}[INST] {{ message.content }} [/INST]"
        "{% elif message.role == 'assistant' %}{{ message.content + eos_token + ' ' }}"
        "{% endif %}{% endfor %}";
    const Json config = {
        { "chat_template", TEMPLATE                                              },
        { "bos_token",     "<s>"                                                 },
        { "eos_token",     { { "__type", "AddedToken" }, { "content", "</s>" } } },
    };
    std::filesystem::create_directory(fixture);
    write_file(fixture / "tokenizer.json", TOKENIZER);
    write_file(fixture / "tokenizer_config.json", config.dump());

    std::vector<std::uint32_t> received;
    ChatCompletions chat("mistral-test", fixture, [&received](std::span<const std::uint32_t> ids) -> std::string {
        received.assign(ids.begin(), ids.end());
        return "Fixed reply";
    });

    constexpr std::string_view             SINGLE_TURN = R"json({
        "model": "mistral-test",
        "messages": [{"role":"user","content":"Hello"}]
    })json";
    constexpr std::array<std::uint32_t, 4> SINGLE_TURN_IDS{ 1, 3, 5, 4 };
    expect(chat.reply(SINGLE_TURN).status == 200, "The single-turn Mistral request failed");
    expect(std::ranges::equal(received, SINGLE_TURN_IDS), "The single-turn Mistral prompt lost the BOS token");

    constexpr std::string_view             MULTI_TURN = R"json({
        "model": "mistral-test",
        "messages": [
            {"role":"user","content":"Hello"},
            {"role":"assistant","content":"Hi!"},
            {"role":"user","content":"Again"}
        ]
    })json";
    constexpr std::array<std::uint32_t, 9> MULTI_TURN_IDS{ 1, 3, 5, 4, 6, 2, 3, 7, 4 };
    expect(chat.reply(MULTI_TURN).status == 200, "The multi-turn Mistral request failed");
    expect(std::ranges::equal(received, MULTI_TURN_IDS),
           "The multi-turn Mistral prompt has incorrect BOS or EOS tokens");
}

void test_qwen_reference(const std::filesystem::path & fixture) {
    constexpr auto             REPO_ID = "Qwen/Qwen2.5-0.5B-Instruct";
    constexpr std::string_view REQUEST = R"json({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [
            {"role":"user","content":"Hello"},
            {"role":"assistant","content":"Hi!"},
            {"role":"user","content":"And caf\u00e9?"}
        ]
    })json";
    bool                       matched = false;
    ChatCompletions            chat(REPO_ID, fixture, [&matched](std::span<const std::uint32_t> ids) -> std::string {
        constexpr std::array<std::uint32_t, 45> EXPECTED{
            151644, 8948,  198,    2610, 525,    1207, 16948,  11,   3465,  553,  54364,  14817, 13,     1446,  525,
            264,    10950, 17847,  13,   151645, 198,  151644, 872,  198,   9707, 151645, 198,   151644, 77091, 198,
            13048,  0,     151645, 198,  151644, 872,  198,    3036, 51950, 30,   151645, 198,   151644, 77091, 198,
        };
        matched = std::ranges::equal(ids, EXPECTED);
        return "Fixed reply";
    });
    expect(chat.reply(REQUEST).status == 200 && matched, "Qwen chat input differs from the pinned Hugging Face IDs");
    std::cout << "Matched 45 Qwen chat token IDs against the pinned Hugging Face reference\n";
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        const TemporaryDirectory directory;
        test_chat_completions(directory.path());
        test_mistral_boundary_tokens(directory.path() / "mistral");
        if (argc == 2) {
            const std::span args(argv, static_cast<std::size_t>(argc));
            test_qwen_reference(args[1]);
        }
        return EXIT_SUCCESS;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
