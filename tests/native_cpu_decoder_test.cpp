#include "backend/execution_backend.hpp"
#include "checkpoint_fixture.hpp"
#include "engine/execution/model_runner.hpp"
#include "engine/execution/step.hpp"
#include "engine/kv_cache/kv_block_manager.hpp"
#include "engine/kv_cache/prefix_cache.hpp"
#include "model/checkpoint.hpp"
#include "model/cpu/cpu_ops.hpp"
#include "model/cpu/dense_decoder.hpp"
#include "model/cpu/weight_matrix.hpp"
#include "model/decoder_model.hpp"
#include "model/device.hpp"
#include "model/family_config.hpp"
#include "model/llama/llama_checkpoint.hpp"
#include "model/llama/llama_config.hpp"
#include "model/llama/llama_model.hpp"
#include "model/qwen2/qwen2_checkpoint.hpp"
#include "model/qwen2/qwen2_config.hpp"
#include "model/qwen2/qwen2_model.hpp"
#include "model/safetensors.hpp"
#include "sampling/sampling_config.hpp"
#include "sampling/token_sampler.hpp"

#ifdef DUCKINFER_HAS_CUDA
#    include "model/cuda/cuda_dense_decoder_model.hpp"

#    include <charconv>
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace {

using duckinfer::test::expect;
using duckinfer::test::Json;

enum class Family : std::uint8_t {
    Qwen2,
    Llama
};

template <std::unsigned_integral Integer> void append_le(std::string & destination, Integer value) {
    for (std::size_t byte = 0; byte < sizeof(Integer); ++byte) {
        destination.push_back(static_cast<char>(value & 0xffU));
        value >>= 8U;
    }
}

Json decoder_config(Family family) {
    auto config            = duckinfer::test::qwen2_config();
    config["hidden_size"]  = 2;
    config["torch_dtype"]  = "float32";
    config["eos_token_id"] = 1;
    if (family == Family::Llama) {
        config["model_type"]          = "llama";
        config["tie_word_embeddings"] = false;
    }
    return config;
}

struct CheckpointOptions {
    std::string_view omitted_tensor;
    bool             position_dependent_attention = false;
    bool             nonfinite_decode_embedding   = false;
    bool             grouped_query_attention      = false;
    std::size_t      context_length               = 8;
    std::size_t      layer_count                  = 1;
};

void write_checkpoint(
    const std::filesystem::path & directory,
    Family                        family,
    CheckpointOptions             options = {}
) {
    auto config                       = decoder_config(family);
    config["max_position_embeddings"] = options.context_length;
    config["num_hidden_layers"]       = options.layer_count;
    if (options.grouped_query_attention) {
        config["hidden_size"]         = 4;
        config["num_attention_heads"] = 2;
    }
    duckinfer::test::write_file(directory / "config.json", config.dump());

    auto        header = Json::object();
    std::string payload;
    const auto  add_tensor = [&](std::string_view                   name,
                                std::initializer_list<std::size_t> shape,
                                std::initializer_list<float>       data) {
        if (name == options.omitted_tensor) {
            return;
        }
        const auto offset = payload.size();
        for (const auto value : data) {
            append_le(payload, std::bit_cast<std::uint32_t>(value));
        }
        header[name] = {
            { "shape", shape },
            { "dtype", "F32" },
            { "data_offsets", { offset, payload.size() } },
        };
    };
    if (options.grouped_query_attention) {
        add_tensor(
            "model.embed_tokens.weight",
            { 3, 4 },
            { 1, 0, 1, 0.25F, 0, 1, 0, 1, -1, 0.2F, 0, 0.8F }
        );
        add_tensor("model.norm.weight", { 4 }, { 1, 1, 1, 1 });
        if (family == Family::Llama) {
            add_tensor("lm_head.weight", { 3, 4 }, { 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0 });
        }
    } else {
        const float token_2_embedding =
            options.nonfinite_decode_embedding ? std::numeric_limits<float>::quiet_NaN() : -1.0F;
        add_tensor("model.embed_tokens.weight", { 3, 2 }, { 1, 0, 0, 1, token_2_embedding, 0 });
        add_tensor("model.norm.weight", { 2 }, { 1, 1 });
        if (family == Family::Llama) {
            if (options.nonfinite_decode_embedding) {
                // Prompt 1 picks the nonfinite embedding, while prompt 0 keeps picking 0.
                add_tensor("lm_head.weight", { 3, 2 }, { 1, 0, 0, 0, 0, 1 });
            } else {
                add_tensor("lm_head.weight", { 3, 2 }, { 1, 0, 0, 1, 2, 0 });
            }
        }
    }
    const float qk_scale = options.position_dependent_attention ? 1.0F : 0.0F;
    for (std::size_t layer = 0; layer < options.layer_count; ++layer) {
        const auto prefix = "model.layers." + std::to_string(layer) + ".";
        if (options.grouped_query_attention) {
            add_tensor(prefix + "input_layernorm.weight", { 4 }, { 1, 1, 1, 1 });
            add_tensor(prefix + "post_attention_layernorm.weight", { 4 }, { 1, 1, 1, 1 });
            if (family == Family::Qwen2) {
                add_tensor(prefix + "self_attn.q_proj.bias", { 4 }, { 0, 0, 0, 0 });
                add_tensor(prefix + "self_attn.k_proj.bias", { 2 }, { 0, 0 });
                add_tensor(prefix + "self_attn.v_proj.bias", { 2 }, { 0, 0 });
            }
            const std::initializer_list<float> identity{ 1, 0, 0, 0, 0, 1, 0, 0,
                                                         0, 0, 1, 0, 0, 0, 0, 1 };
            add_tensor(prefix + "self_attn.q_proj.weight", { 4, 4 }, identity);
            add_tensor(
                prefix + "self_attn.k_proj.weight",
                { 2, 4 },
                { 1, 0, 0.25F, 0, 0, 1, 0, 0.25F }
            );
            add_tensor(
                prefix + "self_attn.v_proj.weight",
                { 2, 4 },
                { 1, 0, 0.3F, 0, 0, 1, 0, 0.3F }
            );
            add_tensor(prefix + "self_attn.o_proj.weight", { 4, 4 }, identity);
            add_tensor(prefix + "mlp.gate_proj.weight", { 1, 4 }, { 0, 0, 0, 0 });
            add_tensor(prefix + "mlp.up_proj.weight", { 1, 4 }, { 0, 0, 0, 0 });
            add_tensor(prefix + "mlp.down_proj.weight", { 4, 1 }, { 0, 0, 0, 0 });
            continue;
        }
        add_tensor(prefix + "input_layernorm.weight", { 2 }, { 1, 1 });
        add_tensor(prefix + "post_attention_layernorm.weight", { 2 }, { 1, 1 });
        if (family == Family::Qwen2) {
            for (const auto * name : { "q_proj", "k_proj", "v_proj" }) {
                add_tensor(prefix + "self_attn." + name + ".bias", { 2 }, { 0, 0 });
            }
        }
        add_tensor(prefix + "self_attn.q_proj.weight", { 2, 2 }, { qk_scale, 0, 0, qk_scale });
        add_tensor(prefix + "self_attn.k_proj.weight", { 2, 2 }, { qk_scale, 0, 0, qk_scale });
        add_tensor(prefix + "self_attn.v_proj.weight", { 2, 2 }, { 1, 0, 0, 1 });
        add_tensor(prefix + "self_attn.o_proj.weight", { 2, 2 }, { 1, 0, 0, 1 });
        add_tensor(prefix + "mlp.gate_proj.weight", { 1, 2 }, { 0, 0 });
        add_tensor(prefix + "mlp.up_proj.weight", { 1, 2 }, { 0, 0 });
        add_tensor(prefix + "mlp.down_proj.weight", { 2, 1 }, { 0, 0 });
    }

    const auto  metadata = header.dump();
    std::string file;
    append_le(file, static_cast<std::uint64_t>(metadata.size()));
    file += metadata;
    file += payload;
    duckinfer::test::write_file(directory / "model.safetensors", file);
}

void expect_logits(std::span<const float> actual, std::span<const float> expected) {
    expect(actual.size() == expected.size(), "Unexpected vocabulary size");
    for (std::size_t index = 0; index < actual.size(); ++index) {
        expect(std::abs(actual[index] - expected[index]) < 1e-5F, "Unexpected logit");
    }
}

void expect_logits_and_greedy(std::span<const float> actual, std::span<const float> expected) {
    expect_logits(actual, expected);
    duckinfer::TokenSampler greedy({ .temperature = 0.0 });
    const auto              expected_token = greedy.select(expected, expected.size());
    expect(greedy.select(actual, expected.size()) == expected_token, "Unexpected greedy token");
}

// Exercise the decoder with the same manager and page store used by the engine.
template <class Decoder> struct TestRequests {
    const Decoder &           model;
    duckinfer::KVBlockManager blocks;

    explicit TestRequests(
        const Decoder &            decoder,
        std::optional<std::size_t> pages = std::nullopt
    ) :
        model(decoder),
        blocks(decoder.make_page_store(pages)) {}

    auto start_request() const { return model.bind_request(blocks.direct()); }

    auto start_request_with_capacity(std::size_t tokens) const {
        return model.bind_request(blocks.require(tokens));
    }
};

std::unique_ptr<duckinfer::model::DecoderModel> load_decoder(
    const std::filesystem::path &  directory,
    Family                         family,
    duckinfer::model::WeightFormat format = duckinfer::model::WeightFormat::Fp32
) {
    namespace model = duckinfer::model;
    const model::Checkpoint checkpoint(directory);
    if (family == Family::Qwen2) {
        return std::make_unique<model::qwen2::Qwen2Model>(
            std::get<model::qwen2::Qwen2Config>(checkpoint.family_config()),
            checkpoint.tensors(),
            format
        );
    }
    return std::make_unique<model::llama::LlamaModel>(
        std::get<model::llama::LlamaConfig>(checkpoint.family_config()),
        checkpoint.tensors()
    );
}

void test_prefill_and_decode(Family family) {
    const duckinfer::test::TemporaryDirectory directory;
    write_checkpoint(directory.path(), family);
    const auto         model = load_decoder(directory.path(), family);
    const TestRequests requests(*model);
    const auto         limits = model->limits();
    expect(
        limits.vocabulary_size == 3 && limits.context_length == 8 &&
            limits.eos_token_ids.size() == 1 && limits.eos_token_ids.front() == 1,
        "The model did not preserve the checkpoint decoding limits"
    );

    constexpr std::array<std::uint32_t, 2> PROMPT{ 0, 1 };
    const auto                             first_token = std::span(PROMPT).first(1);
    const auto                             next_token  = std::span(PROMPT).last(1);

    // Zero queries and keys give equal attention to both visible values.
    constexpr float EPSILON        = 1e-6F;
    const float     half_value     = 0.5F / std::sqrt(0.5F + EPSILON);
    const float     second_feature = 1.0F + half_value;
    const float     mean_square =
        ((half_value * half_value) + (second_feature * second_feature)) / 2.0F;
    const float      scale      = 1.0F / std::sqrt(mean_square + EPSILON);
    const float      head_scale = family == Family::Qwen2 ? -1.0F : 2.0F;
    const std::array expected{ half_value * scale,
                               second_feature * scale,
                               head_scale * half_value * scale };

    expect_logits(requests.start_request()->forward(PROMPT), expected);

    const auto request = requests.start_request();
    static_cast<void>(request->forward(first_token));
    expect(
        std::abs(requests.start_request()->forward(next_token).at(0)) < 1e-5F,
        "The new request used another request's cache"
    );
    expect_logits(request->forward(next_token), expected);
}

void test_long_context_attention(Family family) {
    constexpr std::array<std::size_t, 3>      PREFIX_LENGTHS{ 69, 134, 197 };
    constexpr std::size_t                     TOKEN_RUN             = 64;
    constexpr std::size_t                     TOKEN_CHANGE_INTERVAL = 5;
    constexpr std::uint32_t                   VOCABULARY_SIZE       = 3;
    // A second layer makes causal masking errors on earlier queries visible in the final token's logits.
    const duckinfer::test::TemporaryDirectory directory;
    write_checkpoint(
        directory.path(),
        family,
        { .position_dependent_attention = true,
          .context_length               = PREFIX_LENGTHS.back(),
          .layer_count                  = 2 }
    );
    const auto         model = load_decoder(directory.path(), family);
    const TestRequests requests(*model);
    const auto         chunked    = requests.start_request();
    const auto         sequential = requests.start_request();

    std::array<std::uint32_t, PREFIX_LENGTHS.back()> prompt{};
    for (std::size_t position = 0; position < prompt.size(); ++position) {
        const auto run_token = static_cast<std::uint32_t>((position / TOKEN_RUN) % VOCABULARY_SIZE);
        prompt[position] =
            position % TOKEN_CHANGE_INTERVAL == 0 ? (run_token + 1) % VOCABULARY_SIZE : run_token;
    }

    // Reference final normalized features from FP64 scalar causal softmax over each prefix.
    constexpr std::array REFERENCE{
        std::array{ 1.08889596F, 0.90238856F },
        std::array{ 0.03423971F, 1.41379839F },
        std::array{ 1.03638169F, 0.96224315F },
    };
    const auto  head_scale = family == Family::Qwen2 ? -1.0F : 2.0F;
    std::size_t start      = 0;
    for (std::size_t index = 0; index < PREFIX_LENGTHS.size(); ++index) {
        const auto end     = PREFIX_LENGTHS[index];
        const auto segment = std::span(prompt).subspan(start, end - start);
        for (const auto & token : segment.first(segment.size() - 1)) {
            static_cast<void>(sequential->forward(std::span{ &token, 1 }));
        }

        const auto [x, y] = REFERENCE[index];
        const std::array expected{ x, y, head_scale * x };
        expect_logits_and_greedy(chunked->forward(segment), expected);
        expect_logits_and_greedy(sequential->forward(segment.last(1)), expected);
        expect_logits_and_greedy(
            requests.start_request()->forward(std::span(prompt).first(end)),
            expected
        );
        start = end;
    }
}

template <class Exception>
void expect_rejected_batch(
    const duckinfer::model::DecoderModel &            model,
    std::span<const duckinfer::model::DecodeBatchRow> rows,
    const char *                                      message
) {
    try {
        static_cast<void>(model.forward_decode_batch(rows));
    } catch (const Exception &) {
        return;
    }
    throw std::runtime_error(message);
}

void test_fp32_projection() {
    using duckinfer::model::cpu::project;
    // Two output features with three weights each. The second input selects column zero.
    constexpr std::array WEIGHTS{ 1.F, 2.F, -1.F, -2.F, 0.F, 4.F };
    constexpr std::array INPUT{ 2.F, -1.F, 3.F, 1.F, 0.F, 0.F };
    constexpr std::array BIAS{ 0.5F, -1.F };
    const auto           first = std::span(INPUT).first<3>();

    expect_logits(project(first, 3, { WEIGHTS, {} }), std::array{ -3.F, 8.F });
    expect_logits(project(first, 3, { WEIGHTS, BIAS }), std::array{ -2.5F, 7.F });
    expect_logits(project(INPUT, 3, { WEIGHTS, BIAS }), std::array{ -2.5F, 7.F, 1.5F, -3.F });
}

void test_weight_matrix(duckinfer::model::WeightFormat format) {
    using namespace duckinfer::model;
    // A partial second group, an odd row stride and a zero row.
    constexpr std::size_t        WIDTH = 35;
    std::array<float, 3 * WIDTH> weights{};
    std::array<float, 2 * WIDTH> input{};
    for (std::size_t i = 0; i < 2 * WIDTH; ++i) {
        weights[i] = (static_cast<int>(i % 15) - 7) * 0.125F;
        input[i]   = (static_cast<int>(i % 9) - 4) * 0.25F;
    }
    weights[34] = 4;
    const TensorView        tensor{ "test",
                                    { 3, WIDTH },
                             TensorDType::FP32,
                             std::as_bytes(std::span(weights)) };
    const cpu::WeightMatrix matrix(tensor, format);
    const bool              four = format == WeightFormat::Int4;
    expect(matrix.storage_bytes() == 3 * (four ? 26 : 39), "Wrong packed bytes with scales");
    const std::array bias{ 1.F, 2.F, 3.F };
    const auto       actual = matrix.multiply(input, bias);
    for (std::size_t row = 0; row < 3; ++row) {
        std::array<float, WIDTH> decoded{};
        matrix.read_row(row, decoded);
        for (std::size_t col = 0; col < WIDTH; ++col) {
            const auto start = four ? col / 32 * 32 : 0;
            float      peak  = 0;
            for (auto j = start; j < std::min(WIDTH, start + (four ? 32 : WIDTH)); ++j) {
                peak = std::max(peak, std::abs(weights[row * WIDTH + j]));
            }
            const auto  scale = peak / (four ? 7 : 127);
            const float expected =
                peak ? std::round(weights[row * WIDTH + col] / scale) * scale : 0;
            expect(std::abs(decoded[col] - expected) < 1e-6F, "Incorrect signed packed weight");
        }
        for (std::size_t t = 0; t < 2; ++t) {
            const float expected =
                cpu::dot_product(decoded, std::span(input).subspan(t * WIDTH, WIDTH)) + bias[row];
            expect(std::abs(actual[t * 3 + row] - expected) < 1e-5F, "Packed projection mismatch");
        }
    }
}

void test_decode_batch(
    Family                         family,
    duckinfer::model::WeightFormat format = duckinfer::model::WeightFormat::Fp32
) {
    using duckinfer::model::DecodeBatchRow;

    const duckinfer::test::TemporaryDirectory directory;
    write_checkpoint(directory.path(), family, { .position_dependent_attention = true });
    const auto         model = load_decoder(directory.path(), family, format);
    const TestRequests requests(*model);
    expect(model->supports_decode_batch(), "The CPU decoder did not advertise batched decode");

    constexpr std::array<std::uint32_t, 5> PROMPT_A{ 0, 1, 2, 0, 1 };
    constexpr std::array<std::uint32_t, 2> PROMPT_B{ 2, 0 };
    const auto                             request_a    = requests.start_request();
    const auto                             request_b    = requests.start_request();
    const auto                             standalone_a = requests.start_request();
    const auto                             standalone_b = requests.start_request();
    static_cast<void>(request_a->forward(PROMPT_A));
    static_cast<void>(request_b->forward(PROMPT_B));
    static_cast<void>(standalone_a->forward(PROMPT_A));
    static_cast<void>(standalone_b->forward(PROMPT_B));

    const auto       vocabulary_size = model->limits().vocabulary_size;
    const std::array rows{ DecodeBatchRow{ *request_a, 2 }, DecodeBatchRow{ *request_b, 0 } };
    const std::array duplicate_rows{ rows[0], rows[0] };
    expect_rejected_batch<std::invalid_argument>(
        *model,
        duplicate_rows,
        "Decode batch accepted a duplicate request"
    );
    const std::array invalid_rows{ rows[0],
                                   DecodeBatchRow{ *request_b,
                                                   static_cast<std::uint32_t>(vocabulary_size) } };
    expect_rejected_batch<std::out_of_range>(
        *model,
        invalid_rows,
        "Decode batch accepted an invalid token ID"
    );

    const auto logits = model->forward_decode_batch(rows);
    if (!logits) {
        throw std::runtime_error("The CPU decoder did not return batched logits");
    }
    expect(
        logits->size() == rows.size() * vocabulary_size,
        "Decode batch returned the wrong logits shape"
    );
    const auto actual_a   = std::span(*logits).first(vocabulary_size);
    const auto actual_b   = std::span(*logits).last(vocabulary_size);
    const auto expected_a = standalone_a->forward(std::span{ &rows[0].previous_token, 1 });
    const auto expected_b = standalone_b->forward(std::span{ &rows[1].previous_token, 1 });
    expect_logits(actual_a, expected_a);
    expect_logits(actual_b, expected_b);

    duckinfer::TokenSampler greedy({ .temperature = 0.0 });
    const auto              token_a = greedy.select(expected_a, vocabulary_size);
    const auto              token_b = greedy.select(expected_b, vocabulary_size);
    expect(token_a != token_b, "The test needs requests with different greedy tokens");
    expect(
        greedy.select(actual_a, vocabulary_size) == token_a &&
            greedy.select(actual_b, vocabulary_size) == token_b,
        "Decode batch changed a request's greedy token"
    );

    const auto next_a = std::span{ &token_a, 1 };
    const auto next_b = std::span{ &token_b, 1 };
    expect_logits(request_a->forward(next_a), standalone_a->forward(next_a));
    expect_logits(request_b->forward(next_b), standalone_b->forward(next_b));
}

constexpr std::size_t CPU_KV_PAGE_TOKENS =
    duckinfer::model::cpu::DenseDecoder::WORKING_KV_PAGE_TOKENS;

duckinfer::model::cpu::DenseDecoder make_paging_decoder(Family family) {
    namespace model = duckinfer::model;
    using model::llama::bind_model_tensors;
    using model::qwen2::bind_model_tensors;

    const duckinfer::test::TemporaryDirectory directory;
    write_checkpoint(
        directory.path(),
        family,
        { .position_dependent_attention = true,
          .context_length               = 4 * CPU_KV_PAGE_TOKENS,
          .layer_count                  = 2 }
    );
    const model::Checkpoint checkpoint(directory.path());
    const auto              tensors = checkpoint.tensors();
    return std::visit(
        [&](const auto & config) {
            return model::cpu::DenseDecoder{
                require_dense_config(config, "CPU"),
                bind_model_tensors(config, tensors),
            };
        },
        checkpoint.family_config()
    );
}

std::vector<std::uint32_t> paging_prompt(std::size_t length, std::size_t offset) {
    constexpr std::array<std::uint32_t, 7> PATTERN{ 0, 2, 1, 1, 2, 0, 2 };
    std::vector<std::uint32_t>             prompt(length);
    for (std::size_t position = 0; position < prompt.size(); ++position) {
        prompt[position] = PATTERN[(offset + position) % PATTERN.size()];
    }
    return prompt;
}

void test_paged_decode_and_retirement(Family family) {
    using duckinfer::model::DecodeBatchRow;
    const auto         decoder_model = make_paging_decoder(family);
    const TestRequests decoder(decoder_model, 4);
    const auto         standalone_model = make_paging_decoder(family);
    const TestRequests standalone(standalone_model, 2);
    auto               a        = decoder.start_request();
    auto               b        = decoder.start_request();
    auto               prompt_a = paging_prompt(CPU_KV_PAGE_TOKENS, 0);
    auto               prompt_b = paging_prompt((2 * CPU_KV_PAGE_TOKENS) - 1, 3);
    expect_logits_and_greedy(a->forward(prompt_a), standalone.start_request()->forward(prompt_a));
    expect_logits_and_greedy(b->forward(prompt_b), standalone.start_request()->forward(prompt_b));

    const auto compare_batch =
        [&](const std::array<DecodeBatchRow, 2> & rows, auto & first_prompt, auto & second_prompt) {
            const auto logits = decoder.model.forward_decode_batch(rows);
            const auto vocab  = decoder.model.limits().vocabulary_size;
            expect(
                logits.size() == rows.size() * vocab,
                "Paged decode batch returned the wrong logits shape"
            );
            first_prompt.push_back(rows[0].previous_token);
            second_prompt.push_back(rows[1].previous_token);
            expect_logits_and_greedy(
                std::span(logits).first(vocab),
                standalone.start_request()->forward(first_prompt)
            );
            expect_logits_and_greedy(
                std::span(logits).last(vocab),
                standalone.start_request()->forward(second_prompt)
            );
        };

    // B owns the middle two pages when A crosses its first page boundary.
    compare_batch({ DecodeBatchRow{ *a, 2 }, DecodeBatchRow{ *b, 1 } }, prompt_a, prompt_b);

    // The four-page pool is full. C can prefill two pages only after B retires.
    b.reset();
    auto c        = decoder.start_request();
    auto prompt_c = paging_prompt(CPU_KV_PAGE_TOKENS + 3, 5);
    expect_logits_and_greedy(c->forward(prompt_c), standalone.start_request()->forward(prompt_c));
    // Reverse the rows on the next turn and verify that A kept its original history.
    compare_batch({ DecodeBatchRow{ *c, 0 }, DecodeBatchRow{ *a, 1 } }, prompt_c, prompt_a);
}

void test_cpu_page_admission_and_cancellation(Family family) {
    constexpr auto     CAPACITY      = CPU_KV_PAGE_TOKENS + 4;
    const auto         decoder_model = make_paging_decoder(family);
    const TestRequests decoder(decoder_model, 3);
    const auto         standalone_model = make_paging_decoder(family);
    const TestRequests standalone(standalone_model, 2);
    bool               oversized = false;
    try {
        static_cast<void>(decoder.start_request_with_capacity((3 * CPU_KV_PAGE_TOKENS) + 1));
    } catch (const std::invalid_argument &) {
        oversized = true;
    }
    expect(oversized, "CPU let a four-page request wait for a three-page pool");

    auto       first  = decoder.start_request_with_capacity(CAPACITY);
    const auto prompt = paging_prompt(CPU_KV_PAGE_TOKENS + 1, 0);
    static_cast<void>(first->forward(std::span(prompt).first(CPU_KV_PAGE_TOKENS - 1)));
    expect(
        std::holds_alternative<duckinfer::KVBlockManager::Wait>(decoder.blocks.reserve(CAPACITY)) &&
            decoder.blocks.usage().credited_pages == 2,
        "Prefill should leave one unreserved page while the first request waits to cross the "
        "boundary"
    );
    expect_logits_and_greedy(
        first->forward(std::span(prompt).last(2)),
        standalone.start_request()->forward(prompt)
    );
    first.reset();
    expect(
        decoder.blocks.usage().credited_pages == 0,
        "Cancellation left the waiting two-page request blocked"
    );
    const auto next        = decoder.start_request_with_capacity(CAPACITY);
    const auto next_prompt = paging_prompt(CPU_KV_PAGE_TOKENS + 2, 3);
    expect_logits_and_greedy(
        next->forward(next_prompt),
        standalone.start_request()->forward(next_prompt)
    );
}

void test_paged_batch_capacity_rollback() {
    using duckinfer::model::DecodeBatchRow;
    const auto         decoder_model = make_paging_decoder(Family::Qwen2);
    const TestRequests decoder(decoder_model, 3);
    const auto         standalone_model = make_paging_decoder(Family::Qwen2);
    const TestRequests standalone(standalone_model, 2);
    auto               a        = decoder.start_request();
    auto               b        = decoder.start_request();
    auto               prompt_a = paging_prompt(CPU_KV_PAGE_TOKENS, 0);
    auto               prompt_b = paging_prompt(CPU_KV_PAGE_TOKENS, 2);
    static_cast<void>(a->forward(prompt_a));
    static_cast<void>(b->forward(prompt_b));

    const auto expect_exhaustion = [](const auto & operation) {
        try {
            operation();
        } catch (const std::length_error &) {
            return;
        }
        throw std::runtime_error("CPU decoder accepted work beyond the working KV page capacity");
    };

    const std::array rows{ DecodeBatchRow{ *a, 2 }, DecodeBatchRow{ *b, 1 } };
    // The first row can reserve the last page, but the second needs one too.
    expect_exhaustion([&] {
        static_cast<void>(decoder.model.forward_decode_batch(rows));
    });

    // A failed batch must return any pages reserved for earlier rows.
    const auto probe = std::span(prompt_a).first(1);
    expect(
        decoder.blocks.usage().credited_pages == 2,
        "Failed batch retained the last free CPU page credit"
    );
    expect_logits_and_greedy(
        decoder.start_request_with_capacity(probe.size())->forward(probe),
        standalone.start_request()->forward(probe)
    );

    const auto next_b = std::span{ &rows[1].previous_token, 1 };
    prompt_b.push_back(next_b.front());
    expect_logits_and_greedy(b->forward(next_b), standalone.start_request()->forward(prompt_b));
    const auto next_a = std::span{ &rows[0].previous_token, 1 };
    expect_exhaustion([&] {
        static_cast<void>(a->forward(next_a));
    });
    b.reset();
    prompt_a.push_back(next_a.front());
    expect_logits_and_greedy(a->forward(next_a), standalone.start_request()->forward(prompt_a));
}

void test_cpu_shared_prefix(Family family) {
    using duckinfer::model::DecodeBatchRow;
    constexpr auto                  SHARED_TOKENS = 2 * CPU_KV_PAGE_TOKENS;
    const auto                      decoder       = make_paging_decoder(family);
    const TestRequests              standalone(decoder, 3);
    auto                            store         = decoder.make_page_store(6);
    const auto                      prefix_budget = 2 * store->page_bytes();
    const duckinfer::KVBlockManager manager(std::move(store), prefix_budget);

    auto prompt_a           = paging_prompt(SHARED_TOKENS + 4, 0);
    auto prompt_b           = prompt_a;
    prompt_b[SHARED_TOKENS] = (prompt_a[SHARED_TOKENS] + 1) % 3;
    auto   lease_a          = manager.require(prompt_a.size() + 1);
    auto & producer         = *lease_a;
    auto   a                = decoder.bind_request(std::move(lease_a));
    expect_logits_and_greedy(a->forward(prompt_a), standalone.start_request()->forward(prompt_a));
    producer.publish_prefix(prompt_a);

    auto       lease_b = manager.require(prompt_b.size() + 2);
    const auto reused  = lease_b->attach_prefix(prompt_b);
    expect(reused == SHARED_TOKENS, "CPU prefill did not match both complete pages");
    auto b = decoder.bind_request(std::move(lease_b));
    expect_logits_and_greedy(
        b->forward(std::span(prompt_b).subspan(reused)),
        standalone.start_request()->forward(prompt_b)
    );
    const auto usage = manager.usage();
    expect(
        usage.leased_pages == 4 && usage.allocated_pages == 4 && usage.credited_pages == 6,
        "Two shared pages and two private tails should occupy four pages"
    );

    const std::array batch{ DecodeBatchRow{ *a, 1 }, DecodeBatchRow{ *b, 2 } };
    const auto       logits = decoder.forward_decode_batch(batch);
    const auto       vocab  = decoder.limits().vocabulary_size;
    prompt_a.push_back(batch[0].previous_token);
    prompt_b.push_back(batch[1].previous_token);
    expect_logits_and_greedy(
        std::span(logits).first(vocab),
        standalone.start_request()->forward(prompt_a)
    );
    expect_logits_and_greedy(
        std::span(logits).last(vocab),
        standalone.start_request()->forward(prompt_b)
    );

    // Cancelling the producer must leave the other request's prefix and tail usable.
    a.reset();
    prompt_b.push_back(0);
    expect_logits_and_greedy(
        b->forward(std::span(prompt_b).last(1)),
        standalone.start_request()->forward(prompt_b)
    );
    b.reset();

    // A prompt ending at a page boundary must recompute the final page for its logits.
    const auto exact   = std::span(prompt_a).first(SHARED_TOKENS);
    auto       lease   = manager.require(exact.size());
    const auto matched = lease->attach_prefix(exact);
    expect(matched == CPU_KV_PAGE_TOKENS, "An exact hit skipped the last prompt token");
    expect_logits_and_greedy(
        decoder.bind_request(std::move(lease))->forward(exact.subspan(matched)),
        standalone.start_request()->forward(exact)
    );
}

#ifdef DUCKINFER_HAS_CUDA

constexpr std::size_t CUDA_KV_PAGE_TOKENS = 16;

void expect_cuda_logits(
    std::span<const float> cuda,
    std::span<const float> cpu,
    std::string_view       step
) {
    constexpr float LOGIT_TOLERANCE = 2e-5F;
    expect(cuda.size() == cpu.size(), "CUDA vocabulary size differs from CPU");
    for (std::size_t index = 0; index < cpu.size(); ++index) {
        expect(std::abs(cuda[index] - cpu[index]) < LOGIT_TOLERANCE, step);
    }
    duckinfer::TokenSampler greedy({ .temperature = 0.0 });
    expect(
        greedy.select(cuda, cuda.size()) == greedy.select(cpu, cpu.size()),
        "CUDA greedy token differs from CPU"
    );
}

void test_cuda_page_boundaries(
    const TestRequests<duckinfer::model::cuda::CudaDenseDecoderModel> & cuda,
    const TestRequests<duckinfer::model::DecoderModel> &                cpu
) {
    constexpr std::array<std::size_t, 6> LENGTHS{ 15, 16, 17, 31, 32, 33 };
    const auto                           prompt = paging_prompt(LENGTHS.back(), 0);
    const auto  sequential                      = cuda.start_request_with_capacity(prompt.size());
    const auto  chunked                         = cuda.start_request();
    std::size_t previous                        = 0;
    for (const auto length : LENGTHS) {
        const auto expected = cpu.start_request()->forward(std::span(prompt).first(length));
        const auto segment  = std::span(prompt).subspan(previous, length - previous);
        for (const auto & token : segment.first(segment.size() - 1)) {
            static_cast<void>(sequential->forward(std::span{ &token, 1 }));
        }
        expect_cuda_logits(
            cuda.start_request()->forward(std::span(prompt).first(length)),
            expected,
            "CUDA full prefill differs from CPU at " + std::to_string(length) + " tokens"
        );
        expect_cuda_logits(
            chunked->forward(segment),
            expected,
            "CUDA chunked prefill differs from CPU at " + std::to_string(length) + " tokens"
        );
        expect_cuda_logits(
            sequential->forward(segment.last(1)),
            expected,
            "CUDA token-by-token decode differs from CPU at " + std::to_string(length) + " tokens"
        );
        previous = length;
    }
}

void test_cuda_page_admission_and_retirement(
    const TestRequests<duckinfer::model::cuda::CudaDenseDecoderModel> & cuda,
    const TestRequests<duckinfer::model::DecoderModel> &                cpu
) {
    constexpr auto A_CAPACITY = CUDA_KV_PAGE_TOKENS + 1;
    constexpr auto B_CAPACITY = CUDA_KV_PAGE_TOKENS;
    constexpr auto OVERSIZED  = 3 * CUDA_KV_PAGE_TOKENS + 1;
    bool           oversized  = false;
    try {
        static_cast<void>(cuda.start_request_with_capacity(OVERSIZED));
    } catch (const std::invalid_argument &) {
        oversized = true;
    }
    expect(oversized, "CUDA should reject a request that cannot fit even in an empty pool");

    auto       a = cuda.start_request_with_capacity(A_CAPACITY);
    const auto b = cuda.start_request_with_capacity(B_CAPACITY);
    expect(
        std::holds_alternative<duckinfer::KVBlockManager::Wait>(cuda.blocks.reserve(1)),
        "CUDA admitted a request after reserving all three pages"
    );
    bool exhausted = false;
    try {
        static_cast<void>(cuda.start_request_with_capacity(1));
    } catch (const std::runtime_error &) {
        exhausted = true;
    }
    expect(exhausted, "CUDA request creation accepted an exhausted page pool");

    const auto a_prompt = paging_prompt(A_CAPACITY, 1);
    const auto b_prompt = paging_prompt(B_CAPACITY, 3);
    expect_cuda_logits(
        a->forward(std::span(a_prompt).first(A_CAPACITY - 1)),
        cpu.start_request()->forward(std::span(a_prompt).first(A_CAPACITY - 1)),
        "CUDA request A prefill differs from CPU"
    );
    expect_cuda_logits(
        b->forward(std::span(b_prompt).first(B_CAPACITY - 1)),
        cpu.start_request()->forward(std::span(b_prompt).first(B_CAPACITY - 1)),
        "CUDA request B prefill differs from CPU"
    );
    expect_cuda_logits(
        a->forward(std::span(a_prompt).last(1)),
        cpu.start_request()->forward(a_prompt),
        "CUDA decode differs after crossing into the second page"
    );

    a.reset();
    expect(
        cuda.blocks.usage().credited_pages == 1,
        "Retiring a CUDA request did not return its page credits"
    );
    const auto c        = cuda.start_request_with_capacity(A_CAPACITY);
    const auto c_prompt = paging_prompt(A_CAPACITY, 5);
    expect_cuda_logits(
        c->forward(c_prompt),
        cpu.start_request()->forward(c_prompt),
        "CUDA replacement request differs from CPU after reusing retired pages"
    );
    expect_cuda_logits(
        b->forward(std::span(b_prompt).last(1)),
        cpu.start_request()->forward(b_prompt),
        "CUDA request B changed after A retired and C reused its pages"
    );
}

void test_cuda_shared_prefix(
    const duckinfer::model::cuda::CudaDenseDecoderModel & cuda,
    const TestRequests<duckinfer::model::DecoderModel> &  cpu
) {
    constexpr auto            PREFIX = 2 * CUDA_KV_PAGE_TOKENS;
    auto                      store  = cuda.make_page_store();
    const auto                budget = 2 * store->page_bytes();
    duckinfer::KVBlockManager manager(std::move(store), budget);

    const auto prompt_a = paging_prompt(PREFIX + 1, 2);
    auto       lease_a  = manager.require(prompt_a.size());
    auto &     blocks_a = *lease_a;
    auto       a        = cuda.bind_request(std::move(lease_a));
    expect_cuda_logits(
        a->forward(prompt_a),
        cpu.start_request()->forward(prompt_a),
        "CUDA cold prefill differs"
    );
    blocks_a.publish_prefix(prompt_a);

    auto prompt_b       = prompt_a;
    prompt_b.back()     = (prompt_a.back() + 1) % 3;
    auto       lease_b  = manager.require(prompt_b.size() + CUDA_KV_PAGE_TOKENS);
    auto &     blocks_b = *lease_b;
    const auto reused   = blocks_b.attach_prefix(prompt_b);
    expect(reused == PREFIX, "CUDA did not attach both complete pages");
    auto b = cuda.bind_request(std::move(lease_b));
    expect_cuda_logits(
        b->forward(std::span(prompt_b).subspan(reused)),
        cpu.start_request()->forward(prompt_b),
        "CUDA shared prefill differs from CPU"
    );
    expect(
        blocks_a.block_table().size() == 3 && blocks_b.block_table().size() == 3 &&
            blocks_a.block_table()[0] == blocks_b.block_table()[0] &&
            blocks_a.block_table()[1] == blocks_b.block_table()[1] &&
            blocks_a.block_table()[2] != blocks_b.block_table()[2] &&
            manager.usage().leased_pages == 4,
        "CUDA requests must share only the two full pages"
    );

    // Retire the publisher, reuse its private page, then cross the reader's next page boundary.
    a.reset();
    static_cast<void>(cuda.bind_request(manager.require(1))->forward(std::span(prompt_a).last(1)));
    const auto more = paging_prompt(CUDA_KV_PAGE_TOKENS, 4);
    prompt_b.insert(prompt_b.end(), more.begin(), more.end());
    expect_cuda_logits(
        b->forward(more),
        cpu.start_request()->forward(prompt_b),
        "CUDA reader changed after publisher retirement and table growth"
    );
    b.reset();
    const auto idle = manager.usage();
    expect(
        idle.leased_pages == 0 && idle.credited_pages == 0 && idle.cached_only_pages == 2,
        "CUDA reader retirement must release only its tail and credits"
    );

    const auto aligned = std::span(prompt_a).first(PREFIX);
    auto       lease_c = manager.require(aligned.size());
    const auto hit     = lease_c->attach_prefix(aligned);
    expect(hit == CUDA_KV_PAGE_TOKENS, "CUDA should leave the final prompt token for logits");
    auto c = cuda.bind_request(std::move(lease_c));
    expect_cuda_logits(
        c->forward(aligned.subspan(hit)),
        cpu.start_request()->forward(aligned),
        "CUDA cached-only page changed after the last reader retired"
    );
}

void test_cuda_paging(Family family, int device) {
    namespace model = duckinfer::model;
    using model::llama::bind_model_tensors;
    using model::qwen2::bind_model_tensors;

    constexpr std::size_t LAYERS     = 2;
    constexpr std::size_t KV_WIDTH   = 2;
    constexpr std::size_t PAGE_BYTES = CUDA_KV_PAGE_TOKENS * LAYERS * 2 * KV_WIDTH * sizeof(float);
    constexpr std::size_t BOUNDARY_BUDGET_BYTES = 9 * PAGE_BYTES;
    constexpr std::size_t PRESSURE_BUDGET_BYTES = 3 * PAGE_BYTES;

    const duckinfer::test::TemporaryDirectory directory;
    write_checkpoint(
        directory.path(),
        family,
        { .grouped_query_attention = true,
          .context_length          = 4 * CUDA_KV_PAGE_TOKENS,
          .layer_count             = LAYERS }
    );
    const auto              cpu_model = load_decoder(directory.path(), family);
    const TestRequests      cpu(*cpu_model);
    const model::Checkpoint checkpoint(directory.path());
    const auto              tensors = checkpoint.tensors();
    std::visit(
        [&](const auto & config) {
            const auto dense = require_dense_config(config, "CUDA");
            const auto bound = bind_model_tensors(config, tensors);
            {
                const model::cuda::CudaDenseDecoderModel
                    cuda(dense, bound, device, BOUNDARY_BUDGET_BYTES);
                test_cuda_page_boundaries(TestRequests(cuda), cpu);
                test_cuda_shared_prefix(cuda, cpu);
            }
            const model::cuda::CudaDenseDecoderModel
                               cuda(dense, bound, device, PRESSURE_BUDGET_BYTES);
            const TestRequests cuda_requests(cuda);
            test_cuda_page_admission_and_retirement(cuda_requests, cpu);
        },
        checkpoint.family_config()
    );
}

#endif

void test_generation_lease_lifetime(Family family) {
    const duckinfer::test::TemporaryDirectory directory;
    write_checkpoint(directory.path(), family, { .context_length = 64 });
    duckinfer::ModelRunner runner(
        duckinfer::model::Checkpoint(directory.path()),
        { .kind = duckinfer::model::DeviceKind::Cpu }
    );
    // Token 1 makes both synthetic decoders emit EOS immediately.
    const std::vector<std::uint32_t> prompt(17, 1);
    const auto                       run = [&](std::optional<std::size_t> expected_hit) {
        bool       prefilled = false;
        const auto check_prefix = [&](std::size_t tokens, std::optional<std::size_t> reused) {
            prefilled        = true;
            const auto usage = runner.kv_usage();
            expect(tokens == 17 && reused == expected_hit, "Unexpected prefix reuse");
            const auto restored_pages =
                expected_hit.value_or(0) / duckinfer::PrefixCache::BLOCK_TOKENS;
            expect(
                usage.credited_pages == 3 && usage.leased_pages == restored_pages,
                "Prefill must hold the whole budget and bind only the restored prefix"
            );
        };
        auto generation =
            runner.try_start_generation(prompt, 17, { .temperature = 0.0 }, check_prefix);
        expect(prefilled && generation && generation->advance().reached_eos, "Expected early EOS");
        generation.reset();
        const auto usage = runner.kv_usage();
        expect(
            usage.credited_pages == 0 && usage.leased_pages == 0 && usage.allocated_pages == 2,
            "Early EOS left working KV occupied or allocated the unused output page"
        );
    };

    run(std::nullopt);
    expect(runner.kv_usage().prefix_pages == 0, "Disabled cache retained a prefix");

    runner = duckinfer::ModelRunner(
        duckinfer::model::Checkpoint(directory.path()),
        { .kind = duckinfer::model::DeviceKind::Cpu }
    );
    runner.configure_kv_memory({ .kv_bytes = 4096 }, 4096, true);
    run(0);
    run(16);
    const auto usage = runner.kv_usage();
    expect(
        usage.prefix_pages == 1 && usage.cached_only_pages == 1,
        "Retirement discarded the retained prefix"
    );
}

void test_local_steps(Family family, duckinfer::model::DeviceSpec device = {}) {
    using duckinfer::ModelRunner;
    using duckinfer::StepOperation;
    using duckinfer::StepPlan;
    const duckinfer::test::TemporaryDirectory directory;
    write_checkpoint(directory.path(), family, { .context_length = 64 });
    ModelRunner runner(duckinfer::model::Checkpoint(directory.path()), device);
    runner.configure_kv_memory({}, 4096, true);
    const std::vector<std::uint32_t> prompt(16, 0);
    const duckinfer::RequestKey      key{ 2, 1 };
    const auto                       rejects = [](auto call) {
        try {
            call();
        } catch (const std::logic_error &) {
            return true;
        }
        return false;
    };
    auto input      = prompt;
    auto generation = runner.try_prepare_generation(input, 3, { .temperature = 0.0 });
    expect(input.empty(), "Admitted prompt was not transferred to the generation");
    if (!generation) {
        throw std::runtime_error("A fresh pool failed to admit the first step");
    }
    expect(runner.kv_usage().leased_pages == 0, "Admission allocated a page early");
    {
        StepPlan                   invalid{ { 1, 1 }, {} };
        ModelRunner::LocalExecutor worker(runner, invalid.id);
        invalid.rows.push_back(worker.prepare(key, *generation));
        ++invalid.rows[0].position;
        expect(
            rejects([&] {
                worker.execute(invalid);
            }),
            "Worker accepted a shifted position"
        );
    }
    expect(runner.kv_usage().leased_pages == 0, "Rejected plan leaked a binding");

    for (std::size_t i = 0; i < 3; ++i) {
        StepPlan                   plan{ { 1, i + 2 }, {} };
        ModelRunner::LocalExecutor worker(runner, plan.id);
        plan.rows.push_back(worker.prepare(key, *generation));
        const auto & row = plan.rows.front();
        expect(
            row.position == (i == 0 ? 0 : 15 + i) && row.input.size() == (i == 0 ? 16 : 1) &&
                row.operation == (i == 0 ? StepOperation::Prefill : StepOperation::Decode) &&
                row.new_blocks.size() == (i < 2 ? 1 : 0),
            "Step did not describe exactly the new tokens and pages"
        );
        const auto result = worker.execute(plan);
        expect(
            rejects([&] {
                worker.execute(plan);
            }),
            "Worker executed the same step twice"
        );
        if (i == 0) {
            expect(runner.kv_usage().prefix_pages == 0, "Published a prefix before commit");
        }
        const auto & completed = result.rows.front();
        const auto   step      = generation->commit(completed);
        expect(step && step->finished == (i == 2), "Unexpected planned generation length");
        expect(
            rejects([&] {
                generation->commit(completed);
            }),
            "Duplicate commit"
        );
    }
    const auto planned = std::move(*generation).take_tokens();
    generation.reset();
    expect(
        planned == runner.generate(prompt, 3, { .temperature = 0.0 }),
        "Planned tokens differ from standalone inference"
    );

    auto extended = prompt;
    extended.push_back(0);
    {
        auto cancelled = runner.try_prepare_generation(extended, 2, { .temperature = 0.0 });
        if (!cancelled) {
            throw std::runtime_error("A retired request held the next step's credits");
        }
        StepPlan                   plan{ { 1, 5 }, {} };
        ModelRunner::LocalExecutor worker(runner, plan.id);
        plan.rows.push_back(worker.prepare({ 2, 2 }, *cancelled));
        const auto & row = plan.rows.front();
        expect(
            row.position == 16 && row.input.size() == 1 && row.new_blocks.size() == 1,
            "Shared prefix was prepared twice"
        );
        static_cast<void>(worker.execute(plan));
        // Cancellation after completion discards the result and its private tail.
    }
    const auto usage = runner.kv_usage();
    expect(
        usage.credited_pages == 0 && usage.leased_pages == 0 && usage.cached_only_pages == 1,
        "Cancelled completion leaked credits or released the shared prefix"
    );
}

void test_chunked_prefill_parity(Family family) {
    using duckinfer::ModelRunner;
    using duckinfer::StepOperation;
    const duckinfer::test::TemporaryDirectory directory;
    write_checkpoint(
        directory.path(),
        family,
        { .grouped_query_attention = true, .context_length = 272, .layer_count = 2 }
    );
    const ModelRunner runner{ duckinfer::model::Checkpoint(directory.path()) };

    struct Case {
        std::size_t length;
        std::size_t cap;
    };

    // Zero disables chunking. Cap 17 splits a page, and 32 / 16 ends on a full chunk.
    constexpr Case CASES[]{
        { 49, 0 },  { 15, 16 }, { 16, 16 }, { 17, 16 },   { 32, 16 },
        { 49, 17 }, { 17, 1 },  { 65, 64 }, { 129, 128 }, { 257, 256 },
    };
    for (const auto [length, cap] : CASES) {
        const auto prompt     = paging_prompt(length, 1);
        auto       input      = prompt;
        auto       generation = runner.try_prepare_generation(input, 1, { .temperature = 0.0 });
        if (!generation) {
            throw std::runtime_error("Chunked prompt was not admitted");
        }
        const auto  full_logits = runner.start_request()->forward(prompt);
        const auto  replay      = runner.start_request();
        std::size_t position    = 0;
        while (position < length) {
            duckinfer::StepPlan        plan{ { 1, position + 1 }, {} };
            ModelRunner::LocalExecutor worker(runner, plan.id);
            plan.rows.push_back(worker.prepare({ 0, 1 }, *generation, cap));
            const auto & row   = plan.rows.front();
            const auto   count = cap == 0 ? length : std::min(cap, length - position);
            const bool   final = position + count == length;
            expect(
                row.position == position &&
                    row.operation ==
                        (final ? StepOperation::Prefill : StepOperation::PrefillChunk) &&
                    std::ranges::equal(row.input, std::span(prompt).subspan(position, count)),
                "Worker selected the wrong prompt range"
            );
            // Replay the exact planned input to compare FP32 logits before sampling (absolute error < 1e-5).
            const auto   logits    = replay->forward(row.input);
            const auto   result    = worker.execute(plan);
            const auto & completed = result.rows.front();
            expect(completed.computed == count, "Worker reported the wrong chunk length");
            const auto step = generation->commit(completed);
            if (final) {
                expect_logits_and_greedy(logits, full_logits);
                expect(step && step->finished, "One-token budget did not end at final prefill");
            } else {
                expect(
                    !step && std::holds_alternative<duckinfer::PrefillProgress>(completed.outcome),
                    "Intermediate chunk returned a token"
                );
            }
            position += count;
        }
        expect(
            std::move(*generation).take_tokens() ==
                runner.generate(prompt, 1, { .temperature = 0.0 }),
            "Chunking changed greedy output"
        );
    }
}

void test_cached_chunked_sampling(Family family) {
    using duckinfer::ModelRunner;
    const duckinfer::test::TemporaryDirectory directory;
    write_checkpoint(directory.path(), family, { .context_length = 64 });
    ModelRunner runner{ duckinfer::model::Checkpoint(directory.path()) };
    runner.configure_kv_memory({ .kv_bytes = 4096 }, 4096, true);
    std::vector<std::uint32_t> prompt(49, 0);
    runner.generate(std::span(prompt).first(16), 1);
    // At this temperature the fixture's finite logits all have weight 1. Seed 1 draws 0, 0, EOS.
    constexpr duckinfer::SamplingConfig SAMPLING{
        .temperature = std::numeric_limits<double>::max(),
        .seed        = 1,
    };
    auto generation = runner.try_prepare_generation(prompt, 4, SAMPLING);
    if (!generation) {
        throw std::runtime_error("Cached prompt was not admitted");
    }
    expect(runner.kv_usage().leased_pages == 1, "Expected one shared page");
    constexpr std::array<std::size_t, 5> POSITIONS{ 16, 32, 48, 49, 50 };
    for (std::size_t i = 0; i < POSITIONS.size(); ++i) {
        duckinfer::StepPlan        plan{ { 1, i + 1 }, {} };
        ModelRunner::LocalExecutor worker(runner, plan.id);
        plan.rows.push_back(worker.prepare({ 0, 1 }, *generation, 16));
        const auto & row = plan.rows.front();
        expect(
            row.position == POSITIONS[i] && row.input.size() == (i < 2 ? 16 : 1) &&
                row.new_blocks.size() == (i < 3 ? 1 : 0),
            "A cached chunk repeated input or rebound an existing page"
        );
        const auto result = worker.execute(plan);
        expect(
            runner.kv_usage().prefix_pages == (i < 3 ? 1 : 3),
            "Published prefix before final commit"
        );
        const auto step = generation->commit(result.rows.front());
        if (i < 2) {
            expect(
                !step && runner.kv_usage().prefix_pages == 1,
                "Published an intermediate result"
            );
        } else {
            expect(
                step && step->token_id == (i == 4 ? 1 : 0) && step->reached_eos == (i == 4) &&
                    step->finished == (i == 4),
                "Chunking changed seeded draws or EOS handling"
            );
        }
    }
    expect(
        std::move(*generation).take_tokens() == std::vector<std::uint32_t>{ 0, 0, 1 },
        "Unexpected output count after a prefix hit"
    );
}

void test_interrupted_prefill(Family family) {
    using duckinfer::ModelRunner;
    const duckinfer::test::TemporaryDirectory directory;
    write_checkpoint(directory.path(), family, { .context_length = 64 });
    ModelRunner runner{ duckinfer::model::Checkpoint(directory.path()) };
    runner.configure_kv_memory({ .kv_bytes = 4096 }, 4096, true);
    const std::vector<std::uint32_t> peer_prompt(17, 0);
    const auto                       expected = runner.generate(peer_prompt, 3);
    auto                             peer     = runner.start_generation(peer_prompt, 3);
    peer.advance();

    // Fail one request, cancel its replacement after forward, then reuse the same slot and pages.
    std::optional<duckinfer::StepRowResult> cancelled;
    for (std::size_t attempt = 1; attempt <= 3; ++attempt) {
        std::vector<std::uint32_t> prompt(33, 1);
        if (attempt == 1) {
            prompt[16] = 3;  // Out of vocabulary, discovered only in the second forward.
        }
        auto generation = runner.try_prepare_generation(prompt, 1);
        if (!generation) {
            throw std::runtime_error("Interrupted prompt was not admitted");
        }
        expect(runner.kv_usage().credited_pages == 5, "Missing prefill reservation");
        const auto execute = [&](std::uint64_t sequence) {
            duckinfer::StepPlan        plan{ { attempt, sequence }, {} };
            ModelRunner::LocalExecutor worker(runner, plan.id);
            plan.rows.push_back(worker.prepare({ 1, attempt }, *generation, 16));
            return worker.execute(plan).rows.front();
        };
        expect(!generation->commit(execute(1)), "First slice unexpectedly produced output");
        if (attempt == 1) {
            bool failed = false;
            try {
                execute(2);
            } catch (const std::out_of_range &) {
                failed = true;
            }
            expect(
                failed && runner.kv_usage().leased_pages == 3,
                "Failed chunk retained a new page"
            );
        } else if (attempt == 2) {
            cancelled = execute(2);
        } else {
            if (!cancelled) {
                throw std::runtime_error("Expected a cancelled result before reusing its slot");
            }
            const auto current = execute(2);
            bool       stale   = false;
            try {
                generation->commit(*cancelled);
            } catch (const std::logic_error &) {
                stale = true;
            }
            expect(stale && !generation->commit(current), "Cancelled row changed its replacement");
            const auto final = generation->commit(execute(3));
            expect(final && final->reached_eos, "Reused pages corrupted the replacement prompt");
        }
        generation.reset();
        const auto usage = runner.kv_usage();
        expect(
            usage.credited_pages == 2 && usage.leased_pages == 2 &&
                usage.prefix_pages == (attempt == 3 ? 3 : 1),
            "Interrupted prefill leaked capacity or published a partial prefix"
        );
    }
    for (std::size_t i = 1; i < expected.size(); ++i) {
        peer.advance();
    }
    expect(std::move(peer).take_tokens() == expected, "Retiring a partial prompt changed a peer");
}

void test_decode_batch_sampling_failure() {
    using duckinfer::ModelRunner;
    const duckinfer::test::TemporaryDirectory directory;
    write_checkpoint(directory.path(), Family::Llama, { .nonfinite_decode_embedding = true });
    const ModelRunner runner{ duckinfer::model::Checkpoint(directory.path()),
                              { .kind = duckinfer::model::DeviceKind::Cpu } };

    constexpr std::array<std::uint32_t, 1> FAILING_PROMPT{ 1 };
    constexpr std::array<std::uint32_t, 1> HEALTHY_PROMPT{ 0 };
    auto                                   failing = runner.start_generation(FAILING_PROMPT, 3);
    auto                                   healthy = runner.start_generation(HEALTHY_PROMPT, 3);
    expect(failing.advance().token_id == 2, "The first row did not sample the nonfinite embedding");
    expect(healthy.advance().token_id == 0, "The second row did not sample the healthy embedding");

    duckinfer::StepPlan        plan{ { 1, 2 }, {} };
    ModelRunner::LocalExecutor worker(runner, plan.id);
    plan.rows.push_back(worker.prepare({ 0, 1 }, failing));
    plan.rows.push_back(worker.prepare({ 1, 1 }, healthy));
    const auto results = worker.execute(plan);
    expect(results.rows.size() == 2, "Decode batch dropped a sampling result");
    const auto & failure = std::get<std::exception_ptr>(results.rows[0].outcome);
    expect(static_cast<bool>(failure), "Decode batch lost the sampling failure");
    try {
        std::rethrow_exception(failure);
    } catch (const std::runtime_error & error) {
        expect(
            std::string_view(error.what()) == "Decoder produced invalid logits",
            "Unexpected sampling failure"
        );
    }

    const auto step = healthy.commit(results.rows[1]);
    expect(
        step && step->token_id == 0 && !step->finished,
        "A sampling failure interrupted another row"
    );
    expect(healthy.advance().finished, "The healthy row did not complete after the batch");
    expect(
        std::move(healthy).take_tokens() == runner.generate(HEALTHY_PROMPT, 3),
        "The healthy row changed tokens"
    );
}

Json scaled_llama_config() {
    auto config            = decoder_config(Family::Llama);
    config["rope_scaling"] = {
        { "type", "linear" },
        { "factor", 2.0 },
    };
    return config;
}

void test_llama_preflight() {
    const duckinfer::test::TemporaryDirectory directory;
    duckinfer::test::write_file(directory.path() / "config.json", scaled_llama_config().dump());

    try {
        const duckinfer::model::Checkpoint checkpoint(
            directory.path(),
            [](const duckinfer::model::FamilyConfig & family) {
                duckinfer::model::llama::require_cpu_support(
                    std::get<duckinfer::model::llama::LlamaConfig>(family)
                );
            }
        );
    } catch (const std::invalid_argument & error) {
        expect(
            std::string_view(error.what()).find("Llama CPU") != std::string_view::npos,
            "Expected backend-specific Llama config error before opening weights"
        );
        return;
    }
    throw std::runtime_error("Scaled Llama RoPE passed CPU preflight");
}

class PreparedEmbedding final : public duckinfer::BackendTensor {
  public:
    explicit PreparedEmbedding(const duckinfer::model::TensorView & source) :
        BackendTensor(source) {}
};

class EmbeddingBackend final : public duckinfer::ExecutionBackend {
  public:
    std::unique_ptr<duckinfer::BackendTensor> prepare_tensor(
        const duckinfer::model::TensorView & tensor
    ) const override {
        expect(!prepared_, "Backend tried to prepare more than one tensor");
        expect(
            tensor.name == duckinfer::ModelRunner::EMBEDDING_WEIGHT_NAME,
            "Backend prepared a non-embedding tensor"
        );
        prepared_ = true;
        return std::make_unique<PreparedEmbedding>(tensor);
    }

    std::vector<std::byte> read_back(const duckinfer::BackendTensor &) const override {
        throw std::logic_error("Backend startup should not read back the embedding");
    }

  private:
    mutable bool prepared_ = false;
};

void expect_embedding_only_runner(const std::filesystem::path & directory) {
    const duckinfer::ModelRunner runner(
        std::make_unique<EmbeddingBackend>(),
        duckinfer::model::Checkpoint(directory)
    );
    expect(runner.has_embedding_weights(), "Backend did not prepare the embedding");
    const auto &                         embedding = runner.embedding_weights();
    constexpr std::array<std::size_t, 2> SHAPE{ 3, 2 };
    expect(
        std::ranges::equal(embedding.shape(), SHAPE) &&
            embedding.dtype() == duckinfer::model::TensorDType::FP32 && embedding.byte_size() == 24,
        "Backend prepared an unexpected embedding tensor"
    );

    try {
        static_cast<void>(runner.start_request());
    } catch (const std::logic_error & error) {
        expect(
            std::string_view(error.what()) == "This model runner has no CPU decoder",
            "Unexpected backend-only runner error"
        );
        return;
    }
    throw std::runtime_error("Backend startup created a CPU decoder");
}

void test_backend_embedding_without_cpu_decoder() {
    const duckinfer::test::TemporaryDirectory directory;
    write_checkpoint(directory.path(), Family::Llama);
    // The CPU decoder rejects the scaled variant. The regular variant also needs only embedding preparation.
    for (const auto & config : { scaled_llama_config(), decoder_config(Family::Llama) }) {
        duckinfer::test::write_file(directory.path() / "config.json", config.dump());
        expect_embedding_only_runner(directory.path());
    }
}

void test_decoder_construction(Family family) {
    namespace model = duckinfer::model;
    const duckinfer::test::TemporaryDirectory directory;
    write_checkpoint(directory.path(), family);

    auto checkpoint = std::make_unique<model::Checkpoint>(directory.path());
    if (family == Family::Llama) {
        bool rejected = false;
        try {
            duckinfer::ModelRunner unsupported(*checkpoint, {}, model::WeightFormat::Int8);
        } catch (const std::invalid_argument & error) {
            rejected = std::string_view(error.what()).find("Qwen2") != std::string_view::npos;
        }
        expect(rejected, "Llama accepted Qwen2-only quantization");
    }
    const auto cpu_runner = duckinfer::ModelRunner::for_generation(
        std::make_unique<EmbeddingBackend>(),
        *checkpoint,
        { .kind = model::DeviceKind::Cpu }
    );
    const duckinfer::ModelRunner auto_runner(*checkpoint, { .kind = model::DeviceKind::Auto });
    checkpoint.reset();

    constexpr std::array<std::uint32_t, 2> PROMPT{ 0, 0 };
    // The tied Qwen2 head picks 0. Llama's separate head gives token 2 twice the score.
    const std::uint32_t                    expected_token = family == Family::Qwen2 ? 0 : 2;
    expect(
        cpu_runner.has_embedding_weights(),
        "The CPU generation runner did not prepare its backend embedding"
    );
    expect(
        cpu_runner.generate(PROMPT, 1) == std::vector{ expected_token },
        "The CPU generation runner used the wrong decoder weights"
    );
    expect(
        auto_runner.generate(PROMPT, 1) == std::vector{ expected_token },
        "The automatically selected decoder used the wrong decoder weights"
    );
}

void test_explicit_unavailable_cuda() {
    namespace model = duckinfer::model;
    const duckinfer::test::TemporaryDirectory directory;
    write_checkpoint(directory.path(), Family::Qwen2);
    const model::Checkpoint checkpoint(directory.path());

    constexpr model::DeviceSpec UNAVAILABLE_CUDA{
        .kind  = model::DeviceKind::Cuda,
        .index = std::numeric_limits<std::uint32_t>::max(),
    };
    try {
        const duckinfer::ModelRunner runner(checkpoint, UNAVAILABLE_CUDA);
    } catch (const std::runtime_error & error) {
        expect(
            std::string_view(error.what())
                .starts_with("Device 'cuda:4294967295' is unavailable for inference"),
            "The constructor did not report the unavailable CUDA device"
        );
        return;
    }
    throw std::runtime_error("The constructor accepted an unavailable CUDA device");
}

void test_runner_generation(Family family) {
    const duckinfer::test::TemporaryDirectory directory;
    write_checkpoint(directory.path(), family);
    const duckinfer::ModelRunner runner{
        duckinfer::model::Checkpoint(directory.path(), duckinfer::require_cpu_support)
    };
    constexpr std::array<std::uint32_t, 2> PROMPT{ 0, 1 };
    expect(
        runner.generate(PROMPT, 2) == std::vector<std::uint32_t>{ 1 },
        "Generation did not stop on EOS"
    );
    expect(
        runner.is_eos_token(1) && !runner.is_eos_token(0),
        "Runner did not expose the checkpoint EOS token"
    );

    constexpr std::array<std::uint32_t, 1> FIRST_TOKEN{ 0 };
    expect(
        runner.generate(FIRST_TOKEN, 1).size() == 1,
        "Generation did not observe the token budget"
    );

    bool rejected = false;
    try {
        static_cast<void>(runner.generate(PROMPT, 7));
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    expect(rejected, "Generation accepted a prompt and budget beyond the context length");
}

void test_llama_missing_output_head() {
    const duckinfer::test::TemporaryDirectory directory;
    write_checkpoint(directory.path(), Family::Llama, { .omitted_tensor = "lm_head.weight" });
    try {
        const duckinfer::model::Checkpoint checkpoint(directory.path());
    } catch (const std::runtime_error & error) {
        expect(
            std::string_view(error.what()).find("lm_head.weight") != std::string_view::npos,
            "Expected a tensor validation error for the missing output head"
        );
        return;
    }
    throw std::runtime_error("An untied Llama checkpoint passed without an output head");
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        const std::span arguments(argv, static_cast<std::size_t>(argc));
        if (arguments.size() >= 2 && std::string_view(arguments[1]) == "--test-cuda-paging") {
#ifdef DUCKINFER_HAS_CUDA
            namespace model     = duckinfer::model;
            std::uint32_t index = 0;
            if (arguments.size() == 3) {
                const std::string_view value(arguments[2]);
                const auto *           end    = value.data() + value.size();
                const auto             result = std::from_chars(value.data(), end, index);
                expect(result.ec == std::errc{} && result.ptr == end, "Invalid CUDA device index");
            } else {
                expect(arguments.size() == 2, "Expected --test-cuda-paging [device-index]");
            }
            const auto device =
                model::cuda::require_device({ .kind = model::DeviceKind::Cuda, .index = index });
            for (const auto family : { Family::Qwen2, Family::Llama }) {
                test_cuda_paging(family, device);
                test_local_steps(family, { .kind = model::DeviceKind::Cuda, .index = index });
            }
            return EXIT_SUCCESS;
#else
            throw std::runtime_error(
                "--test-cuda-paging requires a build with DUCKINFER_ENABLE_CUDA=ON"
            );
#endif
        }
        if (arguments.size() == 3 && std::string_view(arguments[1]) == "--write-llama-fixture") {
            write_checkpoint(std::filesystem::path(arguments[2]), Family::Llama);
            return EXIT_SUCCESS;
        }
        if (arguments.size() == 3 && std::string_view(arguments[1]) == "--write-chat-fixture") {
            write_checkpoint(std::filesystem::path(arguments[2]), Family::Qwen2);
            return EXIT_SUCCESS;
        }
        if (arguments.size() == 2 && std::string_view(arguments[1]) == "--test-construction") {
            test_decoder_construction(Family::Qwen2);
            test_decoder_construction(Family::Llama);
            test_explicit_unavailable_cuda();
            return EXIT_SUCCESS;
        }
        test_prefill_and_decode(Family::Qwen2);
        test_prefill_and_decode(Family::Llama);
        test_long_context_attention(Family::Qwen2);
        test_long_context_attention(Family::Llama);
        test_fp32_projection();
        for (auto format :
             { duckinfer::model::WeightFormat::Int8, duckinfer::model::WeightFormat::Int4 }) {
            test_weight_matrix(format);
        }
        for (auto mode : duckinfer::model::PROJECTION_MODES) {
            test_decode_batch(Family::Qwen2, mode.format);
        }
        test_decode_batch(Family::Llama);
        test_paged_decode_and_retirement(Family::Qwen2);
        test_paged_decode_and_retirement(Family::Llama);
        test_cpu_page_admission_and_cancellation(Family::Qwen2);
        test_cpu_page_admission_and_cancellation(Family::Llama);
        test_paged_batch_capacity_rollback();
        test_cpu_shared_prefix(Family::Qwen2);
        test_cpu_shared_prefix(Family::Llama);
        test_generation_lease_lifetime(Family::Qwen2);
        test_generation_lease_lifetime(Family::Llama);
        test_local_steps(Family::Qwen2);
        test_local_steps(Family::Llama);
        for (const auto family : { Family::Qwen2, Family::Llama }) {
            test_chunked_prefill_parity(family);
            test_cached_chunked_sampling(family);
            test_interrupted_prefill(family);
        }
        test_decode_batch_sampling_failure();
        test_runner_generation(Family::Qwen2);
        test_runner_generation(Family::Llama);
        test_llama_preflight();
        test_backend_embedding_without_cpu_decoder();
        test_llama_missing_output_head();
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
