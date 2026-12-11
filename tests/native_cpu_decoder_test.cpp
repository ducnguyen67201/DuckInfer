#include "backend/execution_backend.hpp"
#include "checkpoint_fixture.hpp"
#include "engine/model_runner.hpp"
#include "model/cacheable_decoder_request.hpp"
#include "model/checkpoint.hpp"
#include "model/cpu/dense_decoder.hpp"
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
#include "sampling/token_sampler.hpp"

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

enum class Family : std::uint8_t { Qwen2, Llama };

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
    std::size_t      context_length               = 8;
    std::size_t      layer_count                  = 1;
};

void write_checkpoint(const std::filesystem::path & directory, Family family, CheckpointOptions options = {}) {
    auto config                       = decoder_config(family);
    config["max_position_embeddings"] = options.context_length;
    config["num_hidden_layers"]       = options.layer_count;
    duckinfer::test::write_file(directory / "config.json", config.dump());

    auto        header = Json::object();
    std::string payload;
    const auto  add_tensor = [&](std::string_view name, std::initializer_list<std::size_t> shape,
                                std::initializer_list<float> data) {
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
    const float qk_scale = options.position_dependent_attention ? 1.0F : 0.0F;
    for (std::size_t layer = 0; layer < options.layer_count; ++layer) {
        const auto prefix = "model.layers." + std::to_string(layer) + ".";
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

std::unique_ptr<duckinfer::model::DecoderModel> load_decoder(const std::filesystem::path & directory, Family family) {
    namespace model = duckinfer::model;
    const model::Checkpoint checkpoint(directory);
    if (family == Family::Qwen2) {
        return std::make_unique<model::qwen2::Qwen2Model>(
            std::get<model::qwen2::Qwen2Config>(checkpoint.family_config()), checkpoint.tensors());
    }
    return std::make_unique<model::llama::LlamaModel>(std::get<model::llama::LlamaConfig>(checkpoint.family_config()),
                                                      checkpoint.tensors());
}

void test_prefill_and_decode(Family family) {
    const duckinfer::test::TemporaryDirectory directory;
    write_checkpoint(directory.path(), family);
    const auto model  = load_decoder(directory.path(), family);
    const auto limits = model->limits();
    expect(limits.vocabulary_size == 3 && limits.context_length == 8 && limits.eos_token_ids.size() == 1 &&
               limits.eos_token_ids.front() == 1,
           "The model did not preserve the checkpoint decoding limits");

    constexpr std::array<std::uint32_t, 2> PROMPT{ 0, 1 };
    const auto                             first_token = std::span(PROMPT).first(1);
    const auto                             next_token  = std::span(PROMPT).last(1);

    // Zero queries and keys give equal attention to both visible values.
    constexpr float  EPSILON        = 1e-6F;
    const float      half_value     = 0.5F / std::sqrt(0.5F + EPSILON);
    const float      second_feature = 1.0F + half_value;
    const float      mean_square    = ((half_value * half_value) + (second_feature * second_feature)) / 2.0F;
    const float      scale          = 1.0F / std::sqrt(mean_square + EPSILON);
    const float      head_scale     = family == Family::Qwen2 ? -1.0F : 2.0F;
    const std::array expected{ half_value * scale, second_feature * scale, head_scale * half_value * scale };

    expect_logits(model->start_request()->forward(PROMPT), expected);

    const auto request = model->start_request();
    static_cast<void>(request->forward(first_token));
    expect(std::abs(model->start_request()->forward(next_token).at(0)) < 1e-5F,
           "The new request used another request's cache");
    expect_logits(request->forward(next_token), expected);

    using duckinfer::model::CacheableDecoderRequest;
    const auto   restored         = model->start_request();
    const auto & source           = dynamic_cast<const CacheableDecoderRequest &>(*request);
    auto &       restored_request = dynamic_cast<CacheableDecoderRequest &>(*restored);
    restored_request.restore_kv_block(*source.copy_kv_block(0, first_token.size()), first_token.size());
    expect_logits(restored->forward(next_token), expected);
}

void test_long_context_attention(Family family) {
    constexpr std::array<std::size_t, 3>      PREFIX_LENGTHS{ 69, 134, 197 };
    constexpr std::size_t                     TOKEN_RUN             = 64;
    constexpr std::size_t                     TOKEN_CHANGE_INTERVAL = 5;
    constexpr std::uint32_t                   VOCABULARY_SIZE       = 3;
    // A second layer makes causal masking errors on earlier queries visible in the final token's logits.
    const duckinfer::test::TemporaryDirectory directory;
    write_checkpoint(
        directory.path(), family,
        { .position_dependent_attention = true, .context_length = PREFIX_LENGTHS.back(), .layer_count = 2 });
    const auto model      = load_decoder(directory.path(), family);
    const auto chunked    = model->start_request();
    const auto sequential = model->start_request();

    std::array<std::uint32_t, PREFIX_LENGTHS.back()> prompt{};
    for (std::size_t position = 0; position < prompt.size(); ++position) {
        const auto run_token = static_cast<std::uint32_t>((position / TOKEN_RUN) % VOCABULARY_SIZE);
        prompt[position]     = position % TOKEN_CHANGE_INTERVAL == 0 ? (run_token + 1) % VOCABULARY_SIZE : run_token;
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
        expect_logits_and_greedy(model->start_request()->forward(std::span(prompt).first(end)), expected);
        start = end;
    }
}

template <class Exception>
void expect_rejected_batch(const duckinfer::model::DecoderModel &            model,
                           std::span<const duckinfer::model::DecodeBatchRow> rows,
                           const char *                                      message) {
    try {
        static_cast<void>(model.forward_decode_batch(rows));
    } catch (const Exception &) {
        return;
    }
    throw std::runtime_error(message);
}

void test_decode_batch(Family family) {
    using duckinfer::model::DecodeBatchRow;

    const duckinfer::test::TemporaryDirectory directory;
    write_checkpoint(directory.path(), family, { .position_dependent_attention = true });
    const auto model = load_decoder(directory.path(), family);
    expect(model->supports_decode_batch(), "The CPU decoder did not advertise batched decode");

    constexpr std::array<std::uint32_t, 5> PROMPT_A{ 0, 1, 2, 0, 1 };
    constexpr std::array<std::uint32_t, 2> PROMPT_B{ 2, 0 };
    const auto                             request_a    = model->start_request();
    const auto                             request_b    = model->start_request();
    const auto                             standalone_a = model->start_request();
    const auto                             standalone_b = model->start_request();
    static_cast<void>(request_a->forward(PROMPT_A));
    static_cast<void>(request_b->forward(PROMPT_B));
    static_cast<void>(standalone_a->forward(PROMPT_A));
    static_cast<void>(standalone_b->forward(PROMPT_B));

    const auto       vocabulary_size = model->limits().vocabulary_size;
    const std::array rows{ DecodeBatchRow{ *request_a, 2 }, DecodeBatchRow{ *request_b, 0 } };
    const std::array duplicate_rows{ rows[0], rows[0] };
    expect_rejected_batch<std::invalid_argument>(*model, duplicate_rows, "Decode batch accepted a duplicate request");
    const std::array invalid_rows{ rows[0], DecodeBatchRow{ *request_b, static_cast<std::uint32_t>(vocabulary_size) } };
    expect_rejected_batch<std::out_of_range>(*model, invalid_rows, "Decode batch accepted an invalid token ID");

    const auto logits = model->forward_decode_batch(rows);
    if (!logits) {
        throw std::runtime_error("The CPU decoder did not return batched logits");
    }
    expect(logits->size() == rows.size() * vocabulary_size, "Decode batch returned the wrong logits shape");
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
    expect(greedy.select(actual_a, vocabulary_size) == token_a && greedy.select(actual_b, vocabulary_size) == token_b,
           "Decode batch changed a request's greedy token");

    const auto next_a = std::span{ &token_a, 1 };
    const auto next_b = std::span{ &token_b, 1 };
    expect_logits(request_a->forward(next_a), standalone_a->forward(next_a));
    expect_logits(request_b->forward(next_b), standalone_b->forward(next_b));
}

constexpr std::size_t CPU_KV_PAGE_TOKENS = 16;

duckinfer::model::cpu::DenseDecoder make_paging_decoder(Family family, std::size_t max_pages) {
    namespace model = duckinfer::model;
    using model::llama::bind_model_tensors;
    using model::qwen2::bind_model_tensors;

    const duckinfer::test::TemporaryDirectory directory;
    write_checkpoint(
        directory.path(), family,
        { .position_dependent_attention = true, .context_length = 4 * CPU_KV_PAGE_TOKENS, .layer_count = 2 });
    const model::Checkpoint checkpoint(directory.path());
    const auto              tensors = checkpoint.tensors();
    return std::visit(
        [&](const auto & config) {
            return model::cpu::DenseDecoder{
                require_dense_config(config, "CPU"),
                bind_model_tensors(config, tensors),
                max_pages,
            };
        },
        checkpoint.family_config());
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
    const auto decoder    = make_paging_decoder(family, 4);
    const auto standalone = make_paging_decoder(family, 2);
    auto       a          = decoder.start_request();
    auto       b          = decoder.start_request();
    auto       prompt_a   = paging_prompt(CPU_KV_PAGE_TOKENS, 0);
    auto       prompt_b   = paging_prompt((2 * CPU_KV_PAGE_TOKENS) - 1, 3);
    expect_logits_and_greedy(a->forward(prompt_a), standalone.start_request()->forward(prompt_a));
    expect_logits_and_greedy(b->forward(prompt_b), standalone.start_request()->forward(prompt_b));

    const auto compare_batch = [&](const std::array<DecodeBatchRow, 2> & rows, auto & first_prompt,
                                   auto & second_prompt) {
        const auto logits = decoder.forward_decode_batch(rows);
        const auto vocab  = decoder.limits().vocabulary_size;
        expect(logits.size() == rows.size() * vocab, "Paged decode batch returned the wrong logits shape");
        first_prompt.push_back(rows[0].previous_token);
        second_prompt.push_back(rows[1].previous_token);
        expect_logits_and_greedy(std::span(logits).first(vocab), standalone.start_request()->forward(first_prompt));
        expect_logits_and_greedy(std::span(logits).last(vocab), standalone.start_request()->forward(second_prompt));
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

void test_paged_batch_capacity_rollback() {
    using duckinfer::model::DecodeBatchRow;
    const auto decoder    = make_paging_decoder(Family::Qwen2, 3);
    const auto standalone = make_paging_decoder(Family::Qwen2, 2);
    auto       a          = decoder.start_request();
    auto       b          = decoder.start_request();
    auto       prompt_a   = paging_prompt(CPU_KV_PAGE_TOKENS, 0);
    auto       prompt_b   = paging_prompt(CPU_KV_PAGE_TOKENS, 2);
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
        static_cast<void>(decoder.forward_decode_batch(rows));
    });

    // A failed batch must return any pages reserved for earlier rows.
    const auto probe = std::span(prompt_a).first(1);
    expect_logits_and_greedy(decoder.start_request()->forward(probe), standalone.start_request()->forward(probe));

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

void test_paged_prefix_snapshot(Family family) {
    using duckinfer::model::CacheableDecoderRequest;
    const auto decoder      = make_paging_decoder(family, 2);
    const auto prompt       = paging_prompt(CPU_KV_PAGE_TOKENS + 4, 0);
    const auto prefix_count = prompt.size() - 1;
    const auto split        = CPU_KV_PAGE_TOKENS - 1;
    const auto prefix       = std::span(prompt).first(prefix_count);
    const auto suffix       = std::span(prompt).last(1);

    const auto expected = decoder.start_request()->forward(prompt);
    auto       source   = decoder.start_request();
    static_cast<void>(source->forward(prefix));
    const auto & source_cache = dynamic_cast<const CacheableDecoderRequest &>(*source);
    const auto   first        = source_cache.copy_kv_block(0, split);
    const auto   crossing     = source_cache.copy_kv_block(split, prefix_count - split);
    const auto   whole_prefix = source_cache.copy_kv_block(0, prefix_count);
    source.reset();

    // Reuse both of the source's pages for a different prompt before restoring its snapshots.
    static_cast<void>(decoder.start_request()->forward(paging_prompt(prompt.size(), 1)));

    auto   restored = decoder.start_request();
    auto & target   = dynamic_cast<CacheableDecoderRequest &>(*restored);
    target.restore_kv_block(*first, split);
    target.restore_kv_block(*crossing, prefix_count - split);
    expect_logits_and_greedy(restored->forward(suffix), expected);
    restored.reset();

    auto   restored_whole = decoder.start_request();
    auto & whole_target   = dynamic_cast<CacheableDecoderRequest &>(*restored_whole);
    whole_target.restore_kv_block(*whole_prefix, prefix_count);
    expect_logits_and_greedy(restored_whole->forward(suffix), expected);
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

    const std::array rows{ &failing, &healthy };
    const auto       results = runner.advance_decode_batch(rows);
    expect(results.size() == rows.size(), "Decode batch dropped a sampling result");
    const auto & failure = std::get<std::exception_ptr>(results[0]);
    expect(static_cast<bool>(failure), "Decode batch lost the sampling failure");
    try {
        std::rethrow_exception(failure);
    } catch (const std::runtime_error & error) {
        expect(std::string_view(error.what()) == "Decoder produced invalid logits", "Unexpected sampling failure");
    }

    const auto & step = std::get<ModelRunner::GenerationStep>(results[1]);
    expect(step.token_id == 0 && !step.finished, "A sampling failure interrupted another row");
    expect(healthy.advance().finished, "The healthy row did not complete after the batch");
    expect(std::move(healthy).take_tokens() == runner.generate(HEALTHY_PROMPT, 3), "The healthy row changed tokens");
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
            directory.path(), [](const duckinfer::model::FamilyConfig & family) {
                duckinfer::model::llama::require_cpu_support(std::get<duckinfer::model::llama::LlamaConfig>(family));
            });
    } catch (const std::invalid_argument & error) {
        expect(std::string_view(error.what()).find("Llama CPU") != std::string_view::npos,
               "Expected backend-specific Llama config error before opening weights");
        return;
    }
    throw std::runtime_error("Scaled Llama RoPE passed CPU preflight");
}

class PreparedEmbedding final : public duckinfer::BackendTensor {
  public:
    explicit PreparedEmbedding(const duckinfer::model::TensorView & source) : BackendTensor(source) {}
};

class EmbeddingBackend final : public duckinfer::ExecutionBackend {
  public:
    std::unique_ptr<duckinfer::BackendTensor> prepare_tensor(
        const duckinfer::model::TensorView & tensor) const override {
        expect(!prepared_, "Backend tried to prepare more than one tensor");
        expect(tensor.name == duckinfer::ModelRunner::EMBEDDING_WEIGHT_NAME, "Backend prepared a non-embedding tensor");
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
    const duckinfer::ModelRunner runner(std::make_unique<EmbeddingBackend>(), duckinfer::model::Checkpoint(directory));
    expect(runner.has_embedding_weights(), "Backend did not prepare the embedding");
    const auto &                         embedding = runner.embedding_weights();
    constexpr std::array<std::size_t, 2> SHAPE{ 3, 2 };
    expect(std::ranges::equal(embedding.shape(), SHAPE) && embedding.dtype() == duckinfer::model::TensorDType::FP32 &&
               embedding.byte_size() == 24,
           "Backend prepared an unexpected embedding tensor");

    try {
        static_cast<void>(runner.start_request());
    } catch (const std::logic_error & error) {
        expect(std::string_view(error.what()) == "This model runner has no CPU decoder",
               "Unexpected backend-only runner error");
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

    auto       checkpoint = std::make_unique<model::Checkpoint>(directory.path());
    const auto cpu_runner = duckinfer::ModelRunner::for_generation(std::make_unique<EmbeddingBackend>(), *checkpoint,
                                                                   { .kind = model::DeviceKind::Cpu });
    const duckinfer::ModelRunner auto_runner(*checkpoint, { .kind = model::DeviceKind::Auto });
    checkpoint.reset();

    constexpr std::array<std::uint32_t, 2> PROMPT{ 0, 0 };
    // The tied Qwen2 head picks 0. Llama's separate head gives token 2 twice the score.
    const std::uint32_t                    expected_token = family == Family::Qwen2 ? 0 : 2;
    expect(cpu_runner.has_embedding_weights(), "The CPU generation runner did not prepare its backend embedding");
    expect(cpu_runner.generate(PROMPT, 1) == std::vector{ expected_token },
           "The CPU generation runner used the wrong decoder weights");
    expect(auto_runner.generate(PROMPT, 1) == std::vector{ expected_token },
           "The automatically selected decoder used the wrong decoder weights");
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
        expect(std::string_view(error.what()).starts_with("Device 'cuda:4294967295' is unavailable for inference"),
               "The constructor did not report the unavailable CUDA device");
        return;
    }
    throw std::runtime_error("The constructor accepted an unavailable CUDA device");
}

void test_runner_generation(Family family) {
    const duckinfer::test::TemporaryDirectory directory;
    write_checkpoint(directory.path(), family);
    const duckinfer::ModelRunner           runner{ duckinfer::model::Checkpoint(directory.path(),
                                                                                duckinfer::require_cpu_support) };
    constexpr std::array<std::uint32_t, 2> PROMPT{ 0, 1 };
    expect(runner.generate(PROMPT, 2) == std::vector<std::uint32_t>{ 1 }, "Generation did not stop on EOS");
    expect(runner.is_eos_token(1) && !runner.is_eos_token(0), "Runner did not expose the checkpoint EOS token");

    constexpr std::array<std::uint32_t, 1> FIRST_TOKEN{ 0 };
    expect(runner.generate(FIRST_TOKEN, 1).size() == 1, "Generation did not observe the token budget");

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
        expect(std::string_view(error.what()).find("lm_head.weight") != std::string_view::npos,
               "Expected a tensor validation error for the missing output head");
        return;
    }
    throw std::runtime_error("An untied Llama checkpoint passed without an output head");
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        const std::span arguments(argv, static_cast<std::size_t>(argc));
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
        test_decode_batch(Family::Qwen2);
        test_decode_batch(Family::Llama);
        test_paged_decode_and_retirement(Family::Qwen2);
        test_paged_decode_and_retirement(Family::Llama);
        test_paged_batch_capacity_rollback();
        test_paged_prefix_snapshot(Family::Qwen2);
        test_paged_prefix_snapshot(Family::Llama);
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
