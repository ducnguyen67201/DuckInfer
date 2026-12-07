#include "backend/execution_backend.hpp"
#include "checkpoint_fixture.hpp"
#include "engine/model_runner.hpp"
#include "model/cacheable_decoder_request.hpp"
#include "model/checkpoint.hpp"
#include "model/decoder_model.hpp"
#include "model/device.hpp"
#include "model/family_config.hpp"
#include "model/llama/llama_config.hpp"
#include "model/llama/llama_model.hpp"
#include "model/qwen2/qwen2_config.hpp"
#include "model/qwen2/qwen2_model.hpp"
#include "model/safetensors.hpp"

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

void write_checkpoint(const std::filesystem::path & directory, Family family, std::string_view omitted_tensor = {}) {
    duckinfer::test::write_file(directory / "config.json", decoder_config(family).dump());

    auto        header = Json::object();
    std::string payload;
    const auto  add_tensor = [&](std::string_view name, std::initializer_list<std::size_t> shape,
                                std::initializer_list<float> data) {
        if (name == omitted_tensor) {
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
    add_tensor("model.embed_tokens.weight", { 3, 2 }, { 1, 0, 0, 1, -1, 0 });
    add_tensor("model.norm.weight", { 2 }, { 1, 1 });
    add_tensor("model.layers.0.input_layernorm.weight", { 2 }, { 1, 1 });
    add_tensor("model.layers.0.post_attention_layernorm.weight", { 2 }, { 1, 1 });
    if (family == Family::Qwen2) {
        for (const auto * name : { "q_proj", "k_proj", "v_proj" }) {
            add_tensor(std::string("model.layers.0.self_attn.") + name + ".bias", { 2 }, { 0, 0 });
        }
    } else {
        add_tensor("lm_head.weight", { 3, 2 }, { 1, 0, 0, 1, 2, 0 });
    }
    add_tensor("model.layers.0.self_attn.q_proj.weight", { 2, 2 }, { 0, 0, 0, 0 });
    add_tensor("model.layers.0.self_attn.k_proj.weight", { 2, 2 }, { 0, 0, 0, 0 });
    add_tensor("model.layers.0.self_attn.v_proj.weight", { 2, 2 }, { 1, 0, 0, 1 });
    add_tensor("model.layers.0.self_attn.o_proj.weight", { 2, 2 }, { 1, 0, 0, 1 });
    add_tensor("model.layers.0.mlp.gate_proj.weight", { 1, 2 }, { 0, 0 });
    add_tensor("model.layers.0.mlp.up_proj.weight", { 1, 2 }, { 0, 0 });
    add_tensor("model.layers.0.mlp.down_proj.weight", { 2, 1 }, { 0, 0 });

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
    write_checkpoint(directory.path(), Family::Llama, "lm_head.weight");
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
