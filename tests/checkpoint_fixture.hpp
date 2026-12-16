#ifndef DUCKINFER_TEST_CHECKPOINT_FIXTURE_HPP
#define DUCKINFER_TEST_CHECKPOINT_FIXTURE_HPP

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <ios>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

namespace duckinfer::test {

// Shared JSON type and tensor names for tests that build a tiny local Qwen2 checkpoint.
using Json = nlohmann::json;

inline constexpr std::string_view EMBEDDING_NAME  = "model.embed_tokens.weight";
inline constexpr std::string_view FINAL_NORM_NAME = "model.norm.weight";
inline constexpr std::string_view INPUT_NORM_NAME = "model.layers.0.input_layernorm.weight";

// Create an isolated directory and clean up its contents when the owner leaves scope.
class TemporaryDirectory {
  public:
    TemporaryDirectory() {
        const auto         base = std::filesystem::temp_directory_path();
        std::random_device suffix;
        for (int attempt = 0; attempt < 16; ++attempt) {
            path_ = base / ("duckinfer-checkpoint-test-" + std::to_string(suffix()));
            if (std::filesystem::create_directory(path_)) {
                return;
            }
        }
        throw std::runtime_error("Could not create a unique checkpoint test directory");
    }

    TemporaryDirectory(const TemporaryDirectory &)             = delete;
    TemporaryDirectory & operator=(const TemporaryDirectory &) = delete;

    ~TemporaryDirectory() {
        std::error_code error;
        std::filesystem::remove_all(path_, error);
    }

    const std::filesystem::path & path() const { return path_; }

  private:
    std::filesystem::path path_;
};

inline void expect(bool condition, std::string_view message) {
    if (!condition) {
        throw std::runtime_error(std::string(message));
    }
}

inline void write_file(const std::filesystem::path & path, std::string_view contents) {
    std::ofstream file(path, std::ios::binary);
    file << contents;
    file.close();
    expect(static_cast<bool>(file), "Could not write checkpoint fixture file");
}

// Pair a single-layer config with known BF16, FP16 and FP32 values for loader tests.
inline Json qwen2_config() {
    return Json{
        { "model_type", "qwen2" },
        { "torch_dtype", "bfloat16" },
        { "hidden_size", 1 },
        { "intermediate_size", 1 },
        { "num_hidden_layers", 1 },
        { "num_attention_heads", 1 },
        { "num_key_value_heads", 1 },
        { "vocab_size", 3 },
        { "max_position_embeddings", 8 },
        { "rms_norm_eps", 1e-6 },
        { "rope_theta", 10'000.0 },
        { "tie_word_embeddings", true },
    };
}

inline void write_qwen2_weights(const std::filesystem::path & path) {
    using std::string_view_literals::operator""sv;

    auto        header = Json::object();
    std::string data;
    const auto  add_tensor = [&](std::string_view                   name,
                                std::initializer_list<std::size_t> shape,
                                const char *                       dtype,
                                std::string_view                   values) {
        const auto begin = data.size();
        data += values;
        header[name] = {
            { "shape", shape },
            { "dtype", dtype },
            { "data_offsets", { begin, data.size() } },
        };
    };

    add_tensor(EMBEDDING_NAME, { 3, 1 }, "BF16", "\x80\x3f\x00\xc0\x00\x3f"sv);
    add_tensor(FINAL_NORM_NAME, { 1 }, "F16", "\x00\x40"sv);
    add_tensor(INPUT_NORM_NAME, { 1 }, "F32", "\x00\x00\x40\xc0"sv);

    for (const auto * name : {
             "post_attention_layernorm.weight",
             "self_attn.q_proj.bias",
             "self_attn.k_proj.bias",
             "self_attn.v_proj.bias",
         }) {
        add_tensor(std::string("model.layers.0.") + name, { 1 }, "BF16", "\x80\x3f"sv);
    }
    for (const auto * name : {
             "self_attn.q_proj.weight",
             "self_attn.k_proj.weight",
             "self_attn.v_proj.weight",
             "self_attn.o_proj.weight",
             "mlp.gate_proj.weight",
             "mlp.up_proj.weight",
             "mlp.down_proj.weight",
         }) {
        add_tensor(std::string("model.layers.0.") + name, { 1, 1 }, "BF16", "\x80\x3f"sv);
    }

    const auto    json = header.dump();
    std::string   file;
    std::uint64_t length = json.size();
    for (std::size_t byte = 0; byte < sizeof(length); ++byte) {
        file.push_back(static_cast<char>(length & 0xffU));
        length >>= 8U;
    }
    file += json;
    file += data;
    write_file(path, file);
}

}  // namespace duckinfer::test

#endif  // DUCKINFER_TEST_CHECKPOINT_FIXTURE_HPP
