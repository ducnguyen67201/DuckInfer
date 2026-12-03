#include "cli/inspect_checkpoint.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <ios>
#include <iostream>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

namespace {

namespace fs = std::filesystem;
using Json   = nlohmann::json;
using duckinfer::cli::inspect_checkpoint;
using namespace std::string_view_literals;

constexpr std::string_view EMBEDDING_NAME  = "model.embed_tokens.weight";
constexpr std::string_view FINAL_NORM_NAME = "model.norm.weight";
constexpr std::string_view INPUT_NORM_NAME = "model.layers.0.input_layernorm.weight";

class TemporaryDirectory {
  public:
    TemporaryDirectory() {
        const auto         base = fs::temp_directory_path();
        std::random_device suffix;
        for (int attempt = 0; attempt < 16; ++attempt) {
            path_ = base / ("duckinfer-inspect-" + std::to_string(suffix()));
            if (fs::create_directory(path_)) {
                return;
            }
        }
        throw std::runtime_error("Could not create a unique checkpoint test directory");
    }

    TemporaryDirectory(const TemporaryDirectory &)             = delete;
    TemporaryDirectory & operator=(const TemporaryDirectory &) = delete;

    ~TemporaryDirectory() {
        std::error_code error;
        fs::remove_all(path_, error);
    }

    const fs::path & path() const { return path_; }

  private:
    fs::path path_;
};

void expect(bool condition, std::string_view message) {
    if (!condition) {
        throw std::runtime_error(std::string(message));
    }
}

void write_file(const fs::path & path, std::string_view contents) {
    std::ofstream file(path, std::ios::binary);
    file << contents;
    file.close();
    expect(static_cast<bool>(file), "Could not write checkpoint fixture file");
}

void write_weights(const fs::path & path) {
    auto        header = Json::object();
    std::string data;
    const auto  add_tensor = [&](std::string_view name, std::initializer_list<std::size_t> shape, const char * dtype,
                                std::string_view values) {
        const auto begin = data.size();
        data += values;
        header[name] = {
            { "shape",        shape                  },
            { "dtype",        dtype                  },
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

void expect_rejected(const fs::path & directory, std::string_view diagnostic) {
    std::ostringstream output;
    try {
        inspect_checkpoint(directory, output);
    } catch (const std::runtime_error & error) {
        expect(std::string_view(error.what()).find(diagnostic) != std::string_view::npos,
               "Unexpected diagnostic: " + std::string(error.what()));
        expect(output.str().empty(), "Inspector emitted output for a rejected checkpoint");
        return;
    }
    throw std::runtime_error("Inspector accepted a checkpoint expected to fail with: " + std::string(diagnostic));
}

void expect_tensor(const Json &     tensors,
                   std::string_view name,
                   std::string_view dtype,
                   const Json &     shape,
                   const Json &     samples) {
    const auto tensor = std::ranges::find_if(tensors, [name](const Json & entry) { return entry.at("name") == name; });
    expect(tensor != tensors.end(), "Inspector missed tensor " + std::string(name));
    expect(tensor->at("dtype") == dtype && tensor->at("shape") == shape && tensor->at("samples") == samples,
           "Unexpected metadata or sample values for tensor " + std::string(name));
}

}  // namespace

int main() {
    try {
        const TemporaryDirectory directory;
        const auto               config_path  = directory.path() / "config.json";
        const auto               weights_path = directory.path() / "model.safetensors";

        expect_rejected(directory.path(), "Could not open checkpoint config");
        write_file(config_path, "{");
        expect_rejected(directory.path(), "Invalid checkpoint config");
        write_file(config_path, R"({"model_type":"unknown"})");
        expect_rejected(directory.path(), "Unsupported model_type 'unknown'");

        const Json config{
            { "model_type",              "qwen2"    },
            { "torch_dtype",             "bfloat16" },
            { "hidden_size",             1          },
            { "intermediate_size",       1          },
            { "num_hidden_layers",       1          },
            { "num_attention_heads",     1          },
            { "num_key_value_heads",     1          },
            { "vocab_size",              3          },
            { "max_position_embeddings", 8          },
            { "rms_norm_eps",            1e-6       },
            { "rope_theta",              10'000.0   },
            { "tie_word_embeddings",     true       },
        };
        write_file(config_path, config.dump());
        expect_rejected(directory.path(), "Could not open the file");
        write_file(weights_path, "bad");
        expect_rejected(directory.path(), "Invalid file length");
        write_weights(weights_path);

        std::ostringstream output;
        inspect_checkpoint(directory.path(), output);
        const auto report = Json::parse(output.str());
        expect(report.at("config") == config, "Inspection config differs from the fixture");
        const auto & tensors = report.at("tensors");
        expect(tensors.is_array() && tensors.size() == 14, "Expected 14 tensors in the inspection report");
        expect_tensor(tensors, EMBEDDING_NAME, "BF16", Json::array({ 3, 1 }), Json::array({ 1.0, -2.0, 0.5 }));
        expect_tensor(tensors, FINAL_NORM_NAME, "F16", Json::array({ 1 }), Json::array({ 2.0, 2.0, 2.0 }));
        expect_tensor(tensors, INPUT_NORM_NAME, "F32", Json::array({ 1 }), Json::array({ -3.0, -3.0, -3.0 }));
        return EXIT_SUCCESS;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
