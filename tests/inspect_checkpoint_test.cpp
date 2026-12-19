#include "cli/inspect_checkpoint.hpp"

#include "checkpoint_fixture.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

namespace {

namespace fs = std::filesystem;
using Json   = nlohmann::json;
using duckinfer::cli::inspect_checkpoint;
using duckinfer::cli::inspect_pipeline_metadata;
using duckinfer::test::EMBEDDING_NAME;
using duckinfer::test::expect;
using duckinfer::test::FINAL_NORM_NAME;
using duckinfer::test::INPUT_NORM_NAME;
using duckinfer::test::qwen2_config;
using duckinfer::test::TemporaryDirectory;
using duckinfer::test::write_file;
using duckinfer::test::write_qwen2_weights;

void expect_rejected(
    const fs::path & directory,
    std::string_view diagnostic,
    void (*inspect)(const fs::path &, std::ostream &) = inspect_checkpoint
) {
    std::ostringstream output;
    try {
        inspect(directory, output);
    } catch (const std::runtime_error & error) {
        expect(
            std::string_view(error.what()).find(diagnostic) != std::string_view::npos,
            "Unexpected diagnostic: " + std::string(error.what())
        );
        expect(output.str().empty(), "Inspector emitted output for a rejected checkpoint");
        return;
    }
    throw std::runtime_error(
        "Inspector accepted a checkpoint expected to fail with: " + std::string(diagnostic)
    );
}

Json write_h3_fixture(const fs::path & root) {
    Json       index{ { "_class_name", "MiniMaxH3ModularPipeline" },
                      { "_blocks_class_name", "MiniMaxH3Blocks" } };
    const auto add = [&](const std::string & name,
                         const std::string & library,
                         const std::string & type,
                         const std::string & file,
                         const Json &        config) {
        fs::create_directory(root / name);
        write_file(root / name / file, config.dump());
        const Json options = {
            { "subfolder", name },
            { "type_hint", { library, type } },
            { "variant", nullptr },
            { "revision", nullptr },
            { "pretrained_model_name_or_path", "MiniMaxAI/MiniMax-H3" },
        };
        index[name] = Json::array({ library, type, options });
    };
    add("text_encoder",
        "transformers",
        "Qwen3VLForConditionalGeneration",
        "config.json",
        { { "model_type", "qwen3_vl" }, { "architectures", { "Qwen3VLForConditionalGeneration" } } }
    );
    add("tokenizer",
        "transformers",
        "Qwen2TokenizerFast",
        "tokenizer_config.json",
        { { "tokenizer_class", "Qwen2Tokenizer" } });
    add("processor",
        "transformers",
        "Qwen3VLProcessor",
        "preprocessor_config.json",
        { { "processor_class", "Qwen3VLProcessor" } });
    const auto add_diffusers = [&](const std::string & name,
                                   const std::string & type,
                                   const std::string & file = "config.json") {
        add(name, "diffusers", type, file, { { "_class_name", type } });
    };
    add_diffusers("vae", "AutoencoderKLMiniMaxH3");
    add_diffusers("audio_vae", "AutoencoderKLMiniMaxH3Audio");
    add_diffusers("transformer", "MiniMaxH3Transformer3DModel");
    add_diffusers("transformer_ref", "MiniMaxH3Transformer3DModel");
    add_diffusers("scheduler", "MiniMaxH3Scheduler", "scheduler_config.json");
    add_diffusers("audio_scheduler", "MiniMaxH3Scheduler", "scheduler_config.json");
    write_file(root / "model_index.json", index.dump());
    return index;
}

void test_pipeline_report() {
    const TemporaryDirectory snapshot;
    const auto &             root = snapshot.path();
    write_h3_fixture(root);
    std::ostringstream out;
    inspect_pipeline_metadata(root, out);
    const auto report = Json::parse(out.str());
    expect(
        report.at("pipeline") == "MiniMaxH3ModularPipeline" &&
            report.at("weights_verified") == false && report.at("inference_supported") == false,
        "Incorrect pipeline capabilities"
    );
    expect(
        report.at("components").size() == 9 &&
            report.at("components").at("transformer_ref").at("config") ==
                "transformer_ref/config.json",
        "Missing reference branch"
    );
}

void test_pipeline_declarations() {
    const TemporaryDirectory snapshot;
    const auto &             root   = snapshot.path();
    const auto               index  = write_h3_fixture(root);
    const auto               reject = [&](const Json & bad, std::string_view diagnostic) {
        write_file(root / "model_index.json", bad.dump());
        expect_rejected(root, diagnostic, inspect_pipeline_metadata);
    };
    auto bad           = index;
    bad["_class_name"] = "Unknown";
    reject(bad, "Unknown");
    bad = index;
    bad.erase("_blocks_class_name");
    reject(bad, "_blocks_class_name");
    bad["_blocks_class_name"] = "WrongBlocks";
    reject(bad, "_blocks_class_name");
    bad["_blocks_class_name"] = Json::array();
    reject(bad, "_blocks_class_name");
    bad          = index;
    bad["extra"] = bad["vae"];
    reject(bad, "extra");
    bad = index;
    bad.erase("processor");
    reject(bad, "processor");
    bad                 = index;
    bad["audio_vae"][1] = "Wrong";
    reject(bad, "audio_vae/config.json");
    bad                                 = index;
    bad["tokenizer"][2]["type_hint"][0] = "unknown";
    reject(bad, "tokenizer");
    bad                              = index;
    bad["transformer"][2]["variant"] = "other";
    reject(bad, "variant");
    bad              = index;
    bad["scheduler"] = Json::array({ "diffusers", "MiniMaxH3Scheduler" });
    reject(bad, "scheduler");
    for (auto folder : { "../vae", "/vae", "transformer", R"(..\vae)" }) {
        bad                                    = index;
        bad["transformer_ref"][2]["subfolder"] = folder;
        reject(bad, "transformer_ref");
    }
}

void test_pipeline_config() {
    const TemporaryDirectory snapshot;
    const auto &             root = snapshot.path();
    write_h3_fixture(root);
    const auto audio = root / "audio_vae/config.json";
    write_file(audio, "{");
    expect_rejected(root, "Invalid JSON", inspect_pipeline_metadata);
    write_file(audio, R"({"_class_name":"AutoencoderKLMiniMaxH3"})");
    expect_rejected(root, "audio_vae/config.json", inspect_pipeline_metadata);
    fs::remove(audio);
    expect_rejected(root, "audio_vae/config.json", inspect_pipeline_metadata);
}

void test_pipeline_metadata_size_limit() {
    const TemporaryDirectory snapshot;
    const auto &             root = snapshot.path();
    write_h3_fixture(root);
    const auto            audio   = root / "audio_vae/config.json";
    // Whitespace keeps the JSON valid on either side of the byte limit.
    constexpr std::size_t ONE_MIB = 1U << 20U;
    std::string           config  = R"({"_class_name":"AutoencoderKLMiniMaxH3Audio"})";
    config.resize(ONE_MIB, ' ');
    write_file(audio, config);
    std::ostringstream out;
    inspect_pipeline_metadata(root, out);
    expect(!out.str().empty(), "Expected a report at the metadata size limit");
    write_file(audio, config + " ");
    expect_rejected(root, "size limit", inspect_pipeline_metadata);
}

bool symlinks_unavailable(const std::error_code & error) {
#ifdef _WIN32
    // Windows can return ERROR_PRIVILEGE_NOT_HELD separately from permission_denied.
    constexpr int MISSING_PRIVILEGE = 1314;
    if (error.category() == std::system_category() && error.value() == MISSING_PRIVILEGE) {
        return true;
    }
#endif
    return error == std::errc::operation_not_permitted || error == std::errc::permission_denied ||
           error == std::errc::operation_not_supported ||
           error == std::errc::function_not_supported;
}

void test_pipeline_symlink() {
    const TemporaryDirectory snapshot;
    const TemporaryDirectory outside;
    const auto &             root = snapshot.path();
    write_h3_fixture(root);
    fs::rename(root / "audio_vae/config.json", outside.path() / "config.json");
    fs::remove(root / "audio_vae");
    std::error_code error;
    fs::create_directory_symlink(outside.path(), root / "audio_vae", error);
    if (symlinks_unavailable(error)) {
        std::cerr << "Skipping directory symlink check: " << error.message() << '\n';
        return;
    }
    expect(!error, "Could not create directory symlink: " + error.message());
    expect_rejected(root, "audio_vae/config.json", inspect_pipeline_metadata);
}

void expect_tensor(
    const Json &     tensors,
    std::string_view name,
    std::string_view dtype,
    const Json &     shape,
    const Json &     samples
) {
    const auto tensor = std::ranges::find_if(tensors, [name](const Json & entry) {
        return entry.at("name") == name;
    });
    expect(tensor != tensors.end(), "Inspector missed tensor " + std::string(name));
    expect(
        tensor->at("dtype") == dtype && tensor->at("shape") == shape &&
            tensor->at("samples") == samples,
        "Unexpected metadata or sample values for tensor " + std::string(name)
    );
}

void expect_qwen2_tensors(const Json & tensors) {
    expect(
        tensors.is_array() && tensors.size() == 14,
        "Expected 14 tensors in the inspection report"
    );
    expect_tensor(
        tensors,
        EMBEDDING_NAME,
        "BF16",
        Json::array({ 3, 1 }),
        Json::array({ 1.0, -2.0, 0.5 })
    );
    expect_tensor(
        tensors,
        FINAL_NORM_NAME,
        "F16",
        Json::array({ 1 }),
        Json::array({ 2.0, 2.0, 2.0 })
    );
    expect_tensor(
        tensors,
        INPUT_NORM_NAME,
        "F32",
        Json::array({ 1 }),
        Json::array({ -3.0, -3.0, -3.0 })
    );
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        if (argc == 3 && std::string_view(argv[1]) == "--write-h3-fixture") {
            expect(fs::is_empty(argv[2]), "H3 fixture requires an empty destination");
            write_h3_fixture(argv[2]);
            return EXIT_SUCCESS;
        }
        test_pipeline_report();
        test_pipeline_declarations();
        test_pipeline_config();
        test_pipeline_metadata_size_limit();
        test_pipeline_symlink();
        const TemporaryDirectory directory;
        const auto               config_path  = directory.path() / "config.json";
        const auto               weights_path = directory.path() / "model.safetensors";

        expect_rejected(directory.path(), "Could not open checkpoint config");
        write_file(config_path, "{");
        expect_rejected(directory.path(), "Invalid checkpoint config");
        write_file(config_path, R"({"model_type":"unknown"})");
        expect_rejected(directory.path(), "Unsupported model_type 'unknown'");

        const Json config = qwen2_config();
        write_file(config_path, config.dump());
        expect_rejected(directory.path(), "Could not open the file");
        write_file(weights_path, "bad");
        expect_rejected(directory.path(), "Invalid file length");
        write_qwen2_weights(weights_path);

        std::ostringstream output;
        inspect_checkpoint(directory.path(), output);
        const auto report = Json::parse(output.str());
        expect(report.at("config") == config, "Inspection config differs from the fixture");
        expect_qwen2_tensors(report.at("tensors"));
        return EXIT_SUCCESS;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
