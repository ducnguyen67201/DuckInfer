#include "cli/inspect_checkpoint.hpp"

#include "checkpoint_fixture.hpp"

#include <algorithm>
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

namespace {

namespace fs = std::filesystem;
using Json   = nlohmann::json;
using duckinfer::cli::inspect_checkpoint;
using duckinfer::test::EMBEDDING_NAME;
using duckinfer::test::expect;
using duckinfer::test::FINAL_NORM_NAME;
using duckinfer::test::INPUT_NORM_NAME;
using duckinfer::test::qwen2_config;
using duckinfer::test::TemporaryDirectory;
using duckinfer::test::write_file;
using duckinfer::test::write_qwen2_weights;

void expect_rejected(const fs::path & directory, std::string_view diagnostic) {
    std::ostringstream output;
    try {
        inspect_checkpoint(directory, output);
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
        const auto & tensors = report.at("tensors");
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
        return EXIT_SUCCESS;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
