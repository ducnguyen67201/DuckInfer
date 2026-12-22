#include "checkpoint_fixture.hpp"
#include "h3/text_fixture.hpp"
#include "model/qwen3_vl/text_encoder.hpp"
#include "model/tensor_index.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace fs = std::filesystem;
using duckinfer::model::h3::PromptFeatures;
using duckinfer::model::h3::PromptTokens;
using duckinfer::model::h3::Qwen3VLTextEncoder;
using duckinfer::test::expect;
using duckinfer::test::TemporaryDirectory;
using duckinfer::test::write_file;
using Reference = std::array<float, 24>;

PromptTokens reference_prompt() {
    return { { 2, 7, 31 }, { 1, 1, 1 }, { 0, 0, 0 } };
}

// Transformers 4.57.6 Qwen3VLTextModel, eager FP32 CPU, fixture BF16 weights.
// Forward hooks recorded the decoder block outputs before the model's final RMSNorm.
constexpr Reference BLOCK_0_HEAD_128{
    -1.1388465166F, 0.6687231660F,  -0.2543244064F, 0.2975220084F,  -0.1973070949F, -0.8530994654F,
    0.2657293379F,  -0.3462465107F, 0.2684520781F,  -0.2337424755F, -0.7235082388F, 0.1356948465F,
    -0.2656776309F, -0.2866345048F, -0.8412914276F, -1.0381153822F, 0.7290421128F,  0.8250291944F,
    -0.6383985281F, 0.6807911396F,  -0.4982907176F, -0.7716851234F, 0.6307471991F,  -0.8707708120F,
};

constexpr Reference TINY_STACK{
    -0.4605047703F, 0.1868841201F,  -0.0234869700F, 0.4111902416F,  -0.4327999651F, -0.8654360771F,
    0.6246425509F,  -0.1129274219F, 0.5901661515F,  -0.8225603104F, -0.4147939384F, -0.1734711528F,
    -0.5842209458F, -0.3652942479F, -0.6562662125F, -0.8503143191F, 0.9039999247F,  0.1573053449F,
    -0.2489747852F, 0.4303057790F,  -0.6691823006F, -0.8152028918F, 0.6050297022F,  -0.6741172671F,
};

constexpr Reference BLOCK_50_INPUT{
    0.2484388649F,  -0.3181314468F, -0.8992401361F, 0.4799797535F,  0.2905796766F,  -0.3679890633F,
    0.3829616606F,  -0.4387369156F, 1.0477584600F,  -0.9352921247F, -1.1242003441F, -0.2585356236F,
    -0.2099779844F, -0.1673812270F, -0.9156599045F, -1.1056803465F, 1.2859606743F,  -0.1213881299F,
    -1.0245648623F, 0.4354475439F,  0.0103053283F,  -0.8965854645F, 0.3274861276F,  -0.8961313367F,
};

void compare(
    const std::string &    stage,
    const PromptFeatures & features,
    const Reference &      reference,
    float                  tolerance
) {
    expect(
        features.count == 3 && features.width == 8 && features.values.size() == reference.size(),
        stage + " expected three rows of eight features"
    );
    auto  first   = reference.size();
    float maximum = 0;
    for (std::size_t i = 0; i < reference.size(); ++i) {
        const auto actual = features.values[i];
        const auto error  = std::isfinite(actual) ? std::abs(actual - reference[i]) :
                                                    std::numeric_limits<float>::infinity();
        if (error > tolerance && first == reference.size()) {
            first = i;
        }
        maximum = std::max(maximum, error);
    }
    if (first != reference.size()) {
        std::ostringstream message;
        message << stage << " mismatch at index " << first << ", got " << features.values[first]
                << ", expected " << reference[first] << ", max absolute error " << maximum;
        throw std::runtime_error(message.str());
    }
}

void test_reference_outputs(const fs::path & root) {
    const auto single = root / "single";
    h3_fixture::write_text_stack(single, 1, 128);
    compare(
        "block 0",
        Qwen3VLTextEncoder(single, 8192).encode(reference_prompt(), {}),
        BLOCK_0_HEAD_128,
        1e-5F
    );

    const auto tiny = root / "tiny";
    h3_fixture::write_text(tiny);
    Qwen3VLTextEncoder encoder(tiny, 512);
    compare("two blocks", encoder.encode(reference_prompt(), {}), TINY_STACK, 2e-6F);

    const auto first = encoder.encode({ { 2 }, { 1 }, { 0 } }, {});
    expect(first.count == 1 && first.width == 8 && first.values.size() == 8, "Invalid single row");
    for (std::size_t i = 0; i < first.width; ++i) {
        expect(
            std::abs(first.values[i] - TINY_STACK[i]) <= 2e-6F,
            "Future tokens changed the prefix"
        );
    }

    const auto full = root / "full";
    h3_fixture::write_text_stack(full, 64, 4);
    compare(
        "block 50 input",
        Qwen3VLTextEncoder(full, 512).encode(reference_prompt(), {}),
        BLOCK_50_INPUT,
        2e-5F
    );
}

template <typename Error, typename Action>
void expect_rejected(Action action, std::string_view reason) {
    try {
        action();
    } catch (const Error & error) {
        expect(std::string_view(error.what()).find(reason) != std::string_view::npos, error.what());
        return;
    }
    throw std::runtime_error("Expected rejection for " + std::string(reason));
}

void test_prompt_and_stop(const fs::path & dir) {
    h3_fixture::write_text(dir);
    Qwen3VLTextEncoder encoder(dir, 512);
    const auto         reject = [&](const PromptTokens & prompt) {
        expect_rejected<std::invalid_argument>(
            [&] {
                encoder.encode(prompt, {});
            },
            "Qwen3-VL"
        );
    };
    reject({});
    reject({ { 32 }, { 1 }, { 0 } });
    reject({ { 1 }, {}, { 0 } });
    reject({ { 1 }, { 1 }, {} });
    reject({ { 1 }, { 0 }, { 0 } });
    reject({ { 1 }, { 1 }, { 1 } });
    reject({ std::vector<std::uint32_t>(257),
             std::vector<std::uint8_t>(257, 1),
             std::vector<std::uint8_t>(257) });

    std::stop_source stopped;
    stopped.request_stop();
    expect_rejected<std::runtime_error>(
        [&] {
            encoder.encode(reference_prompt(), stopped.get_token());
        },
        "cancel"
    );
    compare("reuse after cancellation", encoder.encode(reference_prompt(), {}), TINY_STACK, 2e-6F);
    expect_rejected<std::runtime_error>(
        [&] {
            Qwen3VLTextEncoder(dir, 511).encode(reference_prompt(), {});
        },
        "limit"
    );
}

void test_invalid_config_and_weights(const fs::path & dir) {
    h3_fixture::write_text(dir);
    const auto reject_setting = [&](std::string_view key, const duckinfer::test::Json & value) {
        auto config                = h3_fixture::text_config(2, 4);
        config["text_config"][key] = value;
        write_file(dir / "config.json", config.dump());
        expect_rejected<std::invalid_argument>(
            [&] {
                (void) Qwen3VLTextEncoder(dir, 512);
            },
            "Qwen3-VL"
        );
    };
    reject_setting("head_dim", 3);
    reject_setting("num_key_value_heads", 0);
    reject_setting("num_key_value_heads", 3);
    reject_setting("hidden_size", -1);
    reject_setting("rms_norm_eps", 0);
    reject_setting("rope_theta", 0);
    reject_setting("attention_bias", true);
    reject_setting("rope_scaling", { { "rope_type", "linear" } });

    auto overflow = h3_fixture::text_config(2, 4);
    overflow["text_config"]["num_attention_heads"] =
        std::numeric_limits<std::size_t>::max() / 2 + 1;
    write_file(dir / "config.json", overflow.dump());
    expect_rejected<std::invalid_argument>(
        [&] {
            (void) Qwen3VLTextEncoder(dir, 512);
        },
        "overflow"
    );

    write_file(dir / "config.json", h3_fixture::text_config(2, 128).dump());
    expect_rejected<std::runtime_error>(
        [&] {
            Qwen3VLTextEncoder(dir, 512).encode(reference_prompt(), {});
        },
        "q_proj"
    );

    write_file(dir / "config.json", h3_fixture::text_config(3, 4).dump());
    expect_rejected<std::runtime_error>(
        [&] {
            Qwen3VLTextEncoder(dir, 512).encode(reference_prompt(), {});
        },
        "layers.2.input_layernorm"
    );

    write_file(dir / "config.json", h3_fixture::text_config(2, 4).dump());
    const auto tensor = duckinfer::model::read_tensor_index(dir).tensors.at(
        "model.language_model.layers.0.self_attn.q_norm.weight"
    );
    std::fstream shard(dir / tensor.shard, std::ios::binary | std::ios::in | std::ios::out);
    shard.seekp(static_cast<std::streamoff>(tensor.file_offset));
    shard.write("\xc0\x7f", 2);
    shard.close();
    expect(static_cast<bool>(shard), "Could not inject a BF16 NaN");
    expect_rejected<std::runtime_error>(
        [&] {
            Qwen3VLTextEncoder(dir, 512).encode(reference_prompt(), {});
        },
        "Nonfinite"
    );
}

}  // namespace

int main() {
    try {
        const TemporaryDirectory directory;
        test_reference_outputs(directory.path());
        test_prompt_and_stop(directory.path() / "prompt");
        test_invalid_config_and_weights(directory.path() / "invalid");
        return EXIT_SUCCESS;
    } catch (const std::exception & error) {
        std::cerr << "H3 text encoder test failed: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
