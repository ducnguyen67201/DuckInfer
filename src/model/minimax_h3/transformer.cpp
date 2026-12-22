#include "model/minimax_h3/transformer.hpp"

#include "model/cpu/cpu_ops.hpp"
#include "model/cpu/normalization.hpp"
#include "model/dense_decoder_config.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <nlohmann/json.hpp>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace duckinfer::model::h3 {
namespace {

using cpu::matrix_size;
using Json = nlohmann::json;

constexpr std::uint8_t VIDEO = 0;
constexpr std::uint8_t TEXT  = 1;
constexpr std::uint8_t AUDIO = 2;

void check_stop(const std::stop_token & stop) {
    if (stop.stop_requested()) {
        throw std::runtime_error("H3 transformer cancelled");
    }
}

void require_finite(std::span<const float> values, std::string_view stage) {
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (!std::isfinite(values[i])) {
            throw std::runtime_error(
                "Nonfinite H3 " + std::string(stage) + " value at " + std::to_string(i)
            );
        }
    }
}

void require_rows(const Rows & rows, std::size_t width, std::string_view name) {
    if (!rows.count || rows.width != width ||
        rows.values.size() != matrix_size(rows.count, width)) {
        throw std::invalid_argument("Invalid H3 " + std::string(name) + " shape");
    }
    require_finite(rows.values, name);
}

void require_layout(const Layout & layout, std::size_t text, std::size_t audio, std::size_t video) {
    const auto count = layout.tags.size();
    if (layout.positions.size() != count || text > count || audio > count - text ||
        video != count - text - audio) {
        throw std::invalid_argument("Invalid H3 packed sequence length");
    }
    for (std::size_t i = 0; i < count; ++i) {
        const auto tag = i < text ? TEXT : (i < text + audio ? AUDIO : VIDEO);
        if (layout.tags[i] != tag) {
            throw std::invalid_argument("Expected H3 text, audio, video tag order");
        }
        for (const auto coord : layout.positions[i]) {
            if (!std::isfinite(coord) || std::abs(coord) > std::numeric_limits<float>::max()) {
                throw std::invalid_argument("Invalid H3 rotary coordinate");
            }
        }
    }
}

void require_shape(
    const WeightStore &                store,
    const std::string &                name,
    std::initializer_list<std::size_t> shape
) {
    const auto & tensors = store.index().tensors;
    const auto   tensor  = tensors.find(name);
    if (tensor == tensors.end() || !std::ranges::equal(tensor->second.shape, shape)) {
        throw std::runtime_error("Missing or misshaped H3 tensor '" + name + "'");
    }
}

float silu(float value) {
    return value / (1.0F + std::exp(-value));
}

struct Rotation {
    float cosine;
    float sine;
};

std::vector<Rotation> rotary_table(const Layout & layout, std::size_t frequencies, float theta) {
    std::vector<float> inverse(frequencies);
    for (std::size_t i = 0; i < frequencies; ++i) {
        inverse[i] =
            1.0F / std::pow(theta, static_cast<float>(i) / static_cast<float>(frequencies));
    }
    std::vector<Rotation> table;
    table.reserve(matrix_size(layout.tags.size(), 3 * frequencies));
    for (const auto & position : layout.positions) {
        for (const double coordinate : position) {
            for (const auto frequency : inverse) {
                const auto angle = static_cast<float>(coordinate) * frequency;
                if (!std::isfinite(angle)) {
                    throw std::invalid_argument("Invalid H3 rotary angle");
                }
                table.push_back({ std::cos(angle), std::sin(angle) });
            }
        }
    }
    return table;
}

void rotate(Rows & rows, std::size_t head_width, std::span<const Rotation> table) {
    const auto half = table.size() / rows.count;
    for (std::size_t row = 0; row < rows.count; ++row) {
        for (std::size_t head = 0; head < rows.width; head += head_width) {
            const auto data = std::span(rows.values).subspan(row * rows.width + head, head_width);
            for (std::size_t i = 0; i < half; ++i) {
                const auto [cosine, sine] = table[row * half + i];
                const auto left           = data[i];
                const auto right          = data[half + i];
                data[i]                   = left * cosine - right * sine;
                data[half + i]            = right * cosine + left * sine;
            }
        }
    }
}

// Reuse one score row. All keys, including later tokens of other modalities, are visible.
Rows attend(
    const Rows &            q,
    const Rows &            k,
    const Rows &            v,
    std::size_t             head_width,
    const std::stop_token & stop
) {
    Rows               output{ q.count, q.width, std::vector<float>(q.values.size()) };
    std::vector<float> scores(q.count);
    const auto         scale = 1.0F / std::sqrt(static_cast<float>(head_width));
    for (std::size_t row = 0; row < q.count; ++row) {
        for (std::size_t head = 0; head < q.width; head += head_width) {
            check_stop(stop);
            const auto offset = row * q.width + head;
            const auto query  = std::span(q.values).subspan(offset, head_width);
            for (std::size_t j = 0; j < k.count; ++j) {
                const auto key = std::span(k.values).subspan(j * k.width + head, head_width);
                scores[j]      = cpu::dot_product(query, key) * scale;
            }
            const auto maximum = std::ranges::max(scores);
            float      sum     = 0;
            for (auto & score : scores) {
                score = std::exp(score - maximum);
                sum += score;
            }
            for (std::size_t j = 0; j < v.count; ++j) {
                const auto weight = scores[j] / sum;
                const auto source = j * v.width + head;
                for (std::size_t d = 0; d < head_width; ++d) {
                    output.values[offset + d] += weight * v.values[source + d];
                }
            }
        }
    }
    return output;
}

// The refiner has no modulation. Joint blocks project [time, modality, 6, hidden],
// while the final projection is [time, 2, hidden] and has no gate.
struct Modulation {
    enum class Branch {
        Attention,
        FeedForward,
        Output
    };

    std::span<const float>        table;
    std::span<const std::uint8_t> tags;
    Branch                        branch;

    std::size_t offset(std::size_t row, std::size_t width) const {
        const auto        tag  = tags[row];
        const std::size_t time = tag == AUDIO ? 1 : 0;
        if (branch == Branch::Output) {
            return time * 2 * width;
        }
        const std::size_t first = branch == Branch::Attention ? 0 : 3;
        return ((time * 3 + tag) * 6 + first) * width;
    }

    void apply(Rows & normalized) const {
        if (table.empty()) {
            return;
        }
        const auto width = normalized.width;
        for (std::size_t row = 0; row < normalized.count; ++row) {
            const auto shift = offset(row, width);
            for (std::size_t d = 0; d < width; ++d) {
                auto & x = normalized.values[row * width + d];
                x        = x * (1 + table[shift + width + d]) + table[shift + d];
            }
        }
    }

    void add_residual(Rows & hidden, const Rows & update) const {
        const auto width = hidden.width;
        for (std::size_t row = 0; row < hidden.count; ++row) {
            const auto gate = table.empty() ? 0 : offset(row, width) + 2 * width;
            for (std::size_t d = 0; d < width; ++d) {
                const auto i = row * width + d;
                hidden.values[i] += update.values[i] * (table.empty() ? 1.0F : table[gate + d]);
            }
        }
    }
};

}  // namespace

H3Transformer::Config H3Transformer::read_config(const std::filesystem::path & directory) {
    namespace fs    = std::filesystem;
    const auto path = directory / "config.json";
    if (!fs::is_directory(fs::symlink_status(directory)) ||
        !fs::is_regular_file(fs::symlink_status(path)) || fs::file_size(path) > 1024 * 1024) {
        throw std::invalid_argument("Expected a regular H3 transformer config up to 1 MiB");
    }
    std::ifstream file(path);
    const auto    json = Json::parse(file, nullptr, false);
    if (!json.is_object() || json.value("_class_name", Json{}) != "MiniMaxH3Transformer3DModel") {
        throw std::invalid_argument("Invalid H3 transformer config");
    }
    const auto patch = json.value("patch_size", Json{});
    if (patch != Json::array({ 1, 2, 2 }) || !std::ranges::all_of(patch, [](const Json & n) {
            return n.is_number_unsigned();
        })) {
        throw std::invalid_argument("Expected H3 transformer with [1,2,2] video patches");
    }
    const auto dimension = [&](const char * name, bool allow_zero = false) {
        const auto it = json.find(name);
        if (it == json.end() || !it->is_number_unsigned() ||
            !std::in_range<std::size_t>(it->get<std::uint64_t>()) || (!allow_zero && *it == 0)) {
            throw std::invalid_argument(std::string("Invalid H3 dimension ") + name);
        }
        return it->get<std::size_t>();
    };
    const auto positive = [&](const char * name) {
        const auto it = json.find(name);
        if (it == json.end() || !it->is_number() || !is_positive_float(it->get<double>())) {
            throw std::invalid_argument(std::string("Invalid H3 parameter ") + name);
        }
        return it->get<float>();
    };
    const auto head        = dimension("attention_head_dim");
    const auto rope        = dimension("rope_freq_dim");
    const auto frequencies = dimension("freq_dim");
    if (rope > head / 6 || frequencies < 2) {
        throw std::invalid_argument("Invalid H3 rotary or time embedding width");
    }
    return {
        .hidden           = dimension("hidden_size"),
        .head_width       = head,
        .attention_width  = matrix_size(dimension("num_attention_heads"), head),
        .layers           = dimension("num_layers"),
        .refiner_layers   = dimension("num_refiner_layers", true),
        .ffn              = dimension("ffn_dim"),
        .video            = matrix_size(4, dimension("in_channels")),
        .audio            = dimension("audio_in_channels"),
        .text             = dimension("text_dim"),
        .frequencies      = frequencies,
        .time_hidden      = dimension("time_embed_hidden_dim"),
        .time_width       = dimension("time_embed_dim"),
        .rope_frequencies = rope,
        .theta            = positive("rope_theta"),
        .norm_eps         = positive("norm_eps"),
        .qk_eps           = positive("qk_norm_eps"),
        .final_eps        = positive("final_norm_eps"),
    };
}

H3Transformer::H3Transformer(
    const std::filesystem::path & component_directory,
    std::size_t                   weight_byte_limit
) :
    config_(read_config(component_directory)),
    weights_(WeightStore::open(component_directory, weight_byte_limit)) {
    // Check the two tables sized from config before constructing either from untrusted dimensions.
    require_shape(
        weights_,
        "time_embedder.linear_1.weight",
        { config_.time_hidden, config_.frequencies }
    );
    require_shape(
        weights_,
        "transformer_blocks.0.attn.to_q.weight",
        { config_.attention_width, config_.hidden }
    );
}

struct H3Transformer::Forward {
    const Config &          config;
    WeightStore &           weights;
    const std::stop_token & stop;

    std::vector<float> read(const std::string & name, std::initializer_list<std::size_t> shape)
        const {
        require_shape(weights, name, shape);
        const auto lease = weights.acquire(name, stop);
        return cpu::read_floats(lease.view());
    }

    Rows project(
        std::span<const float> input,
        std::size_t            input_width,
        const std::string &    name,
        std::size_t            width,
        bool                   bias
    ) const {
        const auto         matrix = read(name + ".weight", { width, input_width });
        std::vector<float> offset;
        if (bias) {
            offset = read(name + ".bias", { width });
        }
        check_stop(stop);
        auto output = cpu::project(input, input_width, { matrix, offset });
        require_finite(output, name);
        return { input.size() / input_width, width, std::move(output) };
    }

    Rows linear(const Rows & input, const std::string & name, std::size_t width, bool bias = false)
        const {
        return project(input.values, input.width, name, width, bias);
    }

    Rows normalize(const Rows & input, const std::string & name, std::size_t width, float epsilon)
        const {
        require_shape(weights, name + ".weight", { width });
        const auto lease  = weights.acquire(name + ".weight", stop);
        const auto norm   = cpu::build_norm({ NormKind::RmsNorm, epsilon }, lease.view());
        auto       output = norm.apply(input.values);
        require_finite(output, name);
        return { input.count, input.width, std::move(output) };
    }

    Rows time_embedding(Times times) const {
        const std::array steps{ times.video, times.audio };
        const auto       width = config.frequencies;
        const auto       half  = width / 2;
        Rows input{ steps.size(), width, std::vector<float>(matrix_size(steps.size(), width)) };
        for (std::size_t i = 0; i < half; ++i) {
            const auto frequency =
                std::exp(-std::log(10000.0F) * static_cast<float>(i) / static_cast<float>(half));
            for (std::size_t row = 0; row < steps.size(); ++row) {
                const auto angle                     = steps[row] * frequency;
                input.values[row * width + i]        = std::cos(angle);
                input.values[row * width + half + i] = std::sin(angle);
            }
        }
        auto hidden = linear(input, "time_embedder.linear_1", config.time_hidden, true);
        std::ranges::transform(hidden.values, hidden.values.begin(), silu);
        auto embedding = linear(hidden, "time_embedder.linear_2", config.time_width, true);
        // Every block and the output norm consume the same SiLU of the FP32 embedding.
        std::ranges::transform(embedding.values, embedding.values.begin(), silu);
        return embedding;
    }

    Rows attention(const Rows & input, const std::string & name, std::span<const Rotation> rotary)
        const {
        const auto width = config.attention_width;
        auto       query = normalize(
            linear(input, name + "to_q", width),
            name + "norm_q",
            config.head_width,
            config.qk_eps
        );
        auto key = normalize(
            linear(input, name + "to_k", width),
            name + "norm_k",
            config.head_width,
            config.qk_eps
        );
        if (!rotary.empty()) {
            rotate(query, config.head_width, rotary);
            rotate(key, config.head_width, rotary);
        }
        const auto value   = linear(input, name + "to_v", width);
        const auto context = attend(query, key, value, config.head_width, stop);
        return linear(context, name + "to_out.0", config.hidden);
    }

    Rows feed_forward(const Rows & input, const std::string & name) const {
        auto pair = linear(input, name + "net.0.proj", matrix_size(2, config.ffn));
        // Diffusers SwiGLU stores [value, gate]. Compact each product into the front of the buffer.
        for (std::size_t row = 0; row < input.count; ++row) {
            const auto start = row * pair.width;
            for (std::size_t d = 0; d < config.ffn; ++d) {
                pair.values[row * config.ffn + d] =
                    pair.values[start + d] * silu(pair.values[start + config.ffn + d]);
            }
        }
        pair.width = config.ffn;
        pair.values.resize(pair.count * pair.width);
        return linear(pair, name + "net.2", config.hidden);
    }

    void block(
        Rows &                        hidden,
        const std::string &           name,
        std::span<const Rotation>     rotary,
        std::span<const float>        table,
        std::span<const std::uint8_t> tags
    ) const {
        const Modulation msa{ table, tags, Modulation::Branch::Attention };
        auto normalized = normalize(hidden, name + "norm1", config.hidden, config.norm_eps);
        msa.apply(normalized);
        msa.add_residual(hidden, attention(normalized, name + "attn.", rotary));

        const Modulation mlp{ table, tags, Modulation::Branch::FeedForward };
        normalized = normalize(hidden, name + "norm2", config.hidden, config.norm_eps);
        mlp.apply(normalized);
        mlp.add_residual(hidden, feed_forward(normalized, name + "ff."));
        require_finite(hidden.values, name + "residual");
    }

    Rows pack(const Rows & text, const Latents & latents, std::size_t count) const {
        auto context = linear(text, "context_embedder", config.hidden, true);
        for (std::size_t i = 0; i < config.refiner_layers; ++i) {
            block(context, "token_refiner.refiner_blocks." + std::to_string(i) + ".", {}, {}, {});
        }
        auto packed =
            normalize(context, "token_refiner.final_norm", config.hidden, config.final_eps);
        packed.values.reserve(matrix_size(count, config.hidden));
        const auto append = [&](const Rows & rows) {
            packed.values.insert(packed.values.end(), rows.values.begin(), rows.values.end());
            packed.count += rows.count;
        };
        append(linear(latents.audio, "audio_proj_in", config.hidden, true));
        append(linear(latents.video, "proj_in", config.hidden, true));
        return packed;
    }

    Rows head(const Rows & packed, std::size_t start, const Rows & target, const std::string & name)
        const {
        // The linear map is row-local, so select the target range before projection.
        const auto rows =
            std::span(packed.values).subspan(start * packed.width, target.count * packed.width);
        return project(rows, packed.width, name, target.width, true);
    }
};

AVPrediction H3Transformer::predict(
    const PromptFeatures & text,
    const Latents &        latents,
    const Layout &         layout,
    Times                  times,
    std::stop_token        stop
) {
    check_stop(stop);
    require_rows(text, config_.text, "text");
    require_rows(latents.video, config_.video, "video");
    require_rows(latents.audio, config_.audio, "audio");
    require_layout(layout, text.count, latents.audio.count, latents.video.count);
    for (const float time : { times.video, times.audio }) {
        if (!std::isfinite(time) || time < 0 || time > 1) {
            throw std::invalid_argument("H3 time must be in [0,1]");
        }
    }

    const Forward forward{ config_, weights_, stop };
    auto          packed    = forward.pack(text, latents, layout.tags.size());
    const auto    rotary    = rotary_table(layout, config_.rope_frequencies, config_.theta);
    const auto    embedding = forward.time_embedding(times);
    for (std::size_t i = 0; i < config_.layers; ++i) {
        const auto block = "transformer_blocks." + std::to_string(i) + ".";
        const auto table = forward.linear(
            embedding,
            block + "adaln_proj.linear",
            matrix_size(18, config_.hidden),
            true
        );
        forward.block(packed, block, rotary, table.values, layout.tags);
    }

    const auto table =
        forward.linear(embedding, "norm_out.linear", matrix_size(2, config_.hidden), true);
    auto output = forward.normalize(packed, "norm_out.norm", config_.hidden, config_.final_eps);
    Modulation{ table.values, layout.tags, Modulation::Branch::Output }.apply(output);
    require_finite(output.values, "norm_out");
    AVPrediction prediction{
        forward.head(output, text.count + latents.audio.count, latents.video, "proj_out"),
        forward.head(output, text.count, latents.audio, "audio_proj_out"),
    };
    check_stop(stop);
    return prediction;
}

}  // namespace duckinfer::model::h3
