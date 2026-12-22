#include "model/minimax_h3/decoders.hpp"

#include "model/cpu/cpu_ops.hpp"
#include "model/cpu/normalization.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <nlohmann/json.hpp>
#include <numbers>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace duckinfer::model::h3 {
namespace {

using Floats = std::vector<float>;
using Shape  = std::vector<std::size_t>;
using Json   = nlohmann::json;
namespace fs = std::filesystem;

void check_stop(std::stop_token stop) {
    if (stop.stop_requested()) {
        throw std::runtime_error("H3 decode cancelled");
    }
}

void check_finite(std::span<const float> values, const std::string & name) {
    for (const auto value : values) {
        if (!std::isfinite(value)) {
            throw std::runtime_error("Nonfinite H3 decoder value in " + name);
        }
    }
}

Json read_config(const fs::path & dir, const Json & profile, Floats & mean, Floats & stddev) {
    const auto path = dir / "config.json";
    if (!fs::is_regular_file(fs::symlink_status(path)) || fs::file_size(path) > 1024 * 1024) {
        throw std::invalid_argument("Invalid H3 decoder config file");
    }
    const auto config = Json::parse(std::ifstream(path));
    for (const auto & [key, value] : profile.items()) {
        if (!config.contains(key) || config.at(key) != value) {
            throw std::invalid_argument("Unsupported H3 decoder setting: " + key);
        }
    }
    mean   = config.at("latents_mean").get<Floats>();
    stddev = config.at("latents_std").get<Floats>();
    check_finite(mean, "latents_mean");
    check_finite(stddev, "latents_std");
    if (mean.size() != profile.at("latent_channels") || stddev.size() != mean.size() ||
        std::ranges::any_of(stddev, [](float s) {
            return s <= 0;
        })) {
        throw std::invalid_argument("Invalid H3 decoder latent statistics");
    }
    return config;
}

void validate_rows(const Rows & rows, std::size_t count, std::size_t width) {
    if (!count || rows.count != count || rows.width != width ||
        rows.values.size() != cpu::matrix_size(count, width)) {
        throw std::invalid_argument("H3 decoder latent shape mismatch");
    }
    check_finite(rows.values, "latents");
}

struct DecoderWeights {
    WeightStore &   store;
    std::stop_token stop;

    Floats read(const std::string & name, const Shape & shape) const {
        const auto lease = store.acquire(name, stop);
        if (lease.view().shape != shape) {
            throw std::invalid_argument("Wrong H3 tensor shape: " + name);
        }
        auto values = cpu::read_floats(lease.view());
        check_finite(values, name);
        return values;
    }

    // A pointwise Conv1d/Conv3d has the same matrix product as a linear projection.
    Floats project(const Floats & input, const std::string & name, const Shape & shape) const {
        const auto weight = read(name + ".weight", shape);
        const auto bias   = read(name + ".bias", { shape[0] });
        auto       result = cpu::project(input, shape[1], { weight, bias });
        check_finite(result, name);
        return result;
    }
};

// The miniature ViT has one 8-wide head. Its first six lanes are split-half RoPE
// pairs for time, height and width, with one frequency per axis.
constexpr std::size_t HEAD         = 8;
constexpr std::size_t CLIP         = 7;
constexpr std::size_t PATCH        = 16;
constexpr std::size_t PATCH_FRAMES = 4;
constexpr std::size_t PATCH_VOLUME = PATCH_FRAMES * PATCH * PATCH;

Floats normalize_video(
    const DecoderWeights & weights,
    const Floats &         input,
    const std::string &    name,
    float                  eps,
    NormKind               kind
) {
    const auto scale = weights.store.acquire(name + ".weight", weights.stop);
    if (scale.view().shape != Shape{ HEAD }) {
        throw std::invalid_argument("Wrong H3 decoder norm width");
    }
    if (kind == NormKind::RmsNorm) {
        return cpu::build_norm({ kind, eps }, scale.view()).apply(input);
    }
    const auto bias = weights.store.acquire(name + ".bias", weights.stop);
    return cpu::build_norm({ kind, eps }, scale.view(), &bias.view()).apply(input);
}

void rotate_heads(Floats & values, Geometry g, float eps) {
    const auto plane = g.height * g.width;
    for (std::size_t i = 0; i < values.size() / HEAD; ++i) {
        auto        row = std::span{ values }.subspan(i * HEAD, HEAD);
        const float rms = std::sqrt(cpu::dot_product(row, row) / HEAD + eps);
        for (auto & value : row) {
            value /= rms;
        }
        if (i >= CLIP * plane) {
            continue;  // Register and zero token have zero coordinates.
        }
        const std::array position{ i / plane, i % plane / g.width, i % g.width };
        const std::array extent{ CLIP, g.height, g.width };
        for (std::size_t axis = 0; axis < 3; ++axis) {
            const float x = (2.F * static_cast<float>(position[axis]) + 1.F) /
                                static_cast<float>(extent[axis]) -
                            1.F;
            const float angle = 2.F * std::numbers::pi_v<float> * x;
            const float a = row[axis], b = row[axis + 3];
            row[axis]     = a * std::cos(angle) - b * std::sin(angle);
            row[axis + 3] = b * std::cos(angle) + a * std::sin(angle);
        }
    }
}

Floats
video_attention(const DecoderWeights & weights, const Floats & input, Geometry g, float eps) {
    const std::string prefix = "decoder.transformer_blocks.0.attn.";
    auto              q      = weights.project(input, prefix + "to_q", { HEAD, HEAD });
    auto              k      = weights.project(input, prefix + "to_k", { HEAD, HEAD });
    const auto        v      = weights.project(input, prefix + "to_v", { HEAD, HEAD });
    rotate_heads(q, g, eps);
    rotate_heads(k, g, eps);

    Floats result(input.size());
    Floats scores(input.size() / HEAD);
    for (std::size_t i = 0; i < scores.size(); ++i) {
        check_stop(weights.stop);
        const auto query = std::span{ q }.subspan(i * HEAD, HEAD);
        for (std::size_t j = 0; j < scores.size(); ++j) {
            const auto key = std::span{ k }.subspan(j * HEAD, HEAD);
            scores[j]      = cpu::dot_product(query, key) / std::sqrt(static_cast<float>(HEAD));
        }
        const float peak = std::ranges::max(scores);
        float       sum  = 0;
        for (auto & score : scores) {
            score = std::exp(score - peak);
            sum += score;
        }
        for (std::size_t j = 0; j < scores.size(); ++j) {
            for (std::size_t d = 0; d < HEAD; ++d) {
                result[i * HEAD + d] += (scores[j] / sum) * v[j * HEAD + d];
            }
        }
    }
    return weights.project(result, prefix + "to_out.0", { HEAD, HEAD });
}

Floats video_block(const DecoderWeights & weights, Floats tokens, Geometry g, float eps) {
    const auto patches = tokens.size();
    const auto reg     = weights.read("decoder.register_tokens", { 1, 1, HEAD });
    tokens.insert(tokens.end(), reg.begin(), reg.end());
    tokens.resize(tokens.size() + HEAD);

    const std::string block = "decoder.transformer_blocks.0.";
    const auto norm1 = normalize_video(weights, tokens, block + "norm1", eps, NormKind::RmsNorm);
    const auto attention = video_attention(weights, norm1, g, eps);
    const auto scale1    = weights.read(block + "scale1", { HEAD });
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        tokens[i] += attention[i] * scale1[i % HEAD];
    }
    tokens.resize(patches);  // The remaining projections are token-local.
    const auto norm2 = normalize_video(weights, tokens, block + "norm2", eps, NormKind::RmsNorm);
    constexpr auto HIDDEN = 2 * HEAD;
    const auto     ff     = weights.project(norm2, block + "ff.net.0.proj", { 2 * HIDDEN, HEAD });
    Floats         gated(ff.size() / 2);
    for (std::size_t i = 0; i < gated.size(); ++i) {
        const auto  offset = i + i / HIDDEN * HIDDEN;
        const float gate   = ff[offset + HIDDEN];
        gated[i]           = ff[offset] * gate / (1.F + std::exp(-gate));
    }
    const auto out    = weights.project(gated, block + "ff.net.2", { HEAD, HIDDEN });
    const auto scale2 = weights.read(block + "scale2", { HEAD });
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        tokens[i] += out[i] * scale2[i % HEAD];
    }
    return normalize_video(weights, tokens, "decoder.norm_out", eps, NormKind::LayerNorm);
}

VideoFrames expand_patches(const Floats & patches, Geometry g, std::stop_token stop) {
    constexpr std::array MEAN{ 0.485F, 0.456F, 0.406F };
    constexpr std::array STDDEV{ 0.229F, 0.224F, 0.225F };
    // One 5+2 latent clip gives two chunks of 20 and 8 pixel frames. Each
    // chunk includes three leading padding frames, leaving 17+5 visible.
    VideoFrames          frames{ g.width * PATCH, g.height * PATCH, {} };
    frames.rgb.reserve(22 * frames.width * frames.height * 3);
    for (std::size_t t = 0; t < CLIP * PATCH_FRAMES; ++t) {
        check_stop(stop);
        if (t % 20 < 3) {
            continue;
        }
        for (std::size_t y = 0; y < frames.height; ++y) {
            for (std::size_t x = 0; x < frames.width; ++x) {
                const auto token = (t / PATCH_FRAMES * g.height + y / PATCH) * g.width + x / PATCH;
                const auto pixel = (t % PATCH_FRAMES * PATCH + y % PATCH) * PATCH + x % PATCH;
                for (std::size_t c = 0; c < 3; ++c) {
                    const auto value = patches[(3 * token + c) * PATCH_VOLUME + pixel];
                    frames.rgb.push_back(std::clamp(value * STDDEV[c] + MEAN[c], 0.F, 1.F));
                }
            }
        }
    }
    return frames;
}

// Audio features remain time-major, one mono batch item at a time. PyTorch
// normalizes weight_v across all dimensions except the first, also for ConvTranspose.
Floats convolve(
    const DecoderWeights & weights,
    const Floats &         input,
    const std::string &    name,
    std::size_t            in,
    std::size_t            out,
    std::size_t            kernel,
    std::size_t            stride = 1
) {
    const bool up      = stride > 1;
    const auto first   = up ? in : out;
    const auto second  = up ? out : in;
    auto       filters = weights.read(name + ".weight_v", { first, second, kernel });
    const auto gain    = weights.read(name + ".weight_g", { first, 1, 1 });
    for (std::size_t c = 0; c < first; ++c) {
        auto       filter = std::span{ filters }.subspan(c * second * kernel, second * kernel);
        const auto norm   = std::sqrt(cpu::dot_product(filter, filter));
        if (!std::isfinite(norm) || norm == 0) {
            throw std::runtime_error("Invalid H3 audio filter norm");
        }
        for (auto & value : filter) {
            value *= gain[c] / norm;
        }
    }

    const auto length = cpu::matrix_size(input.size() / in, stride);
    Floats     result(cpu::matrix_size(length, out));
    if (name != "decoder.conv_post") {
        const auto bias = weights.read(name + ".bias", { out });
        for (std::size_t i = 0; i < result.size(); ++i) {
            result[i] = bias[i % out];
        }
    }
    const auto padding = (kernel - stride) / 2;
    for (std::size_t t = 0; t < input.size() / in; ++t) {
        if (t % 256 == 0) {
            check_stop(weights.stop);
        }
        for (std::size_t k = 0; k < kernel; ++k) {
            // Scatter from input time t. Ordinary convolution is cross-correlation.
            const auto padded = up ? t * stride + k : t + kernel - 1 - k;
            if (padded < padding || padded - padding >= length) {
                continue;
            }
            const auto dst = (padded - padding) * out;
            for (std::size_t i = 0; i < in; ++i) {
                for (std::size_t j = 0; j < out; ++j) {
                    const auto index = up ? i * out + j : j * in + i;
                    result[dst + j] += input[t * in + i] * filters[index * kernel + k];
                }
            }
        }
    }
    check_finite(result, name);
    return result;
}

Floats snake_beta(
    const DecoderWeights & weights,
    const Floats &         input,
    const std::string &    name,
    std::size_t            width
) {
    const auto up     = weights.read(name + ".upsample.filter", { 1, 1, 12 });
    const auto down   = weights.read(name + ".downsample.lowpass.filter", { 1, 1, 12 });
    const auto alpha  = weights.read(name + ".act.alpha", { width });
    const auto beta   = weights.read(name + ".act.beta", { width });
    const auto length = input.size() / width;
    Floats     result(input.size());
    Floats     high(cpu::matrix_size(length, 2));
    for (std::size_t c = 0; c < width; ++c) {
        check_stop(weights.stop);
        const float frequency = std::exp(alpha[c]);
        const float magnitude = 1.F / (std::exp(beta[c]) + 1e-9F);
        // Fuse the 5-sample replicate pad and 15-sample crop of the 2x upsampler.
        for (std::size_t t = 0; t < high.size(); ++t) {
            float value = 0;
            for (std::size_t k = (t + 5) % 2; k < 12; k += 2) {
                const auto src = std::min(length - 1, (t + 5 > k ? t + 5 - k : 0) / 2);
                value += input[src * width + c] * up[k];
            }
            value *= 2;
            const float sine = std::sin(frequency * value);
            high[t]          = value + magnitude * sine * sine;
        }
        for (std::size_t t = 0; t < length; ++t) {
            for (std::size_t k = 0; k < 12; ++k) {
                const auto src = std::min(high.size() - 1, 2 * t + k > 5 ? 2 * t + k - 5 : 0);
                result[t * width + c] += high[src] * down[k];
            }
        }
    }
    check_finite(result, name);
    return result;
}

Floats
audio_block(const DecoderWeights & weights, Floats input, std::size_t stage, std::size_t width) {
    const auto base     = "decoder.resblocks." + std::to_string(stage) + ".";
    auto       residual = snake_beta(weights, input, base + "activations.0", width);
    residual            = convolve(weights, residual, base + "convs1.0", width, width, 3);
    residual            = snake_beta(weights, residual, base + "activations.1", width);
    residual            = convolve(weights, residual, base + "convs2.0", width, width, 3);
    for (std::size_t i = 0; i < input.size(); ++i) {
        input[i] += residual[i];
    }
    return input;
}

}  // namespace

H3VideoDecoder::H3VideoDecoder(const fs::path & dir, std::size_t limit) :
    weights_(WeightStore::open(dir, limit)) {
    const auto config = read_config(
        dir,
        { { "_class_name", "AutoencoderKLMiniMaxH3" },
          { "latent_channels", 24 },
          { "out_channels", 3 },
          { "spatial_downsample_factors", { 2, 2, 2, 2, 1, 1 } },
          { "temporal_downsample_factors", { 1, 2, 2, 1, 1, 1 } },
          { "clip_length", 17 },
          { "token_drop", 3 },
          { "decoder_num_layers", 1 },
          { "decoder_num_attention_heads", 1 },
          { "decoder_attention_head_dim", HEAD },
          { "decoder_rope_dim_ratio", 0.75 },
          { "decoder_num_register_tokens", 1 },
          { "decoder_ffn_mult", 2 },
          { "decoder_rope_theta", 100 } },
        mean_,
        stddev_
    );
    epsilon_ = config.at("decoder_norm_eps").get<float>();
    if (!std::isfinite(epsilon_) || epsilon_ <= 0) {
        throw std::invalid_argument("Invalid H3 video normalization epsilon");
    }
}

VideoFrames H3VideoDecoder::decode(const Rows & latents, Geometry g, std::stop_token stop) {
    check_stop(stop);
    if (g.frames != CLIP || g.video_channels != mean_.size() || !g.height || g.height > 16 ||
        g.height % 2 || !g.width || g.width > 16 || g.width % 2) {
        throw std::invalid_argument("H3 miniature requires one seven-latent clip in one tile");
    }
    validate_rows(latents, CLIP * g.height * g.width / 4, 4 * g.video_channels);
    Floats voxels(latents.values.size());
    for (std::size_t i = 0; i < voxels.size() / g.video_channels; ++i) {
        const auto x   = i % g.width;
        const auto y   = i / g.width;
        const auto row = y / 2 * (g.width / 2) + x / 2;
        for (std::size_t c = 0; c < g.video_channels; ++c) {
            const auto index                 = row * latents.width + 4 * c + 2 * (y % 2) + x % 2;
            voxels[i * g.video_channels + c] = latents.values[index] * stddev_[c] + mean_[c];
        }
    }
    const DecoderWeights weights{ weights_, stop };
    const auto           post   = weights.project(voxels, "post_quant_conv", { 24, 24, 1, 1, 1 });
    auto                 tokens = weights.project(post, "decoder.proj_in", { HEAD, 24 });
    tokens                      = video_block(weights, std::move(tokens), g, epsilon_);
    const auto patches = weights.project(tokens, "decoder.proj_out", { 3 * PATCH_VOLUME, HEAD });
    return expand_patches(patches, g, stop);
}

H3AudioDecoder::H3AudioDecoder(const fs::path & dir, std::size_t limit) :
    weights_(WeightStore::open(dir, limit)) {
    const auto config = read_config(
        dir,
        { { "_class_name", "AutoencoderKLMiniMaxH3Audio" },
          { "latent_channels", 32 },
          { "latent_dim", 32 },
          { "sampling_rate", AudioSamples::SAMPLE_RATE },
          { "resblock_kernel_sizes", { 3 } },
          { "resblock_dilation_sizes", { { 1 } } } },
        mean_,
        stddev_
    );
    const auto & rates   = config.at("decoder_rates");
    const auto & kernels = config.at("decoder_kernel_sizes");
    if (!rates.is_array() || !kernels.is_array() || rates.empty() || rates.size() > 4 ||
        rates.size() != kernels.size()) {
        throw std::invalid_argument("Unsupported H3 audio decoder depth");
    }
    width_          = std::size_t{ 1 } << rates.size();
    std::size_t hop = 1;
    for (std::size_t i = 0; i < rates.size(); ++i) {
        if (!rates[i].is_number_unsigned() || !kernels[i].is_number_unsigned() || rates[i] < 2 ||
            rates[i] > 32 || kernels[i] < rates[i] || kernels[i] > 64) {
            throw std::invalid_argument("Invalid H3 audio upsampling geometry");
        }
        rates_.push_back(rates[i].get<std::size_t>());
        kernels_.push_back(kernels[i].get<std::size_t>());
        if ((kernels_[i] - rates_[i]) % 2) {
            throw std::invalid_argument("H3 audio requires symmetric upsampler padding");
        }
        hop *= rates_[i];
    }
    if (hop > 800 || config.at("decoder_dim") != width_ || config.at("encoder_rates") != rates_) {
        throw std::invalid_argument("Unsupported H3 audio width or hop length");
    }
}

AudioSamples H3AudioDecoder::decode(const Rows & latents, Geometry g, std::stop_token stop) {
    check_stop(stop);
    if (g.audio_channels != mean_.size() || !g.audio_steps || g.audio_steps > 37) {
        throw std::invalid_argument("Unsupported miniature H3 audio geometry");
    }
    validate_rows(latents, 2 * g.audio_steps, g.audio_channels);
    const DecoderWeights weights{ weights_, stop };
    AudioSamples         samples;
    const auto           count = g.audio_steps * g.audio_channels;
    for (std::size_t side = 0; side < 2; ++side) {
        Floats mono(count);
        for (std::size_t i = 0; i < count; ++i) {
            const auto c = i % g.audio_channels;
            mono[i]      = latents.values[side * count + i] * stddev_[c] + mean_[c];
        }
        auto features = weights.project(mono, "dec_in_proj", { 32, 32, 1 });
        auto width    = width_;
        features      = convolve(weights, features, "decoder.conv_pre", 32, width, 7);
        for (std::size_t i = 0; i < rates_.size(); ++i) {
            const auto name = "decoder.ups." + std::to_string(i) + ".0";
            features = convolve(weights, features, name, width, width / 2, kernels_[i], rates_[i]);
            width /= 2;
            features = audio_block(weights, std::move(features), i, width);
        }
        features = snake_beta(weights, features, "decoder.activation_post", width);
        features = convolve(weights, features, "decoder.conv_post", width, 1, 7);
        samples.pcm.resize(2 * features.size());
        for (std::size_t i = 0; i < features.size(); ++i) {
            samples.pcm[2 * i + side] = std::clamp(features[i], -1.F, 1.F);
        }
    }
    check_stop(stop);
    return samples;
}

}  // namespace duckinfer::model::h3
