#ifndef DUCKINFER_TEST_H3_OUTPUT_FIXTURE_HPP
#define DUCKINFER_TEST_H3_OUTPUT_FIXTURE_HPP

#include "../checkpoint_fixture.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <string>
#include <vector>

namespace h3_fixture {
namespace output {

using duckinfer::test::Json;
using Shape = std::initializer_list<std::size_t>;

inline float sample(std::size_t i) {
    const auto n = static_cast<int>((37 * i + 13 * (i / 7) + 3) % 61);
    return static_cast<float>(n - 30) / 128.F;
}

struct Shard {
    Json        index;
    std::string data;

    template <typename Value> void tensor(const std::string & name, Shape shape, Value value) {
        std::size_t count = 1;
        for (auto dim : shape) {
            count *= dim;
        }
        const auto start = data.size();
        for (std::size_t i = 0; i < count; ++i) {
            const auto bits = std::bit_cast<std::uint32_t>(value(i));
            for (unsigned shift = 0; shift < 32; shift += 8) {
                data.push_back(static_cast<char>((bits >> shift) & 255U));
            }
        }
        index[name] = { { "dtype", "F32" },
                        { "shape", shape },
                        { "data_offsets", { start, data.size() } } };
    }

    void projection(const std::string & name, Shape shape) {
        tensor(name + ".weight", shape, sample);
        tensor(name + ".bias", { *shape.begin() }, sample);
    }

    void save(const std::filesystem::path & dir, Json config) const {
        std::filesystem::create_directories(dir);
        const auto channels = config.at("latent_channels").get<std::size_t>();
        for (std::size_t i = 0; i < channels; ++i) {
            config["latents_mean"].push_back(sample(i));
            config["latents_std"].push_back(1.F + sample(i));
        }
        duckinfer::test::write_file(dir / "config.json", config.dump());
        auto header = index.dump();
        header.append((8 - header.size() % 8) % 8, ' ');
        std::string         file;
        const std::uint64_t length = header.size();
        for (unsigned shift = 0; shift < 64; shift += 8) {
            file.push_back(static_cast<char>((length >> shift) & 255U));
        }
        duckinfer::test::write_file(
            dir / "diffusion_pytorch_model.safetensors",
            file.append(header).append(data)
        );
    }
};

inline void write_video(const std::filesystem::path & dir) {
    Shard shard;
    shard.projection("post_quant_conv", { 24, 24, 1, 1, 1 });
    shard.projection("decoder.proj_in", { 8, 24 });
    shard.tensor("decoder.register_tokens", { 1, 1, 8 }, sample);
    const std::string prefix = "decoder.transformer_blocks.0.";
    const auto        scale  = [](std::size_t i) {
        return 1.F + sample(i);
    };
    for (const auto * suffix : { "norm1.weight", "norm2.weight", "scale1", "scale2" }) {
        shard.tensor(prefix + suffix, { 8 }, scale);
    }
    for (const auto * name : { "to_q", "to_k", "to_v", "to_out.0" }) {
        shard.projection(prefix + "attn." + name, { 8, 8 });
    }
    shard.projection(prefix + "ff.net.0.proj", { 32, 8 });
    shard.projection(prefix + "ff.net.2", { 8, 16 });
    shard.tensor("decoder.norm_out.weight", { 8 }, scale);
    shard.tensor("decoder.norm_out.bias", { 8 }, sample);
    // Each colour shares a projection across a 4x16x16 patch. Pixel-specific
    // bias keeps every axis observable while the reference fits in 28 RGB triples.
    shard.tensor("decoder.proj_out.weight", { 3072, 8 }, [](std::size_t i) {
        return sample(i / 8192 * 8 + i % 8);
    });
    shard.tensor("decoder.proj_out.bias", { 3072 }, sample);
    shard.save(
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
          { "decoder_attention_head_dim", 8 },
          { "decoder_num_register_tokens", 1 },
          { "decoder_rope_dim_ratio", 0.75 },
          { "decoder_ffn_mult", 2 },
          { "decoder_rope_theta", 100 },
          { "decoder_norm_eps", 1e-5 } }
    );
}

inline void write_audio(
    const std::filesystem::path &      dir,
    const std::array<std::size_t, 4> & rates,
    const std::array<std::size_t, 4> & kernels
) {
    Shard      shard;
    const auto conv = [&](const std::string & name, Shape shape, float gain, std::size_t biases) {
        shard.tensor(name + ".weight_v", shape, sample);
        shard.tensor(name + ".weight_g", { *shape.begin(), 1, 1 }, [gain](std::size_t) {
            return gain;
        });
        if (biases != 0) {
            shard.tensor(name + ".bias", { biases }, [](std::size_t i) {
                return sample(i) / 8.F;
            });
        }
    };
    const auto activation = [&](const std::string & name, std::size_t width) {
        // Pinned kaiser_sinc_filter1d(0.25, 0.3, 12), stored as checkpoint buffers.
        const auto filter = [](std::size_t i) {
            constexpr std::array TAPS{ 0.0020289647F, 0.009389466F, -0.025543459F,
                                       -0.057657383F, 0.12857258F,  0.4432098F };
            return TAPS[i < 6 ? i : 11 - i];
        };
        shard.tensor(name + ".act.alpha", { width }, sample);
        shard.tensor(name + ".act.beta", { width }, sample);
        shard.tensor(name + ".upsample.filter", { 1, 1, 12 }, filter);
        shard.tensor(name + ".downsample.lowpass.filter", { 1, 1, 12 }, filter);
    };
    shard.projection("dec_in_proj", { 32, 32, 1 });
    conv("decoder.conv_pre", { 16, 32, 7 }, 1.F, 16);
    std::size_t width = 16;
    for (std::size_t i = 0; i < rates.size(); ++i) {
        const auto id = std::to_string(i);
        conv("decoder.ups." + id + ".0", { width, width / 2, kernels[i] }, 1.5F, width / 2);
        width /= 2;
        const auto base = "decoder.resblocks." + id + ".";
        activation(base + "activations.0", width);
        activation(base + "activations.1", width);
        conv(base + "convs1.0", { width, width, 3 }, 0.35F, width);
        conv(base + "convs2.0", { width, width, 3 }, 0.35F, width);
    }
    activation("decoder.activation_post", 1);
    conv("decoder.conv_post", { 1, 1, 7 }, 0.55F, 0);
    shard.save(
        dir,
        { { "_class_name", "AutoencoderKLMiniMaxH3Audio" },
          { "latent_channels", 32 },
          { "latent_dim", 32 },
          { "sampling_rate", 32000 },
          { "resblock_kernel_sizes", { 3 } },
          { "resblock_dilation_sizes", { { 1 } } },
          { "decoder_dim", 16 },
          { "encoder_rates", rates },
          { "decoder_rates", rates },
          { "decoder_kernel_sizes", kernels } }
    );
}

}  // namespace output

inline void
write_decoders(const std::filesystem::path & video_dir, const std::filesystem::path & audio_dir) {
    output::write_video(video_dir);
    output::write_audio(audio_dir, { 5, 5, 4, 8 }, { 9, 9, 8, 16 });
}

}  // namespace h3_fixture

#endif
