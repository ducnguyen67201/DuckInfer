#ifndef DUCKINFER_TEST_H3_TRANSFORMER_FIXTURE_HPP
#define DUCKINFER_TEST_H3_TRANSFORMER_FIXTURE_HPP

#include "../checkpoint_fixture.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <string>

namespace h3_fixture {

inline duckinfer::test::Json transformer_config(std::size_t layers) {
    return {
        { "_class_name", "MiniMaxH3Transformer3DModel" },
        { "hidden_size", 8 },
        { "num_attention_heads", 2 },
        { "attention_head_dim", 16 },
        { "num_layers", layers },
        { "num_refiner_layers", 1 },
        { "ffn_dim", 11 },
        { "in_channels", 24 },
        { "audio_in_channels", 32 },
        { "patch_size", { 1, 2, 2 } },
        { "text_dim", 8 },
        { "freq_dim", 6 },
        { "time_embed_hidden_dim", 7 },
        { "time_embed_dim", 5 },
        { "rope_freq_dim", 2 },
        { "rope_theta", 64.0 },
        { "norm_eps", 1e-5 },
        { "qk_norm_eps", 3e-5 },
        { "final_norm_eps", 7e-5 },
    };
}

inline void write_transformer_stack(const std::filesystem::path & dir, std::size_t layers) {
    using duckinfer::test::Json;
    using duckinfer::test::write_file;
    std::filesystem::create_directories(dir);
    write_file(dir / "config.json", transformer_config(layers).dump());

    Json        header;
    std::string data;
    const auto  add = [&](const std::string &                name,
                         std::initializer_list<std::size_t> shape,
                         bool                               fp32,
                         float                              base = 0.0F) {
        std::size_t count = 1;
        for (const auto length : shape) {
            count *= length;
        }

        // Seed each tensor independently so the first block is identical in both stacks.
        std::uint32_t state = 17;
        for (const auto c : name) {
            state = state * 31U + static_cast<unsigned char>(c);
        }
        const auto start = data.size();
        for (std::size_t i = 0; i < count; ++i) {
            state              = 1664525U * state + 1013904223U;
            const auto  sample = static_cast<int>(state >> 26U) - 32;
            const float value  = base + static_cast<float>(sample) / 128.0F;
            const auto  bits   = std::bit_cast<std::uint32_t>(value);
            for (unsigned shift = fp32 ? 0 : 16; shift < 32; shift += 8) {
                data.push_back(static_cast<char>((bits >> shift) & 0xffU));
            }
        }
        header[name] = { { "shape", shape },
                         { "dtype", fp32 ? "F32" : "BF16" },
                         { "data_offsets", { start, data.size() } } };
    };
    const auto linear = [&](const std::string & name, std::size_t out, std::size_t in, bool fp32) {
        add(name + ".weight", { out, in }, fp32);
        add(name + ".bias", { out }, fp32);
    };
    const auto block = [&](const std::string & prefix) {
        add(prefix + "norm1.weight", { 8 }, false, 1);
        add(prefix + "attn.to_q.weight", { 32, 8 }, false);
        add(prefix + "attn.to_k.weight", { 32, 8 }, false);
        add(prefix + "attn.to_v.weight", { 32, 8 }, false);
        add(prefix + "attn.norm_q.weight", { 16 }, false, 1);
        add(prefix + "attn.norm_k.weight", { 16 }, false, 1);
        add(prefix + "attn.to_out.0.weight", { 8, 32 }, false);
        add(prefix + "norm2.weight", { 8 }, false, 1);
        add(prefix + "ff.net.0.proj.weight", { 22, 8 }, false);
        add(prefix + "ff.net.2.weight", { 8, 11 }, false);
    };

    linear("context_embedder", 8, 8, false);
    linear("proj_in", 8, 96, true);
    linear("audio_proj_in", 8, 32, true);
    linear("time_embedder.linear_1", 7, 6, true);
    linear("time_embedder.linear_2", 5, 7, true);
    block("token_refiner.refiner_blocks.0.");
    add("token_refiner.final_norm.weight", { 8 }, false, 1);
    for (std::size_t i = 0; i < layers; ++i) {
        const auto prefix = "transformer_blocks." + std::to_string(i) + ".";
        block(prefix);
        linear(prefix + "adaln_proj.linear", 144, 5, false);
    }
    add("norm_out.norm.weight", { 8 }, false, 1);
    linear("norm_out.linear", 16, 5, false);
    linear("proj_out", 96, 8, true);
    linear("audio_proj_out", 32, 8, true);

    auto json = header.dump();
    json.append((8 - json.size() % 8) % 8, ' ');
    std::uint64_t length = json.size();
    std::string   file;
    for (std::size_t i = 0; i < sizeof(length); ++i) {
        file.push_back(static_cast<char>(length & 0xffU));
        length >>= 8U;
    }
    write_file(dir / "diffusion_pytorch_model.safetensors", file + json + data);
}

inline void write_transformer(const std::filesystem::path & dir) {
    write_transformer_stack(dir, 2);
}

}  // namespace h3_fixture
#endif  // DUCKINFER_TEST_H3_TRANSFORMER_FIXTURE_HPP
