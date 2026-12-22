#ifndef DUCKINFER_TEST_H3_TEXT_FIXTURE_HPP
#define DUCKINFER_TEST_H3_TEXT_FIXTURE_HPP

#include "../checkpoint_fixture.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <string>

namespace h3_fixture {

inline duckinfer::test::Json text_config(std::size_t layers, std::size_t head_dim) {
    using duckinfer::test::Json;
    const Json sections = head_dim == 128 ? Json{ 24, 20, 20 } : Json{ 1, 1, 0 };
    return {
        { "model_type", "qwen3_vl" },
        { "architectures", { "Qwen3VLForConditionalGeneration" } },
        { "text_config",
          {
              { "model_type", "qwen3_vl_text" },
              { "vocab_size", 32 },
              { "hidden_size", 8 },
              { "intermediate_size", 12 },
              { "num_hidden_layers", layers },
              { "num_attention_heads", 4 },
              { "num_key_value_heads", 2 },
              { "head_dim", head_dim },
              { "max_position_embeddings", 256 },
              { "rms_norm_eps", 1e-6 },
              { "rope_theta", 5000000 },
              { "rope_scaling",
                {
                    { "rope_type", "default" },
                    { "mrope_interleaved", true },
                    { "mrope_section", sections },
                } },
              { "attention_bias", false },
              { "hidden_act", "silu" },
          } },
    };
}

inline void
write_text_stack(const std::filesystem::path & dir, std::size_t layers, std::size_t head_dim) {
    using duckinfer::test::Json;
    using duckinfer::test::write_file;
    std::filesystem::create_directories(dir);
    write_file(dir / "config.json", text_config(layers, head_dim).dump());

    const std::string shard = "model-00001-of-00001.safetensors";
    Json              header, index;
    std::string       payload;
    std::uint32_t     state = 17;
    // The upper seven bits give exactly representable BF16 weights, including nonuniform norm scales.
    const auto        add   = [&](const std::string &                name,
                         std::initializer_list<std::size_t> shape,
                         float                              base    = 0.0F,
                         float                              divisor = 512.0F) {
        const auto  begin = payload.size();
        std::size_t count = 1;
        for (const auto length : shape) {
            count *= length;
        }
        for (std::size_t i = 0; i < count; ++i) {
            state             = 1664525U * state + 1013904223U;
            const auto sample = static_cast<int>(state >> 25U) - 64;
            const auto bits =
                std::bit_cast<std::uint32_t>(base + static_cast<float>(sample) / divisor);
            payload.push_back(static_cast<char>((bits >> 16U) & 0xffU));
            payload.push_back(static_cast<char>(bits >> 24U));
        }
        header[name] = {
            { "dtype", "BF16" },
            { "shape", shape },
            { "data_offsets", { begin, payload.size() } },
        };
        index["weight_map"][name] = shard;
    };

    add("model.language_model.embed_tokens.weight", { 32, 8 }, 0, 64);
    for (std::size_t i = 0; i < layers; ++i) {
        const auto prefix = "model.language_model.layers." + std::to_string(i) + ".";
        add(prefix + "input_layernorm.weight", { 8 }, 1, 128);
        add(prefix + "self_attn.q_proj.weight", { 4 * head_dim, 8 });
        add(prefix + "self_attn.k_proj.weight", { 2 * head_dim, 8 });
        add(prefix + "self_attn.v_proj.weight", { 2 * head_dim, 8 });
        add(prefix + "self_attn.q_norm.weight", { head_dim }, 1, 128);
        add(prefix + "self_attn.k_norm.weight", { head_dim }, 1, 128);
        add(prefix + "self_attn.o_proj.weight", { 8, 4 * head_dim });
        add(prefix + "post_attention_layernorm.weight", { 8 }, 1, 128);
        add(prefix + "mlp.gate_proj.weight", { 12, 8 });
        add(prefix + "mlp.up_proj.weight", { 12, 8 });
        add(prefix + "mlp.down_proj.weight", { 8, 12 });
    }
    add("model.language_model.norm.weight", { 8 }, 1, 128);

    auto json = header.dump();
    json.append((8 - json.size() % 8) % 8, ' ');
    std::string   file;
    std::uint64_t length = json.size();
    for (std::size_t i = 0; i < sizeof(length); ++i) {
        file.push_back(static_cast<char>(length & 0xffU));
        length >>= 8U;
    }
    write_file(dir / shard, file.append(json).append(payload));
    index["metadata"]["total_size"] = payload.size();
    write_file(dir / "model.safetensors.index.json", index.dump());
}

inline void write_text(const std::filesystem::path & dir) {
    write_text_stack(dir, 2, 4);
}

}  // namespace h3_fixture

#endif  // DUCKINFER_TEST_H3_TEXT_FIXTURE_HPP
