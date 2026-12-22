#ifndef DUCKINFER_TEST_H3_PIPELINE_FIXTURE_HPP
#define DUCKINFER_TEST_H3_PIPELINE_FIXTURE_HPP

#include "model/minimax_h3/pipeline.hpp"
#include "output_fixture.hpp"
#include "text_fixture.hpp"
#include "tokenizer_fixture.hpp"
#include "transformer_fixture.hpp"

#include <cstdint>
#include <filesystem>

namespace h3_fixture {

// Reduced CPU test dimensions only. One 2x2 patch per latent frame and 37 audio rows per ear.
inline constexpr duckinfer::model::h3::Preset PRESET{ { 7, 2, 2, 24, 37, 32 },
                                                      4,
                                                      16,
                                                      8 * 1024 * 1024 };
inline constexpr std::uint64_t                SEED = 1729;

inline void write_pipeline(const std::filesystem::path & root) {
    for (const auto * component :
         { "tokenizer", "text_encoder", "transformer", "vae", "audio_vae" }) {
        std::filesystem::create_directories(root / component);
    }
    write_tokenizer(root / "tokenizer");
    write_text(root / "text_encoder");
    write_transformer(root / "transformer");
    write_decoders(root / "vae", root / "audio_vae");
}

}  // namespace h3_fixture
#endif
