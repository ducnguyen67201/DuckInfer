#ifndef DUCKINFER_TEST_H3_TOKENIZER_FIXTURE_HPP
#define DUCKINFER_TEST_H3_TOKENIZER_FIXTURE_HPP

#include "../checkpoint_fixture.hpp"

#include <filesystem>

namespace h3_fixture {

inline void write_tokenizer(const std::filesystem::path & dir) {
    std::filesystem::create_directories(dir);
    duckinfer::test::write_file(dir / "tokenizer.json", R"json({
        "version": "1.0",
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "model": {
            "type": "WordLevel",
            "unk_token": "[UNK]",
            "vocab": {"[UNK]": 0, "rain": 1, "sun": 2}
        }
    })json");
}

}  // namespace h3_fixture

#endif  // DUCKINFER_TEST_H3_TOKENIZER_FIXTURE_HPP
