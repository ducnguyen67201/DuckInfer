#ifndef DUCKINFER_TOKENIZER_TOKENIZER_HPP
#define DUCKINFER_TOKENIZER_TOKENIZER_HPP

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace duckinfer::model {

struct TokenizerHandle;

class Tokenizer {
  public:
    explicit Tokenizer(const std::filesystem::path & tokenizer_file);
    ~Tokenizer();

    Tokenizer(const Tokenizer &)             = delete;
    Tokenizer & operator=(const Tokenizer &) = delete;
    Tokenizer(Tokenizer &&) noexcept;
    Tokenizer & operator=(Tokenizer &&) noexcept;

    std::vector<std::uint32_t> encode(std::string_view text) const;
    std::string                decode(std::span<const std::uint32_t> ids) const;

  private:
    struct ReleaseHandle {
        void operator()(TokenizerHandle * handle) const noexcept;
    };

    std::unique_ptr<TokenizerHandle, ReleaseHandle> handle_;
};

}  // namespace duckinfer::model

#endif  // DUCKINFER_TOKENIZER_TOKENIZER_HPP
