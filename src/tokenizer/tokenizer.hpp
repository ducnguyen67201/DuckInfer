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
struct TokenizerDecodeStreamHandle;
struct ChatTemplateHandle;

class TokenizerDecodeStream {
  public:
    ~TokenizerDecodeStream();

    TokenizerDecodeStream(const TokenizerDecodeStream &)             = delete;
    TokenizerDecodeStream & operator=(const TokenizerDecodeStream &) = delete;
    TokenizerDecodeStream(TokenizerDecodeStream &&) noexcept;
    TokenizerDecodeStream & operator=(TokenizerDecodeStream &&) noexcept;

    // A partial character can leave push() with no text to emit yet.
    std::string push(std::uint32_t id);
    std::string finish();

  private:
    friend class Tokenizer;

    explicit TokenizerDecodeStream(std::shared_ptr<const TokenizerHandle> tokenizer);

    struct ReleaseHandle {
        void operator()(TokenizerDecodeStreamHandle * handle) const noexcept;
    };

    std::shared_ptr<const TokenizerHandle>                      tokenizer_;
    std::unique_ptr<TokenizerDecodeStreamHandle, ReleaseHandle> handle_;
};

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
    TokenizerDecodeStream      start_decode_stream() const;

  private:
    std::shared_ptr<const TokenizerHandle> handle_;
};

class ChatTemplate {
  public:
    explicit ChatTemplate(const std::filesystem::path & tokenizer_config);
    ~ChatTemplate();

    ChatTemplate(const ChatTemplate &)             = delete;
    ChatTemplate & operator=(const ChatTemplate &) = delete;
    ChatTemplate(ChatTemplate &&) noexcept;
    ChatTemplate & operator=(ChatTemplate &&) noexcept;

    std::string render(std::string_view messages_json) const;

  private:
    struct ReleaseHandle {
        void operator()(ChatTemplateHandle * handle) const noexcept;
    };

    std::unique_ptr<ChatTemplateHandle, ReleaseHandle> handle_;
};

}  // namespace duckinfer::model

#endif  // DUCKINFER_TOKENIZER_TOKENIZER_HPP
