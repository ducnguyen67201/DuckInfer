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

// The C++ wrappers below manage opaque handles allocated by the Rust tokenizer library.
struct TokenizerHandle;
struct TokenizerDecodeStreamHandle;
struct ChatTemplateHandle;

// Each reply owns its incremental decoding state and keeps the shared tokenizer alive.
class TokenizerDecodeStream {
  public:
    ~TokenizerDecodeStream();

    TokenizerDecodeStream(const TokenizerDecodeStream &)             = delete;
    TokenizerDecodeStream & operator=(const TokenizerDecodeStream &) = delete;
    TokenizerDecodeStream(TokenizerDecodeStream &&) noexcept;
    TokenizerDecodeStream & operator=(TokenizerDecodeStream &&) noexcept;

    // A partial character can leave push() with no text to emit yet.
    std::string push(std::uint32_t id);
    // Call once after the final token to flush remaining text and release the stream.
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

// Loads tokenizer.json to convert text to token IDs and back.
class Tokenizer {
  public:
    explicit Tokenizer(const std::filesystem::path & tokenizer_file);
    // Register additional special tokens in configuration order before sharing the tokenizer.
    Tokenizer(
        const std::filesystem::path & tokenizer_file,
        std::string_view              special_tokens_json,
        std::uintmax_t                max_bytes
    );
    ~Tokenizer();

    Tokenizer(const Tokenizer &)             = delete;
    Tokenizer & operator=(const Tokenizer &) = delete;
    Tokenizer(Tokenizer &&) noexcept;
    Tokenizer & operator=(Tokenizer &&) noexcept;

    // Encoding leaves special tokens to the prompt template. Decoding preserves special tokens.
    std::vector<std::uint32_t> encode(std::string_view text) const;
    std::string                decode(std::span<const std::uint32_t> ids) const;
    TokenizerDecodeStream      start_decode_stream() const;

  private:
    std::shared_ptr<const TokenizerHandle> handle_;
};

// Renders a JSON array of messages into a prompt using the model's tokenizer_config.json.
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
