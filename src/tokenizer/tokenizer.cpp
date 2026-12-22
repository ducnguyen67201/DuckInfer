#include "tokenizer.hpp"

#include "pipeline_registry.hpp"
#include "storage/filesystem.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ios>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace duckinfer::model {
namespace {

struct TokenizerBytes {
    const char * data;
    std::size_t  size;
};

struct TokenizerIds {
    const std::uint32_t * data;
    std::size_t           size;
};

// Rust owns the returned buffers until their matching release function is called.
extern "C" {
TokenizerHandle * duckinfer_tokenizer_load(
    const char *     json,
    std::size_t      size,
    const char *     pipeline_tokens,
    std::size_t      pipeline_size,
    TokenizerBytes * error
) noexcept;
TokenizerIds duckinfer_tokenizer_encode(
    const TokenizerHandle * handle,
    const char *            text,
    std::size_t             size,
    TokenizerBytes *        error
) noexcept;
TokenizerBytes duckinfer_tokenizer_decode(
    const TokenizerHandle * handle,
    const std::uint32_t *   ids,
    std::size_t             size,
    TokenizerBytes *        error
) noexcept;
void duckinfer_tokenizer_release(TokenizerHandle * handle) noexcept;
void duckinfer_tokenizer_release_bytes(TokenizerBytes bytes) noexcept;
void duckinfer_tokenizer_release_ids(TokenizerIds ids) noexcept;

TokenizerDecodeStreamHandle * duckinfer_tokenizer_decode_stream_open() noexcept;
TokenizerBytes                duckinfer_tokenizer_decode_stream_push(
                   const TokenizerHandle *       tokenizer,
                   TokenizerDecodeStreamHandle * stream,
                   std::uint32_t                 id,
                   TokenizerBytes *              error
               ) noexcept;
TokenizerBytes duckinfer_tokenizer_decode_stream_finish(
    const TokenizerHandle *             tokenizer,
    const TokenizerDecodeStreamHandle * stream,
    TokenizerBytes *                    error
) noexcept;
void duckinfer_tokenizer_decode_stream_release(TokenizerDecodeStreamHandle * stream) noexcept;

ChatTemplateHandle * duckinfer_chat_template_load(
    const char *     config_json,
    std::size_t      size,
    TokenizerBytes * error
) noexcept;
TokenizerBytes duckinfer_chat_template_render(
    const ChatTemplateHandle * handle,
    const char *               messages_json,
    std::size_t                size,
    TokenizerBytes *           error
) noexcept;
void duckinfer_chat_template_release(ChatTemplateHandle * handle) noexcept;
}

template <typename Buffer, void (*Release)(Buffer) noexcept> class TokenizerBuffer {
  public:
    explicit TokenizerBuffer(Buffer buffer) : buffer_(buffer) {}

    ~TokenizerBuffer() { Release(buffer_); }

    TokenizerBuffer(const TokenizerBuffer &)             = delete;
    TokenizerBuffer & operator=(const TokenizerBuffer &) = delete;

    auto view() const { return std::span(buffer_.data, buffer_.size); }

  private:
    Buffer buffer_;
};

using OwnedTokenizerBytes = TokenizerBuffer<TokenizerBytes, duckinfer_tokenizer_release_bytes>;
using OwnedTokenizerIds   = TokenizerBuffer<TokenizerIds, duckinfer_tokenizer_release_ids>;

std::string read_tokenizer_file(
    const std::filesystem::path & path,
    const std::string &           filename,
    std::size_t                   limit = std::numeric_limits<std::size_t>::max()
) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        throw std::runtime_error("Could not open tokenizer file '" + filename + "'");
    }

    const auto size = static_cast<std::streamoff>(file.tellg());
    if (!std::in_range<std::size_t>(size) || !std::in_range<std::streamsize>(size) ||
        static_cast<std::size_t>(size) > limit) {
        throw std::runtime_error("Invalid size for tokenizer file '" + filename + "'");
    }

    std::string json(static_cast<std::size_t>(size), '\0');
    if (!file.seekg(0) || !file.read(json.data(), static_cast<std::streamsize>(size))) {
        throw std::runtime_error("Could not read tokenizer file '" + filename + "'");
    }
    return json;
}

namespace fs = std::filesystem;
using Json   = nlohmann::json;

void require_pipeline_file(const fs::path & path) {
    if (!fs::is_regular_file(fs::symlink_status(path))) {
        throw std::runtime_error("Expected a regular pipeline file: " + path.filename().string());
    }
}

Json read_pipeline_metadata(const fs::path & path) {
    constexpr std::size_t MAX_METADATA_BYTES = 1U << 20U;
    require_pipeline_file(path);
    const auto name     = path.filename().string();
    const auto json     = read_tokenizer_file(path, name, MAX_METADATA_BYTES);
    auto       metadata = Json::parse(json, nullptr, false);
    if (!metadata.is_object()) {
        throw std::runtime_error("Expected a JSON object in " + name);
    }
    return metadata;
}

const PipelineComponent & tokenizer_component(const PipelineSpec & pipeline, const Json & index) {
    const auto spec = std::ranges::find(pipeline.components, "tokenizer", &PipelineComponent::name);
    if (spec == pipeline.components.end() || pipeline.tokenizer_markers.empty() ||
        !index.contains("_blocks_class_name") ||
        index.at("_blocks_class_name") != pipeline.blocks_class_name) {
        throw std::runtime_error("model_index.json: unsupported tokenizer or blocks class");
    }
    const auto entry = index.find(spec->name);
    if (entry == index.end() || !entry->is_array() || entry->size() != 3 ||
        entry->at(0) != spec->library || entry->at(1) != spec->class_name ||
        !entry->at(2).is_object()) {
        throw std::runtime_error("model_index.json: invalid tokenizer declaration");
    }
    const auto & options = entry->at(2);
    if (!options.contains("subfolder") || options.at("subfolder") != spec->name ||
        (options.contains("type_hint") &&
         options.at("type_hint") != Json::array({ spec->library, spec->class_name })) ||
        (options.contains("variant") && !options.at("variant").is_null())) {
        throw std::runtime_error("model_index.json: invalid tokenizer options");
    }
    return *spec;
}

void check_tokenizer_error(const OwnedTokenizerBytes & error, std::string_view action) {
    const auto message = error.view();
    if (!message.empty()) {
        throw std::runtime_error(
            std::string(action) + ": " + std::string(message.begin(), message.end())
        );
    }
}

}  // namespace

Tokenizer Tokenizer::from_pipeline(const fs::path & root) {
    const auto index = read_pipeline_metadata(root / "model_index.json");
    if (!index.contains("_class_name") || !index.at("_class_name").is_string()) {
        throw std::runtime_error("model_index.json: expected string _class_name");
    }
    const auto   pipeline  = resolve_pipeline(index.at("_class_name").get<std::string>());
    const auto & spec      = tokenizer_component(pipeline, index);
    const auto   directory = root / spec.name;
    if (!fs::is_directory(fs::symlink_status(directory))) {
        throw std::runtime_error("Expected a local tokenizer directory without symlinks");
    }
    const auto config = read_pipeline_metadata(directory / spec.config_file);
    for (const auto & [field, expected] : spec.required_fields.items()) {
        if (!config.contains(field) || config.at(field) != expected) {
            throw std::runtime_error(
                std::string(spec.config_file) + ": expected " + field + " = " + expected.dump()
            );
        }
    }
    const auto file = directory / "tokenizer.json";
    require_pipeline_file(file);
    const Json tokens{ { "config", config },
                       { "first_marker_id", pipeline.first_marker_id },
                       { "markers", pipeline.tokenizer_markers } };
    return Tokenizer(file, tokens.dump());
}

Tokenizer::Tokenizer(const fs::path & tokenizer_file) : Tokenizer(tokenizer_file, {}) {}

Tokenizer::Tokenizer(const fs::path & tokenizer_file, std::string_view pipeline_tokens) {
    const auto     filename = storage::path_to_utf8(tokenizer_file);
    const auto     json     = read_tokenizer_file(tokenizer_file, filename);
    TokenizerBytes error{};
    auto *         handle = duckinfer_tokenizer_load(
        json.data(),
        json.size(),
        pipeline_tokens.data(),
        pipeline_tokens.size(),
        &error
    );
    const OwnedTokenizerBytes load_error(error);
    handle_.reset(handle, duckinfer_tokenizer_release);
    check_tokenizer_error(load_error, "Could not load tokenizer file '" + filename + "'");
}

Tokenizer::~Tokenizer() = default;

Tokenizer::Tokenizer(Tokenizer &&) noexcept             = default;
Tokenizer & Tokenizer::operator=(Tokenizer &&) noexcept = default;

std::vector<std::uint32_t> Tokenizer::encode(std::string_view text) const {
    TokenizerBytes          error{};
    const OwnedTokenizerIds encoded(
        duckinfer_tokenizer_encode(handle_.get(), text.data(), text.size(), &error)
    );
    check_tokenizer_error(OwnedTokenizerBytes(error), "Could not encode text");
    const auto ids = encoded.view();
    return { ids.begin(), ids.end() };
}

std::string Tokenizer::decode(std::span<const std::uint32_t> ids) const {
    TokenizerBytes            error{};
    const OwnedTokenizerBytes decoded(
        duckinfer_tokenizer_decode(handle_.get(), ids.data(), ids.size(), &error)
    );
    check_tokenizer_error(OwnedTokenizerBytes(error), "Could not decode token IDs");
    const auto text = decoded.view();
    return { text.begin(), text.end() };
}

TokenizerDecodeStream Tokenizer::start_decode_stream() const {
    return TokenizerDecodeStream(handle_);
}

TokenizerDecodeStream::TokenizerDecodeStream(std::shared_ptr<const TokenizerHandle> tokenizer) :
    tokenizer_(std::move(tokenizer)),
    handle_(duckinfer_tokenizer_decode_stream_open()) {}

TokenizerDecodeStream::~TokenizerDecodeStream() = default;

TokenizerDecodeStream::TokenizerDecodeStream(TokenizerDecodeStream &&) noexcept = default;
TokenizerDecodeStream & TokenizerDecodeStream::operator=(TokenizerDecodeStream &&) noexcept =
    default;

void TokenizerDecodeStream::ReleaseHandle::operator()(TokenizerDecodeStreamHandle * handle
) const noexcept {
    duckinfer_tokenizer_decode_stream_release(handle);
}

std::string TokenizerDecodeStream::push(std::uint32_t id) {
    TokenizerBytes            error{};
    const OwnedTokenizerBytes decoded(
        duckinfer_tokenizer_decode_stream_push(tokenizer_.get(), handle_.get(), id, &error)
    );
    check_tokenizer_error(OwnedTokenizerBytes(error), "Could not decode streamed token ID");
    const auto text = decoded.view();
    return { text.begin(), text.end() };
}

std::string TokenizerDecodeStream::finish() {
    const auto                handle = std::move(handle_);
    TokenizerBytes            error{};
    const OwnedTokenizerBytes decoded(
        duckinfer_tokenizer_decode_stream_finish(tokenizer_.get(), handle.get(), &error)
    );
    check_tokenizer_error(OwnedTokenizerBytes(error), "Could not finish token decoding");
    const auto text = decoded.view();
    return { text.begin(), text.end() };
}

ChatTemplate::ChatTemplate(const std::filesystem::path & tokenizer_config) {
    const auto     filename = storage::path_to_utf8(tokenizer_config);
    const auto     json     = read_tokenizer_file(tokenizer_config, filename);
    TokenizerBytes error{};
    handle_.reset(duckinfer_chat_template_load(json.data(), json.size(), &error));
    check_tokenizer_error(
        OwnedTokenizerBytes(error),
        "Could not load chat template from '" + filename + "'"
    );
}

ChatTemplate::~ChatTemplate() = default;

ChatTemplate::ChatTemplate(ChatTemplate &&) noexcept             = default;
ChatTemplate & ChatTemplate::operator=(ChatTemplate &&) noexcept = default;

void ChatTemplate::ReleaseHandle::operator()(ChatTemplateHandle * handle) const noexcept {
    duckinfer_chat_template_release(handle);
}

std::string ChatTemplate::render(std::string_view messages_json) const {
    TokenizerBytes            error{};
    const OwnedTokenizerBytes rendered(duckinfer_chat_template_render(
        handle_.get(),
        messages_json.data(),
        messages_json.size(),
        &error
    ));
    check_tokenizer_error(OwnedTokenizerBytes(error), "Could not render chat template");
    const auto prompt = rendered.view();
    return { prompt.begin(), prompt.end() };
}

}  // namespace duckinfer::model
