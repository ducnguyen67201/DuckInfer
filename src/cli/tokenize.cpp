#include "tokenize.hpp"

#include "arguments.hpp"
#include "checkpoint_source.hpp"
#include "tokenizer/tokenizer.hpp"

#include <filesystem>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>
#include <ostream>

namespace duckinfer::cli {
namespace {

model::Tokenizer load_tokenizer(const std::filesystem::path & source) {
    namespace fs = std::filesystem;
    if (fs::is_directory(source) && fs::exists(fs::symlink_status(source / "model_index.json"))) {
        return model::Tokenizer::from_pipeline(source);
    }
    return model::Tokenizer(resolve_tokenizer_file(source));
}

}  // namespace

void tokenize_text(const TokenizeArguments & arguments, std::ostream & out) {
    const auto tokenizer    = load_tokenizer(arguments.source);
    const auto token_ids    = tokenizer.encode(arguments.text);
    const auto decoded_text = tokenizer.decode(token_ids);

    if (arguments.output == TokenizeOutput::DecodedText) {
        out << decoded_text << '\n';
        return;
    }

    const auto result = nlohmann::json::object({
        { "token_ids", token_ids },
        { "decoded_text", decoded_text },
    });
    out << result.dump() << '\n';
}

}  // namespace duckinfer::cli
