#include "tokenize.hpp"

#include "arguments.hpp"
#include "checkpoint_source.hpp"
#include "tokenizer/tokenizer_registry.hpp"

#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>
#include <ostream>

namespace duckinfer::cli {

void tokenize_text(const TokenizeArguments & arguments, std::ostream & out) {
    const auto config       = resolve_tokenization_config(arguments.source);
    const auto encoder      = model::load_prompt_encoder(config);
    const auto token_ids    = encoder.encode(arguments.text);
    const auto decoded_text = encoder.decode(token_ids);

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
