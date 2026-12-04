#include "tokenize.hpp"

#include "arguments.hpp"
#include "checkpoint_source.hpp"
#include "tokenizer/tokenizer.hpp"

#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>
#include <ostream>

namespace duckinfer::cli {

void tokenize_text(const TokenizeArguments & arguments, std::ostream & out) {
    const model::Tokenizer tokenizer(resolve_tokenizer_file(arguments.source));
    const auto             token_ids    = tokenizer.encode(arguments.text);
    const auto             decoded_text = tokenizer.decode(token_ids);

    if (arguments.output == TokenizeOutput::DecodedText) {
        out << decoded_text << '\n';
        return;
    }

    const auto result = nlohmann::json::object({
        { "token_ids",    token_ids    },
        { "decoded_text", decoded_text },
    });
    out << result.dump() << '\n';
}

}  // namespace duckinfer::cli
