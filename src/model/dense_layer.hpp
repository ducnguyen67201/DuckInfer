#ifndef DUCKINFER_MODEL_DENSE_LAYER_HPP
#define DUCKINFER_MODEL_DENSE_LAYER_HPP

#include <utility>

namespace duckinfer::model {

// Run attention followed by the feed-forward network, adding a residual after each.
// The selected backend supplies the operations and owns its activation buffers.
template <typename Hidden, typename Operations>
auto forward_dense_layer(Hidden input, const Operations & operations) {
    const auto attention_input  = operations.normalize_attention_input(input);
    auto       attention_output = operations.attention(attention_input);
    const auto hidden           = operations.add_residual(input, std::move(attention_output));

    const auto mlp_input  = operations.normalize_mlp_input(hidden);
    auto       mlp_output = operations.feed_forward(mlp_input);
    return operations.add_residual(hidden, std::move(mlp_output));
}

}  // namespace duckinfer::model

#endif  // DUCKINFER_MODEL_DENSE_LAYER_HPP
