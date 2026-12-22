#ifndef DUCKINFER_ENGINE_MEDIA_MEDIA_ID_HPP
#define DUCKINFER_ENGINE_MEDIA_MEDIA_ID_HPP

#include <random>
#include <string>

namespace duckinfer::media {

// Generate independent opaque keys for jobs, artifacts and read leases.
inline std::string random_id() {
    constexpr auto                          HEX = "0123456789abcdef";
    std::random_device                      random;
    std::uniform_int_distribution<unsigned> digit(0, 15);
    std::string                             id(32, '0');
    for (auto & character : id) {
        character = HEX[digit(random)];
    }
    return id;
}

}  // namespace duckinfer::media
#endif  // DUCKINFER_ENGINE_MEDIA_MEDIA_ID_HPP
