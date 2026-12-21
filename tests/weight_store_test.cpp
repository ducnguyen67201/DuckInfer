#include "model/weight_store.hpp"

#include "checkpoint_fixture.hpp"
#include "model/safetensors.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace {

namespace fs = std::filesystem;
using duckinfer::model::tensor_value;
using duckinfer::model::WeightLease;
using duckinfer::model::WeightStore;
using duckinfer::test::expect;
using duckinfer::test::TemporaryDirectory;
using duckinfer::test::write_file;

static_assert(!std::is_copy_constructible_v<WeightLease> && !std::is_copy_assignable_v<WeightLease>);

void write_shard(const fs::path & path, std::string_view header, std::string_view payload) {
    std::string   file;
    std::uint64_t length = header.size();
    for (std::size_t i = 0; i < sizeof(length); ++i) {
        file.push_back(static_cast<char>(length & 0xffU));
        length >>= 8U;
    }
    write_file(path, file.append(header).append(payload));
}

void write_component(const fs::path & root) {
    using std::string_view_literals::operator""sv;
    write_file(
        root / "model.safetensors.index.json",
        R"({"weight_map":{
        "a":"a.safetensors","empty":"a.safetensors","b":"b.safetensors","target":"b.safetensors"}})"
    );
    write_shard(
        root / "a.safetensors",
        R"({
        "a":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]},
        "empty":{"dtype":"F32","shape":[0],"data_offsets":[4,4]}})",
        "\x00\x40\x80\xbf"sv
    );
    write_shard(
        root / "b.safetensors",
        R"({
        "b":{"dtype":"F16","shape":[1],"data_offsets":[0,2]},
        "target":{"dtype":"F32","shape":[3],"data_offsets":[2,14]}})",
        "\x00\x40\x00\x00\x80\x3f\x00\x00\x00\xc0\x00\x00\x00\x3f"sv
    );
}

std::string
expect_rejected(WeightStore & store, std::string_view name, const std::stop_token & stop = {}) {
    try {
        (void) store.acquire(name, stop);
    } catch (const std::runtime_error & error) {
        return error.what();
    }
    throw std::runtime_error("Unexpectedly acquired " + std::string(name));
}

void expect_moved(const WeightLease & lease) {
    try {
        (void) lease.view();
    } catch (const std::logic_error &) {
        return;
    }
    throw std::runtime_error("Moved lease still exposes its view");
}

void test_exact_read_and_budget(const fs::path & root) {
    auto selected = WeightStore::open(root, 12, "target");
    expect(selected.index().shard_count == 2, "Skipped other shard headers");
    expect_rejected(selected, "a");
    const auto selected_lease = selected.acquire("target");
    expect(selected_lease.view().bytes.size() == 12, "Selected shard missing");

    auto       small = WeightStore::open(root, 11);
    const auto error = expect_rejected(small, "target");
    expect(
        error.find("12") != std::string::npos && error.find("11") != std::string::npos,
        "Limit error omitted required or allowed bytes"
    );
    expect(
        small.payload_bytes_requested() == 0 && small.live_bytes() == 0,
        "Oversize read consumed bytes"
    );

    auto store = WeightStore::open(root, 12);
    expect_rejected(store, "missing");
    const auto empty = store.acquire("empty");
    expect(
        empty.view().bytes.empty() && store.live_bytes() == 0 &&
            store.payload_bytes_requested() == 0,
        "Missing or empty tensor consumed bytes"
    );
    {
        const auto first = store.acquire("a");
        expect(tensor_value(first.view(), 1) == -1.0F, "Wrong first shard value");
        expect_rejected(store, "target");
        expect(
            store.live_bytes() == 4 && store.payload_bytes_requested() == 4,
            "Aggregate limit failure changed the active lease or read more payload"
        );
    }
    {
        const auto   lease  = store.acquire("target");
        const auto & target = lease.view();
        expect(
            target.name == "target" && target.bytes.size() == 12 &&
                tensor_value(target, 0) == 1.0F && tensor_value(target, 1) == -2.0F &&
                tensor_value(target, 2) == 0.5F,
            "Incorrect slice of second shard"
        );
        expect(
            store.live_bytes() == 12 && store.payload_bytes_requested() == 16,
            "Read outside the requested tensor"
        );
    }
    expect(
        store.live_bytes() == 0 && store.peak_bytes() == 12,
        "Incorrect accounting after release"
    );
}

void test_lease_ownership(const fs::path & root) {
    auto store = WeightStore::open(root, 6);
    {
        auto first  = store.acquire("a");
        auto second = store.acquire("b");
        auto moved  = std::move(first);
        expect(store.live_bytes() == 6, "Move changed the reservation");
        expect_moved(first);
        moved = std::move(second);
        expect_moved(second);
        expect(
            store.live_bytes() == 2 && tensor_value(moved.view(), 0) == 2.0F,
            "Move assignment did not replace the original reservation"
        );
    }
    expect(store.live_bytes() == 0, "Moved lease leaked bytes");
    const auto survivor = WeightStore::open(root, 12).acquire("target");
    expect(
        survivor.view().name == "target" && tensor_value(survivor.view(), 1) == -2.0F,
        "Lease lost its storage after store destruction"
    );
}

void test_cancellation(const fs::path & root) {
    auto             store = WeightStore::open(root, 12);
    std::stop_source stop;

    struct ConsumerFailure : std::exception {};

    try {
        const auto   lease    = store.acquire("target", stop.get_token());
        const auto & borrowed = lease.view();
        stop.request_stop();
        expect(
            store.live_bytes() == 12 && tensor_value(borrowed, 2) == 0.5F,
            "Cancellation released a borrowed tensor"
        );
        throw ConsumerFailure{};
    } catch (const ConsumerFailure &) {
        expect(store.live_bytes() == 0, "Consumer exception leaked the lease");
    }
    expect_rejected(store, "target", stop.get_token());
    expect(
        store.payload_bytes_requested() == 12 && store.live_bytes() == 0,
        "Cancelled read consumed bytes"
    );
    const auto retry = store.acquire("target");
    expect(
        store.live_bytes() == 12 && retry.view().bytes.size() == 12,
        "Could not reuse capacity after cancellation"
    );
}

void test_changed_shard(const fs::path & root) {
    auto       store = WeightStore::open(root, 12);
    const auto path  = root / "b.safetensors";
    fs::resize_file(path, fs::file_size(path) - 1);
    expect_rejected(store, "target");
    expect(store.live_bytes() == 0, "Truncated shard leaked a reservation");
    const auto retry = store.acquire("a");
    expect(tensor_value(retry.view(), 0) == 2.0F, "Unchanged shard failed after truncation");
}

}  // namespace

int main() {
    try {
        const TemporaryDirectory directory;
        write_component(directory.path());
        test_exact_read_and_budget(directory.path());
        test_lease_ownership(directory.path());
        test_cancellation(directory.path());
        test_changed_shard(directory.path());
        return EXIT_SUCCESS;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
