#include "model/weight_store.hpp"

#include "checkpoint_fixture.hpp"
#include "model/safetensors.hpp"
#include "model/tensor_index.hpp"

#include <array>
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
#include <system_error>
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

constexpr auto MODEL_INDEX     = "model.safetensors.index.json";
constexpr auto DIFFUSION_INDEX = "diffusion_pytorch_model.safetensors.index.json";
constexpr auto MODEL_FILE      = "model.safetensors";
constexpr auto DIFFUSION_FILE  = "diffusion_pytorch_model.safetensors";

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

void write_component(const fs::path & root, const char * index) {
    using std::string_view_literals::operator""sv;
    write_file(
        root / index,
        R"({"metadata":{"total_size":18},"weight_map":{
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

void expect_open_rejected(
    const fs::path & root,
    std::string_view diagnostic,
    std::string_view selected = {}
) {
    try {
        (void) WeightStore::open(root, 12, selected);
    } catch (const std::runtime_error & error) {
        expect(
            std::string_view(error.what()).find(diagnostic) != std::string_view::npos,
            error.what()
        );
        return;
    }
    throw std::runtime_error("Unexpectedly opened invalid component");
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
    expect(
        selected.index().shard_count == 2 && selected.index().declared_bytes == 18 &&
            selected.index().weight_bytes == 18 && selected.payload_bytes_requested() == 0,
        "Incorrect shard metadata or unexpected payload read"
    );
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
        small.payload_bytes_requested() == 0 && small.live_bytes() == 0 && small.peak_bytes() == 0,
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
    expect(
        expect_rejected(store, "target", stop.get_token()).find("cancelled") != std::string::npos,
        "Expected a cancellation error"
    );
    expect(
        store.payload_bytes_requested() == 12 && store.live_bytes() == 0 &&
            store.peak_bytes() == 12,
        "Cancelled read consumed bytes"
    );
    const auto retry = store.acquire("target");
    expect(
        store.live_bytes() == 12 && retry.view().bytes.size() == 12 &&
            store.payload_bytes_requested() == 24 && store.peak_bytes() == 12,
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

void test_single_file(const char * filename) {
    using std::string_view_literals::operator""sv;
    const TemporaryDirectory directory;
    const auto &             root   = directory.path();
    constexpr auto           HEADER = R"({"__metadata__":{"format":"pt"},
        "a":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]},
        "b":{"dtype":"F32","shape":[2],"data_offsets":[2,10]}})"sv;
    write_shard(root / filename, HEADER, "\x00\x40\x00\x00\x00\xc0\x00\x00\x00\x3f"sv);

    const auto   index = duckinfer::model::read_tensor_index(root);
    const auto & entry = index.tensors.at("b");
    expect(
        index.shard_count == 1 && index.tensors.size() == 2 && !index.declared_bytes &&
            index.weight_bytes == 10 && index.metadata_bytes_requested == 8 + HEADER.size() &&
            index.payload_bytes_requested == 0 && entry.shard == filename &&
            entry.file_offset == 8 + HEADER.size() + 2 && entry.length == 8,
        "Incorrect single-file metadata"
    );
    expect_open_rejected(root, "Unknown tensor", "missing");
    auto             store = WeightStore::open(root, 10, "b");
    std::stop_source stop;
    stop.request_stop();
    expect_rejected(store, "b", stop.get_token());
    expect(
        store.live_bytes() == 0 && store.peak_bytes() == 0 && store.payload_bytes_requested() == 0,
        "Cancelled single-file read reserved or requested bytes"
    );
    {
        const auto a = store.acquire("a");
        const auto b = store.acquire("b");
        expect_rejected(store, "a");
        store.close();
        store.close();
        expect(
            expect_rejected(store, "b").find("closed") != std::string::npos,
            "Closed store accepted a read or checked budget before closure"
        );
        expect(
            tensor_value(a.view(), 0) == 2.0F && tensor_value(b.view(), 0) == -2.0F &&
                tensor_value(b.view(), 1) == 0.5F && store.live_bytes() == 10,
            "Closing the store invalidated live leases"
        );
    }
    expect_rejected(store, "a");
    expect(
        store.live_bytes() == 0 && store.peak_bytes() == 10 &&
            store.payload_bytes_requested() == 10,
        "Incorrect counters after close and release"
    );
}

void test_partial_last_chunk() {
    using std::string_view_literals::operator""sv;
    const TemporaryDirectory directory;
    std::string              payload(1U << 20U, '\0');
    payload += "\x00\x00\x80\x3f"sv;
    write_shard(
        directory.path() / MODEL_FILE,
        R"({"x":{"dtype":"F32","shape":[262145],"data_offsets":[0,1048580]}})",
        payload
    );
    auto       store = WeightStore::open(directory.path(), payload.size());
    const auto lease = store.acquire("x");
    expect(
        tensor_value(lease.view(), 262143) == 0.0F && tensor_value(lease.view(), 262144) == 1.0F &&
            store.payload_bytes_requested() == payload.size() &&
            store.peak_bytes() == payload.size(),
        "Incorrect final partial read or byte count"
    );
}

void test_ambiguous_layouts() {
    constexpr std::array     NAMES{ MODEL_INDEX, DIFFUSION_INDEX, MODEL_FILE, DIFFUSION_FILE };
    const TemporaryDirectory directory;
    const auto &             root = directory.path();
    expect_open_rejected(root, "model.safetensors.index.json");
    for (std::size_t i = 0; i < NAMES.size(); ++i) {
        write_file(root / NAMES[i], "");
        for (std::size_t j = 0; j < i; ++j) {
            write_file(root / NAMES[j], "");
            expect_open_rejected(root, "Ambiguous");
            fs::remove(root / NAMES[j]);
        }
        fs::remove(root / NAMES[i]);
    }
}

void test_invalid_single_file() {
    const TemporaryDirectory directory;
    const auto &             root = directory.path();
    const auto               path = root / DIFFUSION_FILE;
    fs::create_directory(path);
    expect_open_rejected(root, "regular file");
    fs::remove(path);
    write_shard(path, "{}", "");
    expect_open_rejected(root, "tensor count");
    write_shard(path, R"({"bad\nname":{"dtype":"F16","shape":[1],"data_offsets":[0,2]}})", "xx");
    expect_open_rejected(root, "tensor name");
    write_shard(path, R"({"x":{"dtype":"F32","shape":[1],"data_offsets":[0,2]}})", "xx");
    expect_open_rejected(root, "Data offsets");
    write_shard(path, R"({"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})", "xx");
    expect_open_rejected(root, "Invalid data range");
    fs::remove(path);
    std::error_code error;
    fs::create_symlink(root / "missing", path, error);
    if (!error) {
        expect_open_rejected(root, "without symlinks");
    }
}

void test_invalid_diffusion_index() {
    const TemporaryDirectory directory;
    const auto &             root = directory.path();
    write_component(root, DIFFUSION_INDEX);
    fs::remove(root / "b.safetensors");
    expect_open_rejected(root, "b.safetensors", "a");
    write_file(root / DIFFUSION_INDEX, R"({"weight_map":{"a":"../a.safetensors"}})");
    expect_open_rejected(root, "Invalid shard filename");
}

}  // namespace

int main() {
    try {
        for (const auto * index : { MODEL_INDEX, DIFFUSION_INDEX }) {
            const TemporaryDirectory directory;
            write_component(directory.path(), index);
            test_exact_read_and_budget(directory.path());
            test_lease_ownership(directory.path());
            test_cancellation(directory.path());
            test_changed_shard(directory.path());
        }
        test_single_file(MODEL_FILE);
        test_single_file(DIFFUSION_FILE);
        test_partial_last_chunk();
        test_ambiguous_layouts();
        test_invalid_single_file();
        test_invalid_diffusion_index();
        return EXIT_SUCCESS;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
