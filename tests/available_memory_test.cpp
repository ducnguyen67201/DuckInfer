#include "model/cpu/available_memory.hpp"

#include <cstddef>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>

namespace {

using duckinfer::model::cpu::MemorySnapshot;
using duckinfer::model::cpu::memory_detail::mac_available_bytes;
using Files = std::map<std::string, std::string>;

void expect(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

MemorySnapshot snapshot(
    const Files &              files,
    std::optional<std::size_t> address_limit = std::nullopt,
    std::optional<std::size_t> data_limit    = std::nullopt
) {
    const auto read = [&](const std::string & path) -> std::optional<std::string> {
        const auto file = files.find(path);
        if (file == files.end()) {
            return std::nullopt;
        }
        return file->second;
    };
    return duckinfer::model::cpu::memory_detail::linux_memory(read, address_limit, data_limit);
}

void test_linux_ancestor_and_process_limits() {
    Files files{
        { "/proc/meminfo", "MemFree: 1 kB\nMemAvailable: 10 kB\nCached: 5 kB" },
        { "/proc/self/cgroup", "0::/parent/leaf" },
        { "/proc/self/mountinfo", "9 8 0:13 / /cg rw shared:5 - cgroup2 cgroup rw" },
        { "/cg/parent/leaf/memory.max", "9000" },
        { "/cg/parent/leaf/memory.current", "1000" },
        { "/cg/parent/memory.max", "20000" },
        { "/cg/parent/memory.current", "16000" },
        { "/cg/cgroup.controllers", "cpu memory io" },
        { "/proc/self/status", "VmRSS: 1 kB\nVmSize: 2 kB\nVmData: 1 kB" },
    };
    const auto limited = snapshot(files);
    expect(
        limited.complete && limited.available_bytes == 4000 &&
            limited.details.find("source=cgroup_v2_1") != std::string::npos,
        "Parent usage must include siblings"
    );
    expect(snapshot(files, 3072).available_bytes == 1024, "Address space must use VmSize");
    expect(snapshot(files, 1024).available_bytes == 0, "Address space underflow");
    const auto data = snapshot(files, 3072, 1536);
    expect(
        data.complete && data.available_bytes == 512 &&
            data.details.find("source=RLIMIT_DATA") != std::string::npos,
        "Finite RLIMIT_DATA must use VmData"
    );
    expect(snapshot(files, std::nullopt, 512).available_bytes == 0, "Data segment underflow");
    files["/proc/self/status"] = "VmSize: 2 kB";
    const auto missing_data    = snapshot(files, 3072, 1536);
    expect(
        !missing_data.complete && missing_data.available_bytes == 1024,
        "Missing VmData lost address-space bound"
    );
    files["/cg/parent/memory.max"] = "max";
    expect(snapshot(files).available_bytes == 8000, "Unbounded parent hid a finite leaf");
    files["/cg/parent/leaf/memory.max"] = "max";
    expect(
        snapshot(files).available_bytes == 10240,
        "Expected MemAvailable in bytes without re-adding caches"
    );
    files.erase("/cg/parent/leaf/memory.max");
    files["/cg/parent/leaf/cgroup.controllers"] = "cpu";
    expect(
        !snapshot(files).complete,
        "A readable memory.current indicates the controller is active"
    );
    files.erase("/cg/parent/leaf/memory.current");
    expect(snapshot(files).complete, "A disabled memory controller should impose no bound");
    files.erase("/proc/self/mountinfo");
    const auto missing = snapshot(files);
    expect(
        !missing.complete && missing.available_bytes == 10240,
        "Missing cgroup mount must flag partial telemetry"
    );
}

void test_linux_root_mount() {
    Files files{
        { "/proc/meminfo", "MemAvailable: 20 kB" },
        { "/proc/self/cgroup", "0::/work" },
        { "/proc/self/mountinfo", "9 8 0:13 / / rw - cgroup2 cgroup rw" },
        { "/work/memory.max", "max" },
        { "/memory.max", "10000" },
        { "/memory.current", "8000" },
    };
    auto result = snapshot(files);
    expect(result.complete && result.available_bytes == 2000, "Missed a tighter ancestor at /");
    files["/proc/self/cgroup"] = "0::/";
    files["/proc/self/mountinfo"] =
        "9 8 0:13 /other /other rw - cgroup2 cgroup rw\n10 8 0:13 / / rw - cgroup2 cgroup rw";
    files["/other/memory.max"]     = "100";
    files["/other/memory.current"] = "100";
    result                         = snapshot(files);
    expect(
        result.complete && result.available_bytes == 2000,
        "Unrelated mount masked the exact cgroup root"
    );
    files.erase("/memory.max");
    files.erase("/memory.current");
    files["/cgroup.controllers"] = "cpu memory";
    files["/cgroup.type"]        = "domain";
    expect(
        !snapshot(files).complete,
        "A container root with unreadable memory limits looked unlimited"
    );
    files["/proc/self/mountinfo"] =
        "9 8 0:13 /other /other rw - cgroup2 cgroup rw\n10 8 0:13 /another /cg rw - cgroup2 cgroup "
        "rw";
    expect(
        !snapshot(files).complete,
        "Ambiguous cgroup namespace selected an unrelated controller"
    );
}

void test_linux_namespace_and_incomplete_readings() {
    Files files{
        { "/proc/meminfo", "MemAvailable: 20 kB" },
        { "/proc/self/cgroup", "0::/" },
        { "/proc/self/mountinfo", "9 8 0:13 /container /cg rw - cgroup2 cgroup rw" },
        { "/cg/memory.max", "10000" },
        { "/cg/memory.current", "12000" },
    };
    auto result = snapshot(files);
    expect(result.complete && result.available_bytes == 0, "Exhausted cgroup is a valid zero");
    files.erase("/cg/memory.current");
    result = snapshot(files);
    expect(
        !result.complete && result.available_bytes == 10000,
        "Missing usage must preserve the known hard limit"
    );
    files["/proc/meminfo"]      = "MemAvailable: 18446744073709551615 kB";
    files["/cg/memory.current"] = "1000";
    result                      = snapshot(files);
    expect(
        !result.complete && result.available_bytes == 9000,
        "Host byte overflow lost a known cgroup bound"
    );
    files["/cg/memory.max"] = "not-a-limit";
    result                  = snapshot(files);
    expect(
        !result.complete && !result.available_bytes,
        "Invalid readings must not become a zero measurement"
    );
}

void test_linux_v1_memory_controller() {
    const Files files{
        { "/proc/meminfo", "MemAvailable: 20 kB" },
        { "/proc/self/cgroup", "0::/unified\n4:cpu,memory:/team/worker" },
        { "/proc/self/mountinfo",
          "9 8 0:13 /team /my\\040groups rw - cgroup cgroup rw,cpu,memory" },
        { "/my groups/memory.limit_in_bytes", "9223372036854771712" },
        { "/my groups/worker/memory.limit_in_bytes", "14000" },
        { "/my groups/worker/memory.usage_in_bytes", "1000" },
    };
    const auto result = snapshot(files);
    expect(
        result.complete && result.available_bytes == 13000,
        "v1 mount root, memory controller or unlimited limit"
    );
}

void test_mac_estimate() {
    expect(
        mac_available_bytes({ 20, 16, 12, 2 }, 16384) == 30 * 16384,
        "Speculative pages counted twice"
    );
    expect(
        mac_available_bytes({ 20, 5, 12, 2 }, 4096) == 25 * 4096,
        "Inactive count should cap estimated reclaim"
    );
    expect(mac_available_bytes({ 20, 5, 2, 3 }, 4096) == 20 * 4096, "File-backed count underflow");
    constexpr auto MAX_BYTES = std::numeric_limits<std::size_t>::max();
    expect(
        !mac_available_bytes({ MAX_BYTES, 2, 2, 0 }, 4096) &&
            !mac_available_bytes({ MAX_BYTES, 0, 0, 0 }, 4096),
        "macOS page overflow"
    );
}

}  // namespace

int main() {
    try {
        test_linux_ancestor_and_process_limits();
        test_linux_root_mount();
        test_linux_namespace_and_incomplete_readings();
        test_linux_v1_memory_controller();
        test_mac_estimate();
        const auto native = duckinfer::model::cpu::available_memory();
        expect(
            !native.details.empty() && (!native.complete || native.available_bytes),
            "Missing native diagnostic"
        );
        std::cout << native.details << '\n';
        return EXIT_SUCCESS;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
