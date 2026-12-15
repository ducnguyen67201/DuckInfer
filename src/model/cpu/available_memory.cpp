#include "available_memory.hpp"

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

#ifdef __APPLE__
#    include <mach/mach.h>
#    include <sys/resource.h>
#elif defined(__linux__)
#    include <sys/resource.h>

#    include <fstream>
#elif defined(_WIN32)
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
// psapi.h depends on the Windows SDK types above.
#    include <psapi.h>
#endif

namespace duckinfer::model::cpu {
namespace {

using Bytes = std::optional<std::size_t>;

std::size_t remaining(std::size_t limit, std::size_t used) {
    return used < limit ? limit - used : 0;
}

Bytes byte_count(std::size_t pages, std::size_t page_size) {
    if (page_size == 0 || pages > std::numeric_limits<std::size_t>::max() / page_size) {
        return std::nullopt;
    }
    return pages * page_size;
}

class Measurements {
  public:
    void record(const std::string & name, Bytes bytes) {
        if (!bytes) {
            result_.complete = false;
            result_.details += name + "=unavailable ";
            return;
        }
        result_.details += name + "=" + std::to_string(*bytes) + "B ";
        if (!result_.available_bytes || *bytes < *result_.available_bytes) {
            result_.available_bytes = bytes;
            source_                 = name;
        }
    }

    void limit(const std::string & name, std::size_t maximum, Bytes used) {
        if (!used) {
            record(name + "_usage", std::nullopt);
            record(name + "_limit", maximum);
            return;
        }
        result_.details += name + "_limit=" + std::to_string(maximum) + "B ";
        record(name, remaining(maximum, *used));
    }

    MemorySnapshot finish() {
        result_.details += "source=" + source_;
        return std::move(result_);
    }

  private:
    MemorySnapshot result_;
    std::string    source_ = "unknown";
};

Bytes decimal(std::string_view text) {
    std::size_t        value = 0;
    const auto * const begin = text.data();
    const auto * const end   = begin + text.size();
    const auto [next, error] = std::from_chars(begin, end, value);
    if (error != std::errc{} || next != end) {
        return std::nullopt;
    }
    return value;
}

Bytes proc_bytes(const std::optional<std::string> & file, std::string_view field) {
    std::istringstream input(file.value_or(""));
    for (std::string line; std::getline(input, line);) {
        if (line.starts_with(field)) {
            std::istringstream row(line.substr(field.size()));
            std::string        size;
            std::string        unit;
            row >> size >> unit;
            const auto kib = decimal(size);
            if (kib && unit == "kB") {
                return byte_count(*kib, 1024);
            }
        }
    }
    return std::nullopt;
}

bool has_memory_controller(const std::string & controllers) {
    return ("," + controllers + ",").find(",memory,") != std::string::npos;
}

std::string mount_path(std::string path) {
    // mountinfo escapes whitespace and backslashes in paths as octal.
    for (auto i = path.find('\\'); i != std::string::npos; i = path.find('\\', i + 1)) {
        const auto digits = path.substr(i + 1, 3);
        if (digits == "040" || digits == "011" || digits == "012" || digits == "134") {
            path.replace(i, 4, 1, static_cast<char>(std::stoi(digits, nullptr, 8)));
        }
    }
    return path;
}

void read_hierarchy(
    Measurements &                  measurements,
    const memory_detail::ReadFile & read,
    bool                            v2,
    const std::string &             mount,
    std::string                     relative,
    bool                            exposes_root
) {
    // v1 encodes unlimited as LONG_MAX rounded down to a kernel page (up to 64 KiB).
    constexpr std::uint64_t V1_UNLIMITED = std::numeric_limits<std::int64_t>::max() - 65535;
    const auto *            maximum_file = v2 ? "/memory.max" : "/memory.limit_in_bytes";
    const auto *            usage_file   = v2 ? "/memory.current" : "/memory.usage_in_bytes";
    // Walk the relative suffix only. The empty suffix is the mount itself, including a mount at /.
    for (int depth = 0;; ++depth) {
        const auto path    = mount == "/" ? relative : mount + relative;
        const auto name    = (v2 ? "cgroup_v2_" : "cgroup_v1_") + std::to_string(depth);
        const auto maximum = read(path + maximum_file);
        if (!maximum) {
            // The physical v2 root and groups without a delegated controller lack memory.max.
            const auto controllers = v2 ? read(path + "/cgroup.controllers") : std::nullopt;
            const bool physical_root =
                exposes_root && relative.empty() && !read(path + "/cgroup.type");
            if (!controllers || read(path + usage_file) ||
                (!physical_root && controllers->find("memory") != std::string::npos)) {
                measurements.record(name, std::nullopt);
            }
        } else if (*maximum != (v2 ? "max" : "-1")) {
            const auto limit = decimal(*maximum);
            if (!limit) {
                measurements.record(name, std::nullopt);
            } else if (v2 || *limit < V1_UNLIMITED) {
                measurements.limit(name, *limit, decimal(read(path + usage_file).value_or("")));
            }
        }
        if (relative.empty()) {
            return;
        }
        const auto last = relative.rfind('/');
        if (last == std::string::npos) {
            measurements.record("cgroup_path", std::nullopt);
            return;
        }
        relative.resize(last);
    }
}

void read_cgroups(Measurements & measurements, const memory_detail::ReadFile & read) {
    const auto membership = read("/proc/self/cgroup");
    if (!membership || membership->empty()) {
        measurements.record("cgroup_membership", std::nullopt);
        return;
    }
    std::istringstream groups(*membership);
    std::string        group;
    bool               v2 = true;
    for (std::string line; std::getline(groups, line);) {
        const auto start = line.find(':');
        const auto end   = line.find(':', start + 1);
        if (start == std::string::npos || end == std::string::npos ||
            !line.substr(end + 1).starts_with('/')) {
            measurements.record("cgroup_membership", std::nullopt);
            return;
        }
        if (has_memory_controller(line.substr(start + 1, end - start - 1))) {
            group = line.substr(end + 1);
            v2    = false;
            break;
        }
        if (line.starts_with("0::")) {
            group = line.substr(end + 1);
        }
    }
    if (group.empty()) {
        return;
    }
    std::istringstream         mounts(read("/proc/self/mountinfo").value_or(""));
    bool                       found = false;
    std::optional<std::string> namespace_mount;
    bool                       ambiguous = false;
    for (std::string line; std::getline(mounts, line);) {
        const auto separator = line.find(" - ");
        if (separator == std::string::npos) {
            continue;
        }
        std::istringstream fields(line.substr(separator + 3));
        std::string        type;
        std::string        source;
        std::string        options;
        fields >> type >> source >> options;
        const bool matches =
            v2 ? type == "cgroup2" : type == "cgroup" && has_memory_controller(options);
        if (!matches) {
            continue;
        }
        std::istringstream prefix(line.substr(0, separator));
        std::string        unused;
        std::string        root;
        std::string        mount;
        if (!(prefix >> unused >> unused >> unused >> root >> mount)) {
            continue;
        }
        root  = mount_path(root);
        mount = mount_path(mount);
        if (group == "/" && root != "/") {
            // A namespace may expose its root under a host path. Prefer an exact mount if present.
            ambiguous       = namespace_mount.has_value();
            namespace_mount = mount;
            continue;
        }
        if (root != "/" && group != root && !group.starts_with(root + "/")) {
            continue;
        }
        const auto relative = group == root ? "" : group.substr(root == "/" ? 0 : root.size());
        if (relative.find("/../") != std::string::npos || relative.ends_with("/..")) {
            continue;
        }
        read_hierarchy(measurements, read, v2, mount, relative, root == "/");
        found = true;
    }
    if (!found) {
        if (namespace_mount && !ambiguous) {
            read_hierarchy(measurements, read, v2, *namespace_mount, "", false);
        } else {
            measurements.record(
                ambiguous ? "ambiguous_cgroup_mount" : "cgroup_mount",
                std::nullopt
            );
        }
    }
}

}  // namespace

namespace memory_detail {

MemorySnapshot linux_memory(const ReadFile & read_file, Bytes address_limit, Bytes data_limit) {
    Measurements readings;
    readings.record("MemAvailable", proc_bytes(read_file("/proc/meminfo"), "MemAvailable:"));
    if (address_limit || data_limit) {
        const auto status = read_file("/proc/self/status");
        if (address_limit) {
            readings.limit("RLIMIT_AS", *address_limit, proc_bytes(status, "VmSize:"));
        }
        if (data_limit) {
            readings.limit("RLIMIT_DATA", *data_limit, proc_bytes(status, "VmData:"));
        }
    }
    read_cgroups(readings, read_file);
    auto result = readings.finish();
    result.details += " cgroup_scope=visible";
    return result;
}

Bytes mac_available_bytes(MacPages pages, std::size_t page_size) {
    // free_count includes speculative pages. The inactive/file-backed overlap is an estimate.
    const auto reclaimable =
        std::min(pages.inactive, remaining(pages.file_backed, pages.speculative));
    if (reclaimable > std::numeric_limits<std::size_t>::max() - pages.free) {
        return std::nullopt;
    }
    return byte_count(pages.free + reclaimable, page_size);
}

}  // namespace memory_detail

#ifdef __APPLE__
MemorySnapshot available_memory() {
    Measurements           readings;
    const auto             host      = mach_host_self();
    vm_size_t              page_size = 0;
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    const bool             ok =
        host_page_size(host, &page_size) == KERN_SUCCESS &&
        host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count) ==
            KERN_SUCCESS &&
        count >= HOST_VM_INFO64_REV1_COUNT;
    mach_port_deallocate(mach_task_self(), host);
    const memory_detail::MacPages pages{
        vm.free_count,
        vm.inactive_count,
        vm.external_page_count,
        vm.speculative_count,
    };
    readings.record(
        "macOS_estimate",
        ok ? memory_detail::mac_available_bytes(pages, page_size) : std::nullopt
    );

    struct rlimit limit = {};
    if (getrlimit(RLIMIT_RSS, &limit) != 0) {
        readings.record("RLIMIT_RSS", std::nullopt);
    } else if (limit.rlim_cur != RLIM_INFINITY) {
        mach_task_basic_info_data_t task{};
        count             = MACH_TASK_BASIC_INFO_COUNT;
        const auto status = task_info(
            mach_task_self(),
            MACH_TASK_BASIC_INFO,
            reinterpret_cast<task_info_t>(&task),
            &count
        );
        readings.limit(
            "RLIMIT_RSS",
            limit.rlim_cur,
            status == KERN_SUCCESS ? Bytes(task.resident_size) : std::nullopt
        );
    }
    return readings.finish();
}
#elif defined(__linux__)
MemorySnapshot available_memory() {
    const auto read = [](const std::string & path) -> std::optional<std::string> {
        std::ifstream input(path);
        if (!input) {
            return std::nullopt;
        }
        std::ostringstream data;
        data << input.rdbuf();
        auto text = std::move(data).str();
        if (text.ends_with('\n')) {
            text.pop_back();
        }
        return text;
    };
    struct rlimit address      = {};
    struct rlimit data         = {};
    const bool    address_ok   = getrlimit(RLIMIT_AS, &address) == 0;
    const bool    data_ok      = getrlimit(RLIMIT_DATA, &data) == 0;
    const auto    finite_limit = [](bool ok, const struct rlimit & limit) -> Bytes {
        return ok && limit.rlim_cur != RLIM_INFINITY ? Bytes(limit.rlim_cur) : std::nullopt;
    };
    auto result = memory_detail::linux_memory(
        read,
        finite_limit(address_ok, address),
        finite_limit(data_ok, data)
    );
    if (!address_ok) {
        result.complete = false;
        result.details += " RLIMIT_AS=unavailable";
    }
    if (!data_ok) {
        result.complete = false;
        result.details += " RLIMIT_DATA=unavailable";
    }
    return result;
}
#elif defined(_WIN32)
MemorySnapshot available_memory() {
    Measurements   readings;
    MEMORYSTATUSEX status{};
    status.dwLength        = sizeof(status);
    const auto have_status = GlobalMemoryStatusEx(&status);
    if (have_status) {
        readings.record("available_physical", status.ullAvailPhys);
        readings.record("available_commit", status.ullAvailPageFile);
        readings.record("available_virtual", status.ullAvailVirtual);
    } else {
        readings.record("GlobalMemoryStatusEx", std::nullopt);
    }

    PERFORMANCE_INFORMATION system{};
    if (GetPerformanceInfo(&system, sizeof(system))) {
        if (!have_status) {
            readings.record(
                "available_physical",
                byte_count(system.PhysicalAvailable, system.PageSize)
            );
        }
        readings.record(
            "system_commit",
            byte_count(remaining(system.CommitLimit, system.CommitTotal), system.PageSize)
        );
    } else {
        readings.record("system_commit", std::nullopt);
    }

    const auto process = GetCurrentProcess();
    BOOL       in_job  = FALSE;
    if (!IsProcessInJob(process, nullptr, &in_job)) {
        readings.record("job_membership", std::nullopt);
        return readings.finish();
    }
    if (!in_job) {
        return readings.finish();
    }

    JOBOBJECT_EXTENDED_LIMIT_INFORMATION job{};
    if (!QueryInformationJobObject(
            nullptr,
            JobObjectExtendedLimitInformation,
            &job,
            sizeof(job),
            nullptr
        )) {
        readings.record("job_limits", std::nullopt);
        return readings.finish();
    }
    const auto flags = job.BasicLimitInformation.LimitFlags;
    if (flags & JOB_OBJECT_LIMIT_PROCESS_MEMORY) {
        PROCESS_MEMORY_COUNTERS_EX counters{};
        const auto                 ok = GetProcessMemoryInfo(
            process,
            reinterpret_cast<PROCESS_MEMORY_COUNTERS *>(&counters),
            sizeof(counters)
        );
        readings.limit(
            "process_commit",
            job.ProcessMemoryLimit,
            ok ? Bytes(counters.PrivateUsage) : std::nullopt
        );
    }
    if (flags & JOB_OBJECT_LIMIT_JOB_MEMORY) {
        // JobObjectMemoryUsageInformation in Microsoft's hcsshim. Some SDKs omit the name.
        constexpr auto JOB_MEMORY_USAGE = static_cast<JOBOBJECTINFOCLASS>(28);

        struct {
            ULONG64 current;
            ULONG64 peak;
        } usage{};

        const auto ok =
            QueryInformationJobObject(nullptr, JOB_MEMORY_USAGE, &usage, sizeof(usage), nullptr);
        readings.limit("job_commit", job.JobMemoryLimit, ok ? Bytes(usage.current) : std::nullopt);
    }
    return readings.finish();
}
#else
MemorySnapshot available_memory() {
    return { std::nullopt, false, "unsupported platform" };
}
#endif

}  // namespace duckinfer::model::cpu
