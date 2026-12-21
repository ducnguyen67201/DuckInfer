#include "engine_process.hpp"

#include "../terminal_color.hpp"
#include "../transport/ipc_address.hpp"
#include "cli/arguments.hpp"
#include "model/cpu/memory_options.hpp"
#include "model/device.hpp"
#include "model/weight_format.hpp"
#include "served_model.hpp"

#include <uv.h>

#include <array>
#include <atomic>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace duckinfer {
namespace {

constexpr std::uint64_t    STARTUP_TIMEOUT_MS       = 5'000;
constexpr std::uint64_t    MODEL_STARTUP_TIMEOUT_MS = 30ULL * 60 * 1'000;
constexpr std::size_t      MAX_ENDPOINT_BYTES       = 128;
constexpr std::string_view READY_PREFIX             = "Engine ready ";
constexpr std::string_view LOOPBACK_PREFIX          = "tcp://127.0.0.1:";

void check_uv(int result, std::string_view action) {
    if (result < 0) {
        throw std::runtime_error(std::string(action) + ": " + uv_strerror(result));
    }
}

std::string executable_path() {
    std::string path(1'024, '\0');
    for (;;) {
        auto      length = path.size();
        const int result = uv_exepath(path.data(), &length);
        if (result != UV_ENOBUFS) {
            check_uv(result, "Find the DuckInfer executable");
            if (length < path.size() - 1) {
                path.resize(length);
                return path;
            }
        }
        path.resize(path.size() * 2);
    }
}

std::string parse_ready_endpoint(std::string_view line) {
    if (line.ends_with('\r')) {
        line.remove_suffix(1);
    }
    if (!line.starts_with(READY_PREFIX)) {
        throw std::runtime_error("Expected readiness from the engine process");
    }
    line.remove_prefix(READY_PREFIX.size());
    if (!line.starts_with(LOOPBACK_PREFIX)) {
        throw std::runtime_error("Expected a loopback engine endpoint");
    }
    transport::validate_local_engine_address(line);
    return std::string(line);
}

}  // namespace

class EngineProcess::Impl {
  public:
    Impl() { check_uv(uv_loop_init(&loop_), "Initialize the engine process loop"); }

    ~Impl() {
        if (loop_thread_.joinable()) {
            uv_async_send(&stop_);
            loop_thread_.join();
        } else {
            close_handles();
            uv_run(&loop_, UV_RUN_DEFAULT);
        }
        uv_loop_close(&loop_);
    }

    void start(
        const std::optional<std::string> & model_source,
        model::DeviceSpec                  device,
        bool                               log_kv_cache,
        bool                               verbose,
        const model::cpu::MemoryOptions &  memory,
        model::WeightFormat                format
    ) {
        check_uv(uv_pipe_init(&loop_, &output_, 0), "Initialize the engine output pipe");
        check_uv(uv_timer_init(&loop_, &startup_timer_), "Initialize the engine startup timer");
        check_uv(uv_async_init(&loop_, &stop_, on_stop), "Initialize the engine shutdown signal");

        output_.data        = this;
        startup_timer_.data = this;
        stop_.data          = this;
        child_.data         = this;

        watch_startup_signal(interrupt_, SIGINT);
        watch_startup_signal(terminate_, SIGTERM);

        expect_model_ = model_source.has_value();

        // Start the engine in a separate process with the requested --device.
        // The engine resolves auto after reading the model's config.
        spawn(model_source, device, log_kv_cache, verbose, memory, format);

        check_uv(
            uv_read_start(
                reinterpret_cast<uv_stream_t *>(&output_),
                allocate_output,
                on_engine_output
            ),
            "Read engine readiness"
        );
        const auto startup_timeout = model_source ? MODEL_STARTUP_TIMEOUT_MS : STARTUP_TIMEOUT_MS;
        check_uv(
            uv_timer_start(&startup_timer_, on_startup_timeout, startup_timeout, 0),
            "Start the engine startup timer"
        );
        uv_run(&loop_, UV_RUN_DEFAULT);

        if (!startup_error_.empty()) {
            throw std::runtime_error(std::string(startup_error_));
        }
        if (uv_is_active(reinterpret_cast<uv_handle_t *>(&child_)) == 0) {
            throw std::runtime_error("The engine process exited before startup completed");
        }
        const std::string_view record(readiness_.data(), readiness_length_);
        endpoint_ = parse_ready_endpoint(record.substr(0, endpoint_length_));
        if (model_source) {
            auto identity = record.substr(endpoint_length_ + 1);
            if (identity.ends_with('\r')) {
                identity.remove_suffix(1);
            }
            served_model_ = ServedModel::decode(identity, *model_source);
            const terminal_color::Palette diagnostics(stderr);
            std::cerr << diagnostics.apply(terminal_color::Style::Accent, "Engine PID:") << ' '
                      << child_.pid << '\n';
        }

        uv_close(reinterpret_cast<uv_handle_t *>(&startup_timer_), nullptr);
        uv_close(reinterpret_cast<uv_handle_t *>(&interrupt_), nullptr);
        uv_close(reinterpret_cast<uv_handle_t *>(&terminate_), nullptr);
        running_     = true;
        loop_thread_ = std::thread([this] {
            uv_run(&loop_, UV_RUN_DEFAULT);
        });
    }

    bool running() const { return running_.load(); }

    const std::string & endpoint() const { return endpoint_; }

    const std::optional<ServedModel> & served_model() const { return served_model_; }

  private:
    void watch_startup_signal(uv_signal_t & watcher, int signal) {
        check_uv(uv_signal_init(&loop_, &watcher), "Initialize the engine startup signal watcher");
        watcher.data = this;
        check_uv(
            uv_signal_start(&watcher, on_startup_signal, signal),
            "Watch for engine startup interruption"
        );
    }

    void spawn(
        const std::optional<std::string> & model_source,
        model::DeviceSpec                  device,
        bool                               log_kv_cache,
        bool                               verbose,
        const model::cpu::MemoryOptions &  memory,
        model::WeightFormat                format
    ) {
        auto                executable        = executable_path();
        std::string         mode              = "engine";
        std::string         automatic         = "--automatic";
        std::string         device_flag       = "--device";
        auto                device_arg        = model::format_device(device);
        std::string         model_flag        = "--model";
        auto                model_arg         = model_source.value_or("");
        std::string         log_kv_cache_flag = "--log-kv-cache";
        std::string         verbose_flag      = "--verbose";
        std::vector<char *> arguments{
            executable.data(), mode.data(), automatic.data(), device_flag.data(), device_arg.data(),
        };
        if (model_source) {
            arguments.push_back(model_flag.data());
            arguments.push_back(model_arg.data());
        }
        if (log_kv_cache) {
            arguments.push_back(log_kv_cache_flag.data());
        }
        if (verbose) {
            arguments.push_back(verbose_flag.data());
        }
        std::string flag(cli::QUANTIZATION_OPTION), value(model::weight_format_name(format));
        if (format != model::WeightFormat::Fp32) {
            arguments.push_back(flag.data());
            arguments.push_back(value.data());
        }
        auto memory_args = cli::format_memory_options(memory);
        for (auto & arg : memory_args) {
            arguments.push_back(arg.data());
        }
        arguments.push_back(nullptr);

        std::array<uv_stdio_container_t, 3> streams{};
        streams[0].flags       = UV_IGNORE;
        // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange) libuv specifies this flag combination.
        streams[1].flags       = static_cast<uv_stdio_flags>(UV_CREATE_PIPE | UV_WRITABLE_PIPE);
        streams[1].data.stream = reinterpret_cast<uv_stream_t *>(&output_);
        streams[2].flags       = UV_INHERIT_FD;
        streams[2].data.fd     = 2;

        uv_process_options_t options{};
        options.file        = executable.c_str();
        options.args        = arguments.data();
        options.stdio       = streams.data();
        options.stdio_count = static_cast<int>(streams.size());
        options.exit_cb     = on_exit;

        check_uv(uv_spawn(&loop_, &child_, &options), "Start the engine process");
    }

    static void allocate_output(
        uv_handle_t *                handle,
        [[maybe_unused]] std::size_t suggested_size,
        uv_buf_t *                   buffer
    ) {
        auto & self = *static_cast<Impl *>(handle->data);
        *buffer     = uv_buf_init(
            self.output_buffer_.data(),
            static_cast<unsigned int>(self.output_buffer_.size())
        );
    }

    static void on_engine_output(uv_stream_t * stream, ssize_t length, const uv_buf_t * buffer) {
        auto & self = *static_cast<Impl *>(stream->data);
        if (length < 0) {
            uv_close(reinterpret_cast<uv_handle_t *>(stream), nullptr);
            self.finish_startup("The engine output closed before it reported readiness");
        } else if (length > 0 && !self.startup_complete_) {
            const auto count = static_cast<std::size_t>(length);
            self.receive_readiness({ buffer->base, count });
        }
    }

    // A pipe read can split either line or deliver both together. Parse the
    // bounded record after uv_run returns so exceptions never cross libuv.
    void receive_readiness(std::string_view chunk) {
        for (const char byte : chunk) {
            if (byte == '\n') {
                if (!endpoint_received_) {
                    endpoint_length_   = readiness_length_;
                    endpoint_received_ = true;
                } else {
                    finish_startup({});
                    return;
                }
                if (!expect_model_) {
                    finish_startup({});
                    return;
                }
            }
            if ((!endpoint_received_ && readiness_length_ == MAX_ENDPOINT_BYTES) ||
                readiness_length_ == readiness_.size()) {
                finish_startup("The engine readiness record exceeded the size limit");
                return;
            }
            readiness_[readiness_length_++] = byte;
        }
    }

    static void on_startup_timeout(uv_timer_t * timer) {
        auto & self = *static_cast<Impl *>(timer->data);
        self.finish_startup("Timed out waiting for engine startup");
    }

    static void on_startup_signal(uv_signal_t * watcher, [[maybe_unused]] int signal) {
        auto & self = *static_cast<Impl *>(watcher->data);
        self.finish_startup("Engine startup interrupted");
    }

    static void on_exit(uv_process_t * process, std::int64_t exit_status, int signal) {
        auto & self   = *static_cast<Impl *>(process->data);
        self.running_ = false;
        uv_close(reinterpret_cast<uv_handle_t *>(process), nullptr);
        const bool exited_successfully = exit_status == 0 && signal == 0;
        self.finish_startup(
            exited_successfully ? "The engine process exited before it reported readiness" :
                                  "The engine process failed before it reported readiness"
        );
    }

    void finish_startup(std::string_view error) {
        if (!startup_complete_) {
            startup_complete_ = true;
            startup_error_    = error;
            uv_stop(&loop_);
        }
    }

    static void on_stop(uv_async_t * async) { static_cast<Impl *>(async->data)->close_handles(); }

    void close_handles() {
        uv_walk(
            &loop_,
            [](uv_handle_t * handle, void *) {
                if (uv_is_closing(handle) != 0) {
                    return;
                }
                if (uv_handle_get_type(handle) == UV_PROCESS && uv_is_active(handle) != 0) {
                    uv_process_kill(reinterpret_cast<uv_process_t *>(handle), SIGKILL);
                } else {
                    uv_close(handle, nullptr);
                }
            },
            nullptr
        );
    }

    uv_loop_t             loop_{};
    uv_pipe_t             output_{};
    uv_timer_t            startup_timer_{};
    uv_signal_t           interrupt_{};
    uv_signal_t           terminate_{};
    uv_async_t            stop_{};
    uv_process_t          child_{};
    std::thread           loop_thread_;
    std::atomic_bool      running_{ false };
    std::array<char, 256> output_buffer_{};

    // Allow a separator after the address and a trailing CR on Windows.
    std::array<char, MAX_ENDPOINT_BYTES + ServedModel::MAX_RECORD_BYTES + 2> readiness_{};

    std::size_t                endpoint_length_   = 0;
    bool                       endpoint_received_ = false;
    bool                       expect_model_      = false;
    std::optional<ServedModel> served_model_;
    std::size_t                readiness_length_ = 0;
    bool                       startup_complete_ = false;
    std::string_view           startup_error_;
    std::string                endpoint_;
};

void EngineProcess::initialize(int argc, char ** argv) {
    uv_setup_args(argc, argv);
}

EngineProcess::EngineProcess(
    const std::optional<std::string> & model_source,
    model::DeviceSpec                  device,
    bool                               log_kv_cache,
    bool                               verbose,
    model::cpu::MemoryOptions          memory,
    model::WeightFormat                format
) :
    impl_(std::make_unique<Impl>()) {
    impl_->start(model_source, device, log_kv_cache, verbose, memory, format);
}

EngineProcess::~EngineProcess() = default;

const std::string & EngineProcess::endpoint() const {
    return impl_->endpoint();
}

bool EngineProcess::running() const {
    return impl_->running();
}

const std::optional<ServedModel> & EngineProcess::served_model() const {
    return impl_->served_model();
}

}  // namespace duckinfer
