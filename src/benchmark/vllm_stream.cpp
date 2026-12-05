#include "stream.hpp"

#include <curl/curl.h>
#include <curl/easy.h>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace duckinfer::benchmark {
namespace {

using Json        = nlohmann::json;
using CurlHandle  = std::unique_ptr<CURL, decltype(&curl_easy_cleanup)>;
using CurlHeaders = std::unique_ptr<curl_slist, decltype(&curl_slist_free_all)>;

constexpr long             HTTP_OK         = 200;
constexpr std::string_view SSE_DATA_PREFIX = "data:";

void check_curl(CURLcode result, std::string_view action) {
    if (result != CURLE_OK) {
        throw std::runtime_error(std::string(action) + ": " + curl_easy_strerror(result));
    }
}

class CurlRuntime {
  public:
    CurlRuntime() { check_curl(curl_global_init(CURL_GLOBAL_DEFAULT), "Initialize vLLM HTTP client"); }

    ~CurlRuntime() { curl_global_cleanup(); }

    CurlRuntime(const CurlRuntime &)             = delete;
    CurlRuntime & operator=(const CurlRuntime &) = delete;
};

template <typename Value> void set_option(CURL * request, CURLoption option, Value value) {
    check_curl(curl_easy_setopt(request, option, value), "Configure vLLM HTTP request");
}

long response_status(CURL * request) {
    long status = 0;
    check_curl(curl_easy_getinfo(request, CURLINFO_RESPONSE_CODE, &status), "Read vLLM HTTP status");
    return status;
}

std::uint64_t read_token_count(const Json & usage, const char * field) {
    const auto count = usage.find(field);
    if (count == usage.end() || !count->is_number_unsigned()) {
        throw std::runtime_error("Invalid vLLM usage token count: " + std::string(field));
    }
    return count->get<std::uint64_t>();
}

class CompletionStream {
  public:
    explicit CompletionStream(const TextSink & on_text) : on_text_(on_text) {}

    void append(std::span<const char> chunk) {
        std::string_view bytes(chunk.data(), chunk.size());
        while (!bytes.empty() && !done_) {
            if (skip_line_feed_) {
                skip_line_feed_ = false;
                if (bytes.front() == '\n') {
                    bytes.remove_prefix(1);
                    continue;
                }
            }

            const auto newline = bytes.find_first_of("\r\n");
            line_.append(bytes.substr(0, newline));
            if (newline == std::string_view::npos) {
                break;
            }
            skip_line_feed_ = bytes[newline] == '\r';
            bytes.remove_prefix(newline + 1);
            read_line();
            line_.clear();
        }
    }

    bool done() const { return done_; }

    std::optional<TokenUsage> usage() const { return usage_; }

  private:
    void read_line() {
        std::string_view field = line_;
        if (field.starts_with(SSE_DATA_PREFIX)) {
            field.remove_prefix(SSE_DATA_PREFIX.size());
            if (field.starts_with(' ')) {
                field.remove_prefix(1);
            }
            event_.append(field);
            event_.push_back('\n');
        } else if (field.empty() && !event_.empty()) {
            event_.pop_back();
            read_event();
            event_.clear();
        }
    }

    void read_event() {
        if (event_ == "[DONE]") {
            done_ = true;
            return;
        }

        const auto chunk = Json::parse(event_, nullptr, false);
        if (!chunk.is_object() || event_.find('\0') != std::string::npos) {
            throw std::runtime_error("Expected a JSON object in the vLLM event stream");
        }
        if (const auto error = chunk.find("error"); error != chunk.end() && !error->is_null()) {
            throw std::runtime_error("vLLM returned a streaming error");
        }
        if (const auto usage = chunk.find("usage"); usage != chunk.end() && !usage->is_null()) {
            usage_ = TokenUsage{
                .prompt_tokens = read_token_count(*usage, "prompt_tokens"),
                .output_tokens = read_token_count(*usage, "completion_tokens"),
            };
        }

        const auto choices = chunk.find("choices");
        if (choices == chunk.end() || !choices->is_array() || choices->size() > 1) {
            throw std::runtime_error("Invalid choices in the vLLM event stream");
        }
        if (choices->empty()) {
            return;
        }
        const auto & choice = choices->front();
        const auto   text   = choice.find("text");
        if (text == choice.end() || !text->is_string()) {
            throw std::runtime_error("Missing text in the vLLM event stream");
        }
        const auto & content = text->get_ref<const std::string &>();
        if (!content.empty()) {
            on_text_(content);
        }
    }

    const TextSink &          on_text_;
    std::string               line_;
    std::string               event_;
    std::optional<TokenUsage> usage_;
    bool                      skip_line_feed_ = false;
    bool                      done_           = false;
};

struct ResponseBody {
    CURL *             request;
    CompletionStream & stream;
    std::exception_ptr error{};
};

std::size_t write_body(char * data, std::size_t /*element_size*/, std::size_t byte_count, void * context) noexcept {
    auto & response = *static_cast<ResponseBody *>(context);
    try {
        if (response_status(response.request) != HTTP_OK) {
            return 0;
        }
        response.stream.append(std::span(data, byte_count));
        // The SSE terminator completes the request even if the server leaves the HTTP connection open.
        return response.stream.done() ? 0 : byte_count;
    } catch (...) {
        response.error = std::current_exception();
        return 0;
    }
}

}  // namespace

std::optional<TokenUsage> stream_vllm(const StreamRequest & request, const TextSink & on_text) {
    const auto timeout = request.timeout.count();
    if (timeout <= 0 || !std::in_range<long>(timeout)) {
        throw std::invalid_argument("Expected a positive vLLM request timeout in milliseconds");
    }

    const auto url  = "http://127.0.0.1:" + std::to_string(request.port) + "/v1/completions";
    const auto body = Json::object({
                                       { "model",          request.model                 },
                                       { "prompt",         request.prompt                },
                                       { "max_tokens",     request.max_output_tokens     },
                                       { "temperature",    0                             },
                                       { "stream",         true                          },
                                       { "stream_options", { { "include_usage", true } } },
    })
                          .dump();

    static const CurlRuntime runtime;
    const CurlHeaders        headers(curl_slist_append(nullptr, "Content-Type: application/json"), curl_slist_free_all);
    const CurlHandle         handle(curl_easy_init(), curl_easy_cleanup);
    if (!handle || !headers) {
        throw std::runtime_error("Could not create the vLLM HTTP request");
    }

    auto *           curl = handle.get();
    CompletionStream stream(on_text);
    ResponseBody     response{ .request = curl, .stream = stream };
    set_option(curl, CURLOPT_URL, url.c_str());
    set_option(curl, CURLOPT_HTTPHEADER, headers.get());
    set_option(curl, CURLOPT_POSTFIELDS, body.c_str());
    set_option(curl, CURLOPT_PROXY, "");
    set_option(curl, CURLOPT_NOSIGNAL, 1L);
    set_option(curl, CURLOPT_TIMEOUT_MS, static_cast<long>(timeout));
    set_option(curl, CURLOPT_WRITEFUNCTION, static_cast<curl_write_callback>(write_body));
    set_option(curl, CURLOPT_WRITEDATA, static_cast<void *>(&response));

    const auto result = curl_easy_perform(curl);
    if (response.error) {
        std::rethrow_exception(response.error);
    }
    if (const auto status = response_status(curl); status != 0 && status != HTTP_OK) {
        throw std::runtime_error("vLLM returned HTTP " + std::to_string(status) + " from /v1/completions");
    }
    if (!stream.done() || result != CURLE_WRITE_ERROR) {
        check_curl(result, "Stream vLLM request");
    }
    if (!stream.done()) {
        throw std::runtime_error("vLLM event stream ended without [DONE]");
    }
    return stream.usage();
}

}  // namespace duckinfer::benchmark
