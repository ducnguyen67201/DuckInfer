#include "gateway_endpoint.hpp"

#include "../protocol/messages.hpp"
#include "../terminal_color.hpp"
#include "transport/http_message.hpp"
#include "video_download.hpp"

#include <algorithm>
#include <atomic>
#include <boost/asio/buffer.hpp>
#include <boost/asio/io_context.hpp>
#include <boost/asio/ip/address_v4.hpp>
#include <boost/asio/ip/basic_endpoint.hpp>
#include <boost/asio/ip/tcp.hpp>
#include <boost/asio/post.hpp>
#include <boost/asio/thread_pool.hpp>
#include <boost/asio/write.hpp>
#include <boost/beast/core/buffers_to_string.hpp>
#include <boost/beast/core/error.hpp>
#include <boost/beast/core/flat_buffer.hpp>
#include <boost/beast/core/role.hpp>
#include <boost/beast/core/stream_traits.hpp>
#include <boost/beast/core/string.hpp>
#include <boost/beast/core/string_type.hpp>
#include <boost/beast/core/tcp_stream.hpp>
#include <boost/beast/http/chunk_encode.hpp>
#include <boost/beast/http/empty_body.hpp>
#include <boost/beast/http/error.hpp>
#include <boost/beast/http/field.hpp>
#include <boost/beast/http/message.hpp>
#include <boost/beast/http/parser.hpp>
#include <boost/beast/http/read.hpp>
#include <boost/beast/http/serializer.hpp>
#include <boost/beast/http/status.hpp>
#include <boost/beast/http/string_body.hpp>
#include <boost/beast/http/verb.hpp>
#include <boost/beast/http/write.hpp>
#include <boost/beast/websocket/rfc6455.hpp>
#include <boost/beast/websocket/stream.hpp>
#include <boost/beast/websocket/stream_base.hpp>
#include <boost/system/system_error.hpp>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <exception>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>

namespace duckinfer {
namespace {

namespace net       = boost::asio;
namespace beast     = boost::beast;
namespace http      = beast::http;
namespace websocket = beast::websocket;

using beast::error_code;
using net::ip::tcp;

constexpr std::size_t          MAX_CONNECTIONS        = 64;
constexpr std::size_t          MAX_OUTBOUND_MESSAGES  = 64;
constexpr std::size_t          MAX_HTTP_STREAM_CHUNKS = 256;
constexpr std::size_t          MAX_OUTBOUND_BYTES     = 262'144;
constexpr std::uint32_t        MAX_HEADER_BYTES       = 8'192;
constexpr std::chrono::seconds HTTP_REQUEST_TIMEOUT{ 10 };

enum class HttpRoute : std::uint8_t {
    Generate,
    ChatCompletions,
    Unknown
};

HttpRoute route_for_target(beast::string_view target) {
    if (target == "/generate") {
        return HttpRoute::Generate;
    }
    if (target == "/v1/chat/completions") {
        return HttpRoute::ChatCompletions;
    }
    return HttpRoute::Unknown;
}

bool is_json_content_type(beast::string_view content_type) {
    const auto media_type = content_type.substr(0, content_type.find(';'));
    const auto first      = media_type.find_first_not_of(" \t");
    if (first == beast::string_view::npos) {
        return false;
    }
    const auto last = media_type.find_last_not_of(" \t");
    return beast::iequals(media_type.substr(first, last - first + 1), "application/json");
}

terminal_color::Style http_status_style(unsigned int status) {
    switch (status / 100) {
        case 2:
            return terminal_color::Style::Success;
        case 4:
            return terminal_color::Style::Warning;
        case 5:
            return terminal_color::Style::Error;
        default:
            return terminal_color::Style::Plain;
    }
}

template <typename Acceptor> error_code close_acceptor(Acceptor & acceptor) {
    error_code error;
    if constexpr (std::is_void_v<decltype(acceptor.close(error))>) {
        acceptor.close(error);
    } else {
        error = acceptor.close(error);
    }
    return error;
}

}  // namespace

class GatewayEndpoint::Impl : public std::enable_shared_from_this<Impl> {
  public:
    Impl(
        net::io_context &          io,
        std::uint16_t              port,
        WebSocketMessageHandler    on_websocket_message,
        WebSocketDisconnectHandler on_websocket_disconnect,
        ChatHandler                on_chat
    );

    std::uint16_t port() const;
    void          start();
    void          stop() noexcept;
    bool          send_websocket(ConnectionId connection, std::string message);

  private:
    class Session;

    void accept_next();
    void on_accept(error_code error, tcp::socket socket);
    void on_session_disconnect(ConnectionId connection, bool websocket_upgraded);

    tcp::acceptor                                              acceptor_;
    WebSocketMessageHandler                                    on_websocket_message_;
    WebSocketDisconnectHandler                                 on_websocket_disconnect_;
    ChatHandler                                                on_chat_;
    // Allocate file workers only on gateways that actually serve a download.
    std::optional<net::thread_pool>                            file_pool_;
    std::unordered_map<ConnectionId, std::shared_ptr<Session>> sessions_;
    ConnectionId                                               next_connection_id_ = 1;
    bool                                                       started_            = false;
};

class GatewayEndpoint::Impl::Session : public std::enable_shared_from_this<Session> {
  public:
    Session(tcp::socket socket, ConnectionId connection, std::weak_ptr<Impl> endpoint) :
        stream_(std::move(socket)),
        connection_(connection),
        endpoint_(std::move(endpoint)) {}

    void start() {
        request_.header_limit(MAX_HEADER_BYTES);
        request_.body_limit(protocol::MAX_MESSAGE_BYTES);
        auto & transport = beast::get_lowest_layer(stream_);
        transport.expires_after(HTTP_REQUEST_TIMEOUT);
        http::async_read_header(
            transport,
            incoming_,
            request_,
            [self = shared_from_this()](error_code error, std::size_t) {
                self->on_http_header(error);
            }
        );
    }

    bool send_websocket(std::string message) {
        if (!ready_) {
            return false;
        }
        if (outbound_.size() >= MAX_OUTBOUND_MESSAGES ||
            message.size() > MAX_OUTBOUND_BYTES - outbound_bytes_) {
            ready_ = false;
            net::post(stream_.get_executor(), [self = shared_from_this()] {
                self->disconnect();
            });
            return false;
        }

        outbound_bytes_ += message.size();
        outbound_.push_back(std::move(message));
        if (outbound_.size() == 1) {
            write_next();
        }
        return true;
    }

    void stop() noexcept {
        stopped_ = true;
        ready_   = false;
        if (http_cancelled_) {
            http_cancelled_->store(true);
        }
        if (const auto on_disconnect = std::exchange(http_stream_disconnected_, {})) {
            try {
                on_disconnect();
            } catch (...) {
                std::fputs("HTTP stream disconnect callback failed\n", stderr);
            }
        }
        beast::get_lowest_layer(stream_).close();
    }

  private:
    struct StreamingResponse {
        explicit StreamingResponse(unsigned int version) :
            header(static_cast<http::status>(HttpStatus::Ok), version),
            serializer(header) {
            header.keep_alive(false);
            header.set(http::field::content_type, "text/event-stream");
            header.set(http::field::cache_control, "no-cache");
            header.chunked(version >= 11);
        }

        http::response<http::empty_body>            header;
        http::response_serializer<http::empty_body> serializer;
        bool                                        writing  = true;
        bool                                        finished = false;
    };

    void on_http_header(error_code error) {
        if (!check_http_read(error)) {
            return;
        }

        switch (route_for_target(request_.get().target())) {
            case HttpRoute::Generate:
                upgrade_websocket();
                break;
            case HttpRoute::ChatCompletions:
                read_chat_request();
                break;
            case HttpRoute::Unknown:
                reject_request(HttpStatus::NotFound, "Unknown endpoint");
                break;
        }
    }

    void read_chat_request() {
        const auto & request = request_.get();
        if (request.method() != http::verb::post) {
            reject_request(HttpStatus::MethodNotAllowed, "Chat completions requires POST");
            return;
        }
        if (!is_json_content_type(request[http::field::content_type])) {
            reject_request(
                HttpStatus::UnsupportedMediaType,
                "Content-Type must be application/json"
            );
            return;
        }

        http::async_read(
            stream_.next_layer(),
            incoming_,
            request_,
            [self = shared_from_this()](error_code error, std::size_t) {
                self->on_chat_request(error);
            }
        );
    }

    void on_chat_request(error_code error) {
        if (!check_http_read(error)) {
            return;
        }
        const auto endpoint = endpoint_.lock();
        if (!endpoint) {
            disconnect();
            return;
        }

        try {
            http_cancelled_    = std::make_shared<std::atomic_bool>(false);
            const auto session = weak_from_this();
            auto       reply   = [session](HttpResponse response) {
                if (const auto self = session.lock()) {
                    self->write_http_response(std::move(response));
                }
            };
            endpoint->on_chat_(request_.get().body(), std::move(reply), response_stream());
        } catch (const std::exception &) {
            if (http_response_started_) {
                disconnect();
            } else {
                reject_request(
                    HttpStatus::InternalServerError,
                    "Could not process chat completion"
                );
            }
        }
    }

    HttpStream response_stream() {
        const auto session = weak_from_this();
        return {
            .write =
                [session](std::string data) {
                    if (const auto self = session.lock()) {
                        return self->write_http_stream(std::move(data));
                    }
                    return false;
                },
            .finish =
                [session] {
                    if (const auto self = session.lock()) {
                        self->finish_http_stream();
                    }
                },
            .cancelled = http_cancelled_,
            .watch_disconnect =
                [session](std::function<void()> on_disconnect) {
                    if (const auto self = session.lock()) {
                        self->watch_http_disconnect(std::move(on_disconnect));
                    } else if (on_disconnect) {
                        on_disconnect();
                    }
                },
            .download =
                [session](VideoDownload download) {
                    if (const auto self = session.lock()) {
                        self->start_video_download(std::move(download));
                    }
                },
        };
    }

    void start_video_download(VideoDownload download) {
        if (stopped_ || http_response_started_) {
            return;
        }
        const auto endpoint = endpoint_.lock();
        if (!endpoint) {
            disconnect();
            return;
        }
        http_response_started_ = true;
        async_send_video(
            stream_.next_layer(),
            endpoint->file_pool_,
            request_.get().version(),
            HTTP_REQUEST_TIMEOUT,
            std::move(download),
            std::bind_front(&Session::finish_video, shared_from_this())
        );
    }

    void finish_video(VideoDelivery result) {
        if (stopped_) {
            return;
        }
        if (result == VideoDelivery::Unavailable) {
            http_response_started_ = false;
            reject_request(HttpStatus::ServiceUnavailable, "Video download unavailable");
            return;
        }
        if (result == VideoDelivery::Sent) {
            log_http_response(200, "OK");
        }
        // A partial MP4 must end at the broken connection, without a JSON trailer.
        disconnect();
    }

    void watch_http_disconnect(std::function<void()> on_disconnect) {
        if (stopped_) {
            if (on_disconnect) {
                on_disconnect();
            }
            return;
        }
        http_stream_disconnected_ = std::move(on_disconnect);
        if (watching_http_disconnect_) {
            return;
        }
        watching_http_disconnect_ = true;
        // The client has sent its whole request. Further input and EOF both end this one-request connection.
        stream_.next_layer().socket().async_wait(
            tcp::socket::wait_read,
            [self = shared_from_this()](error_code) {
                self->disconnect();
            }
        );
    }

    bool write_http_stream(std::string data) {
        if (stopped_ || (http_response_started_ && !streaming_response_) ||
            (streaming_response_ && streaming_response_->finished)) {
            return false;
        }
        if (data.empty()) {
            return true;
        }
        if (outbound_.size() >= MAX_HTTP_STREAM_CHUNKS ||
            data.size() > MAX_OUTBOUND_BYTES - outbound_bytes_) {
            disconnect();
            return false;
        }

        outbound_.push_back(std::move(data));
        outbound_bytes_ += outbound_.back().size();
        if (!streaming_response_) {
            streaming_response_.emplace(request_.get().version());
            http_response_started_ = true;
            auto & transport       = stream_.next_layer();
            transport.expires_after(HTTP_REQUEST_TIMEOUT);
            http::async_write_header(
                transport,
                streaming_response_->serializer,
                [self = shared_from_this()](error_code error, std::size_t) {
                    if (error || self->stopped_) {
                        self->disconnect();
                        return;
                    }
                    self->write_http_stream_next();
                }
            );
        } else if (!streaming_response_->writing) {
            write_http_stream_next();
        }
        return true;
    }

    void finish_http_stream() {
        if (stopped_ || !streaming_response_ || streaming_response_->finished) {
            return;
        }
        streaming_response_->finished = true;
        if (!streaming_response_->writing) {
            write_http_stream_next();
        }
    }

    void write_http_stream_next() {
        auto & response  = streaming_response_.value();
        response.writing = true;
        auto & transport = stream_.next_layer();
        transport.expires_after(HTTP_REQUEST_TIMEOUT);
        if (!outbound_.empty()) {
            const auto body     = net::buffer(outbound_.front());
            auto       complete = [self = shared_from_this()](error_code error, std::size_t) {
                if (error || self->stopped_) {
                    self->disconnect();
                    return;
                }
                self->outbound_bytes_ -= self->outbound_.front().size();
                self->outbound_.pop_front();
                self->write_http_stream_next();
            };
            if (response.header.chunked()) {
                net::async_write(transport, http::make_chunk(body), std::move(complete));
            } else {
                net::async_write(transport, body, std::move(complete));
            }
            return;
        }
        if (!response.finished) {
            response.writing = false;
            return;
        }
        if (!response.header.chunked()) {
            close_http_stream({});
            return;
        }
        net::async_write(
            transport,
            http::make_chunk_last(),
            [self = shared_from_this()](error_code error, std::size_t) {
                self->close_http_stream(error);
            }
        );
    }

    void close_http_stream(error_code error) {
        if (!error && !stopped_) {
            const auto & header = streaming_response_.value().header;
            log_http_response(header.result_int(), header.reason());
        }
        disconnect();
    }

    bool check_http_read(error_code error) {
        if (stopped_) {
            return false;
        }
        if (!error) {
            return true;
        }
        if (!stream_.next_layer().socket().is_open()) {
            disconnect();
            return false;
        }

        const auto & http_category = http::make_error_code(http::error::end_of_stream).category();
        if (error.category() == http_category) {
            switch (static_cast<http::error>(error.value())) {
                case http::error::end_of_stream:
                    disconnect();
                    return false;
                case http::error::body_limit:
                    reject_request(
                        HttpStatus::ContentTooLarge,
                        "Request body exceeds the size limit"
                    );
                    return false;
                case http::error::header_limit:
                    reject_request(
                        HttpStatus::RequestHeaderFieldsTooLarge,
                        "Request headers exceed the size limit"
                    );
                    return false;
                default:
                    break;
            }
        }
        reject_request(HttpStatus::BadRequest, "Malformed HTTP request");
        return false;
    }

    void upgrade_websocket() {
        const auto & request = request_.get();
        if (!websocket::is_upgrade(request) || !request_.is_done() || incoming_.size() != 0) {
            reject_request(HttpStatus::BadRequest, "Expected a WebSocket upgrade");
            return;
        }

        beast::get_lowest_layer(stream_).expires_never();
        stream_.set_option(websocket::stream_base::timeout::suggested(beast::role_type::server));
        stream_.read_message_max(protocol::MAX_MESSAGE_BYTES);
        stream_.text(true);
        stream_.async_accept(request, [self = shared_from_this()](error_code accept_error) {
            if (accept_error || self->stopped_) {
                self->disconnect();
                return;
            }
            self->websocket_upgraded_ = true;
            self->ready_              = true;
            self->read_next();
        });
    }

    void reject_request(HttpStatus code, std::string_view message) {
        write_http_response(http_error_response(code, message));
    }

    void write_http_response(HttpResponse response) {
        if (stopped_ || http_response_started_) {
            return;
        }
        http_response_started_ = true;
        response_.result(static_cast<http::status>(response.status));
        response_.version(request_.get().version());
        response_.keep_alive(false);
        response_.set(http::field::content_type, "application/json");
        if (response.status == HttpStatus::MethodNotAllowed) {
            response_.set(http::field::allow, "POST");
        }
        response_.body() = std::move(response.body);
        response_.prepare_payload();
        if (request_.get().method() == http::verb::head) {
            response_.body().clear();
        }
        auto & transport = stream_.next_layer();
        transport.expires_after(HTTP_REQUEST_TIMEOUT);
        http::async_write(
            transport,
            response_,
            [self = shared_from_this()](error_code error, std::size_t) {
                if (!error) {
                    self->log_http_response(self->response_.result_int(), self->response_.reason());
                }
                self->disconnect();
            }
        );
    }

    void log_http_response(unsigned int status, beast::string_view reason) const {
        const auto & request = request_.get();
        const auto   method  = request.method_string();
        const auto   target  = request.target();
        const auto   path    = target.substr(0, target.find('?'));
        std::string  log_path(path.begin(), path.end());
        std::ranges::replace_if(
            log_path,
            [](char character) {
                return character < ' ' || character > '~' || character == '"' || character == '\\';
            },
            '?'
        );

        error_code endpoint_error;
        const auto peer = stream_.next_layer().socket().remote_endpoint(endpoint_error);

        std::ostringstream line;
        line << "INFO:     ";
        if (endpoint_error) {
            line << '-';
        } else {
            line << peer;
        }
        const terminal_color::Palette diagnostics(stderr);
        line << " - \"" << (method.empty() ? "-" : method) << ' '
             << (log_path.empty() ? "-" : log_path) << " HTTP/" << request.version() / 10 << '.'
             << request.version() % 10 << "\" "
             << diagnostics.apply(http_status_style(status), std::to_string(status)) << ' '
             << reason << '\n';
        std::cerr << line.str();
    }

    void read_next() {
        stream_.async_read(incoming_, [self = shared_from_this()](error_code error, std::size_t) {
            self->on_read(error);
        });
    }

    void on_read(error_code error) {
        if (error || !ready_ || !stream_.got_text()) {
            disconnect();
            return;
        }
        const auto message = beast::buffers_to_string(incoming_.data());
        incoming_.consume(incoming_.size());
        if (const auto endpoint = endpoint_.lock()) {
            endpoint->on_websocket_message_(connection_, message);
        }
        if (ready_) {
            read_next();
        }
    }

    void write_next() {
        stream_.async_write(
            net::buffer(outbound_.front()),
            [self = shared_from_this()](error_code error, std::size_t) {
                self->on_write(error);
            }
        );
    }

    void on_write(error_code error) {
        if (error || !ready_) {
            disconnect();
            return;
        }
        outbound_bytes_ -= outbound_.front().size();
        outbound_.pop_front();
        if (!outbound_.empty()) {
            write_next();
        }
    }

    void disconnect() {
        if (stopped_) {
            return;
        }
        stop();
        if (const auto endpoint = endpoint_.lock()) {
            endpoint->on_session_disconnect(connection_, websocket_upgraded_);
        }
    }

    websocket::stream<beast::tcp_stream, false> stream_;
    beast::flat_buffer                          incoming_{ protocol::MAX_MESSAGE_BYTES };
    http::request_parser<http::string_body>     request_;
    http::response<http::string_body>           response_;
    std::optional<StreamingResponse>            streaming_response_;
    std::shared_ptr<std::atomic_bool>           http_cancelled_;
    std::function<void()>                       http_stream_disconnected_;
    std::deque<std::string>                     outbound_;
    std::size_t                                 outbound_bytes_ = 0;
    ConnectionId                                connection_;
    std::weak_ptr<Impl>                         endpoint_;
    bool                                        http_response_started_    = false;
    bool                                        watching_http_disconnect_ = false;
    bool                                        websocket_upgraded_       = false;
    bool                                        ready_                    = false;
    bool                                        stopped_                  = false;
};

GatewayEndpoint::Impl::Impl(
    net::io_context &          io,
    std::uint16_t              port,
    WebSocketMessageHandler    on_websocket_message,
    WebSocketDisconnectHandler on_websocket_disconnect,
    ChatHandler                on_chat
) :
    acceptor_(io, tcp::endpoint{ net::ip::address_v4::loopback(), port }),
    on_websocket_message_(std::move(on_websocket_message)),
    on_websocket_disconnect_(std::move(on_websocket_disconnect)),
    on_chat_(std::move(on_chat)) {}

std::uint16_t GatewayEndpoint::Impl::port() const {
    return acceptor_.local_endpoint().port();
}

void GatewayEndpoint::Impl::start() {
    if (!started_) {
        started_ = true;
        accept_next();
    }
}

void GatewayEndpoint::Impl::stop() noexcept {
    const auto close_error = close_acceptor(acceptor_);
    if (close_error) {
        std::fprintf(stderr, "Could not close gateway acceptor (error %d)\n", close_error.value());
    }
    for (const auto & entry : sessions_) {
        entry.second->stop();
    }
    sessions_.clear();
    // Join the file workers while the caller's I/O context still exists.
    file_pool_.reset();
}

bool GatewayEndpoint::Impl::send_websocket(ConnectionId connection, std::string message) {
    const auto session = sessions_.find(connection);
    return session != sessions_.end() && session->second->send_websocket(std::move(message));
}

void GatewayEndpoint::Impl::accept_next() {
    acceptor_.async_accept([self = shared_from_this()](error_code error, tcp::socket socket) {
        self->on_accept(error, std::move(socket));
    });
}

void GatewayEndpoint::Impl::on_accept(error_code error, tcp::socket socket) {
    if (!acceptor_.is_open()) {
        return;
    }
    if (error) {
        throw boost::system::system_error(error, "Could not accept gateway connection");
    }
    if (sessions_.size() < MAX_CONNECTIONS) {
        const auto connection = next_connection_id_++;
        const auto session =
            std::make_shared<Session>(std::move(socket), connection, weak_from_this());
        sessions_.emplace(connection, session);
        session->start();
    }
    accept_next();
}

void GatewayEndpoint::Impl::on_session_disconnect(
    ConnectionId connection,
    bool         websocket_upgraded
) {
    sessions_.erase(connection);
    if (websocket_upgraded) {
        on_websocket_disconnect_(connection);
    }
}

GatewayEndpoint::GatewayEndpoint(
    net::io_context &          io,
    std::uint16_t              port,
    WebSocketMessageHandler    on_websocket_message,
    WebSocketDisconnectHandler on_websocket_disconnect,
    ChatHandler                on_chat
) :
    impl_(std::make_shared<Impl>(
        io,
        port,
        std::move(on_websocket_message),
        std::move(on_websocket_disconnect),
        std::move(on_chat)
    )) {}

GatewayEndpoint::~GatewayEndpoint() {
    impl_->stop();
}

std::uint16_t GatewayEndpoint::port() const {
    return impl_->port();
}

void GatewayEndpoint::start() {
    impl_->start();
}

bool GatewayEndpoint::send_websocket(ConnectionId connection, std::string message) {
    return impl_->send_websocket(connection, std::move(message));
}

}  // namespace duckinfer
