#include "websocket_endpoint.hpp"

#include "../protocol/messages.hpp"

#include <boost/asio/buffer.hpp>
#include <boost/asio/io_context.hpp>
#include <boost/asio/ip/address_v4.hpp>
#include <boost/asio/ip/tcp.hpp>
#include <boost/asio/post.hpp>
#include <boost/beast/core/buffers_to_string.hpp>
#include <boost/beast/core/error.hpp>
#include <boost/beast/core/flat_buffer.hpp>
#include <boost/beast/core/role.hpp>
#include <boost/beast/core/stream_traits.hpp>
#include <boost/beast/core/tcp_stream.hpp>
#include <boost/beast/http/empty_body.hpp>
#include <boost/beast/http/message.hpp>
#include <boost/beast/http/parser.hpp>
#include <boost/beast/http/read.hpp>
#include <boost/beast/http/status.hpp>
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
#include <memory>
#include <string>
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

constexpr std::size_t          MAX_CONNECTIONS       = 64;
constexpr std::size_t          MAX_OUTBOUND_MESSAGES = 64;
constexpr std::size_t          MAX_OUTBOUND_BYTES    = 262'144;
constexpr std::uint32_t        MAX_HEADER_BYTES      = 8'192;
constexpr std::chrono::seconds HANDSHAKE_TIMEOUT{ 10 };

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

class WebSocketEndpoint::Impl : public std::enable_shared_from_this<Impl> {
  public:
    Impl(net::io_context & io, std::uint16_t port, MessageHandler on_message, DisconnectHandler on_disconnect);

    std::uint16_t port() const;
    void          start();
    void          stop() noexcept;
    bool          send(ConnectionId connection, std::string message);

  private:
    class Session;

    void accept_next();
    void on_accept(error_code error, tcp::socket socket);
    void on_disconnect(ConnectionId connection);

    tcp::acceptor                                              acceptor_;
    MessageHandler                                             on_message_;
    DisconnectHandler                                          on_disconnect_;
    std::unordered_map<ConnectionId, std::shared_ptr<Session>> sessions_;
    ConnectionId                                               next_connection_id_ = 1;
    bool                                                       started_            = false;
};

class WebSocketEndpoint::Impl::Session : public std::enable_shared_from_this<Session> {
  public:
    Session(tcp::socket socket, ConnectionId connection, std::weak_ptr<Impl> endpoint) :
        stream_(std::move(socket)),
        connection_(connection),
        endpoint_(std::move(endpoint)) {}

    void start() {
        upgrade_.header_limit(MAX_HEADER_BYTES);
        upgrade_.body_limit(0);
        auto & transport = beast::get_lowest_layer(stream_);
        transport.expires_after(HANDSHAKE_TIMEOUT);
        http::async_read(transport, incoming_, upgrade_,
                         [self = shared_from_this()](error_code error, std::size_t) { self->on_upgrade(error); });
    }

    bool send(std::string message) {
        if (!ready_) {
            return false;
        }
        if (outbound_.size() >= MAX_OUTBOUND_MESSAGES || message.size() > MAX_OUTBOUND_BYTES - outbound_bytes_) {
            ready_ = false;
            net::post(stream_.get_executor(), [self = shared_from_this()] { self->disconnect(); });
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
        beast::get_lowest_layer(stream_).close();
    }

  private:
    void on_upgrade(error_code error) {
        if (error || stopped_) {
            disconnect();
            return;
        }

        const auto & request = upgrade_.get();
        if (request.target() != "/generate") {
            reject_upgrade(http::status::not_found);
            return;
        }
        if (!websocket::is_upgrade(request) || incoming_.size() != 0) {
            reject_upgrade(http::status::bad_request);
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
            self->ready_ = true;
            self->read_next();
        });
    }

    void reject_upgrade(http::status status) {
        rejection_.result(status);
        rejection_.version(upgrade_.get().version());
        rejection_.keep_alive(false);
        rejection_.content_length(0);
        http::async_write(stream_.next_layer(), rejection_,
                          [self = shared_from_this()](error_code, std::size_t) { self->disconnect(); });
    }

    void read_next() {
        stream_.async_read(incoming_,
                           [self = shared_from_this()](error_code error, std::size_t) { self->on_read(error); });
    }

    void on_read(error_code error) {
        if (error || !ready_ || !stream_.got_text()) {
            disconnect();
            return;
        }
        const auto message = beast::buffers_to_string(incoming_.data());
        incoming_.consume(incoming_.size());
        if (const auto endpoint = endpoint_.lock()) {
            endpoint->on_message_(connection_, message);
        }
        if (ready_) {
            read_next();
        }
    }

    void write_next() {
        stream_.async_write(net::buffer(outbound_.front()),
                            [self = shared_from_this()](error_code error, std::size_t) { self->on_write(error); });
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
            endpoint->on_disconnect(connection_);
        }
    }

    websocket::stream<beast::tcp_stream, false> stream_;
    beast::flat_buffer                          incoming_{ protocol::MAX_MESSAGE_BYTES };
    http::request_parser<http::empty_body>      upgrade_;
    http::response<http::empty_body>            rejection_;
    std::deque<std::string>                     outbound_;
    std::size_t                                 outbound_bytes_ = 0;
    ConnectionId                                connection_;
    std::weak_ptr<Impl>                         endpoint_;
    bool                                        ready_   = false;
    bool                                        stopped_ = false;
};

WebSocketEndpoint::Impl::Impl(net::io_context & io,
                              std::uint16_t     port,
                              MessageHandler    on_message,
                              DisconnectHandler on_disconnect) :
    acceptor_(io, tcp::endpoint{ net::ip::address_v4::loopback(), port }),
    on_message_(std::move(on_message)),
    on_disconnect_(std::move(on_disconnect)) {}

std::uint16_t WebSocketEndpoint::Impl::port() const {
    return acceptor_.local_endpoint().port();
}

void WebSocketEndpoint::Impl::start() {
    if (!started_) {
        started_ = true;
        accept_next();
    }
}

void WebSocketEndpoint::Impl::stop() noexcept {
    const auto close_error = close_acceptor(acceptor_);
    if (close_error) {
        std::fprintf(stderr, "Could not close WebSocket acceptor (error %d)\n", close_error.value());
    }
    for (const auto & entry : sessions_) {
        entry.second->stop();
    }
    sessions_.clear();
}

bool WebSocketEndpoint::Impl::send(ConnectionId connection, std::string message) {
    const auto session = sessions_.find(connection);
    return session != sessions_.end() && session->second->send(std::move(message));
}

void WebSocketEndpoint::Impl::accept_next() {
    acceptor_.async_accept([self = shared_from_this()](error_code error, tcp::socket socket) {
        self->on_accept(error, std::move(socket));
    });
}

void WebSocketEndpoint::Impl::on_accept(error_code error, tcp::socket socket) {
    if (!acceptor_.is_open()) {
        return;
    }
    if (error) {
        throw boost::system::system_error(error, "Could not accept WebSocket connection");
    }
    if (sessions_.size() < MAX_CONNECTIONS) {
        const auto connection = next_connection_id_++;
        const auto session    = std::make_shared<Session>(std::move(socket), connection, weak_from_this());
        sessions_.emplace(connection, session);
        session->start();
    }
    accept_next();
}

void WebSocketEndpoint::Impl::on_disconnect(ConnectionId connection) {
    sessions_.erase(connection);
    on_disconnect_(connection);
}

WebSocketEndpoint::WebSocketEndpoint(net::io_context & io,
                                     std::uint16_t     port,
                                     MessageHandler    on_message,
                                     DisconnectHandler on_disconnect) :
    impl_(std::make_shared<Impl>(io, port, std::move(on_message), std::move(on_disconnect))) {}

WebSocketEndpoint::~WebSocketEndpoint() {
    impl_->stop();
}

std::uint16_t WebSocketEndpoint::port() const {
    return impl_->port();
}

void WebSocketEndpoint::start() {
    impl_->start();
}

bool WebSocketEndpoint::send(ConnectionId connection, std::string message) {
    return impl_->send(connection, std::move(message));
}

}  // namespace duckinfer
