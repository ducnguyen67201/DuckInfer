#ifndef DUCKINFER_TRANSPORT_HTTP_MESSAGE_HPP
#define DUCKINFER_TRANSPORT_HTTP_MESSAGE_HPP

#include <string>
#include <string_view>

namespace duckinfer {

// HTTP status codes used by both the gateway and the checkpoint downloader.
// https://www.iana.org/assignments/http-status-codes/
enum class HttpStatus : unsigned int {
    // 1xx Informational
    Continue           = 100,
    SwitchingProtocols = 101,
    Processing         = 102,
    EarlyHints         = 103,

    // 2xx Success
    Ok                          = 200,
    Created                     = 201,
    Accepted                    = 202,
    NonAuthoritativeInformation = 203,
    NoContent                   = 204,
    ResetContent                = 205,
    PartialContent              = 206,
    MultiStatus                 = 207,
    AlreadyReported             = 208,
    ImUsed                      = 226,

    // 3xx Redirection
    MultipleChoices   = 300,
    MovedPermanently  = 301,
    Found             = 302,
    SeeOther          = 303,
    NotModified       = 304,
    UseProxy          = 305,  // Deprecated.
    TemporaryRedirect = 307,
    PermanentRedirect = 308,

    // 4xx Client error
    BadRequest                  = 400,
    Unauthorized                = 401,
    PaymentRequired             = 402,
    Forbidden                   = 403,
    NotFound                    = 404,
    MethodNotAllowed            = 405,
    NotAcceptable               = 406,
    ProxyAuthenticationRequired = 407,
    RequestTimeout              = 408,
    Conflict                    = 409,
    Gone                        = 410,
    LengthRequired              = 411,
    PreconditionFailed          = 412,
    ContentTooLarge             = 413,
    UriTooLong                  = 414,
    UnsupportedMediaType        = 415,
    RangeNotSatisfiable         = 416,
    ExpectationFailed           = 417,
    MisdirectedRequest          = 421,
    UnprocessableContent        = 422,
    Locked                      = 423,
    FailedDependency            = 424,
    TooEarly                    = 425,
    UpgradeRequired             = 426,
    PreconditionRequired        = 428,
    TooManyRequests             = 429,
    RequestHeaderFieldsTooLarge = 431,
    UnavailableForLegalReasons  = 451,

    // 5xx Server error
    InternalServerError           = 500,
    NotImplemented                = 501,
    BadGateway                    = 502,
    ServiceUnavailable            = 503,
    GatewayTimeout                = 504,
    HttpVersionNotSupported       = 505,
    VariantAlsoNegotiates         = 506,
    InsufficientStorage           = 507,
    LoopDetected                  = 508,
    NotExtended                   = 510,  // Obsolete.
    NetworkAuthenticationRequired = 511,
};

// A complete gateway reply owns its serialized JSON body until the session takes it.
struct HttpResponse {
    HttpStatus  status;
    std::string body;
};

// Wrap the message in the chat API's error object and classify 5xx responses as server errors.
HttpResponse http_error_response(HttpStatus status, std::string_view message);

}  // namespace duckinfer

#endif  // DUCKINFER_TRANSPORT_HTTP_MESSAGE_HPP
