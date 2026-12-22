"""Serve the browser chat locally and forward requests to DuckInfer."""

import argparse
from contextlib import ExitStack, closing, contextmanager
from http import HTTPStatus
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from selectors import DefaultSelector, EVENT_READ
from socket import MSG_PEEK, SHUT_RDWR
from threading import Event, Thread


HOST = "127.0.0.1"
CHAT_API = "/v1/chat/completions"
CANCEL_ON_DISCONNECT_HEADER = "X-DuckInfer-Cancel-On-Disconnect"
UI_DIR = Path(__file__).resolve().parent
MAX_REQUEST_BYTES = 65_536
ASSETS = {
    "/": ("browser_chat.html", "text/html"),
    "/browser_chat.html": ("browser_chat.html", "text/html"),
    "/chat-state.mjs": ("chat-state.mjs", "text/javascript"),
    "/browser-chat.css": ("browser-chat.css", "text/css"),
    "/design-tokens.css": ("design-tokens.css", "text/css"),
    "/duck-mascot.css": ("duck-mascot.css", "text/css"),
}


@contextmanager
def watch_browser_disconnect(browser, upstream):
    finished = Event()
    disconnected = Event()

    def watch():
        with DefaultSelector() as selector:
            selector.register(browser, EVENT_READ)
            while not finished.is_set():
                if not selector.select(timeout=0.05):
                    continue
                try:
                    if browser.recv(1, MSG_PEEK):
                        return
                except OSError:
                    # A reset also means the browser abandoned the stream.
                    pass
                disconnected.set()
                try:
                    # Wake http.client even if it is blocked reading response headers.
                    upstream.shutdown(SHUT_RDWR)
                except OSError:
                    # The upstream connection may already have finished.
                    pass
                return

    watcher = Thread(target=watch, daemon=True)
    watcher.start()
    try:
        yield disconnected
    finally:
        finished.set()
        watcher.join()


class ChatUIHandler(BaseHTTPRequestHandler):
    timeout = 120

    def do_GET(self):
        self.serve_asset(send_body=True)

    def do_HEAD(self):
        self.serve_asset(send_body=False)

    def serve_asset(self, send_body):
        asset = ASSETS.get(self.path.partition("?")[0])
        if asset is None:
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        filename, content_type = asset
        try:
            body = (UI_DIR / filename).read_bytes()
        except FileNotFoundError:
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if send_body:
            self.wfile.write(body)

    def do_POST(self):
        if self.path != CHAT_API:
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1 or self.headers.get("Transfer-Encoding") is not None:
            self.chat_error(HTTPStatus.BAD_REQUEST, "Chat requests require a single Content-Length.")
            return

        try:
            length = int(lengths[0])
        except ValueError:
            self.chat_error(HTTPStatus.BAD_REQUEST, "Invalid Content-Length.")
            return
        if length < 0:
            self.chat_error(HTTPStatus.BAD_REQUEST, "Invalid Content-Length.")
            return
        if length > MAX_REQUEST_BYTES:
            self.chat_error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "Chat request is too large.")
            return

        body = self.rfile.read(length)
        if len(body) != length:
            self.chat_error(HTTPStatus.BAD_REQUEST, "Incomplete chat request.")
            return

        api_port = self.server.api_port
        with ExitStack() as relay:
            upstream = relay.enter_context(closing(HTTPConnection(HOST, api_port, timeout=self.timeout)))
            disconnected = None
            try:
                content_type = self.headers.get("Content-Type", "")
                upstream.request("POST", CHAT_API, body, {"Content-Type": content_type})
                # The browser opts in because a client may otherwise half-close its write side and wait for a reply.
                if self.headers.get(CANCEL_ON_DISCONNECT_HEADER) == "1":
                    disconnected = relay.enter_context(watch_browser_disconnect(self.connection, upstream.sock))
                response = relay.enter_context(closing(upstream.getresponse()))
            except (OSError, HTTPException):
                if disconnected is None or not disconnected.is_set():
                    self.chat_error(HTTPStatus.BAD_GATEWAY, f"DuckInfer did not respond on port {api_port}.")
                return

            try:
                self.send_response(response.status)
                for name in ("Content-Type", "Cache-Control"):
                    value = response.getheader(name)
                    if value is not None:
                        self.send_header(name, value)
                if response.length is not None:
                    self.send_header("Content-Length", str(response.length))
                self.end_headers()

                # http.client removes HTTP chunk framing. Read one available block
                # at a time so the browser receives SSE updates as they arrive.
                while data := response.read1(8192):
                    self.wfile.write(data)
            except (OSError, HTTPException):
                # Closing the stream lets the browser detect a missing [DONE].
                return

    def chat_error(self, status, message):
        body = json.dumps({"error": {"message": message}}).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8081, help="Browser UI port (default 8081)")
    parser.add_argument("--api-port", type=int, default=8080, help="DuckInfer API port (default 8080)")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535 or not 1 <= args.api_port <= 65535:
        parser.error("port numbers must be between 1 and 65535, or 0 for an automatic UI port")
    if args.port == args.api_port:
        parser.error("the browser UI and DuckInfer API need separate ports")

    with ThreadingHTTPServer((HOST, args.port), ChatUIHandler) as server:
        server.api_port = args.api_port
        print(f"DuckInfer chat is ready at http://{HOST}:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
