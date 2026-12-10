from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .contracts import from_wire, header_pairs, outbound
from .routes import Terminal


class Receiver(BaseHTTPRequestHandler):
    def __init__(self, *args, terminal, **options):
        self.terminal = terminal
        super().__init__(*args, **options)

    def do_GET(self):
        self.reply(*self.terminal.request('GET', self.path, {}))

    def do_POST(self):
        try:
            payload = from_wire(self.rfile, self.headers.get('Content-Length'))
        except (ValueError, UnicodeError) as exc:
            self.reply(400, {'status': 'bad-body', 'detail': str(exc)})
            return
        self.reply(*self.terminal.request('POST', self.path, payload))

    def reply(self, code, content):
        message = outbound(content)
        self.send_response(code)
        for name, value in header_pairs(code, content, message):
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(message)


def serve(journal, bind, port):
    endpoint = partial(Receiver, terminal=Terminal(journal))
    with ThreadingHTTPServer((bind, port), endpoint) as web:
        web.serve_forever()
