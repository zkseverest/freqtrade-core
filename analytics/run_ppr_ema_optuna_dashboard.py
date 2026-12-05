"""
Optuna Dashboard для ppr_1h_ema_optuna.db
Порт: 8095 | https://freq.kos2ai.ru/optuna/
"""
from wsgiref.simple_server import make_server, WSGIServer
from socketserver import ThreadingMixIn
from urllib.parse import urlparse, urlunparse
import optuna_dashboard

DB     = "sqlite:////home/dev/trade/analytics/ppr_1h_ema_optuna.db"
HOST   = "127.0.0.1"
PORT   = 8095
PREFIX = "/optuna"


class PrefixMiddleware:
    def __init__(self, app, prefix):
        self.app = app
        self.prefix = prefix.rstrip("/")

    def __call__(self, environ, start_response):
        environ["SCRIPT_NAME"] = self.prefix

        def rewrite(status, headers, exc_info=None):
            new_headers = []
            for name, value in headers:
                if name.lower() == "location":
                    parsed = urlparse(value)
                    if parsed.path and not parsed.path.startswith(self.prefix + "/"):
                        value = urlunparse(parsed._replace(path=self.prefix + parsed.path))
                new_headers.append((name, value))
            return start_response(status, new_headers, exc_info)

        return self.app(environ, rewrite)


class ThreadingWSGIServer(ThreadingMixIn, WSGIServer):
    daemon_threads = True


print(f"Optuna Dashboard → http://{HOST}:{PORT}{PREFIX}/")
print(f"Публичный адрес : https://freq.kos2ai.ru{PREFIX}/")
print(f"Study: ppr_1h_ema_31p | DB: {DB}")

app = PrefixMiddleware(optuna_dashboard.wsgi(DB), PREFIX)
make_server(HOST, PORT, app, server_class=ThreadingWSGIServer).serve_forever()
