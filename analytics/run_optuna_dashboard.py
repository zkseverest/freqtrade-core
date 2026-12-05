"""
Запуск optuna-dashboard с поддержкой subpath /optuna/
Перехватываем Location-заголовки и дописываем prefix.
"""
from wsgiref.simple_server import make_server, WSGIServer
from socketserver import ThreadingMixIn
from urllib.parse import urlparse, urlunparse
import optuna_dashboard

DB     = "sqlite:////home/dev/trade/analytics/orb_optuna.db"
HOST   = "127.0.0.1"
PORT   = 8095
PREFIX = "/optuna"


class PrefixMiddleware:
    """
    1. Устанавливает SCRIPT_NAME = PREFIX
    2. Перехватывает Location-заголовки и добавляет PREFIX если его нет
    """
    def __init__(self, app, prefix: str):
        self.app = app
        self.prefix = prefix.rstrip("/")

    def __call__(self, environ, start_response):
        environ["SCRIPT_NAME"] = self.prefix

        def rewrite_start_response(status, headers, exc_info=None):
            new_headers = []
            for name, value in headers:
                if name.lower() == "location":
                    parsed = urlparse(value)
                    # Если путь не начинается с PREFIX — добавляем
                    if parsed.path and not parsed.path.startswith(self.prefix + "/"):
                        new_path = self.prefix + parsed.path
                        value = urlunparse(parsed._replace(path=new_path))
                new_headers.append((name, value))
            return start_response(status, new_headers, exc_info)

        return self.app(environ, rewrite_start_response)


class ThreadingWSGIServer(ThreadingMixIn, WSGIServer):
    daemon_threads = True


app     = optuna_dashboard.wsgi(DB)
wrapped = PrefixMiddleware(app, PREFIX)

print(f"Optuna Dashboard → http://{HOST}:{PORT}{PREFIX}/")
print(f"Доступно по: https://freq.kos2ai.ru{PREFIX}/")
print(f"DB: {DB}")

httpd = make_server(HOST, PORT, wrapped, server_class=ThreadingWSGIServer)
httpd.serve_forever()
