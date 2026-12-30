"""Use the same port on loopback and, when configured, a single LAN address."""
from contextlib import ExitStack, contextmanager
from errno import EADDRNOTAVAIL
from http.server import ThreadingHTTPServer
from ipaddress import IPv4Address
from pathlib import Path
import sys
from threading import Thread

CONFIG = Path(__file__).resolve().parents[2] / '.env.dashboard'


def lan_endpoint(args):
    # The workstation device manager handles SSH credentials. Never serve it over LAN.
    if getattr(args, 'devices', False) or args.port != 8766 or not CONFIG.is_file():
        return None
    address, operator = map(IPv4Address, CONFIG.read_text(encoding='utf8').split())
    for ip in (address, operator):
        if not ip.is_private or ip.is_loopback or ip.is_unspecified or ip.is_link_local or ip.is_reserved:
            raise ValueError('Expected two private LAN IPv4 addresses in .env.dashboard')
    return str(address), str(operator)


class OperatorServer(ThreadingHTTPServer):
    def __init__(self, address, handler, operator):
        self.operator = operator
        super().__init__(address, handler)

    def verify_request(self, request, client_address):
        return client_address[0] in (self.operator, self.server_address[0])


@contextmanager
def serve_dashboard(args, handler):
    """Start and close both listeners as one unit, including on startup failure."""
    with ExitStack() as stack:
        local = stack.enter_context(ThreadingHTTPServer(('127.0.0.1', args.port), handler))
        servers = [local]
        endpoint = lan_endpoint(args)
        if endpoint:
            address, operator = endpoint
            try:
                lan = OperatorServer((address, args.port), handler, operator)
            except OSError as exc:
                if exc.errno != EADDRNOTAVAIL:
                    raise
                print(f'[web] {address} unavailable, using loopback only', file=sys.stderr)
            else:
                servers.insert(0, stack.enter_context(lan))
        for server in servers:
            worker = Thread(target=server.serve_forever, args=(.1,), daemon=True, name='dashboard-http')
            worker.start()
            stack.callback(server.shutdown)
            print(f'[web] http://{server.server_address[0]}:{server.server_port}/', file=sys.stderr)
        yield
