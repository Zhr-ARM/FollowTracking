"""Workstation-only panel, loaded with --demo --devices."""
from pathlib import Path


def device_assets(base, handler, route):
    # Isolate device-specific assets to this request.
    from copy import copy
    dashboard = copy(base)
    dashboard.slots = base.slots.copy()
    dashboard.assets = base.assets.copy()
    web = Path(__file__).resolve().parent / 'web'
    dashboard.slots.update(body=' data-devices',
        devices=(web/'devices.html').read_text(encoding='utf8'),
        device_css='<link rel="stylesheet" href="/devices.css">',
        device_js='<script src="/devices.js" defer></script>')
    dashboard.assets.update({
        '/devices.js': (web/'devices.js', 'text/javascript'),
        '/devices.css': (web/'devices.css', 'text/css')})
    dashboard.serve_asset(handler, route)
    return True


def device_fields(action):
    if action == 'connect':
        return {'action', 'ip', 'username', 'password', 'fingerprint'}
    return {'action', 'token', 'value'}
