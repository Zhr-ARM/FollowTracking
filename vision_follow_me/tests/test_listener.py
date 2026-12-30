import unittest
from types import SimpleNamespace
from unittest.mock import patch

from vision_follow_me.dashboard import listener
from vision_follow_me.dashboard.server import local


class DashboardAccessTests(unittest.TestCase):
    def test_lan_only_on_configured_dashboard(self):
        args = SimpleNamespace(port=8766, devices=False)
        with patch.object(listener, 'CONFIG') as config:
            config.is_file.return_value = False
            self.assertIsNone(listener.lan_endpoint(args))
            config.is_file.return_value = True
            config.read_text.return_value = '192.168.1.10 192.168.1.11'
            self.assertEqual(listener.lan_endpoint(args), ('192.168.1.10', '192.168.1.11'))
            args.devices = True
            self.assertIsNone(listener.lan_endpoint(args))
            args.devices, args.port = False, 8767
            self.assertIsNone(listener.lan_endpoint(args))
            args.port = 8766
            config.read_text.return_value = '0.0.0.0 192.168.1.11'
            with self.assertRaises(ValueError):
                listener.lan_endpoint(args)

    def test_operator_filter(self):
        with listener.OperatorServer(('127.0.0.1', 0), None, '192.168.1.11') as server:
            self.assertTrue(server.verify_request(None, ('192.168.1.11', 50000)))
            self.assertTrue(server.verify_request(None, ('127.0.0.1', 50000)))
            self.assertFalse(server.verify_request(None, ('192.168.1.12', 50000)))

    def test_lan_control_and_local_forwarding(self):
        server = SimpleNamespace(server_address=('192.168.1.10', 8766))
        headers = {'Host': '192.168.1.10:8766', 'X-Follow-Request': 'control'}
        request = SimpleNamespace(server=server, headers=headers)
        self.assertFalse(local(request, write=True))
        headers['Origin'] = 'http://192.168.1.10:8766'
        self.assertTrue(local(request, write=True))
        headers['Origin'] = 'http://localhost:18766'
        self.assertFalse(local(request, write=True))
        headers['Host'] = 'localhost:18766'
        self.assertFalse(local(request, write=True))
        server.server_address = ('127.0.0.1', 8766)
        self.assertTrue(local(request, write=True))
        del headers['X-Follow-Request']
        self.assertFalse(local(request, write=True))
