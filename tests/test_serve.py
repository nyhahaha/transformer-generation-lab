import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import serve


class ServerStartupTests(unittest.TestCase):
    def test_browser_opens_only_after_successful_health_check(self):
        response = MagicMock()
        response.__enter__.return_value = io.BytesIO(b'{"app":"qwen-lab"}')
        opener = MagicMock()
        opener.open.return_value = response
        with tempfile.TemporaryDirectory() as directory, patch.object(serve, 'ROOT', Path(directory)), \
                patch.object(serve.urllib.request, 'build_opener', return_value=opener), \
                patch.object(serve.webbrowser, 'open', return_value=True) as browser:
            serve.open_when_ready('http://127.0.0.1:12345/')
        opener.open.assert_called_once_with('http://127.0.0.1:12345/__qwen_health__', timeout=1.5)
        browser.assert_called_once_with('http://127.0.0.1:12345/')

    def test_failed_health_check_never_opens_broken_page(self):
        opener = MagicMock()
        opener.open.side_effect = OSError('connection refused')
        with patch.object(serve.urllib.request, 'build_opener', return_value=opener), \
                patch.object(serve.webbrowser, 'open') as browser, \
                patch.object(serve.time, 'sleep'), self.assertLogs(serve.LOGGER, level='ERROR') as logs:
            serve.open_when_ready('http://127.0.0.1:12345/')
        self.assertEqual(opener.open.call_count, 2)
        browser.assert_not_called()
        self.assertIn('SELF-CHECK FAILED', '\n'.join(logs.output))

    def test_http_loop_is_not_blocked_by_browser_launch(self):
        server = MagicMock()
        server.__enter__.return_value = server
        server.server_port = 12345
        server.serve_forever.side_effect = KeyboardInterrupt
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(serve, 'ROOT', Path(directory)), \
                patch.object(sys, 'argv', ['serve.py', '--open']), \
                patch.object(serve.logging, 'basicConfig'), \
                patch.object(serve.logging, 'FileHandler'), \
                patch.object(serve, 'ThreadingHTTPServer', return_value=server), \
                patch.object(serve.threading, 'Thread') as thread, \
                patch.object(serve.webbrowser, 'open') as browser:
            serve.main()
        self.assertEqual(thread.call_count, 1)
        self.assertTrue(thread.call_args.kwargs['daemon'])
        self.assertTrue(callable(thread.call_args.kwargs['target']))
        thread.return_value.start.assert_called_once()
        server.serve_forever.assert_called_once()
        browser.assert_not_called()

    def test_health_endpoint_identifies_application(self):
        handler = object.__new__(serve.Handler)
        handler.path = '/__qwen_health__'
        handler.wfile = io.BytesIO()
        handler.send_response = MagicMock()
        handler.send_header = MagicMock()
        handler.end_headers = MagicMock()
        handler.do_GET()
        handler.send_response.assert_called_once_with(200)
        self.assertEqual(json.loads(handler.wfile.getvalue())['app'], 'qwen-lab')

    def test_failed_route_moves_to_new_port_then_ipv6(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(serve, 'ROOT', Path(directory)), \
                patch.object(sys, 'argv', ['serve.py', '--open']), \
                patch.object(serve.logging, 'basicConfig'), \
                patch.object(serve.logging, 'FileHandler'), \
                patch.object(serve, 'ThreadingHTTPServer') as ipv4, \
                patch.object(serve, 'IPv6Server') as ipv6, \
                patch.object(serve, 'run_endpoint', side_effect=[False, False, True]) as run:
            serve.main()
        self.assertEqual([c.args[0] for c in ipv4.call_args_list], [('127.0.0.1', 8765), ('127.0.0.1', 0)])
        self.assertEqual(ipv6.call_args.args[0], ('::1', 0))
        self.assertEqual([c.args[1] for c in run.call_args_list], ['127.0.0.1', '127.0.0.1', '::1'])

    def test_failed_probe_shuts_down_unreachable_listener(self):
        server = MagicMock()
        server.server_port = 12345
        with patch.object(serve, 'open_when_ready', return_value=False), \
                patch.object(serve.threading, 'Thread') as thread:
            thread.return_value.start.side_effect = lambda: thread.call_args.kwargs['target']()
            self.assertFalse(serve.run_endpoint(server, '::1', True))
        server.shutdown.assert_called_once()


if __name__ == '__main__':
    unittest.main()
