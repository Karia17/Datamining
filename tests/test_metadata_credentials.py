"""Do not print or persist credentials; enforce destination and credential shape."""
import os
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
import prepare_specter_inputs as p


class CredentialTests(unittest.TestCase):
    def test_local_file_and_environment(self):
        with tempfile.TemporaryDirectory() as tmp,patch.dict(os.environ,{'OPENALEX_API_KEY':''}):
            f=Path(tmp)/'key.txt';f.write_text('test-token\n',encoding='utf-8')
            self.assertEqual(p.load_api_key(f),'test-token')
            with patch.dict(os.environ,{'OPENALEX_API_KEY':'environment-token'}):
                self.assertEqual(p.load_api_key(f),'environment-token')
            f.write_text('bad\nheader',encoding='utf-8')
            with self.assertRaises(ValueError):p.load_api_key(f)

    def test_header_destination(self):
        with patch.object(p,'API_KEY','test-token'):
            h=p.request_headers('https://api.openalex.org/works?search=logic')
            self.assertEqual(h['Authorization'],'Bearer test-token')
            for url in ['http://api.openalex.org/works','https://example.org/works']:
                with self.assertRaises(ValueError):p.request_headers(url)

    def test_rate_limit_stops_without_leaking_key_or_caching_as_success(self):
        error=HTTPError('https://api.openalex.org/works',429,'Too Many Requests',
                        {'Retry-After':'300'},io.BytesIO(b'Pacing limit; test-token'))
        with tempfile.TemporaryDirectory() as tmp, patch.object(p,'API_KEY','test-token'), \
             patch.object(p,'MIN_INTERVAL',0), patch.object(p,'urlopen',side_effect=error) as request:
            with self.assertRaises(HTTPError):
                p.request_json('https://api.openalex.org/works',Path(tmp))
            self.assertEqual(request.call_count,1)
            paths=list(Path(tmp).glob('*.json'))
            self.assertEqual(len(paths),1)
            self.assertTrue(paths[0].name.endswith('.error.json'))
            saved=paths[0].read_text()
            self.assertNotIn('test-token',saved)
            self.assertEqual(json.loads(saved)['retry_after'],'300')
            self.assertIn('[REDACTED]',p.error_detail(error))


if __name__=='__main__':unittest.main()
