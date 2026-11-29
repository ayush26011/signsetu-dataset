"""Production boundary software fixtures; no training or camera access."""
import io
import os
import unittest
from unittest.mock import patch
from production_wsgi import create_app, allowed_origins
from signsetu_ml.inference import InferenceService
from pathlib import Path

class Processor:
    def close(self): pass
    def predict(self, frame): raise RuntimeError('private details')

class ProductionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = InferenceService(Path(__file__).resolve().parents[1])
    def setUp(self):
        with patch.dict(os.environ, {'SIGNSETU_ALLOWED_ORIGINS':'https://example.invalid'}):
            self.app = create_app(self.service, Processor())
        self.client = self.app.test_client()
    def session(self):
        return self.client.post('/sessions').json['session_id']
    def test_origins_fail_closed(self):
        for value in ('','*','http://example.invalid','https://example.invalid/path','https://x@y.invalid'):
            with self.assertRaises(ValueError): allowed_origins(value)
    def test_health_real_production_pair(self):
        self.assertTrue(self.service.ready)
        self.assertEqual(self.client.get('/health').status_code,200)
        self.assertFalse(self.app.debug)
    def test_cors(self):
        result=self.client.get('/health',headers={'Origin':'https://example.invalid'})
        self.assertEqual(result.headers['Access-Control-Allow-Origin'],'https://example.invalid')
        result=self.client.post('/sessions',headers={'Origin':'https://evil.invalid'})
        self.assertEqual(result.status_code,403)
        self.assertNotIn('Access-Control-Allow-Origin',result.headers)
    def test_session_required(self):
        for path in ('/sentence','/clear','/sessions/current'):
            self.assertEqual(self.client.get(path).status_code,400)
        self.assertEqual(self.client.post('/predict').status_code,400)
    def test_session_isolation_cleanup(self):
        a,b=self.session(),self.session();self.assertNotEqual(a,b)
        h={'X-SignSetu-Session':a}
        self.assertEqual(self.client.get('/sentence',headers=h).json,{'sentence':''})
        self.assertEqual(self.client.post('/clear',headers=h).status_code,200)
        self.assertEqual(self.client.delete('/sessions/current',headers=h).status_code,200)
        self.assertGreaterEqual(self.client.get('/sentence',headers=h).status_code,400)
        self.assertEqual(self.client.get('/sentence',headers={'X-SignSetu-Session':b}).status_code,200)
    def test_upload_errors(self):
        h={'X-SignSetu-Session':self.session()}
        self.assertEqual(self.client.post('/predict',headers=h).status_code,400)
        r=self.client.post('/predict',headers=h,data={'image':(io.BytesIO(b'bad'),'a.jpg','image/jpeg')})
        self.assertEqual(r.status_code,415)
        self.assertEqual(r.json['status'],'INVALID_INPUT')
    def test_no_server_camera_endpoint(self):
        self.assertEqual(self.client.get('/video').status_code,404)
    def test_unexpected_error_redacted(self):
        self.app.add_url_rule('/failure',view_func=lambda: 1/0)
        r=self.client.get('/failure');self.assertEqual(r.status_code,500)
        self.assertNotIn('division',str(r.json))
    def test_preflight(self):
        r=self.client.options('/predict',headers={'Origin':'https://example.invalid','Access-Control-Request-Method':'POST','Access-Control-Request-Headers':'X-SignSetu-Session'})
        self.assertEqual(r.status_code,200)
        self.assertIn('X-SignSetu-Session',r.headers['Access-Control-Allow-Headers'])
