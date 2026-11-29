"""Stage E software fixtures only: never train or collect samples."""
import copy
import io
import json
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock
import cv2
import numpy as np
from flask import Flask
from signsetu_ml.inference import InferenceService, response
from signsetu_ml.image_input import decode_image, ImageInputError, UploadedFrameProcessor, MAX_IMAGE_BYTES
from signsetu_ml.api import register_api
from signsetu_ml.sessions import SessionStore, SessionError
from signsetu_ml.features import extract_features

ROOT = Path(__file__).resolve().parents[1]
POINTS = [{'x': .3 + i*.01, 'y': .4 + i*.005} for i in range(21)]


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = InferenceService(ROOT)

    def test_production_load(self):
        self.assertTrue(self.service.ready)
        self.assertEqual(self.service.model.n_features_in_,42)
        self.assertEqual(self.service.model.n_estimators,300)

    def test_pair_compatibility(self):
        encoder=copy.deepcopy(self.service.encoder)
        encoder.classes_=encoder.classes_[::-1]
        with self.assertRaises(ValueError):
            self.service.validate_pair(self.service.model,encoder)

    def test_missing_model(self):
        with TemporaryDirectory() as directory:
            with self.assertLogs('signsetu_ml.inference',level='ERROR'):
                service=InferenceService(directory)
            self.assertEqual(service.predict_landmarks(POINTS)['status'],'UNAVAILABLE')

    def test_checksum_before_deserialization(self):
        with TemporaryDirectory() as directory:
            (Path(directory)/'sign_model.pkl').write_bytes(b'bad')
            with patch('signsetu_ml.inference.joblib.load') as load:
                with self.assertLogs('signsetu_ml.inference',level='ERROR'):
                    service=InferenceService(directory)
                load.assert_not_called()
            self.assertFalse(service.ready)

    def test_canonical_features_and_threshold(self):
        for confidence, status in [(.8,'RECOGNIZED'),(.799,'REJECTED_CONFIDENCE')]:
            probs=np.array([[confidence]+[(1-confidence)/5]*5])
            with patch.object(self.service.model,'predict_proba',return_value=probs) as predict:
                result=self.service.predict_landmarks(POINTS)
                np.testing.assert_array_equal(predict.call_args[0][0],np.asarray(extract_features(POINTS),np.float32).reshape(1,42))
            self.assertEqual(result['status'],status)
            self.assertEqual(result['confidence'],confidence)
            self.assertEqual(result['label'],'fuck off')

    def test_missing_and_invalid_landmarks(self):
        self.assertEqual(self.service.predict_landmarks(None)['status'],'NO_HAND')
        for points in [[],POINTS[:-1],[{'x':float('nan'),'y':.2}]*21]:
            self.assertEqual(self.service.predict_landmarks(points)['status'],'INVALID_LANDMARKS')
        self.assertEqual(self.service.predict_landmarks([{'x':.5,'y':.5}]*21)['status'],'REJECTED_QUALITY')

    def test_inference_failure(self):
        with patch.object(self.service.model,'predict_proba',side_effect=RuntimeError('fixture')):
            with self.assertLogs('signsetu_ml.inference',level='ERROR'):
                result=self.service.predict_landmarks(POINTS)
        self.assertIsNone(result['prediction'])
        self.assertEqual(result['error_code'],'INFERENCE_FAILED')

    def test_real_rf_feature_path_matches_legacy(self):
        import csv
        with (ROOT/'data/clean/legacy-v1/samples.csv').open() as stream:
            records=list(csv.DictReader(stream))
        from signsetu_ml.features import features_from_record
        # Reconstruct absolute points from legitimate stored features for a
        # software parity assertion only; never save them or claim live accuracy.
        seen=set()
        for record in records:
            if record['label'] in seen:
                continue
            seen.add(record['label'])
            features=np.asarray(features_from_record(record)).reshape(21,2)
            offsets=.5-(features.max(axis=0)+features.min(axis=0))/2
            points=[{'x':float(x),'y':float(y)} for x,y in features+offsets]
            result=self.service.predict_landmarks(points)
            direct=self.service.model.predict_proba(features.astype(np.float32).reshape(1,42))[0]
            self.assertAlmostEqual(result['confidence'],float(direct.max()),places=12)
            self.assertEqual(result['label'],self.service.encoder.inverse_transform([direct.argmax()])[0])
        self.assertEqual(len(seen),6)

    def test_frozen_stage_d_artifacts(self):
        verification=json.loads((ROOT/'reports/stage-d-v1/verification.json').read_text())
        for name, digest in verification['protected_hashes'].items():
            if name == 'app.py':
                continue  # Stage E explicitly integrates this backend source.
            self.assertEqual(hashlib.sha256((ROOT/name).read_bytes()).hexdigest(),digest['after'],name)
        for name, digest in verification['experiment_artifact_hashes'].items():
            self.assertEqual(hashlib.sha256((ROOT/'experiments/stage-d-v1'/name).read_bytes()).hexdigest(),digest,name)



class ImageTests(unittest.TestCase):
    def test_jpeg_png(self):
        for extension,mime in [('.jpg','image/jpeg'),('.png','image/png')]:
            ok,data=cv2.imencode(extension,np.zeros((32,48,3),np.uint8))
            self.assertTrue(ok)
            self.assertEqual(decode_image(data.tobytes(),mime).shape,(32,48,3))

    def test_invalid_images(self):
        for data in (b'',b'GIF89a',b'\xff\xd8bad',b'\x89PNG\r\n\x1a\n',b'x'*(MAX_IMAGE_BYTES+1)):
            with self.assertRaises(ImageInputError):decode_image(data)

    def test_mime_and_dimension_limits(self):
        _,png=cv2.imencode('.png',np.zeros((10,10,3),np.uint8))
        with self.assertRaises(ImageInputError):decode_image(png.tobytes(),'image/jpeg')
        data=bytearray(png.tobytes());data[16:20]=(99999).to_bytes(4,'big')
        with patch('cv2.imdecode') as decoder:
            with self.assertRaises(ImageInputError):decode_image(bytes(data))
            decoder.assert_not_called()

    def test_reuse_and_missing_hand(self):
        service=Mock(ready=True)
        service.predict_landmarks.return_value=response('No Hand',0,'NO_HAND')
        detector=Mock();detector.process.return_value=SimpleNamespace(multi_hand_landmarks=[])
        factory=Mock(return_value=detector)
        processor=UploadedFrameProcessor(service,factory)
        for _ in range(2):self.assertEqual(processor.predict(np.zeros((10,10,3),np.uint8))['status'],'NO_HAND')
        factory.assert_called_once();service.predict_landmarks.assert_called_with(None)
        processor.close();detector.close.assert_called_once()

    def test_frame_failure(self):
        processor=UploadedFrameProcessor(Mock(ready=True),Mock(side_effect=RuntimeError('fixture')))
        with self.assertLogs('signsetu_ml.image_input',level='ERROR'):
            result=processor.predict(np.zeros((10,10,3),np.uint8))
        self.assertEqual(result['error_code'],'FRAME_PROCESSING_FAILED')


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.app=Flask(__name__)
        self.service=Mock(ready=True);self.service.health.return_value={'status':'ok'}
        self.processor=Mock();self.processor.predict.return_value=response('hello',.9,'RECOGNIZED',label='hello')
        self.clear=Mock()
        register_api(self.app,self.service,self.processor,lambda:'legacy text',self.clear,lambda:{})
        self.client=self.app.test_client()

    def upload(self):
        _,data=cv2.imencode('.jpg',np.zeros((32,32,3),np.uint8))
        return self.client.post('/predict',data={'image':(io.BytesIO(data.tobytes()),'frame.jpg')})

    def test_legacy_contract(self):
        self.assertEqual(self.client.get('/sentence').json,{'sentence':'legacy text'})
        self.assertEqual(self.client.get('/clear').json,{'status':'cleared'})
        self.clear.assert_called_once()
        result=self.upload();self.assertEqual(result.status_code,200)
        self.assertEqual(result.json['prediction'],'hello');self.assertEqual(result.json['confidence'],.9)
        self.assertEqual(set(result.json),{'prediction','confidence','label','status','error','error_code'})

    def test_invalid_uploads(self):
        self.assertEqual(self.client.post('/predict').status_code,400)
        self.assertEqual(self.client.post('/predict',json={}).json['error'],'No image provided')
        self.assertEqual(self.client.post('/predict',data={'image':(io.BytesIO(b'bad'),'f.gif')}).status_code,415)
        self.assertEqual(self.client.post('/predict',data=b'x'*(MAX_IMAGE_BYTES+65537),content_type='multipart/form-data').status_code,413)
        self.processor.predict.assert_not_called()

    def test_error_statuses(self):
        for status, code in [('REJECTED_CONFIDENCE',200),('NO_HAND',200),('UNAVAILABLE',503),('ERROR',500),('INVALID_LANDMARKS',422)]:
            self.processor.predict.return_value=response(status=status)
            self.assertEqual(self.upload().status_code,code)
        self.service.ready=False
        self.assertEqual(self.client.get('/health').status_code,503)

    def test_sessions(self):
        first=self.client.post('/sessions');self.assertEqual(first.status_code,201)
        key=first.json['session_id'];headers={'X-SignSetu-Session':key}
        self.assertNotEqual(key,self.client.post('/sessions').json['session_id'])
        self.assertEqual(self.client.get('/sentence',headers=headers).json,{'sentence':''})
        self.assertEqual(self.client.post('/clear',headers=headers).status_code,200)
        self.clear.assert_not_called()
        self.assertEqual(self.client.delete('/sessions/current',headers=headers).status_code,200)
        self.assertEqual(self.client.get('/sentence',headers=headers).status_code,404)
        self.assertEqual(self.client.get('/sessions/current').status_code,400)
        self.assertEqual(self.client.post('/predict',headers=headers).status_code,404)
        self.processor.predict.assert_not_called()

    def test_session_expiry_capacity(self):
        now=[0];store=SessionStore(ttl=10,capacity=1,clock=lambda:now[0]);key=store.create()
        with self.assertRaises(SessionError):store.create()
        now[0]=11;self.assertEqual(store.cleanup(),1)
        with self.assertRaises(SessionError):store.get(key)
        self.assertTrue(store.create())


class AppTests(unittest.TestCase):
    def test_import_and_routes_without_camera(self):
        with patch('cv2.VideoCapture') as camera:
            import app
            camera.assert_not_called()
            client=app.app.test_client()
            self.assertEqual(client.get('/health').status_code,200)
            self.assertEqual(client.get('/sentence').status_code,200)
            self.assertEqual(client.get('/').status_code,200)
            with patch.object(app,'render_frame',side_effect=RuntimeError('fixture')):
                with self.assertLogs(app.app.logger,level='ERROR'):
                    result=client.get('/video')
                self.assertEqual(result.status_code,503)
            camera.assert_not_called()

    def test_video_success_and_legacy_clear(self):
        import app
        client=app.app.test_client()
        with patch.object(app,'safe_frame',side_effect=[b'jpeg-fixture',None]):
            result=client.get('/video',buffered=True)
            self.assertEqual(result.status_code,200)
            self.assertIn('multipart/x-mixed-replace',result.content_type)
            self.assertIn(b'Content-Type: image/jpeg',result.data)
        app.sentence=['hello'];app.last_prediction='hello'
        app.prediction_buffer=['hello'];app.cooldown=20
        self.assertEqual(client.post('/clear').json,{'status':'cleared'})
        self.assertEqual((app.sentence,app.last_prediction,app.prediction_buffer,app.cooldown),([], '', [], 0))


if __name__=='__main__':unittest.main()
