"""Production RF inference only. No training, image storage or camera capture."""
import hashlib
import io
import logging
from pathlib import Path
from threading import Lock

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from .features import FeatureError, extract_features
from .schema import FEATURE_COLUMNS, LEGACY_CLASSES, SCHEMA_VERSION

THRESHOLD = 0.80
PRODUCTION_HASHES = {
    'sign_model.pkl': '3c4a52990ae8e981da5a1ddddacad32f76ae9b9b16d1c3347a9257121007874f',
    'label_encoder.pkl': 'e91cadad148ff2a9ded41e2586c2fadebdf90db6d53836a2261cfb2cc1257e9b',
}
LOG = logging.getLogger(__name__)


def response(prediction=None, confidence=None, status='ERROR', label=None, error=None, error_code=None):
    return {'prediction': prediction, 'confidence': confidence, 'status': status,
            'label': label, 'error': error, 'error_code': error_code}


class InferenceService:
    def __init__(self, root):
        self.model = self.encoder = None
        self.loading_error = None
        self.lock = Lock()
        try:
            blobs = {}
            for name, expected in PRODUCTION_HASHES.items():
                blob = (Path(root)/name).read_bytes()
                if hashlib.sha256(blob).hexdigest() != expected:
                    raise ValueError('Production artifact checksum mismatch: ' + name)
                blobs[name] = blob
            model = joblib.load(io.BytesIO(blobs['sign_model.pkl']))
            encoder = joblib.load(io.BytesIO(blobs['label_encoder.pkl']))
            self.validate_pair(model, encoder)
            self.model, self.encoder = model, encoder
        except Exception:
            LOG.exception('Production model initialization failed')
            self.loading_error = 'Production model unavailable or incompatible'

    @staticmethod
    def validate_pair(model, encoder):
        if not isinstance(model, RandomForestClassifier) or not isinstance(encoder, LabelEncoder):
            raise ValueError('Only the production Random Forest / LabelEncoder pair is supported')
        if model.n_features_in_ != len(FEATURE_COLUMNS) or list(encoder.classes_) != sorted(LEGACY_CLASSES):
            raise ValueError('Feature schema or labels incompatible')
        if not np.array_equal(model.classes_, np.arange(len(encoder.classes_))):
            raise ValueError('Encoded class ordering incompatible')

    @property
    def ready(self):
        return self.model is not None and self.encoder is not None

    def predict_landmarks(self, landmarks):
        if not self.ready:
            return response(error=self.loading_error, error_code='MODEL_UNAVAILABLE', status='UNAVAILABLE')
        if landmarks is None:
            return response('No Hand', 0.0, 'NO_HAND')
        try:
            features = extract_features(landmarks)
        except FeatureError as exc:
            reason = str(exc)
            if reason.startswith(('LOW_QUALITY', 'OUT_OF_FRAME')):
                return response('Uncertain', None, 'REJECTED_QUALITY', error=reason, error_code='LOW_QUALITY')
            return response(status='INVALID_LANDMARKS', error=reason, error_code='INVALID_LANDMARKS')
        try:
            with self.lock:
                probabilities = np.asarray(self.model.predict_proba(np.asarray(features, dtype=np.float32).reshape(1,42)))
            if probabilities.shape != (1,6) or not np.isfinite(probabilities).all() or np.any(probabilities < 0) or np.any(probabilities > 1) or not np.isclose(probabilities.sum(),1):
                raise ValueError('Invalid model probabilities')
            index = int(probabilities[0].argmax())
            label = str(self.encoder.inverse_transform([int(self.model.classes_[index])])[0])
            confidence = float(probabilities[0,index])
            return response(label if confidence >= THRESHOLD else 'Uncertain', confidence,
                            'RECOGNIZED' if confidence >= THRESHOLD else 'REJECTED_CONFIDENCE', label=label)
        except Exception:
            LOG.exception('Model inference failed')
            return response(status='ERROR', error='Prediction processing failed', error_code='INFERENCE_FAILED')

    def health(self):
        return {'status':'ok' if self.ready else 'unavailable', 'model':'production_random_forest',
                'feature_schema':SCHEMA_VERSION,'feature_count':42,'confidence_threshold':THRESHOLD,
                'model_sha256':PRODUCTION_HASHES['sign_model.pkl'],
                'encoder_sha256':PRODUCTION_HASHES['label_encoder.pkl'], 'error':self.loading_error}
