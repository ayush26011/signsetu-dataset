"""Opt-in production factory. Existing development/legacy servers are unchanged."""
import atexit
import os
from pathlib import Path
from urllib.parse import urlsplit
from flask import Flask, jsonify, request
from flask_cors import CORS
from signsetu_ml.api import register_api, SESSION_HEADER
from signsetu_ml.inference import InferenceService, response
from signsetu_ml.image_input import UploadedFrameProcessor


def allowed_origins(value):
    origins = [item.strip() for item in value.split(',') if item.strip()]
    if not origins:
        raise ValueError('SIGNSETU_ALLOWED_ORIGINS requires explicit HTTPS origins')
    for origin in origins:
        parsed = urlsplit(origin)
        if (parsed.scheme != 'https' or not parsed.hostname or parsed.username or
                parsed.password or parsed.path or parsed.query or parsed.fragment or '*' in origin):
            raise ValueError('Allowed origins must be exact HTTPS origins without paths')
        parsed.port  # Validate malformed ports too.
    return origins


def create_app(service=None, processor=None):
    origins = allowed_origins(os.environ.get('SIGNSETU_ALLOWED_ORIGINS', ''))
    app = Flask(__name__)
    app.config.update(DEBUG=False, TESTING=False)
    CORS(app, origins=origins, allow_headers=['Content-Type', SESSION_HEADER],
         methods=['GET', 'POST', 'DELETE', 'OPTIONS'], supports_credentials=False)

    @app.before_request
    def boundary():
        origin = request.headers.get('Origin')
        if origin and origin not in origins:
            return jsonify(response(status='INVALID_INPUT', error='Origin not allowed', error_code='ORIGIN_DENIED')), 403
        if request.method != 'OPTIONS' and request.path in ('/predict', '/sentence', '/clear', '/sessions/current'):
            if not request.headers.get(SESSION_HEADER):
                return jsonify(response(status='INVALID_INPUT', error='Session header required', error_code='INVALID_SESSION')), 400

    service = service if service is not None else InferenceService(Path(__file__).resolve().parent)
    processor = processor if processor is not None else UploadedFrameProcessor(service)
    atexit.register(processor.close)
    register_api(app, service, processor, lambda: '', lambda: None,
                 lambda: {'mode': 'browser_upload', 'server_camera': False})

    @app.errorhandler(Exception)
    def unexpected_error(exc):
        app.logger.error('Unhandled request failure: %s', type(exc).__name__)
        return jsonify(response(status='ERROR', error='Internal processing error', error_code='INTERNAL_ERROR')), 500

    return app
