"""HTTP boundary for production inference and opt-in session lifecycle."""
from flask import jsonify, request, g
from werkzeug.exceptions import HTTPException
from .image_input import decode_image, ImageInputError, MAX_IMAGE_BYTES
from .inference import response
from .sessions import SessionError, SessionStore

SESSION_HEADER = 'X-SignSetu-Session'


def register_api(app, service, processor, legacy_sentence, legacy_clear, camera_status):
    sessions = SessionStore(stability_config=app.config.get("SIGNSETU_STABILITY_CONFIG"))
    app.extensions['signsetu_sessions'] = sessions
    app.config['MAX_CONTENT_LENGTH'] = MAX_IMAGE_BYTES + 65536

    def token():
        value = request.headers.get(SESSION_HEADER)
        if value is not None:
            sessions.get(value)
        return value

    def attach_recognition(result):
        if getattr(g, 'recognition_ticket', None) is not None:
            try:
                result['recognition'] = sessions.apply_frame(
                    g.recognition_session, g.recognition_ticket, result)
            except SessionError:
                # Deletion/expiry during inference must never recreate a session.
                result['recognition'] = {'state':'IDLE', 'accepted_label':None,
                                         'reason':'SESSION_ENDED'}
        return result

    @app.errorhandler(SessionError)
    @app.errorhandler(ImageInputError)
    def validation_error(exc):
        return jsonify(attach_recognition(response(status='INVALID_INPUT', error=str(exc), error_code=exc.code))), exc.http_status

    @app.errorhandler(HTTPException)
    def http_error(exc):
        return jsonify(attach_recognition(response(status='INVALID_INPUT', error=exc.description,
                                error_code='HTTP_' + str(exc.code)))), exc.code

    @app.get('/health')
    def health():
        result = service.health()
        result['camera'] = camera_status()
        return jsonify(result), 200 if service.ready else 503

    @app.post('/sessions')
    def create_session():
        return jsonify(session_id=sessions.create(), expires_in_seconds=sessions.ttl), 201

    @app.route('/sessions/current', methods=['GET', 'DELETE'])
    def current_session():
        key = token()
        if key is None:
            raise SessionError('Session header required', http_status=400)
        if request.method == 'DELETE':
            sessions.delete(key)
            return jsonify(status='deleted')
        return jsonify(session_id=key, **sessions.get(key))

    @app.get('/sentence')
    def get_sentence():
        key = token()
        return jsonify(sentence=' '.join(sessions.get(key)['sentence']) if key is not None else legacy_sentence())

    @app.route('/clear', methods=['GET', 'POST'])
    def clear_sentence():
        key = token()
        if key is None:
            legacy_clear()
        else:
            sessions.clear(key)
        return jsonify(status='cleared')

    @app.post('/predict')
    def predict():
        key = token()
        if key is not None:
            g.recognition_session = key
            g.recognition_ticket = sessions.begin_frame(key)
        if 'image' not in request.files:
            raise ImageInputError('No image provided', 'MISSING_IMAGE')
        file = request.files['image']
        frame = decode_image(file.read(MAX_IMAGE_BYTES + 1), file.mimetype)
        result = processor.predict(frame)
        code = {'UNAVAILABLE':503, 'ERROR':500, 'INVALID_LANDMARKS':422}.get(result['status'],200)
        return jsonify(attach_recognition(result)), code
