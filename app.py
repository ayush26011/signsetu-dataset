from flask import Flask, render_template, Response, jsonify, request
from flask_cors import CORS
import cv2
import mediapipe as mp
from pathlib import Path
import atexit
from signsetu_ml.inference import InferenceService, response
from signsetu_ml.image_input import UploadedFrameProcessor
from signsetu_ml.api import register_api
from collections import Counter
from threading import Lock

app = Flask(__name__)
CORS(app)
# Resolve only the verified production pair, independently of working directory.
service = InferenceService(Path(__file__).resolve().parent)
upload_processor = UploadedFrameProcessor(service)
atexit.register(upload_processor.close)

sentence = []
last_prediction = ""

# stability variables
prediction_buffer = []
BUFFER_SIZE = 12
COOLDOWN_FRAMES = 20
cooldown = 0

CONFIDENCE_THRESHOLD = 0.80

# Mediapipe
mp_hands = mp.solutions.hands
hands = None

mp_draw = mp.solutions.drawing_utils

# MediaPipe graphs and the camera must not be accessed concurrently.
processing_lock = Lock()
camera = None
camera_error = None


def render_frame():
    """Read and annotate one frame while processing_lock is held."""
    global sentence, last_prediction, prediction_buffer, cooldown, camera, hands

    if not service.ready:
        raise RuntimeError('Production model unavailable')
    if camera is None:
        camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError('Camera unavailable')
    if hands is None:
        hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1,
                              min_detection_confidence=.75, min_tracking_confidence=.75)
    success, frame = camera.read()

    if not success:
        raise RuntimeError('Camera frame unavailable')

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = hands.process(rgb)

    prediction = "No Hand"
    confidence = 0

    if result.multi_hand_landmarks:

        hand = result.multi_hand_landmarks[0]

        mp_draw.draw_landmarks(
            frame,
            hand,
            mp_hands.HAND_CONNECTIONS
        )

        outcome = service.predict_landmarks(hand)
        if outcome['status'] in ('ERROR', 'UNAVAILABLE', 'INVALID_LANDMARKS'):
            raise RuntimeError(outcome['error'])
        prediction = outcome['prediction']
        confidence = outcome['confidence']

        # Preserve the existing temporal policy until Stage F.
        if outcome['status'] == 'RECOGNIZED':

            prediction_buffer.append(prediction)

            if len(prediction_buffer) > BUFFER_SIZE:
                prediction_buffer.pop(0)

            if len(prediction_buffer) == BUFFER_SIZE:

                most_common = Counter(prediction_buffer).most_common(1)[0][0]

                if cooldown == 0 and most_common != last_prediction:

                    sentence.append(most_common)

                    if len(sentence) > 6:
                        sentence.pop(0)

                    last_prediction = most_common

                    cooldown = COOLDOWN_FRAMES

        else:
            prediction = "Uncertain"

    # cooldown reduce
    if cooldown > 0:
        cooldown -= 1

    # display prediction
    cv2.putText(
        frame,
        f"Prediction: {prediction}",
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        3
    )

    # confidence
    cv2.putText(
        frame,
        f"Confidence: {round(confidence*100,1) if confidence is not None else 'N/A'}%",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255,255,255),
        2
    )

    # sentence
    cv2.putText(
        frame,
        "Sentence: " + " ".join(sentence),
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 0),
        2
    )

    ret, buffer = cv2.imencode('.jpg', frame)

    if not ret:
        raise RuntimeError('Frame encoding failed')
    frame = buffer.tobytes()

    return frame


def safe_frame():
    global camera, camera_error
    try:
        frame = render_frame()
        camera_error = None
        return frame
    except Exception:
        app.logger.exception('Legacy camera stream failed')
        camera_error = 'Camera or frame processing unavailable'
        if camera is not None:
            camera.release()
            camera = None
        return None


def generate_frames(first):
    frame = first
    while frame is not None:
        # Preserve the existing fix: never hold the lock while yielding.
        yield b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame + b'\r\n'
        with processing_lock:
            frame = safe_frame()


@app.route('/')
def home():
    return render_template("index.html")


@app.route('/video')
def video():
    with processing_lock:
        first = safe_frame()
    if first is None:
        return jsonify(response(status='UNAVAILABLE', error=camera_error,
                                error_code='CAMERA_UNAVAILABLE')), 503
    return Response(generate_frames(first),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


def legacy_sentence():
    with processing_lock:
        return ' '.join(sentence)


def legacy_clear():
    global sentence, last_prediction, prediction_buffer, cooldown
    with processing_lock:
        sentence = []
        last_prediction = ''
        prediction_buffer = []
        cooldown = 0


register_api(app, service, upload_processor, legacy_sentence, legacy_clear,
             lambda: {'opened': camera is not None and camera.isOpened(), 'error': camera_error})


def close_resources():
    with processing_lock:
        if camera is not None:
            camera.release()
        if hands is not None:
            hands.close()


atexit.register(close_resources)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5002)
