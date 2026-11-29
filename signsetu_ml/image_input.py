"""Bounded JPEG/PNG decode, in memory only; static upload tracker avoids session leakage."""
import logging
import struct
from threading import Lock
import cv2
import numpy as np
from .inference import response

MAX_IMAGE_BYTES = 2 * 1024 * 1024
MAX_PIXELS = 4_000_000
MAX_DIMENSION = 4096


class ImageInputError(ValueError):
    def __init__(self, message, code='INVALID_IMAGE', http_status=400):
        super().__init__(message)
        self.code, self.http_status = code, http_status


def image_dimensions(data):
    if data.startswith(b'\x89PNG\r\n\x1a\n'):
        if len(data) < 33 or data[12:16] != b'IHDR' or struct.unpack('>I',data[8:12])[0] != 13:
            raise ImageInputError('Invalid PNG header')
        w,h = struct.unpack('>II',data[16:24])
        return 'image/png',w,h
    if data.startswith(b'\xff\xd8'):
        pos = 2
        while pos < len(data):
            if data[pos] != 255:
                raise ImageInputError('Invalid JPEG marker')
            while pos < len(data) and data[pos] == 255:
                pos += 1
            if pos >= len(data):break
            marker = data[pos];pos += 1
            if marker in (0xDA,0xD9):break
            if marker in [0x01,0xD8] + list(range(0xD0,0xD8)):continue
            if pos+2 > len(data):break
            length = int.from_bytes(data[pos:pos+2],'big')
            if length < 2 or pos+length > len(data):break
            if marker in (0xC0,0xC1,0xC2):
                if length < 8:break
                h,w = struct.unpack('>HH',data[pos+3:pos+7])
                return 'image/jpeg',w,h
            pos += length
        raise ImageInputError('Invalid or unsupported JPEG header')
    raise ImageInputError('Only JPEG and PNG images are supported', 'UNSUPPORTED_FORMAT', 415)


def decode_image(data, mimetype='application/octet-stream'):
    if not data:raise ImageInputError('Empty image')
    if len(data) > MAX_IMAGE_BYTES:raise ImageInputError('Image exceeds 2 MiB limit','IMAGE_TOO_LARGE',413)
    kind,w,h = image_dimensions(data)
    if mimetype not in ('', 'application/octet-stream', kind):
        raise ImageInputError('Image content and declared MIME type do not match','UNSUPPORTED_FORMAT',415)
    if w <= 0 or h <= 0:raise ImageInputError('Empty image dimensions')
    if w > MAX_DIMENSION or h > MAX_DIMENSION or w*h > MAX_PIXELS:
        raise ImageInputError('Image dimensions exceed limits','IMAGE_TOO_LARGE',413)
    try:
        frame = cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    except cv2.error as exc:
        raise ImageInputError('Image decode failed') from exc
    if frame is None or frame.size == 0 or frame.shape[:2] != (h,w):
        raise ImageInputError('Invalid image data')
    return frame


class UploadedFrameProcessor:
    def __init__(self, service, detector_factory=None):
        self.service, self.factory = service, detector_factory
        self.detector = None
        self.lock = Lock()

    def predict(self, frame):
        if not self.service.ready:
            return self.service.predict_landmarks(None)
        try:
            # Raw browser canvas frame: flip once to match collector/training convention.
            rgb = cv2.cvtColor(cv2.flip(frame,1),cv2.COLOR_BGR2RGB)
            with self.lock:
                if self.detector is None:
                    if self.factory is None:
                        import mediapipe as mp
                        self.detector = mp.solutions.hands.Hands(static_image_mode=True,max_num_hands=1,
                            min_detection_confidence=.75,min_tracking_confidence=.75)
                    else:
                        self.detector = self.factory()
                result = self.detector.process(rgb)
            hands = result.multi_hand_landmarks or []
            return self.service.predict_landmarks(hands[0] if hands else None)
        except Exception:
            logging.getLogger(__name__).exception('Uploaded frame processing failed')
            return response(status='ERROR',error='Frame processing failed',error_code='FRAME_PROCESSING_FAILED')

    def close(self):
        with self.lock:
            if self.detector is not None:
                self.detector.close()
                self.detector = None
