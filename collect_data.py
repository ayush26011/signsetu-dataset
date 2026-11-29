"""Genuine webcam collector; importing this module never opens a camera."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

from signsetu_ml.collection import CollectorSession
from signsetu_ml.dataset import label_error, load_dataset
from signsetu_ml.schema import UNKNOWN

ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = ROOT / 'data/collected/stage-c-v1'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--participant', required=True, help='Pseudonymous code assigned to the actual participant')
    parser.add_argument('--labels', nargs='+', required=True, help='Exact demonstrated labels; quote multiword labels')
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--session', help='Optional unique session code; never reused')
    parser.add_argument('--output-root', type=Path, default=OUTPUT_ROOT)
    parser.add_argument('--samples', type=int, help='Stop at this many accepted samples PER label')
    parser.add_argument('--conditions', default=UNKNOWN, help='Observed conditions as a JSON object, or unknown')
    parser.add_argument('--interval', type=float, default=0.75)
    parser.add_argument('--duplicate-rms', type=float, default=0.008)
    parser.add_argument('--min-hand-span', type=float, default=0.05)
    parser.add_argument('--reference', type=Path, action='append', default=[], help='Optional prior canonical CSVs for duplicate comparison; never modified')
    args = parser.parse_args()
    if label_error(args.participant) or any(label_error(x) for x in args.labels):
        parser.error('Invalid participant code or label')
    if args.samples is not None and args.samples <= 0:
        parser.error('--samples must be positive')
    references = [r for path in args.reference for r in load_dataset(path)]
    # Optional dependencies loaded only for the genuine webcam entrypoint.
    import cv2
    import mediapipe as mp
    if re.search(r'GUI:\s+NONE', cv2.getBuildInformation()):
        raise RuntimeError('Desktop collector requires GUI-capable OpenCV. No dependencies were changed; see COLLECTION_STAGE_C.md.')
    cap = None
    hands = None
    session = None
    try:
        cap = cv2.VideoCapture(args.camera)
        if not cap.isOpened():
            raise RuntimeError('Camera unavailable/permission denied/in use. No samples collected.')
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        camera_info = json.dumps({'index': args.camera, 'backend': cap.getBackendName(),
            'width': cap.get(cv2.CAP_PROP_FRAME_WIDTH), 'height': cap.get(cv2.CAP_PROP_FRAME_HEIGHT),
            'reported_fps': cap.get(cv2.CAP_PROP_FPS)}, sort_keys=True)
        session = CollectorSession(args.output_root, args.participant, args.labels, camera_info,
            args.conditions, args.interval, args.duplicate_rms, args.min_hand_span, references, session_id=args.session)
        hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2,
            min_detection_confidence=0.75, min_tracking_confidence=0.75)
        selected, recording, single = 0, False, False
        print('SPACE: start/pause | S: one capture | N/P: next/previous label (pauses) | Q: finish')
        print('Session:', session.path)
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError('Camera frame read failed/disconnected; existing samples retained.')
            frame = cv2.flip(frame, 1)
            result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            detected = result.multi_hand_landmarks or []
            for hand in detected:
                mp.solutions.drawing_utils.draw_landmarks(frame, hand, mp.solutions.hands.HAND_CONNECTIONS)
            handedness = UNKNOWN
            if len(detected) == 1 and result.multi_handedness:
                category = result.multi_handedness[0].classification[0]
                if category.score >= 0.8:
                    handedness = category.label.lower()
            if (recording or single) and (args.samples is None or sum(r['label'] == args.labels[selected] for r in session.records) < args.samples):
                session.capture(detected[0] if detected else None, args.labels[selected], handedness, len(detected))
                single = False
            counts = Counter(r['label'] for r in session.records)
            if args.samples and all(counts[label] >= args.samples for label in args.labels):
                break
            lines = [f"Label: {args.labels[selected]} | {'RECORDING' if recording else 'PAUSED'}",
                     f'Hands: {len(detected)} | Handedness: {handedness}', session.last_status[:85],
                     'SPACE start/pause  S sample  N/P label  Q quit']
            lines += [f'{label}: {counts[label]}' for label in args.labels]
            for i, line in enumerate(lines):
                cv2.putText(frame, line, (10, 25 + i * 23), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 0), 1)
            cv2.imshow('SignSetu - genuine sample collection', frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == ord(' '):
                recording = not recording
            if key == ord('s'):
                single = True
            if key in (ord('n'), ord('p')):
                selected = (selected + (1 if key == ord('n') else -1)) % len(args.labels)
                recording, single = False, False
    finally:
        if cap is not None:
            cap.release()
        if hands is not None:
            hands.close()
        cv2.destroyAllWindows()
        if session is not None:
            session.finish()
            print('Saved counts:', dict(Counter(r['label'] for r in session.records)))
            print('Quality and rejection logs:', session.path)


if __name__ == '__main__':
    main()
