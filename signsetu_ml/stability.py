"""Per-session static-class prediction smoothing, not a temporal ML model.

Caller serializes access. All timing uses an injected monotonic clock.
"""
from collections import deque
from dataclasses import asdict, dataclass
import math
from numbers import Real
import time
from .inference import THRESHOLD
from .schema import LEGACY_CLASSES


@dataclass(frozen=True)
class StabilityConfig:
    window_size: int = 5
    min_votes: int = 2
    min_consecutive: int = 2
    min_agreement: float = 0.6
    stable_seconds: float = 0.05
    cooldown_seconds: float = 0.35
    neutral_seconds: float = 0.25
    neutral_frames: int = 2
    max_gap_seconds: float = 1.75
    history_seconds: float = 1.75

    def __post_init__(self):
        for key in ('window_size', 'min_votes', 'min_consecutive', 'neutral_frames'):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(key + ' must be a positive integer')
        if self.window_size > 120 or max(self.min_votes, self.min_consecutive) > self.window_size:
            raise ValueError('Invalid window requirements')
        for key in ('min_agreement', 'stable_seconds', 'cooldown_seconds',
                    'neutral_seconds', 'max_gap_seconds', 'history_seconds'):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
                raise ValueError(key + ' must be positive and finite')
        if not .5 < self.min_agreement <= 1:
            raise ValueError('Agreement must be > 0.5 and <= 1')


class RecognitionEngine:
    def __init__(self, config=None, clock=time.monotonic, labels=LEGACY_CLASSES):
        self.config = config or StabilityConfig()
        self.clock = clock
        self.labels = frozenset(labels)
        self.event_id = 0
        self.reset()

    def reset(self):
        # Keep event IDs monotonic even after clear, so clients can deduplicate.
        self.history = deque(maxlen=self.config.window_size)
        self.state = 'IDLE'
        self.last_accepted = self.blocked_label = None
        self.accepted_at = self.last_frame_at = None
        self.neutral_since = self.stable_since = None
        self.neutral_count = 0
        self.stable_label = None
        self.reason = 'RESET'

    def _clear_evidence(self):
        self.history.clear()
        self.stable_label = self.stable_since = None

    def interrupt(self):
        """A missing observation breaks continuity without rearming duplicates."""
        self._clear_evidence()
        self.neutral_since, self.neutral_count = None, 0
        self.state, self.reason = 'IDLE', 'INTERRUPTED_SEQUENCE'

    def snapshot(self, now=None):
        now = self.clock() if now is None else now
        remaining = 0 if self.accepted_at is None else max(0, self.config.cooldown_seconds - (now-self.accepted_at))
        return {'state': self.state, 'reason': self.reason, 'accepted_label': None,
                'event_id': self.event_id, 'last_accepted_label': self.last_accepted,
                'stable_label': self.stable_label, 'cooldown_remaining_seconds': remaining,
                'history': [{'label': label, 'confidence': confidence, 'time': stamp}
                            for label, confidence, stamp in self.history]}

    def update(self, prediction):
        now = self.clock()
        if not isinstance(now, Real) or not math.isfinite(now):
            raise ValueError('Clock must be finite')
        if self.last_frame_at is not None and now <= self.last_frame_at:
            result = self.snapshot(now)
            result['reason'] = 'NON_INCREASING_TIME'
            return result
        if self.last_frame_at is not None and now-self.last_frame_at > self.config.max_gap_seconds:
            self._clear_evidence()
            self.neutral_since, self.neutral_count = None, 0
        self.last_frame_at = now
        status = prediction.get('status') if isinstance(prediction, dict) else None
        if status == 'NO_HAND':
            self._clear_evidence()
            if self.neutral_since is None:
                self.neutral_since = now
            self.neutral_count += 1
            if (self.neutral_count >= self.config.neutral_frames and
                    now-self.neutral_since + 1e-9 >= self.config.neutral_seconds):
                self.blocked_label = None
                self.reason = 'NEUTRAL_RESET'
            else:
                self.reason = 'AWAITING_NEUTRAL'
            self.state = 'IDLE'
            return self.snapshot(now)
        self.neutral_since, self.neutral_count = None, 0
        label = prediction.get('label') if isinstance(prediction, dict) else None
        confidence = prediction.get('confidence') if isinstance(prediction, dict) else None
        valid = (status == 'RECOGNIZED' and isinstance(label, str) and label in self.labels
                 and isinstance(confidence, Real) and not isinstance(confidence, bool)
                 and math.isfinite(confidence) and THRESHOLD <= confidence <= 1)
        if not valid:
            self._clear_evidence()
            self.state, self.reason = 'IDLE', 'INVALID_OR_REJECTED_FRAME'
            # Invalid/uncertain frames are NOT proof of a neutral hand.
            return self.snapshot(now)
        self.history.append((label, float(confidence), now))
        while self.history and now-self.history[0][2] > self.config.history_seconds:
            self.history.popleft()
        votes = sum(item[0] == label for item in self.history)
        consecutive = 0
        for item in reversed(self.history):
            if item[0] != label:
                break
            consecutive += 1
        consistent = (votes >= self.config.min_votes and consecutive >= self.config.min_consecutive
                      and votes/len(self.history) >= self.config.min_agreement)
        if not consistent:
            self.stable_label = self.stable_since = None
            self.state, self.reason = 'OBSERVING', 'INSUFFICIENT_AGREEMENT'
            return self.snapshot(now)
        if self.stable_label != label:
            self.stable_label, self.stable_since = label, now
        if label == self.blocked_label:
            self.state, self.reason = 'COOLDOWN', 'HELD_GESTURE'
            return self.snapshot(now)
        if self.accepted_at is not None and now-self.accepted_at + 1e-9 < self.config.cooldown_seconds:
            self.state, self.reason = 'COOLDOWN', 'TIME_COOLDOWN'
            return self.snapshot(now)
        if now-self.stable_since + 1e-9 < self.config.stable_seconds:
            self.state, self.reason = 'STABLE', 'AWAITING_CONFIRMATION'
            return self.snapshot(now)
        self.last_accepted = self.blocked_label = label
        self.accepted_at = now
        self.event_id += 1
        self.state, self.reason = 'ACCEPTED', 'STABILITY_CONFIRMED'
        result = self.snapshot(now)
        result['accepted_label'] = label
        return result

    def configuration(self):
        return dict(asdict(self.config), confidence_threshold=THRESHOLD)
