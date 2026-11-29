"""Synthetic prediction sequences are software fixtures, never training data."""
import io
import math
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock
import cv2
import numpy as np
from flask import Flask
from signsetu_ml.stability import RecognitionEngine, StabilityConfig
from signsetu_ml.sessions import SessionStore, SessionError
from signsetu_ml.api import register_api


def prediction(label='hello', confidence=.9, status='RECOGNIZED'):
    return dict(label=label, confidence=confidence, status=status, prediction=label)


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.time = 0.
        self.engine = RecognitionEngine(clock=lambda:self.time)

    def feed(self, label='hello', confidence=.9, status='RECOGNIZED', step=.1):
        self.time += step
        return self.engine.update(prediction(label,confidence,status))

    def accept(self, label='hello'):
        events=[]
        for _ in range(10):
            result=self.feed(label)
            if result['accepted_label']:events.append(result)
        self.assertEqual(len(events),1)
        return events[0]

    def test_state_transitions(self):
        self.assertEqual(self.engine.snapshot()['state'],'IDLE')
        self.assertEqual([self.feed()['state'] for _ in range(5)],
                         ['OBSERVING','OBSERVING','STABLE','ACCEPTED','COOLDOWN'])
        self.assertIsNone(self.engine.snapshot()['accepted_label'])

    def test_unstable_alternation(self):
        for i in range(100):self.assertIsNone(self.feed('hello' if i%2 else 'ok')['accepted_label'])
        self.assertLessEqual(len(self.engine.history),5)

    def test_single_high_confidence_not_sufficient(self):
        self.assertIsNone(self.feed(confidence=1)['accepted_label'])

    def test_threshold_exact_and_below(self):
        for _ in range(20):self.assertIsNone(self.feed(confidence=.799999)['accepted_label'])
        self.assertEqual([self.feed(confidence=.8)['accepted_label'] for _ in range(4)],
                         [None,None,None,'hello'])

    def test_invalid_probability_or_unknown_label(self):
        for value in (None,True,float('nan'),float('inf'),-1,1.01,'0.99'):
            self.assertEqual(self.feed(confidence=value)['state'],'IDLE')
        self.assertEqual(self.feed('unsupported')['state'],'IDLE')

    def test_held_gesture_does_not_repeat_after_cooldown(self):
        self.accept()
        for _ in range(100):self.assertIsNone(self.feed()['accepted_label'])
        self.assertEqual(self.engine.event_id,1)

    def test_changed_gesture_independent_and_return(self):
        self.accept('hello');self.accept('ok');self.accept('hello')
        self.assertEqual(self.engine.event_id,3)

    def test_short_dropout_not_neutral(self):
        self.accept();self.feed(status='NO_HAND')
        for _ in range(10):self.assertIsNone(self.feed()['accepted_label'])

    def test_sustained_neutral_rearms_same_sign(self):
        self.accept();self.feed(status='NO_HAND')
        self.assertEqual(self.feed(status='NO_HAND',step=.3)['reason'],'NEUTRAL_RESET')
        self.accept();self.assertEqual(self.engine.event_id,2)

    def test_invalid_frames_break_evidence(self):
        self.feed();self.feed()
        self.feed(status='INVALID_INPUT')
        self.assertEqual([self.feed()['state'] for _ in range(4)],
                         ['OBSERVING','OBSERVING','STABLE','ACCEPTED'])

    def test_errors_are_not_neutral(self):
        self.accept()
        for status in ('ERROR','UNAVAILABLE','REJECTED_CONFIDENCE','REJECTED_QUALITY','INVALID_LANDMARKS'):
            self.feed(status=status,step=1)
        for _ in range(10):self.assertIsNone(self.feed()['accepted_label'])

    def test_stale_gap_clears_evidence_not_duplicate_latch(self):
        self.feed();self.feed();self.assertEqual(self.feed(step=2)['state'],'OBSERVING')
        self.accept()
        self.feed(step=2)
        for _ in range(10):self.assertIsNone(self.feed()['accepted_label'])

    def test_gap_does_not_count_as_observed_neutral(self):
        self.accept();self.feed(status='NO_HAND')
        self.assertEqual(self.feed(status='NO_HAND',step=2)['reason'],'AWAITING_NEUTRAL')
        for _ in range(10):self.assertIsNone(self.feed()['accepted_label'])

    def test_time_cooldown_for_different_sign(self):
        self.engine=RecognitionEngine(StabilityConfig(window_size=1,min_votes=1,min_consecutive=1,
            stable_seconds=.01,cooldown_seconds=1),clock=lambda:self.time)
        self.feed();self.assertEqual(self.feed(step=.02)['state'],'ACCEPTED')
        self.assertEqual(self.feed('ok')['reason'],'TIME_COOLDOWN')
        self.assertEqual(self.feed('ok',step=.5)['state'],'COOLDOWN')
        self.assertEqual(self.feed('ok',step=.5)['accepted_label'],'ok')

    def test_non_increasing_time_not_counted(self):
        self.feed();size=len(self.engine.history)
        result=self.engine.update(prediction())
        self.assertEqual(result['reason'],'NON_INCREASING_TIME')
        self.assertEqual(len(self.engine.history),size)
        self.time-=1;self.assertEqual(self.engine.update(prediction())['reason'],'NON_INCREASING_TIME')

    def test_clear_rearms_preserves_event_counter(self):
        self.accept();self.engine.reset();self.accept()
        self.assertEqual(self.engine.event_id,2)

    def test_config_validation(self):
        for kwargs in ({'window_size':0},{'window_size':True},{'min_votes':6},
                       {'stable_seconds':float('nan')},{'cooldown_seconds':-1},
                       {'min_agreement':.5},{'min_agreement':1.01}):
            with self.assertRaises(ValueError):StabilityConfig(**kwargs)

    def test_configurable_requirements(self):
        self.engine=RecognitionEngine(StabilityConfig(window_size=7,min_votes=5,min_consecutive=5),clock=lambda:self.time)
        self.assertEqual([self.feed()['state'] for _ in range(6)],
                         ['OBSERVING']*4+['STABLE','ACCEPTED'])


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.time=0
        self.store=SessionStore(clock=lambda:self.time)
        self.a,self.b=self.store.create(),self.store.create()

    def feed(self,key,label='hello'):
        self.time+=.1
        return self.store.apply_frame(key,self.store.begin_frame(key),prediction(label))

    def test_session_isolation_and_multiword_sentence(self):
        for _ in range(5):self.feed(self.a,'fuck off')
        self.assertEqual(self.store.get(self.a)['sentence'],['fuck off'])
        self.assertEqual(self.store.get(self.b)['sentence'],[])
        self.assertEqual(self.store.get(self.b)['recognition']['history'],[])

    def test_clear_isolated_and_cancels_inflight(self):
        for _ in range(5):self.feed(self.a)
        ticket=self.store.begin_frame(self.a)
        self.store.clear(self.a)
        self.time+=.1
        self.assertEqual(self.store.apply_frame(self.a,ticket,prediction())['reason'],'STALE_FRAME')
        self.assertEqual(self.store.get(self.a)['sentence'],[])
        self.assertEqual(self.store.get(self.a)['recognition']['history'],[])

    def test_late_response_and_replay_ignored(self):
        old=self.store.begin_frame(self.a);new=self.store.begin_frame(self.a)
        self.time+=.1;self.store.apply_frame(self.a,new,prediction('ok'))
        self.time+=.1
        for ticket in (old,new):
            self.assertEqual(self.store.apply_frame(self.a,ticket,prediction())['reason'],'STALE_FRAME')
        self.assertEqual(len(self.store.get(self.a)['recognition']['history']),1)

    def test_skipped_inflight_frame_breaks_continuity(self):
        self.feed(self.a);self.feed(self.a)
        self.store.begin_frame(self.a)  # still processing when newer frame finishes
        newer=self.store.begin_frame(self.a)
        self.time+=.1
        result=self.store.apply_frame(self.a,newer,prediction())
        self.assertEqual(result['state'],'OBSERVING')
        self.assertEqual(len(result['history']),1)

    def test_deleted_and_expired_sessions_remove_state(self):
        self.feed(self.a);ticket=self.store.begin_frame(self.a)
        self.store.delete(self.a)
        with self.assertRaises(SessionError):self.store.apply_frame(self.a,ticket,prediction())
        self.assertNotIn(self.a,self.store.entries)
        self.time+=1801;self.assertEqual(self.store.cleanup(),1)
        self.assertFalse(self.store.entries)

    def test_concurrent_tickets_unique(self):
        with ThreadPoolExecutor(max_workers=8) as pool:
            tickets=list(pool.map(lambda _:self.store.begin_frame(self.a),range(50)))
        self.assertEqual(len(set(tickets)),50)

    def test_returned_state_is_not_mutable_store(self):
        self.feed(self.a);view=self.store.get(self.a)
        view['sentence'].append('fake');view['recognition']['history'].clear()
        self.assertEqual(self.store.get(self.a)['sentence'],[])
        self.assertEqual(len(self.store.get(self.a)['recognition']['history']),1)


class ApiStabilityTests(unittest.TestCase):
    def setUp(self):
        self.app=Flask(__name__);self.processor=Mock()
        self.processor.predict.return_value=prediction()
        register_api(self.app,Mock(ready=True),self.processor,lambda:'legacy',Mock(),lambda:{})
        self.store=self.app.extensions['signsetu_sessions'];self.time=0
        self.store.clock=lambda:self.time
        self.client=self.app.test_client()
        self.key=self.client.post('/sessions').json['session_id']
        self.headers={'X-SignSetu-Session':self.key}
        _,data=cv2.imencode('.jpg',np.zeros((10,10,3),np.uint8));self.image=data.tobytes()

    def upload(self):
        self.time+=.1
        return self.client.post('/predict',headers=self.headers,
            data={'image':(io.BytesIO(self.image),'fixture.jpg')})

    def test_acceptance_raw_and_sentence_contract(self):
        results=[self.upload().json for _ in range(5)]
        self.assertTrue(all(r['prediction']=='hello' for r in results))
        self.assertEqual([r['recognition']['accepted_label'] for r in results],[None,None,None,'hello',None])
        self.assertEqual(self.client.get('/sentence',headers=self.headers).json,{'sentence':'hello'})
        self.assertEqual(self.client.get('/sentence').json,{'sentence':'legacy'})

    def test_invalid_image_resets_evidence(self):
        self.upload();self.upload();self.time+=.1
        result=self.client.post('/predict',headers=self.headers)
        self.assertEqual(result.status_code,400)
        self.assertEqual(result.json['recognition']['state'],'IDLE')
        self.assertIsNone(self.upload().json['recognition']['accepted_label'])
        self.assertEqual(len(self.store.get(self.key)['recognition']['history']),1)

    def test_processing_failure_resets_evidence(self):
        self.upload();self.upload();self.processor.predict.return_value=prediction(status='ERROR')
        result=self.upload();self.assertEqual(result.status_code,500)
        self.assertEqual(result.json['recognition']['state'],'IDLE')

    def test_clear_during_prediction_prevents_stale_acceptance(self):
        for _ in range(3):self.upload()
        def delayed(_):
            self.store.clear(self.key)
            return prediction()
        self.processor.predict.side_effect=delayed
        result=self.upload().json['recognition']
        self.assertEqual(result['reason'],'STALE_FRAME')
        self.assertEqual(self.store.get(self.key)['sentence'],[])

    def test_delete_during_prediction_never_recreates_session(self):
        def delayed(_):
            self.store.delete(self.key)
            return prediction()
        self.processor.predict.side_effect=delayed
        self.assertEqual(self.upload().json['recognition']['reason'],'SESSION_ENDED')
        self.assertNotIn(self.key,self.store.entries)


if __name__=='__main__':unittest.main()
