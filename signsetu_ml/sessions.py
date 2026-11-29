"""Bounded, locked session state with ordered recognition updates."""
import secrets
import time
from threading import RLock
from .stability import RecognitionEngine, StabilityConfig


class SessionError(ValueError):
    def __init__(self, message, code='INVALID_SESSION', http_status=404):
        super().__init__(message)
        self.code,self.http_status=code,http_status


class SessionStore:
    def __init__(self, ttl=1800, capacity=128, clock=time.monotonic, stability_config=None):
        if ttl <= 0 or capacity <= 0:raise ValueError('Invalid session limits')
        self.ttl,self.capacity,self.clock=ttl,capacity,clock
        self.lock=RLock()
        self.entries={}
        self.stability_config = stability_config or StabilityConfig()

    def cleanup(self):
        with self.lock:
            now=self.clock()
            expired=[key for key,value in self.entries.items() if now-value['last_seen'] >= self.ttl]
            for key in expired:del self.entries[key]
            return len(expired)

    def create(self):
        with self.lock:
            self.cleanup()
            if len(self.entries)>=self.capacity:raise SessionError('Session capacity reached','SESSION_CAPACITY',503)
            token=secrets.token_urlsafe(32)
            self.entries[token]={'last_seen':self.clock(),'sentence':[],
                'engine':RecognitionEngine(self.stability_config, self.clock),
                'epoch':0, 'issued':0, 'applied':0}
            return token

    def get(self, token):
        with self.lock:
            if not isinstance(token,str) or not token or len(token)>128:
                raise SessionError('Malformed session identifier','INVALID_SESSION',400)
            self.cleanup()
            if token not in self.entries:raise SessionError('Session not found or expired')
            self.entries[token]['last_seen']=self.clock()
            return {'sentence':list(self.entries[token]['sentence']),
                    'recognition':self.entries[token]['engine'].snapshot()}

    def clear(self, token):
        with self.lock:
            self.get(token)
            self.entries[token]['sentence']=[]
            self.entries[token]['engine'].reset()
            self.entries[token]['epoch'] += 1

    def delete(self, token):
        with self.lock:
            self.get(token)
            del self.entries[token]

    def begin_frame(self, token):
        """Reserve arrival order before expensive image/model processing."""
        with self.lock:
            self.get(token)
            entry = self.entries[token]
            entry['issued'] += 1
            return (entry['epoch'], entry['issued'])

    def apply_frame(self, token, ticket, prediction):
        with self.lock:
            self.get(token)
            entry = self.entries[token]
            if ticket[0] != entry['epoch'] or ticket[1] <= entry['applied']:
                result = entry['engine'].snapshot()
                result['reason'] = 'STALE_FRAME'
                return result
            if ticket[1] != entry['applied'] + 1:
                entry['engine'].interrupt()
            entry['applied'] = ticket[1]
            result = entry['engine'].update(prediction)
            if result['accepted_label'] is not None:
                entry['sentence'].append(result['accepted_label'])
                entry['sentence'] = entry['sentence'][-6:]
            return result
