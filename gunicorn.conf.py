"""Single process is mandatory while recognition sessions are in memory."""
import os
bind = os.environ.get('SIGNSETU_BIND', '127.0.0.1:8000')
workers = 1
worker_class = 'gthread'
threads = 2
preload_app = False
timeout = 60
graceful_timeout = 30
accesslog = '-'
errorlog = '-'
# Never log query strings, uploaded data, or session headers.
access_log_format = '%(m)s %(U)s %(s)s %(L)s'
