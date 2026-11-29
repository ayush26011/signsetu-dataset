"""Non-training Stage F audit; never contacts the running prediction server."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import time
import unittest
from signsetu_ml.stability import RecognitionEngine

ROOT = Path(__file__).resolve().parent
BACKUP = Path('/Users/ayushtiwari/signsetu-stage-f-backups/20261128T185704Z')
OUT = ROOT/'reports/stage-f-v1'
ALLOWED = {'signsetu_ml/api.py', 'signsetu_ml/sessions.py'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    suite = unittest.TestSuite()
    for pattern in ('test_dataset.py', 'test_collection.py', 'test_inference.py', 'test_stability.py'):
        suite.addTests(unittest.TestLoader().discover(str(ROOT/'tests'), pattern=pattern))
    log = io.StringIO()
    start = time.perf_counter()
    result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    elapsed = time.perf_counter()-start
    (OUT/'tests.txt').write_text(log.getvalue())
    if not result.wasSuccessful():
        print(log.getvalue())
        raise SystemExit('Regression failure')
    manifest = json.loads((BACKUP/'manifest.json').read_text())
    repos, protected, modified = [], {}, {}
    for index, repo in enumerate(manifest):
        root = Path(repo['root'])
        changes = []
        for name, before in repo['files'].items():
            assert sha(BACKUP/str(index)/name) == before, ('Backup mismatch', name)
            after = sha(root/name)
            if after != before:
                assert root == ROOT and name in ALLOWED, ('Unauthorized change', root, name)
                changes.append(name)
                modified[name] = {'before':before, 'after':after}
            if root == ROOT and name in ('sign_model.pkl','label_encoder.pkl','sign_data.csv'):
                protected[name] = {'before':before, 'after':after, 'unchanged':before==after}
        repos.append({'root':str(root), 'git_status_before':repo['git_status'],
            'git_status_after':subprocess.check_output(['git','status','--short'],cwd=root,text=True),
            'preexisting_files_changed':changes,'original_files_hash_verified':len(repo['files'])})
    # Timing of synthetic in-memory updates only; not webcam or network latency.
    now = [0.]
    engine = RecognitionEngine(clock=lambda:now[0])
    start = time.perf_counter()
    accepted = 0
    for _ in range(10000):
        now[0] += .1
        accepted += engine.update({'status':'RECOGNIZED','label':'hello','confidence':.9})['accepted_label'] is not None
    average_ms = (time.perf_counter()-start)*1000/10000
    assert accepted == 1
    processes = subprocess.check_output(['ps','-p','25295,27581','-o','pid,lstart,command'],text=True)
    assert '25295' in processes and '27581' in processes
    ports = subprocess.check_output(['lsof','-nP','-iTCP:5002','-iTCP:5175','-sTCP:LISTEN'],text=True)
    new_files = ['signsetu_ml/stability.py','tests/test_stability.py','verify_stage_f.py',
                 'reports/stage-f-v1/STAGE_F_REPORT.md','reports/stage-f-v1/tests.txt',
                 'reports/stage-f-v1/verification.json']
    verification = {
        'stage':'F','date_local':'2026-11-29 Asia/Kolkata','scope':'session upload recognition stability only',
        'tests':{'executed':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),
                 'duration_seconds':elapsed,'log':'tests.txt','stage_b':13,'stage_c':11,'stage_e':21,
                 'stage_f':result.testsRun-45,
                 'stage_d':'12 training-dependent tests not executed; frozen artifact hashes verified by existing Stage E regression'},
        'configuration':engine.configuration(),
        'software_benchmark':{'updates':10000,'mean_update_ms':average_ms,'accepted_events':accepted,
            'input':'synthetic held hello at simulated 10 Hz; no training or camera',
            'not_measured':['live recognition latency','camera FPS','model accuracy','dynamic gestures']},
        'production_artifacts':protected,'modified_existing_files':modified,'created_files':new_files,
        'source_hashes':{name:sha(ROOT/name) for name in list(ALLOWED)+new_files if name.endswith('.py')},
        'backup_manifest':str(BACKUP/'manifest.json'),'backup_manifest_sha256':sha(BACKUP/'manifest.json'),
        'backup_verified':True,'repositories':repos,'server_processes':processes,'server_ports':ports,
        'server_restarted':False,'deployed':False,'trained':False,'webcam_data_collected':False,
        'model_promoted':False,'threshold_changed':False,'frontend_changed':False,
        'live_integration':'Requires a later controlled restart of the appropriate backend; not performed.',
        'limitations':['Defaults are engineering heuristics, not tuned on verified temporal data.',
            'Smoothing does not improve underlying model accuracy or recognize dynamic gestures.',
            'Explicit sessions use the new engine; unchanged legacy MJPEG/global buffer remains outside this path.',
            'Process-local sessions require shared storage or sticky routing for multiworker deployments.',
            'Server request-arrival order and monotonic processing times are used; capture timestamps are not available.',
            'Client must send one in-flight frame and consume accepted_label events, not raw labels, in Stage G.']}
    (OUT/'verification.json').write_text(json.dumps(verification,sort_keys=True,indent=2)+'\n')
    print(json.dumps({'tests':verification['tests'],'software_benchmark':verification['software_benchmark'],
                      'protection':'passed'},indent=2))


if __name__ == '__main__':
    main()
