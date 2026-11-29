"""Run non-training regressions and verify Stage E protection boundaries."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import time
import unittest
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parent
BACKUP=Path('/Users/ayushtiwari/signsetu-stage-e-backups/20261128T184523Z')
OUT=ROOT/'reports/stage-e-v1'

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    suite=unittest.TestSuite()
    loader=unittest.TestLoader()
    for pattern in ('test_dataset.py','test_collection.py','test_inference.py'):
        suite.addTests(loader.discover(str(ROOT/'tests'),pattern=pattern))
    stream=io.StringIO();start=time.perf_counter()
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    elapsed=time.perf_counter()-start
    (OUT/'tests.txt').write_text(stream.getvalue())
    if not result.wasSuccessful():
        print(stream.getvalue());raise SystemExit('Critical regression failure')
    # Real production model + real MediaPipe, synthetic blank software fixture only.
    # Does not access a camera, upload to the running server, or save any image.
    import app
    _,image=cv2.imencode('.jpg',np.zeros((240,320,3),np.uint8))
    client=app.app.test_client();times=[];responses=[]
    for _ in range(3):
        start=time.perf_counter()
        response=client.post('/predict',data={'image':(io.BytesIO(image.tobytes()),'blank.jpg')})
        times.append((time.perf_counter()-start)*1000)
        responses.append({'http_status':response.status_code,'body':response.json})
        assert response.status_code==200 and response.json['status']=='NO_HAND',responses
    app.upload_processor.close()
    manifest=json.loads((BACKUP/'manifest.json').read_text())
    repositories=[];changed=[];protected={};backup_verified=True
    for index,repo in enumerate(manifest):
        root=Path(repo['root']);differences=[]
        for name,digest in repo['files'].items():
            assert sha(BACKUP/str(index)/name)==digest,('Backup integrity',name)
            current=sha(root/name)
            if current!=digest:
                differences.append(name);changed.append(str(root/name))
                assert root==ROOT and name=='app.py',('Protected file changed',root,name)
            if root==ROOT and name in ('sign_model.pkl','label_encoder.pkl','sign_data.csv'):
                protected[name]={'before':digest,'after':current,'unchanged':digest==current}
        repositories.append({'root':str(root),'status_before':repo['git_status'],
            'status_after':subprocess.check_output(['git','status','--short'],cwd=root,text=True),
            'preexisting_files_changed':differences,'verified_original_file_count':len(repo['files'])})
    created=sorted(str(p.relative_to(ROOT)) for p in ROOT.rglob('*') if p.is_file()
        and str(p.relative_to(ROOT)) not in manifest[1]['files']
        and (p.parent==ROOT or 'signsetu_ml' in p.parts or 'tests' in p.parts or 'stage-e-v1' in p.parts)
        and '__pycache__' not in p.parts and '.git' not in p.parts and p.name != '.DS_Store')
    process=subprocess.check_output(['ps','-p','25295,27581','-o','pid,lstart,command'],text=True)
    assert '25295' in process and '27581' in process
    report={'stage':'E','scope':'backend integration; no training or live webcam test',
        'tests':{'executed':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),
                 'duration_seconds':elapsed,'log':'tests.txt',
                 'not_executed':'12 Stage D training-dependent tests: no model fitting permitted in Stage E',
                 'stage_d_frozen_artifact_integrity':'passed'},
        'real_mediapipe_blank_upload':{'responses':responses,'latency_ms':times,
          'interpretation':'isolated Flask client, blank 320x240 fixture; not network/live-hand FPS or accuracy'},
        'production_artifacts':protected,'backup_manifest':str(BACKUP/'manifest.json'),
        'backup_sha256':sha(BACKUP/'manifest.json'),'backup_verified':backup_verified,
        'modified_existing_files':changed,'created_files':sorted(set(created+['reports/stage-e-v1/verification.json'])),
        'repositories':repositories,'server_processes':process,'servers_restarted':False,
        'deployment_status':'code tested in isolated test client; running server still has original in-memory implementation',
        'candidate_promoted':False,'models_trained':False,'images_saved':False,
        'limitations':['No physical webcam/browser permission or real-hand test executed.',
            'Stage D training regression tests not rerun; frozen artifacts verified.',
            'Legacy video sentence remains process-global; opt-in sessions are lifecycle groundwork only.',
            'Browser getUserMedia wiring, queue control and temporal policy are deferred.',
            'Session state is process-local and not authentication; multiworker shared storage is not implemented.']}
    (OUT/'verification.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'tests':report['tests'],'latency_ms':times,'protection':'passed'},indent=2))

if __name__=='__main__':main()
