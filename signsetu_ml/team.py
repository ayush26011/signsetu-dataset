"""Collaborative canonical datasets. No camera access, promotion, or server imports."""
import csv
import io
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from .dataset import csv_bytes, json_bytes, label_error, sha256, validate_record
from .features import features_from_record, prepare_training_input
from .quality import duplicate_of, missing_metadata, quality_report
from .schema import COLUMNS, SCHEMA_VERSION

RMS = 0.008


def code(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', value) or value.lower() == 'unknown':
        raise ValueError('Participant/session/version must be a known safe code (1-64 characters)')
    return value


def registry(path):
    data = json.loads(Path(path).read_text())
    if data.get('version') != 1:
        raise ValueError('Invalid label registry version')
    groups = [data.get(k) for k in ('verified_labels','additional_labels','excluded_labels')]
    if any(not isinstance(g, list) or any(not isinstance(x,str) or label_error(x) for x in g) for g in groups):
        raise ValueError('Invalid labels')
    all_labels = sum(groups, [])
    if len(set(all_labels)) != len(all_labels) or not groups[0]:
        raise ValueError('Duplicate/ambiguous or empty label registry')
    if not {'hello','namaste','help','ok'} <= set(groups[0]):
        raise ValueError('Preserve the four verified labels')
    if not {'thankyou','fuck off'} <= set(groups[2]):
        raise ValueError('Excluded labels require separately reviewed scope change')
    return data


def check_record(record, labels):
    validate_record(record)
    features = features_from_record(record)
    if record['label'] not in labels['verified_labels'] + labels['additional_labels']:
        raise ValueError('LABEL_NOT_ENABLED: ' + record['label'])
    missing = missing_metadata(record)
    if missing:
        raise ValueError('MISSING_METADATA: ' + ','.join(missing))
    code(record['participant_id']); code(record['session_id'])
    if max(max(features[axis::2]) - min(features[axis::2]) for axis in (0,1)) < .05:
        raise ValueError('LOW_QUALITY: hand span below canonical collection minimum')
    return features


def inspect_csv(path, labels):
    """Every logical CSV row is accepted or reported; malformed quoting fails file closed."""
    data = Path(path).read_bytes()
    try:
        rows = list(csv.reader(io.StringIO(data.decode('utf-8'), newline=''), strict=True))
    except (UnicodeError,csv.Error) as exc:
        return [], [{'row':None,'status':'rejected','reason':'UNPARSEABLE_FILE: '+str(exc),'source_sha256':sha256(data)}]
    if not rows or tuple(rows[0]) != COLUMNS:
        return [], [{'row':i+1,'status':'rejected','reason':'SCHEMA_HEADER_MISMATCH','raw_fields':r} for i,r in enumerate(rows)] or [{'row':None,'status':'rejected','reason':'EMPTY_FILE'}]
    accepted, ledger, ids = [], [], set()
    for number, row in enumerate(rows[1:],2):
        try:
            if len(row) != len(COLUMNS): raise ValueError('FIELD_COUNT_MISMATCH')
            record = dict(zip(COLUMNS,row)); check_record(record,labels)
            if record['sample_id'] in ids: raise ValueError('DUPLICATE_SAMPLE_ID')
            ids.add(record['sample_id']);accepted.append(record)
            ledger.append({'row':number,'sample_id':record['sample_id'],'status':'accepted',
                'quality':{'canonical_features':True,'required_metadata':True,'minimum_span_passed':True,
                           'sign_correctness':'not_automatically_verified'}})
        except (ValueError,TypeError) as exc:
            ledger.append({'row':number,'status':'rejected','reason':str(exc),'raw_fields':row})
    return accepted,ledger


def write_package(output, records, labels, report, kind, extra=None):
    output=Path(output)
    # New directory only; cannot overwrite any existing dataset/model/source.
    output.mkdir(parents=True,exist_ok=False)
    payloads={'samples.csv':csv_bytes(records),'labels.json':json_bytes(labels),
              'validation.json':json_bytes(report),'quality.json':json_bytes(quality_report(records,RMS))}
    if extra: payloads.update(extra)
    for name,data in payloads.items():
        with (output/name).open('xb') as stream: stream.write(data)
    manifest={'kind':kind,'schema_version':SCHEMA_VERSION,'feature_count':42,
              'samples':len(records),'files':{n:sha256(d) for n,d in sorted(payloads.items())}}
    (output/'manifest.json').write_bytes(json_bytes(manifest))
    return manifest


def verify_package(path, kind=None):
    path=Path(path);manifest=json.loads((path/'manifest.json').read_text())
    if manifest.get('schema_version') != SCHEMA_VERSION or manifest.get('feature_count') != 42:
        raise ValueError('SCHEMA_MISMATCH')
    if manifest.get('kind') not in ('contribution','combined') or (kind and manifest['kind'] != kind):
        raise ValueError('PACKAGE_KIND_MISMATCH')
    expected={'samples.csv','labels.json','validation.json','quality.json'}
    if manifest['kind']=='contribution':expected.add('session.json')
    if set(manifest.get('files',{})) != expected:raise ValueError('MANIFEST_FILES_MISMATCH')
    for name,digest in manifest['files'].items():
        p=path/name
        if p.is_symlink() or sha256(p.read_bytes()) != digest:raise ValueError('CHECKSUM_MISMATCH: '+name)
    labels=registry(path/'labels.json');records,ledger=inspect_csv(path/'samples.csv',labels)
    if not records or any(r['status']=='rejected' for r in ledger) or len(records)!=manifest['samples']:
        raise ValueError('INVALID_PACKAGE_RECORDS: '+json.dumps(ledger))
    if manifest['kind']=='contribution':
        meta=json.loads((path/'session.json').read_text())
        if meta.get('schema_version') != SCHEMA_VERSION:raise ValueError('SESSION_SCHEMA_MISMATCH')
        for r in records:
            if any(r[k]!=meta.get(k) for k in ('participant_id','session_id')):raise ValueError('SESSION_IDENTITY_MISMATCH')
    if manifest['kind']=='combined':
        report=json.loads((path/'validation.json').read_text())
        accepted=[r['sample_id'] for r in report['rows'] if r['status']=='accepted']
        if accepted != [r['sample_id'] for r in records] or report['accepted']!=len(records):
            raise ValueError('COMBINED_LEDGER_MISMATCH')
        refs=[]
        for r in records:
            features=features_from_record(r)
            if duplicate_of(features,refs,RMS):raise ValueError('COMBINED_DUPLICATES')
            refs.append((r,features))
    return records,labels,manifest


def export_session(source, root, labels):
    source=Path(source);meta=json.loads((source/'session.json').read_text())
    participant,session=code(meta['participant_id']),code(meta['session_id'])
    records,ledger=inspect_csv(source/'samples.csv',labels)
    if not records or any(x['status']=='rejected' for x in ledger):
        raise ValueError('Export refused; source unchanged. Validation: '+json.dumps(ledger))
    if meta.get('schema_version') != SCHEMA_VERSION or any(r['participant_id']!=participant or r['session_id']!=session for r in records):
        raise ValueError('SESSION_IDENTITY_OR_SCHEMA_MISMATCH')
    report={'rows':ledger,'accepted':len(records),'rejected':0,'source_samples_sha256':sha256((source/'samples.csv').read_bytes()),
            'quality_policy':'Canonical finite features, minimum span, known metadata; signing correctness requires human review'}
    output=Path(root)/participant/session
    write_package(output,records,labels,report,'contribution',{'session.json':json_bytes(meta)})
    return output


def combine(root, output, labels):
    paths=sorted(p/'manifest.json' for p in Path(root).glob('*/*') if p.is_dir())
    if not paths:raise ValueError('No contribution directories found')
    records,ledger,sources,refs,ids=[],[],[],[],set()
    for path in paths:
        source=path.parent;relative=str(source.relative_to(root))
        try:
            incoming,local,manifest=verify_package(source,'contribution')
            if local != labels:raise ValueError('LABEL_REGISTRY_MISMATCH: re-export using agreed registry')
            if source.parent.name!=incoming[0]['participant_id'] or source.name!=incoming[0]['session_id']:
                raise ValueError('CONTRIBUTION_DIRECTORY_IDENTITY_MISMATCH')
        except (ValueError,KeyError,TypeError,OSError) as exc:
            if (source/'samples.csv').is_file():
                _, rows=inspect_csv(source/'samples.csv',labels)
            else:rows=[{'row':None}]
            for row in rows:ledger.append({**row,'source':relative,'status':'rejected','reason':'CONTRIBUTION_INVALID: '+str(exc)})
            sources.append({'source':relative,'status':'rejected','manifest_sha256':sha256(path.read_bytes()) if path.is_file() else None})
            continue
        sources.append({'source':relative,'status':'verified','manifest_sha256':sha256(path.read_bytes()),'files':manifest['files']})
        for number,record in enumerate(incoming,2):
            features=features_from_record(record);duplicate=duplicate_of(features,refs,RMS)
            reason=None
            if record['sample_id'] in ids:reason='DUPLICATE_SAMPLE_ID'
            elif duplicate:reason=duplicate['kind'].upper()+': '+duplicate['sample_id']
            entry={'source':relative,'row':number,'sample_id':record['sample_id'],'status':'rejected' if reason else 'accepted'}
            if reason:entry.update(reason=reason,record=record,match=duplicate)
            else:records.append(record);ids.add(record['sample_id']);refs.append((record,features))
            ledger.append(entry)
    report={'sources':sources,'rows':ledger,'accepted':len(records),'rejected':sum(x['status']=='rejected' for x in ledger),
            'near_duplicate_rms':RMS,'class_counts':dict(sorted(Counter(r['label'] for r in records).items())),
            'participant_counts':dict(sorted(Counter(r['participant_id'] for r in records).items())),
            'policy':'Sorted contributions; first valid geometry wins. Rejected records stay in source and ledger. Cross-label duplicates require human review.'}
    write_package(output,records,labels,report,'combined')
    return report


def team_split(records, X, y, seed=42):
    from .experiment import make_split
    # Stage D groups matching participant OR session; namespace local session IDs.
    grouping=[dict(r,session_id=r['participant_id']+'::'+r['session_id']) for r in records]
    if len({r['participant_id'] for r in records}) < 5:
        raise ValueError('Need at least five real participants with sufficient class coverage; no row-split fallback')
    split,manifest=make_split(grouping,X,y,seed)
    for name,indices in split.items():
        manifest['partitions'][name]=[{'sample_id':records[i]['sample_id'],'participant_id':records[i]['participant_id'],
            'session_id':records[i]['session_id'],'label':str(y[i])} for i in indices]
    manifest['independent_user_evaluation']=True
    manifest['independence_scope']='Candidate train/validation/test identities; production training identities are unknown'
    return split,manifest


def train(combined, output, production_root, seed=42):
    from .experiment import candidates, select_candidate, evaluate, save_bundle
    from .inference import InferenceService
    from sklearn.preprocessing import LabelEncoder
    records,labels,manifest=verify_package(combined,'combined')
    X,y=prepare_training_input(records);X,y=np.asarray(X),np.asarray(y)
    expected=set(labels['verified_labels']+labels['additional_labels'])
    if set(y)!=expected:
        raise ValueError('Missing enabled classes: '+', '.join(sorted(expected-set(y))))
    split,splits=team_split(records,X,y,seed)
    output=Path(output)
    if output.exists():raise FileExistsError('Candidate version already exists')
    # Verify production pairing via the existing hash-protected loader, never arbitrary pickle paths.
    baseline=InferenceService(Path(production_root))
    if not baseline.ready:raise ValueError('Production model unavailable')
    winner,selection=select_candidate(X,y,split,seed)
    development=np.concatenate((split['train'],split['validation']))
    encoder=LabelEncoder().fit(y[development]);model=candidates(seed)[winner]
    model.fit(X[development],encoder.transform(y[development]))
    indices=split['test'];ids=[records[i]['sample_id'] for i in indices]
    metrics=evaluate(model,encoder,X[indices],y[indices],ids)
    # Baseline evaluate must include all actual/predicted classes, including new labels.
    from sklearn.metrics import classification_report,confusion_matrix,accuracy_score
    baseline_labels=baseline.encoder.inverse_transform(baseline.model.predict(X[indices]))
    union=sorted(set(y.tolist())|set(baseline.encoder.classes_.tolist()))
    details=classification_report(y[indices],baseline_labels,labels=union,output_dict=True,zero_division=0)
    baseline_metrics={'accuracy':float(accuracy_score(y[indices],baseline_labels)),
        'macro_precision':details['macro avg']['precision'],'macro_recall':details['macro avg']['recall'],
        'macro_f1':details['macro avg']['f1-score'],'per_class':details,'labels':union,
        'confusion_matrix':confusion_matrix(y[indices],baseline_labels,labels=union).tolist(),
        'predictions':[{'sample_id':sid,'truth':str(truth),'prediction':str(pred)} for sid,truth,pred in zip(ids,y[indices],baseline_labels)]}
    # Fair macro comparison uses identical union label space for both models.
    pred=encoder.inverse_transform(model.predict(X[indices]))
    common=classification_report(y[indices],pred,labels=union,output_dict=True,zero_division=0)
    comparison={'same_test_sample_ids':ids,'comparison_label_space':union,'candidate_macro_f1_same_label_space':common['macro avg']['f1-score'],
        'baseline_macro_f1_same_label_space':baseline_metrics['macro_f1'],'conclusion':'INCONCLUSIVE',
        'promotion_justified':False,'reason':'Production participant membership unknown; no unknown-gesture or live evaluation; team metadata is contributor supplied.'}
    output.mkdir(parents=True,exist_ok=False)
    config={'seed':seed,'winner':winner,'hyperparameters':model.get_params(),'dataset_manifest_sha256':sha256((Path(combined)/'manifest.json').read_bytes()),
        'dataset_sha256':manifest['files']['samples.csv'],'feature_schema':SCHEMA_VERSION,'threshold_unchanged':.80}
    results={'candidate':metrics,'baseline':baseline_metrics,'comparison':comparison,'validation':selection}
    for name,value in [('splits.json',splits),('config.json',config),('metrics.json',results)]:
        (output/name).write_bytes(json_bytes(value))
    metadata={'model_version':output.name,'trained_at_utc':datetime.now(timezone.utc).isoformat(),'labels':encoder.classes_.tolist(),
        'dataset_sha256':config['dataset_sha256'],'training_configuration':config,'test_metrics':metrics,'promotion_status':'NOT_PROMOTED',
        'excluded_from_candidate_scope':labels['excluded_labels'],'registered_labels':labels,
        'split_sha256':sha256((output/'splits.json').read_bytes()),'production_hashes':baseline.health()}
    save_bundle(output/'models',model,encoder,metadata)
    return results


def reevaluate(combined, version):
    from .experiment import load_bundle, evaluate
    records,_,manifest=verify_package(combined,'combined');version=Path(version)
    model,encoder,meta=load_bundle(version/'models')
    if manifest['files']['samples.csv']!=meta['dataset_sha256']:raise ValueError('Evaluation dataset differs from frozen version')
    if sha256((version/'splits.json').read_bytes())!=meta['split_sha256']:raise ValueError('Split checksum mismatch')
    ids=[r['sample_id'] for r in json.loads((version/'splits.json').read_text())['partitions']['test']]
    by_id={r['sample_id']:r for r in records};subset=[by_id[sid] for sid in ids]
    X,y=prepare_training_input(subset)
    return evaluate(model,encoder,np.asarray(X),np.asarray(y),ids)
