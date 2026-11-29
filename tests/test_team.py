"""Synthetic software fixtures only; no real signing accuracy claims or dataset export."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from signsetu_ml import team
from signsetu_ml.collection import CollectorSession
from signsetu_ml.dataset import make_record,csv_bytes,json_bytes,sha256
from signsetu_ml.features import prepare_training_input
from signsetu_ml.schema import SCHEMA_VERSION
from signsetu_ml.experiment import load_bundle
ROOT=Path(__file__).resolve().parents[1]
LABELS=team.registry(ROOT/'config/team_labels.json')


def fixture(participant='p01',session='s01',label='hello',index=1):
    values=np.random.default_rng(index).uniform(-.4,.4,42);values[:2]=0
    return make_record(values,label,f'fixture-{participant}-{session}-{index}',participant_id=participant,session_id=session,
        collected_at='2026-11-29T00:00:00+00:00',handedness='left',camera_id='SOFTWARE_FIXTURE_ONLY',
        collection_conditions='{"purpose":"synthetic software test, not actual signing"}')


class TeamTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
    def source(self,records,name='source'):
        p=self.root/name;p.mkdir();(p/'samples.csv').write_bytes(csv_bytes(records))
        (p/'session.json').write_bytes(json_bytes({'participant_id':records[0]['participant_id'],'session_id':records[0]['session_id'],'schema_version':SCHEMA_VERSION}))
        return p
    def contribution(self,records,name='source'):
        return team.export_session(self.source(records,name),self.root/'contributions',LABELS)
    def test_export_roundtrip_no_overwrite(self):
        source=self.source([fixture()]);out=team.export_session(source,self.root/'c',LABELS)
        records,_,_=team.verify_package(out,'contribution');self.assertEqual(records[0]['participant_id'],'p01')
        with self.assertRaises(FileExistsError):team.export_session(source,self.root/'c',LABELS)
    def test_missing_metadata(self):
        row=fixture();row['participant_id']='unknown'
        with self.assertRaises(ValueError):team.check_record(row,LABELS)
    def test_invalid_and_excluded_labels(self):
        for label in ['thankyou','fuck off','invented','unknown']:
            row=fixture();row['label']=label
            with self.assertRaises(ValueError):team.check_record(row,LABELS)
    def test_new_label_configuration(self):
        labels=copy.deepcopy(LABELS);labels['additional_labels']=['team-reviewed-new-label']
        self.assertEqual(len(team.check_record(fixture(label='team-reviewed-new-label'),labels)),42)
    def test_schema_and_corrupt_rows(self):
        source=self.source([fixture()]);text=(source/'samples.csv').read_text();(source/'samples.csv').write_text(text+'bad,row\n')
        records,ledger=team.inspect_csv(source/'samples.csv',LABELS);self.assertEqual(len(records),1);self.assertEqual(len(ledger),2)
        self.assertIn('FIELD_COUNT',ledger[-1]['reason'])
        row=fixture();row['schema_version']='wrong'
        with self.assertRaises(ValueError):team.check_record(row,LABELS)
    def test_nonfinite_and_double_normalization(self):
        row=fixture();row['lm_00_x']='.1'
        with self.assertRaises(ValueError):team.check_record(row,LABELS)
        row['lm_00_x']='nan'
        with self.assertRaises(ValueError):team.check_record(row,LABELS)
    def test_checksum_tampering(self):
        out=self.contribution([fixture()]);(out/'samples.csv').write_text('corrupt')
        with self.assertRaises(ValueError):team.verify_package(out)
    def test_multiple_sessions_and_participants(self):
        for i,(p,s) in enumerate([('p01','s01'),('p01','s02'),('p02','s01')]):
            self.contribution([fixture(p,s,index=i)],f'source{i}')
        result=team.combine(self.root/'contributions',self.root/'combined',LABELS)
        self.assertEqual(result['accepted'],3);self.assertEqual(result['participant_counts'],{'p01':2,'p02':1})
        team.verify_package(self.root/'combined','combined')
    def test_exact_near_duplicates_accounted(self):
        a=fixture();b=fixture('p02',index=1);c=fixture('p03',index=1);c['lm_01_x']=str(float(c['lm_01_x'])+.001)
        for i,row in enumerate([a,b,c]):self.contribution([row],f'src{i}')
        result=team.combine(self.root/'contributions',self.root/'combined',LABELS)
        self.assertEqual(result['accepted'],1);self.assertEqual(result['rejected'],2)
        self.assertIn('EXACT_DUPLICATE',result['rows'][1]['reason']);self.assertIn('NEAR_DUPLICATE',result['rows'][2]['reason'])
    def test_corrupt_contribution_ledger(self):
        p=self.contribution([fixture()]);(p/'samples.csv').write_bytes((p/'samples.csv').read_bytes()+b'bad,row\n')
        result=team.combine(self.root/'contributions',self.root/'combined',LABELS)
        self.assertEqual(result['accepted'],0);self.assertEqual(result['rejected'],2)
        self.assertTrue(all('CONTRIBUTION_INVALID' in r['reason'] for r in result['rows']))
    def test_merge_reproducible(self):
        self.contribution([fixture()]);team.combine(self.root/'contributions',self.root/'a',LABELS);team.combine(self.root/'contributions',self.root/'b',LABELS)
        for p in (self.root/'a').iterdir():self.assertEqual(p.read_bytes(),(self.root/'b'/p.name).read_bytes())
    def test_paths_and_session_selection(self):
        for value in ['../p','unknown','p/s','', 'p'*65]:
            with self.assertRaises(ValueError):team.code(value)
        s=CollectorSession(self.root/'sessions','p01',['hello'],'fixture',session_id='named-session')
        self.assertEqual(s.session_id,'named-session')
        with self.assertRaises(FileExistsError):CollectorSession(self.root/'sessions','p01',['hello'],'fixture',session_id='named-session')
    def test_insufficient_participants(self):
        records=[fixture(index=i) for i in range(10)];X,y=prepare_training_input(records)
        with self.assertRaisesRegex(ValueError,'five real participants'):team.team_split(records,np.asarray(X),np.asarray(y))
    def grouped_records(self):
        return [fixture(f'p{p:02}','s01',label,p*100+k) for p in range(10) for k,label in enumerate(LABELS['verified_labels'])]
    def test_participant_split_reproducible(self):
        records=self.grouped_records();X,y=prepare_training_input(records);X,y=np.asarray(X),np.asarray(y)
        a,ma=team.team_split(records,X,y);b,mb=team.team_split(records,X,y)
        self.assertEqual(ma,mb)
        identities={k:{records[i]['participant_id'] for i in indices} for k,indices in a.items()}
        self.assertFalse(identities['train']&identities['test']);self.assertFalse(identities['validation']&identities['test']);self.assertFalse(identities['train']&identities['validation'])
    def test_training_bundle_reproducibility_and_protection(self):
        records=self.grouped_records()
        for i in range(10):self.contribution(records[i*4:i*4+4],f'source{i}')
        dataset=self.root/'combined';team.combine(self.root/'contributions',dataset,LABELS)
        paths=[ROOT/'sign_model.pkl',ROOT/'label_encoder.pkl',ROOT/'sign_data.csv'];before=[sha256(p.read_bytes()) for p in paths]
        # Full Stage D candidate selection runs on synthetic SOFTWARE FIXTURES, in temporary storage only.
        first=team.train(dataset,self.root/'candidate-a',ROOT);second=team.train(dataset,self.root/'candidate-b',ROOT)
        self.assertEqual(first,second)
        self.assertEqual(team.reevaluate(dataset,self.root/'candidate-a'),first['candidate'])
        model,encoder,manifest=load_bundle(self.root/'candidate-a/models');self.assertEqual(model.n_features_in_,42)
        self.assertEqual(set(encoder.classes_),set(LABELS['verified_labels']));self.assertEqual(manifest['promotion_status'],'NOT_PROMOTED')
        with self.assertRaises(FileExistsError):team.train(dataset,ROOT,ROOT)
        self.assertEqual(before,[sha256(p.read_bytes()) for p in paths])
    def test_cli_collect_delegates_without_camera(self):
        import team_data
        with patch.object(team_data.subprocess,'call',return_value=0) as call:
            self.assertEqual(team_data.main(['collect','--participant','p01','--session','s01','--label','hello','--samples','10']),0)
            command=call.call_args.args[0];self.assertIn('--samples',command);self.assertIn('--session',command)
        self.assertEqual(team_data.main(['collect','--participant','p01','--session','s01','--label','thankyou','--samples','10']),2)
    def test_cli_workflow(self):
        import contextlib,io,shutil,team_data
        for n in ['sign_model.pkl','label_encoder.pkl']:shutil.copyfile(ROOT/n,self.root/n)
        records=self.grouped_records()
        with patch.object(team_data,'ROOT',self.root),contextlib.redirect_stdout(io.StringIO()):
            def command(args):return team_data.main(['--labels-config',str(ROOT/'config/team_labels.json')]+args)
            for i in range(10):
                source=self.source(records[i*4:i*4+4],f'cli-source{i}')
                self.assertEqual(command(['inspect',str(source/'samples.csv')]),0)
                self.assertEqual(command(['export',str(source)]),0)
                self.assertEqual(command(['validate',str(self.root/'data/contributions'/f'p{i:02}'/'s01')]),0)
            self.assertEqual(command(['combine','--version','test-only']),0)
            combined=self.root/'data/team-combined/test-only'
            self.assertEqual(command(['validate',str(combined)]),0)
            self.assertEqual(command(['train','--dataset',str(combined),'--version','fixture-only']),0)
            self.assertEqual(command(['evaluate','--dataset',str(combined),'--version','fixture-only']),0)
            self.assertEqual(command(['versions']),0)
    def test_package_identity_mismatch(self):
        source=self.source([fixture()]);meta=json.loads((source/'session.json').read_text());meta['participant_id']='p02'
        (source/'session.json').write_bytes(json_bytes(meta))
        with self.assertRaisesRegex(ValueError,'IDENTITY'):team.export_session(source,self.root/'contributions',LABELS)
    def test_label_registry_change_requires_review(self):
        config=copy.deepcopy(LABELS);config['verified_labels'].append('thankyou');config['excluded_labels'].remove('thankyou')
        p=self.root/'labels.json';p.write_bytes(json_bytes(config))
        with self.assertRaisesRegex(ValueError,'Excluded'):team.registry(p)
    def test_near_duplicates_across_people_block_split_leakage(self):
        records=self.grouped_records()
        # Same geometry from two different people joins their full identity groups.
        for column in team.COLUMNS[11:]:records[4][column]=records[0][column]
        X,y=prepare_training_input(records);split,_=team.team_split(records,np.asarray(X),np.asarray(y))
        part={records[i]['participant_id']:name for name,indices in split.items() for i in indices}
        self.assertEqual(part['p00'],part['p01'])
    def test_missing_manifest_accounted(self):
        p=self.contribution([fixture()]);(p/'manifest.json').unlink()
        result=team.combine(self.root/'contributions',self.root/'combined',LABELS)
        self.assertEqual(result['accepted'],0);self.assertEqual(result['rejected'],1)
        self.assertIsNone(result['sources'][0]['manifest_sha256'])
    def test_missing_enabled_class_prevents_training(self):
        records=[r for r in self.grouped_records() if r['label']!='hello']
        for i in range(10):self.contribution(records[i*3:i*3+3],f'source{i}')
        dataset=self.root/'combined';team.combine(self.root/'contributions',dataset,LABELS)
        with self.assertRaisesRegex(ValueError,'Missing enabled classes: hello'):team.train(dataset,self.root/'candidate',ROOT)
    def test_registries_cannot_silently_mix(self):
        self.contribution([fixture()]);changed=copy.deepcopy(LABELS);changed['additional_labels']=['future']
        result=team.combine(self.root/'contributions',self.root/'combined',changed)
        self.assertEqual(result['accepted'],0);self.assertIn('LABEL_REGISTRY_MISMATCH',result['rows'][0]['reason'])
