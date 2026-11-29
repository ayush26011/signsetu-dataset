"""Stage I commands; collection only opens a camera on explicit collect invocation."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from signsetu_ml import team

ROOT=Path(__file__).resolve().parent


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--labels-config',type=Path,default=ROOT/'config/team_labels.json')
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('collect');p.add_argument('--participant',required=True);p.add_argument('--session',required=True)
    p.add_argument('--label',required=True);p.add_argument('--samples',required=True,type=int);p.add_argument('--camera',type=int,default=0)
    p.add_argument('--conditions',default='unknown')
    p=sub.add_parser('export');p.add_argument('source',type=Path)
    p=sub.add_parser('combine');p.add_argument('--version',required=True)
    p=sub.add_parser('validate');p.add_argument('package',type=Path)
    p=sub.add_parser('inspect');p.add_argument('samples',type=Path)
    p=sub.add_parser('train');p.add_argument('--dataset',required=True,type=Path);p.add_argument('--version',required=True);p.add_argument('--seed',type=int,default=42)
    p=sub.add_parser('evaluate');p.add_argument('--dataset',required=True,type=Path);p.add_argument('--version',required=True)
    sub.add_parser('versions')
    args=parser.parse_args(argv)
    try:
        labels=team.registry(args.labels_config)
        if args.command=='collect':
            team.code(args.participant);team.code(args.session)
            if args.label not in labels['verified_labels']+labels['additional_labels']:raise ValueError('Label not enabled in registry')
            if args.samples <= 0:raise ValueError('samples must be positive')
            if (ROOT/'data/collected/team'/args.participant/('session-'+args.session)).exists():
                raise FileExistsError('Collection session exists; choose a new session ID')
            # Reuse Stage C UI, quality gates, fsync and event provenance.
            command=[sys.executable,str(ROOT/'collect_data.py'),'--participant',args.participant,'--session',args.session,
                '--labels',args.label,'--samples',str(args.samples),'--camera',str(args.camera),'--conditions',args.conditions,
                '--output-root',str(ROOT/'data/collected/team'/args.participant)]
            return subprocess.call(command)
        if args.command=='export':result={'exported':str(team.export_session(args.source,ROOT/'data/contributions',labels))}
        elif args.command=='combine':result=team.combine(ROOT/'data/contributions',ROOT/'data/team-combined'/team.code(args.version),labels)
        elif args.command=='validate':
            rows,_,manifest=team.verify_package(args.package);result={'valid':True,'samples':len(rows),'manifest':manifest}
        elif args.command=='inspect':
            rows,ledger=team.inspect_csv(args.samples,labels);result={'accepted':len(rows),'rows':ledger}
            print(json.dumps(result,indent=2));return int(any(x['status']=='rejected' for x in ledger))
        elif args.command=='train':result=team.train(args.dataset,ROOT/'experiments/team'/team.code(args.version),ROOT,args.seed)
        elif args.command=='evaluate':result=team.reevaluate(args.dataset,ROOT/'experiments/team'/team.code(args.version))
        elif args.command=='versions':
            result=[{'version':p.parent.parent.name,'manifest':json.loads(p.read_text())} for p in sorted((ROOT/'experiments/team').glob('*/models/manifest.json'))]
        print(json.dumps(result,indent=2));return 0
    except (ValueError,OSError,KeyError,TypeError) as exc:
        print('Stage I error: '+str(exc),file=sys.stderr);return 2


if __name__=='__main__':
    raise SystemExit(main())
