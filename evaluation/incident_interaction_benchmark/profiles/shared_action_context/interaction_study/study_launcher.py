"""Read a registered comparison plan; three case groups share one budget. Network is opt-in."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import threading
import time
from datetime import datetime, timezone

from .contracts import Arm, CALL_RESERVE, PICO_USD, write_json
from .expanded_environment import ExpandedEnvironment
from .expanded_evaluation import evaluate
from .runner import run_episode
from .shared_ledger import SharedLedger
from .transport import API_BASE_URL, BudgetedClient, NetworkAuthorization, open_network_gateway

WORKER_LIMIT = 3
PROGRESS_NAME = 'progress.json'
WRITE_LOCK = threading.Lock()


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path, value):
    with WRITE_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + '.pending')
        with temporary.open('wb') as stream:
            stream.write(write_json(value)); stream.flush(); os.fsync(stream.fileno())
        temporary.replace(path)


def verify_plan(root):
    path = root / 'manifest.json'
    plan = json.loads(path.read_text())
    for name, expected in plan['files'].items():
        if checksum(root / name) != expected: raise ValueError('Frozen source or case hash differs: ' + name)
    episodes = plan['episodes']
    if len(episodes) != plan['episode_count'] or len({row['episode_id'] for row in episodes}) != plan['episode_count']:
        raise ValueError('Episode coverage differs')
    if set(row['worker'] for row in episodes) != {1,2,3}:
        raise ValueError('Exactly three family blocks are required')
    by_case = {}
    for row in episodes: by_case.setdefault(row['case_key'],[]).append(row)
    if len(by_case) != plan['case_count'] or any({r['arm'] for r in rows} != set(Arm) or len({r['worker'] for r in rows}) != 1 for rows in by_case.values()):
        raise ValueError('Matched triplet or worker ownership differs')
    if plan['prior_pico_usd'] + len(episodes) * plan['model_turn_limit'] * CALL_RESERVE > plan['aggregate_cap_pico_usd']:
        raise ValueError('Whole plan cannot fit conservative aggregate bound')
    return plan, checksum(path)


def export_saved(root, ledger):
    with ledger.mutex:
        rows = list(ledger.db.execute("SELECT id,trace,evaluation FROM episodes WHERE status='done'"))
    for episode, trace, evaluation in rows:
        for suffix, value in [('trace',trace),('evaluation',evaluation)]:
            path = root / 'records' / (episode + '.' + suffix + '.json')
            if path.exists() and path.read_bytes() != value: raise ValueError('Existing result differs from ledger')
            if not path.exists(): atomic_json(path,json.loads(value))


def launch(root, plan, manifest_hash, credential_file, phase):
    ledger = SharedLedger(root/'records/ledger.sqlite3',manifest_hash,plan['aggregate_cap_pico_usd'],plan['prior_pico_usd'])
    export_saved(root,ledger)
    rows = [r for r in plan['episodes'] if phase == 'all' or r['phase'] == phase]
    def progress():
        atomic_json(root/'records'/PROGRESS_NAME, {'updated_utc':datetime.now(timezone.utc).isoformat(),
                    'pid':os.getpid(),'manifest_sha256':manifest_hash,'phase':phase,**ledger.snapshot()})
    progress()
    def work(worker):
        authorization = NetworkAuthorization(manifest_hash,plan['aggregate_cap_pico_usd'],API_BASE_URL,True)
        gateway = open_network_gateway(manifest_hash,plan['aggregate_cap_pico_usd'],credential_file,authorization)
        try:
            for row in rows:
                if row['worker'] != worker: continue
                episode = row['episode_id']
                if not ledger.begin_episode(episode): continue
                progress()
                world = json.loads((root/row['world_file']).read_text())
                expected = json.loads((root/row['expected_file']).read_text())
                trace = run_episode(ExpandedEnvironment(world),BudgetedClient(gateway,ledger,episode),Arm(row['arm']),execution_mode='provider')
                trace['episode_id'] = episode
                trace['manifest_sha256'] = manifest_hash
                metric = evaluate(trace,expected)
                ledger.finish_episode(episode,trace,metric)
                atomic_json(root/'records'/(episode+'.trace.json'),trace)
                atomic_json(root/'records'/(episode+'.evaluation.json'),metric)
                progress()
                if trace['status'] == 'infrastructure_failure':
                    ledger.halt('Infrastructure failure; preserve all in-flight reservations')
                    break
        except BaseException as error:
            ledger.halt('Worker halted: '+type(error).__name__)
            atomic_json(root/'records'/('worker-'+str(worker)+'.error.json'),{'type':type(error).__name__,'at_utc':datetime.now(timezone.utc).isoformat()})
        finally:
            gateway.client.close()
            progress()
    try:
        with ThreadPoolExecutor(max_workers=WORKER_LIMIT) as pool:
            list(pool.map(work,range(1,WORKER_LIMIT+1)))
        export_saved(root,ledger); progress()
        return ledger.snapshot()
    finally:
        ledger.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--phase',choices=['regression','confirmation','all'],default='regression')
    parser.add_argument('--live',action='store_true')
    parser.add_argument('--confirmed-manifest')
    parser.add_argument('--credential-file',type=Path)
    args=parser.parse_args()
    plan,digest=verify_plan(args.root)
    result={'mode':'offline_preflight','manifest_sha256':digest,'episodes':len(plan['episodes']),
            'regression_episodes':sum(row['phase']=='regression' for row in plan['episodes']),
            'confirmation_episodes':sum(row['phase']=='confirmation' for row in plan['episodes']),
            'workers':WORKER_LIMIT,'maximum_generation_calls':len(plan['episodes'])*plan['model_turn_limit'],
            'maximum_token_counts':len(plan['episodes'])*plan['model_turn_limit'],
            'new_upper_usd':len(plan['episodes'])*plan['model_turn_limit']*CALL_RESERVE/PICO_USD,
            'prior_upper_usd':plan['prior_pico_usd']/PICO_USD,
            'aggregate_cap_usd':plan['aggregate_cap_pico_usd']/PICO_USD}
    if args.live:
        if args.confirmed_manifest != digest or args.credential_file is None:
            parser.error('New explicit payload/destination/cap approval and exact confirmed manifest required')
        result=launch(args.root,plan,digest,args.credential_file,args.phase)
    print(json.dumps(result,sort_keys=True))

if __name__ == '__main__': main()
