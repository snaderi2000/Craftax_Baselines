"""Run the waypoint-selector pilot on GPU 1 after the local trail checkpoint is saved."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT/'concept_mapping/runs/wide_sru_20p2b_fading_trail'
sys.path.insert(0, str(STUDY/'trainer'))
from cap_reward_shaped_runs import try_evaluation_lock
from run_reward_shaped_architectures import checkpoint_ready, environment, write_json

OUT = STUDY/'waypoint_selector'
GPU = 1


def status(stage, **details):
    write_json(OUT/'queue.json', dict(stage=stage, time=time.time(), gpu=GPU, pid=os.getpid(), **details))


def run():
    source = STUDY/'trail/gru/progress.json'
    status('waiting_for_trail_checkpoint', source=str(source))
    while True:
        progress = json.loads(source.read_text())
        path = progress.get('final_checkpoint')
        if progress.get('training_exit_code',0) != 0 or progress.get('state') == 'failed':
            raise RuntimeError('Trail trainer failed. See '+str(source))
        if path and checkpoint_ready(Path(path)):
            break
        if progress.get('state') in ('wall_clock_complete','complete','complete_with_failures'):
            raise RuntimeError('Trail study finished without a readable final checkpoint.')
        time.sleep(30)
    status('waiting_for_gpu', checkpoint=path)
    while True:
        lock = try_evaluation_lock(GPU)
        if lock is not None:
            free = int(subprocess.check_output(['nvidia-smi','--id',str(GPU),'--query-gpu=memory.free',
                                                '--format=csv,noheader,nounits'],text=True).strip())
            if free >= 14000:
                break
            lock.close()
        time.sleep(30)
    with lock:
        command = [sys.executable,'-u',str(ROOT/'experiments/trail_waypoint_selector.py'),
                   '--checkpoint',path,'--out',str(OUT/'pilot')]
        status('running', checkpoint=path, command=command)
        with (OUT/'pilot.log').open('w') as log:
            subprocess.run(command,env=environment(GPU),cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    status('complete', checkpoint=path, results=str(OUT/'pilot/results.json'))


if __name__ == '__main__':
    if sys.argv[1:] == ['--worker']:
        try:
            run()
        except Exception as error:
            status('failed', error=str(error))
            raise
    elif not sys.argv[1:]:
        OUT.mkdir(parents=True, exist_ok=False)
        with (OUT/'queue.log').open('w') as log:
            p = subprocess.Popen([sys.executable,'-u',__file__,'--worker'],cwd=ROOT,
                                 stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        print('Waypoint pilot worker',p.pid,OUT,flush=True)
    else:
        raise SystemExit('Usage: python experiments/queue_trail_waypoint_selector.py')
