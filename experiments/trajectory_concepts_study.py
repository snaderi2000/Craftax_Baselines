"""Run offline trajectory discovery, closed-loop tests, and paired PPO learning curves."""
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import traceback

import numpy as np

from cap_reward_shaped_runs import try_evaluation_lock
from run_reward_shaped_architectures import ROOT, PYTHON, checkpoint_ready, environment
from experiments.trajectory_concepts_report import ARMS, atomic, report


MODULE = 'experiments.trajectory_concepts_'
SOURCES = ['run_ppo_study.py', *[f'experiments/trajectory_concepts_{k}.py'
           for k in ('offline', 'ppo', 'commands', 'study', 'report')]]


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    atomic(path, json.dumps(value, indent=2, allow_nan=False)+'\n')


def utc(timestamp):
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat(timespec='seconds')


def resolve(config, out):
    if config['study_type'] != 'trajectory_concepts' or (config['online']['segment_length'] != 20):
        raise ValueError('This experiment requires the trajectory20 model')
    if not checkpoint_ready((ROOT/config['parent_checkpoint']).resolve()):
        raise FileNotFoundError(config['parent_checkpoint'])
    if read(ROOT/config['parent_config']).get('SRU_FADING_TRAIL') != 'trail':
        raise ValueError('The parent needs an active fading trail')
    steps = config['online']['max_steps']
    if len(set(config['seeds'])) != 2 or not all(0 < x <= steps for x in config['online']['checkpoints']):
        raise ValueError('Expected two paired seeds and positive training milestones')
    out.mkdir(parents=True, exist_ok=True)
    panel = out/'worlds.json'
    rng = np.random.default_rng(int(config['online']['eval_seed']))
    ids = []
    while len(ids) < config['online']['eval_worlds']:
        seed = int(rng.integers(0,2**32,dtype=np.uint32))
        if seed not in ids:
            ids.append(seed)
    expected = {'world_seeds': ids}
    if panel.exists() and read(panel) != expected:
        raise ValueError('Another panel already exists in the output directory')
    save(panel, expected)
    resolved = {**config, 'online':{**config['online'], 'world_seeds_file':str(panel.resolve())}}
    if (out/'preset.json').exists() and read(out/'preset.json') != resolved:
        raise ValueError('The output directory already has different settings')
    save(out/'preset.json',resolved)
    return resolved


def cpu_env():
    return {**os.environ, 'CUDA_VISIBLE_DEVICES':'', 'JAX_PLATFORMS':'cpu',
            'OPENBLAS_NUM_THREADS':'4', 'OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4'}


def affinity(gpu, smoke=False):
    cpus = sorted(os.sched_getaffinity(0))
    if gpu is None:
        result = cpus[12:20] if smoke and len(cpus) >= 20 else cpus[:min(10,len(cpus))]
    else:
        # Bound JAX's per-process compilation and device thread pools on this shared server.
        result = cpus[gpu*len(cpus)//8:(gpu+1)*len(cpus)//8] or cpus[:1]
    return ','.join(map(str,result))


def command(module, *args):
    return [PYTHON,'-u','-m', MODULE+module,*map(str,args)]


def run_child(args, log, deadline, gpu=None, smoke=False, lock=None):
    if time.time() >= deadline:
        raise TimeoutError('Study deadline reached before starting subprocess')
    log.parent.mkdir(parents=True, exist_ok=True)
    env = (cpu_env() if gpu is None else {**environment(gpu), 'JAX_PLATFORMS':'cuda', 'TRAJECTORY_REQUIRE_GPU':'1'})
    env['PYTHONUNBUFFERED'] = '1'
    args = ['taskset','--cpu-list',affinity(gpu,smoke),*args]
    with log.open('a') as stream:
        stream.write(f'\n{utc(time.time())} {args!r}\n')
        stream.flush()
        proc = subprocess.Popen(args,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,
                                stdout=stream,stderr=subprocess.STDOUT,
                                pass_fds=(() if lock is None else (lock.fileno(),)))
        try:
            result = proc.wait(timeout=max(1,deadline-time.time()))
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            raise TimeoutError(f'Time limit, see {log}')
    if result:
        raise RuntimeError(f'Exit {result}, see {log}')


def offline_args(config, out, smoke):
    params = config['offline']
    args = command('offline','--out',out,'--seed',params['seed'],'--epochs',1 if smoke else params['epochs'],
                   '--batch-size',8 if smoke else params['batch_size'],
                   '--frames-per-clip',2 if smoke else params.get('frames_per_clip',8))
    if smoke:
        args += ['--max-worlds','12']
    return args


def online_args(out, job, worker, seed, mode, flat=False):
    args = command('ppo','--config',out/'preset.json','--out',job,'--seed',seed,'--mode',mode)
    if worker:
        args += ['--worker',str(worker)]
    if flat:
        args.append('--flat')
    return args


def commands_args(config, out, worker, destination, smoke):
    st = config['commands']
    return command('commands','--out',destination,'--worker',worker,
                   '--worlds',4 if smoke else st['worlds'],'--batch',2 if smoke else st['batch'],
                   '--seed',st['seed'],'--horizon',20,'--anchor-times',
                   '0,20' if smoke else ','.join(map(str,st['anchor_times'])))


def valid_workers(path):
    with np.load(path/'worker.npz') as a, np.load(path/'control_worker.npz') as b:
        if set(a.files) != set(b.files) or not all(np.isfinite(a[k]).all() and np.isfinite(b[k]).all() for k in a.files):
            raise ValueError('Invalid or nonfinite worker checkpoint')
        if all(np.array_equal(a[k], b[k]) for k in a.files):
            raise ValueError('Shuffled/factual checkpoints are unexpectedly identical')
    if not (path/'encoder.npz').is_file():
        raise FileNotFoundError(path/'encoder.npz')


def source_hashes():
    return {k:hashlib.sha256((ROOT/k).read_bytes()).hexdigest() for k in SOURCES}


def smoke_test(config, out, deadline):
    sources = source_hashes()
    key = hashlib.sha256(json.dumps([sources,config],sort_keys=True).encode()).hexdigest()
    cache = out/'smoke'/key
    cache.mkdir(parents=True,exist_ok=True)
    if (cache/'passed.json').is_file():
        return
    attempt = cache/f'attempt-{time.time_ns()}'
    off = attempt/'offline'
    run_child(offline_args(config,off,True), attempt/'offline.log',deadline,smoke=True)
    valid_workers(off)
    jobs = {
        'manager':online_args(out,attempt/'manager',off/'worker.npz',31,'smoke'),
        'flat':online_args(out,attempt/'flat',None,31,'smoke',True),
        'commands':commands_args(config,out,off/'worker.npz',attempt/'commands',True)}
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {name:pool.submit(run_child,args,attempt/(name+'.log'),deadline,None,True)
                   for name,args in jobs.items()}
        for f in futures.values():
            f.result()
    for name in ('flat','manager'):
        if read(attempt/name/'progress.json')['stage'] != 'complete' or not (attempt/name/'latest.json').exists():
            raise ValueError(f'{name} did not finish the PPO smoke')
    if not (attempt/'commands/goal_cards.md').is_file():
        raise ValueError('Missing command smoke output')
    if source_hashes()!=sources:
        raise RuntimeError('Implementation changed during validation')
    save(cache/'passed.json',{'sources':sources, 'attempt':str(attempt),'passed':True,'time':utc(time.time())})
    save(out/'validation.json',{'key':key,'passed':True,'details':str(cache/'passed.json')})


def prior_active(path):
    if not path.is_file():
        return False
    status = read(path)
    if status.get('stage') in {'complete','failed'}:
        return False
    pid = status.get('pid')
    if pid:
        try:
            stat = Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]
            return stat not in ('Z','X')
        except FileNotFoundError:
            return False
    return True


def gpu_is_idle(gpu):
    result = subprocess.run(['nvidia-smi','--query-gpu=index,name,memory.free,utilization.gpu',
                             '--format=csv,noheader'],capture_output=True,text=True,timeout=20,check=True)
    for row in result.stdout.splitlines():
        key,_,memory,utilization = row.split(',')
        if int(key)==gpu:
            return int(memory.strip().split()[0])>=14500 and int(utilization.strip().split()[0])<=10
    raise ValueError(f'GPU {gpu} is unavailable')


def acquire(gpu, deadline):
    while time.time() < deadline:
        lock = try_evaluation_lock(gpu)
        if lock:
            try:
                if gpu_is_idle(gpu):
                    return lock
            except Exception:
                lock.close()
                raise
            lock.close()
        time.sleep(15)
    raise TimeoutError(f'GPU {gpu} remained busy until deadline')


def supervise(out):
    config = read(out/'preset.json')
    launch = read(out/'launch.json')
    deadline = launch['deadline']
    state = {'stage':'starting','pid':os.getpid(),'deadline':utc(deadline),'jobs':{}}
    mutex = threading.Lock()
    def stage(name):
        with mutex:
            state['stage'] = name
            save(out/'status.json',state)
    def update(job, **fields):
        with mutex:
            state['jobs'].setdefault(job,{}).update(**fields,updated=utc(time.time()))
            save(out/'status.json',state)
    def offline():
        update('discovery',state='running',device='cpu')
        if not (out/'offline_done.json').exists():
            run_child(offline_args(config,out/'offline',False),out/'offline.log',deadline)
            valid_workers(out/'offline')
            save(out/'offline_done.json',{'finished':utc(time.time())})
        update('discovery',state='complete')
    def validate():
        update('validation',state='running',device='cpu')
        smoke_test(config,out,deadline)
        update('validation',state='complete')
    def gpu_job(name, gpu, args):
        update(name,state='waiting_for_device',gpu=gpu)
        lock = acquire(gpu, deadline)
        with lock:
            for n in range(2):
                update(name,state='running',attempt=n+1)
                try:
                    run_child(args,out/f'{name}.log',deadline,gpu,lock=lock)
                    if name=='commands':
                        if not (out/'commands/goal_cards.md').is_file():
                            raise RuntimeError('Missing goal cards')
                    else:
                        end = 0 if name=='parent' else config['online']['max_steps']
                        path = out/name/'evaluation'/str(end)/'summary.json'
                        if not path.is_file() or read(path)['worlds']!=config['online']['eval_worlds']:
                            raise RuntimeError('Full evaluation has not reached the planned world count')
                    update(name,state='complete')
                    return
                except (OSError,RuntimeError,TimeoutError) as exc:
                    if n or time.time()>deadline-300:
                        update(name,state='incomplete',error=str(exc))
                        return
                    update(name,state='retrying',last_error=str(exc))
                    time.sleep(10)
    def safe_report():
        try:
            report(out,config)
        except Exception as e:
            update('report',state='incomplete',error=repr(e))
            with (out/'report_errors.log').open('a') as f:
                traceback.print_exc(file=f)
        else:
            if 'report' in state['jobs']:
                with mutex:
                    state['jobs'].pop('report',None)
                    save(out/'status.json',state)
    with (out/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            stage('trajectory_discovery_and_validation')
            safe_report()
            with ThreadPoolExecutor(max_workers=2) as pool:
                work = {'discovery':pool.submit(offline),'validation':pool.submit(validate)}
                for name, task in work.items():
                    try:
                        task.result()
                    except Exception as exc:
                        update(name,state='failed',error=repr(exc))
                        raise
            off = out/'offline'
            causal_args = commands_args(config,out,off/'worker.npz',out/'commands',False)
            prior = ROOT/config['prior_study']
            if prior_active(prior):
                stage('command_tests_on_cpu_and_gpu_queue')
                update('commands',state='running',device='cpu')
                try:
                    run_child(causal_args,out/'commands.log',min(deadline,time.time()+3600))
                    if not (out/'commands/command_effects.json').is_file():
                        raise RuntimeError('CPU command evaluation did not finish')
                    update('commands',state='complete')
                except (RuntimeError,TimeoutError,OSError) as e:
                    update('commands',state='queued_for_gpu',last_error=str(e))
                safe_report()
            stage('waiting_for_existing_gpu_study')
            while prior_active(prior) and time.time()<deadline:
                time.sleep(20)
            if time.time() >= deadline:
                raise TimeoutError('Prior study was still using the GPUs at the deadline')
            stage('command_tests_and_online_ppo')
            tasks = [('parent',7,online_args(out,out/'parent',None,config['seeds'][0],'parent'))]
            if not (out/'commands/command_effects.json').is_file():
                tasks.append(('commands',6,causal_args))
            for i, seed in enumerate(config['seeds']):
                for j,arm in enumerate(ARMS):
                    job = f'{arm}_{seed}'
                    worker = {'concept':off/'worker.npz','shuffled':off/'control_worker.npz','flat':None}[arm]
                    tasks.append((job,i*3+j,online_args(out,out/job,worker,seed,'train',arm=='flat')))
            with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
                futures = {name:pool.submit(gpu_job,name,gpu,args) for name,gpu,args in tasks}
                while any(not f.done() for f in futures.values()):
                    safe_report()
                    time.sleep(45)
                for name,f in futures.items():
                    try:
                        f.result()
                    except Exception as e:
                        update(name,state='incomplete',error=repr(e))
            stage('complete' if all(v['state']=='complete' for v in state['jobs'].values()) else 'partial')
        except BaseException as e:
            update('supervisor',state='failed',error=repr(e))
            stage('failed')
            raise
        finally:
            safe_report()


def entry(args, config):
    out = (args.out or ROOT/'concept_mapping/runs'/config['name']).resolve()
    if args.queue_worker:
        supervise(out)
        return
    with _prepare_lock(out):
        resolved = resolve(config,out)
        if args.smoke:
            smoke_test(resolved,out,time.time()+1800)
        elif args.queue or args.launch:
            if (out/'launch.json').exists():
                raise FileExistsError(f'Study already registered: {out}')
            started = time.time()
            source_dir = out/'source'
            source_dir.mkdir(exist_ok=True)
            for name in SOURCES:
                shutil.copy2(ROOT/name,source_dir/Path(name).name)
            manifest = {'started':utc(started),'deadline':started+3600*config['hours'],
                        'source_sha256':source_hashes(),'config':str(out/'preset.json')}
            save(out/'launch.json',manifest)
            with (out/'supervisor.log').open('a') as log:
                proc = subprocess.Popen([PYTHON,'-u',str(ROOT/'run_ppo_study.py'),
                        '--config',str(out/'preset.json'),'--out',str(out),'--queue-worker'],
                        cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
            save(out/'supervisor.json',{'pid':proc.pid,'deadline':utc(manifest['deadline'])})
            print(f'Detached trajectory study supervisor {proc.pid}, deadline {utc(manifest["deadline"])}',flush=True)
        else:
            report(out,resolved)
            print(f'Prepared study {out}',flush=True)


@contextmanager
def _prepare_lock(out):
    out.mkdir(parents=True,exist_ok=True)
    with (out/'launch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        yield
