"""Run short matched recurrent PPO pilots with two-step counterfactual inputs."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import sys
from types import SimpleNamespace

import distrax
import jax
import jax.numpy as jnp
import numpy as np
import optax
from craftax.craftax_env import make_craftax_env_from_name
from flax.training.train_state import TrainState
from flax import serialization

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from advantage_experiments.advantage import compute_gae
from models.craftax_transition_program import ClassicTransitionProgram
from models.two_step_judge import forecast_size, TwoStepJudge, make_two_step_forecast
from ppo_rnn_og import ActorCriticRNN, Transition, initialize_recurrent_carry, recurrent_ppo_loss
from symbolic_motion_inputs import with_motion_inputs
from wrappers import LogWrapper, OptimisticResetVecEnvWrapper

BASE_CONFIG = ROOT / "concept_mapping/runs/mechanics_oracle_100m/seed50/control/gru/inference_config.json"


class ReplayPolicy:
    """Rebuild the behavior distribution using the cached inputs and current weights."""
    def __init__(self, base, judge, mode):
        self.base, self.judge, self.mode = base, judge, mode

    def apply(self, params, hidden, inputs):
        (obs, candidate_ids, features), done = inputs
        hidden, base_pi, value, memory = self.base.apply(
            params["base"], hidden, (obs, done), return_memory=True)
        if self.mode == "plain":
            return hidden, base_pi, value
        logits = self.judge.apply(params["judge"], base_pi.logits, memory, candidate_ids, features)
        return hidden, distrax.Categorical(logits=logits), value


def make_pilot(cfg, mode):
    n_envs, length = cfg["NUM_ENVS"], cfg["NUM_STEPS"]
    epochs, minibatches = cfg["UPDATE_EPOCHS"], cfg["NUM_MINIBATCHES"]
    raw = with_motion_inputs(make_craftax_env_from_name(cfg["ENV_NAME"], False), cfg)
    env = OptimisticResetVecEnvWrapper(LogWrapper(raw), n_envs, cfg["OPTIMISTIC_RESET_RATIO"])
    base = ActorCriticRNN(17, cfg)
    judge = TwoStepJudge(forecast_size(mode))
    policy = ReplayPolicy(base, judge, mode)
    rng = jax.random.split(jax.random.PRNGKey(cfg["SEED"]), 1)[0]
    rng, actor_key = jax.random.split(rng)
    rng, reset_key = jax.random.split(rng)
    done = jnp.zeros(n_envs, bool)
    hidden = initialize_recurrent_carry(n_envs, cfg)
    obs, state = jax.jit(env.reset, static_argnums=(1,))(reset_key, env.default_params)
    params = {"base": base.init(actor_key, hidden, (jnp.zeros_like(obs)[None], done[None]))}
    if mode != "plain":
        params["judge"] = judge.init(jax.random.fold_in(actor_key, 9083),
                                     jnp.zeros((1,17)), hidden[:1], jnp.arange(3)[None],
                                     jnp.zeros((1,3,forecast_size(mode)), jnp.float16))
        example = jax.tree.map(lambda a: a[0], state.env_state)
        program = ClassicTransitionProgram.from_function(
            lambda key, s, a: raw.step(key, s, a, raw.default_params),
            actor_key, example, jnp.int32(0))
        symbolic_env = SimpleNamespace(default_params=raw.default_params,
                                       step=lambda k,s,a,_p: program.run(k,s,a))
        forecast = make_two_step_forecast(symbolic_env, base, mode)

    horizon_updates = cfg["LR_HORIZON_TIMESTEPS"] // (n_envs * length)
    def rate(count):
        return cfg["LR"] * (1 - (count // (epochs * minibatches)) / horizon_updates)
    optimizer = optax.chain(optax.clip_by_global_norm(cfg["MAX_GRAD_NORM"]),
                            optax.adam(rate, eps=1e-5))
    train_state = TrainState.create(params=params, tx=optimizer, apply_fn=policy.apply)

    def update(runner):
        train, state, obs, done, hidden, rng = runner
        init_hidden = hidden
        def collect(carry, _):
            state, obs, done, hidden, rng = carry
            rng, action_key = jax.random.split(rng)
            rng, env_key = jax.random.split(rng)
            hidden, base_pi, value = base.apply(train.params["base"], hidden, (obs[None],done[None]))
            base_logits = base_pi.logits[0]
            if mode == "plain":
                candidate_ids = jnp.zeros((n_envs,0), jnp.int8)
                features = jnp.zeros((n_envs,0,0), jnp.float16)
                logits = base_logits
            else:
                plan_keys = jax.random.split(jax.random.fold_in(action_key, 3319), n_envs)
                ids, features = forecast(train.params["base"], state.env_state, obs, hidden,
                                         base_logits, plan_keys)
                candidate_ids, features = ids.astype(jnp.int8), features.astype(jnp.float16)
                if mode == "shuffled":
                    shift = jax.random.randint(jax.random.fold_in(action_key, 9471), (n_envs,1), 1, 3)
                    order = (jnp.arange(3)[None,:] + shift) % 3
                    features = jnp.take_along_axis(features, order[...,None], axis=1)
                logits = judge.apply(train.params["judge"], base_logits, hidden, candidate_ids, features)
            pi = distrax.Categorical(logits=logits)
            action = pi.sample(seed=action_key)
            next_obs, next_state, reward, next_done, info = env.step(
                env_key, state, action, env.default_params)
            transition = Transition(done, action, value[0], reward, pi.log_prob(action),
                                    (obs, candidate_ids, features),
                                    {"old_logits": pi.logits, "next_done": next_done,
                                     "finished_return": jnp.where(next_done, info["returned_episode_returns"], 0.),
                                     "base_judge_tv": .5*jnp.abs(base_pi.probs[0]-pi.probs).sum(-1)})
            return (next_state, next_obs, next_done, hidden, rng), transition
        (state, obs, done, hidden, rng), trajectory = jax.lax.scan(
            collect, (state, obs, done, hidden, rng), None, length=length)
        _, _, last_value = base.apply(train.params["base"], hidden, (obs[None],done[None]))
        advantages, targets, _ = compute_gae(
            SimpleNamespace(rewards=trajectory.reward, values=trajectory.value, dones=trajectory.info["next_done"]),
            last_value[0], gamma=cfg["GAMMA"], gae_lambda=cfg["GAE_LAMBDA"])

        def replay(params):
            return policy.apply(params, init_hidden, (trajectory.obs,trajectory.done))[1]
        before = replay(train.params)
        parity = jnp.abs(jnp.expm1(before.log_prob(trajectory.action) - trajectory.log_prob)).max()

        def epoch(carry, _):
            tr, key = carry
            key, perm_key = jax.random.split(key)
            groups = jax.random.permutation(perm_key, n_envs).reshape(minibatches,-1)
            def learn(state, indices):
                batch, gae, y = jax.tree.map(lambda arr: jnp.take(arr, indices, axis=1),
                                             (trajectory, advantages, targets))
                h0 = init_hidden[indices]
                def loss(params):
                    return recurrent_ppo_loss(params, policy, h0, batch, gae, y, cfg)
                (total, (vl, pl, ent)), grad = jax.value_and_grad(loss,has_aux=True)(state.params)
                grad_norm = optax.global_norm(grad)
                return state.apply_gradients(grads=grad), jnp.stack((total,vl,pl,ent,grad_norm))
            tr, logging = jax.lax.scan(learn, tr, groups)
            return (tr,key), logging
        (new_train,rng), logging = jax.lax.scan(epoch, (train,rng), None, length=epochs)
        after = replay(new_train.params)
        old_pi = distrax.Categorical(logits=trajectory.info["old_logits"])
        ratio = jnp.exp(after.log_prob(trajectory.action)-trajectory.log_prob)
        metrics = {
            "preupdate_max_ratio_error": parity, "query_kl": old_pi.kl_divergence(after).mean(),
            "postupdate_clip_fraction": (jnp.abs(ratio-1)>cfg["CLIP_EPS"]).mean(),
            "postupdate_entropy": after.entropy().mean(),
            "base_vs_judged_tv": trajectory.info["base_judge_tv"].mean(),
            "max_grad_norm_before_clip": logging[...,4].max(), "mean_total_loss": logging[...,0].mean(),
            "mean_value_loss": logging[...,1].mean(), "mean_actor_loss": logging[...,2].mean(),
            "total_reward": trajectory.reward.sum(), "episodes_completed": trajectory.info["next_done"].sum(),
            "sum_episode_return": trajectory.info["finished_return"].sum(),
            "finite": jnp.isfinite(logging).all(),
        }
        if mode != "plain":
            delta = jax.tree.map(lambda x,y: x-y,new_train.params["judge"],train.params["judge"])
            metrics["judge_update_l2"] = optax.global_norm(delta)
        return (new_train,state,obs,done,hidden,rng), metrics

    return (train_state,state,obs,done,hidden,rng), jax.jit(update)


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def main(args):
    cfg = json.loads(BASE_CONFIG.read_text())
    cfg.update(NUM_ENVS=args.envs, NUM_STEPS=args.steps, SEED=args.seed)
    if args.envs % cfg["NUM_MINIBATCHES"] or args.envs % cfg["OPTIMISTIC_RESET_RATIO"]:
        raise ValueError("envs must be divisible by both 8 minibatches and reset ratio 16")
    if min(args.updates,args.steps,args.envs) <= 0:
        raise ValueError("Pilot dimensions must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out/"metadata.json").exists():
        raise FileExistsError(args.out)
    sources = [Path(__file__).resolve(),ROOT/"models/two_step_judge.py",ROOT/"ppo_rnn_og.py",
               ROOT/"models/craftax_transition_program.py",ROOT/"advantage_experiments/advantage.py",BASE_CONFIG]
    metadata = {"mode":args.mode,"seed":args.seed,"updates":args.updates,"config":cfg,
                "real_steps_per_update":args.envs*args.steps,"imagined_steps_per_decision":0 if args.mode in ("plain","spatial_zero") else 6,
                "device":str(jax.devices()[0].device_kind), "jax_version":jax.__version__,
                "precision":jax.config.jax_default_matmul_precision, "resume":str(args.resume) if args.resume else None,
                "source_sha256":{str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in sources}}
    atomic_json(args.out/"metadata.json", metadata)
    runner, update = make_pilot(cfg,args.mode)
    start_update = 0
    if args.resume:
        prior = json.loads((args.resume.parents[1] / "metadata.json").read_text())
        if (prior["mode"], prior["config"]) != (args.mode, cfg):
            raise ValueError("Incompatible checkpoint configuration")
        runner = jax.device_put(serialization.from_bytes(runner, (args.resume / "runner.msgpack").read_bytes()))
        start_update = int(runner[0].step) // (cfg["UPDATE_EPOCHS"] * cfg["NUM_MINIBATCHES"])
        if int(args.resume.name) != start_update * args.envs * args.steps or start_update >= args.updates:
            raise ValueError("Unexpected resume step")
    print("Compiling pilot",flush=True)
    start = time.perf_counter()
    compiled = update.lower(runner).compile()
    compile_sec = time.perf_counter()-start
    print(f"Compile seconds {compile_sec:.2f}",flush=True)
    completed = []
    for i in range(start_update,args.updates):
        start = time.perf_counter()
        runner, stats = compiled(runner)
        jax.block_until_ready((runner,stats))
        sec = time.perf_counter()-start
        row = {k:float(v) for k,v in jax.device_get(stats).items()}
        if not row["finite"] or not all(np.isfinite(list(row.values()))):
            raise FloatingPointError(f"Nonfinite optimizer metrics at update {i+1}: {row}")
        row.update(update=i+1,wall_seconds=sec,real_steps=(i+1)*args.envs*args.steps)
        if i+1 in args.checkpoint_updates:
            dest = args.out / "checkpoints" / str(row["real_steps"])
            tmp = dest.with_suffix(".partial")
            tmp.mkdir(parents=True, exist_ok=False)
            (tmp / "runner.msgpack").write_bytes(serialization.to_bytes(jax.device_get(runner)))
            (tmp / "policy.msgpack").write_bytes(serialization.to_bytes(jax.device_get(runner[0].params)))
            tmp.rename(dest)
        completed.append(row)
        with (args.out/"updates.jsonl").open("a") as f:
            print(json.dumps(row),file=f)
        print(f"Update {i+1}/{args.updates}  KL {row['query_kl']:.6f}  ratio error {row['preupdate_max_ratio_error']:.2e}  {sec:.3f}s",flush=True)
    steady = completed[1:] or completed
    median_time = float(np.median([r["wall_seconds"] for r in steady]))
    steps = args.envs*args.steps*args.updates
    summary = dict(mode=args.mode,training_steps=steps,
                   imagined_steps=steps*metadata["imagined_steps_per_decision"],
                   updates=args.updates,compile_seconds=compile_sec,median_warm_update_seconds=median_time,
                   median_warm_real_sps=args.envs*args.steps/median_time,
                   max_preupdate_ratio_error=max(r["preupdate_max_ratio_error"] for r in completed),
                   mean_postupdate_kl=float(np.mean([r["query_kl"] for r in completed])),
                   max_postupdate_kl=max(r["query_kl"] for r in completed),
                   mean_postupdate_clip_fraction=float(np.mean([r["postupdate_clip_fraction"] for r in completed])),
                   max_postupdate_clip_fraction=max(r["postupdate_clip_fraction"] for r in completed),
                   final_update=completed[-1])
    atomic_json(args.out/"summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=("plain","paired","shuffled","spatial","spatial_zero"),required=True)
    parser.add_argument("--envs",type=int,default=256)
    parser.add_argument("--steps",type=int,default=64)
    parser.add_argument("--updates",type=int,default=32)
    parser.add_argument("--seed",type=int,default=50)
    parser.add_argument("--checkpoint-updates", nargs="+", type=int, default=[])
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--out",type=Path,required=True)
    main(parser.parse_args())
