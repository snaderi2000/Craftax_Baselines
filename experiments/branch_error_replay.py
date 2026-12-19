"""Choose replay rows by current one-step search and prediction errors on training data."""
import json
import jax
import jax.numpy as jnp
import numpy as np

from evaluate_reward_shaped_ppo import load_frozen_params
from experiments.train_branch_transformer import unpack
from models.all_action_search import bonus_from_values, decode
from ppo_rnn_og import ActorCriticRNN, initialize_recurrent_carry


def observed_successors(batch, actions):
    terrain = jax.nn.one_hot(batch['terrain'],17)
    mobs = (batch['mob'][...,None] >> jnp.arange(4)) & 1
    grid = jnp.concatenate((terrain,mobs),axis=-1).reshape(*actions.shape,1323)
    return jnp.concatenate((grid,batch['player'],jax.nn.one_hot(actions,17),batch['delta']),axis=-1)


def make_scorer(model, policy_dir, *, report_ranking=False):
    config = json.loads((policy_dir/'inference_config.json').read_text())
    checkpoint = json.loads((policy_dir/'progress.json').read_text())['final_checkpoint']
    actor = ActorCriticRNN(17,config)
    policy_params = load_frozen_params(checkpoint)

    @jax.jit
    def score(params,batch):
        history = unpack(batch)
        n = len(history)
        # Branch records contain four observations, not the behavior policy's hidden state.
        hidden, pi, _ = actor.apply(policy_params,initialize_recurrent_carry(n,config),
                                    (history.swapaxes(0,1),jnp.zeros((4,n),bool)))
        obs,r,done = decode(model.apply(params,history),history)
        def values(x,terminal):
            b,a,d = x.shape
            _,_,v = actor.apply(policy_params,jnp.repeat(hidden,a,axis=0),
                                (x.reshape(1,b*a,d),jnp.zeros((1,b*a),bool)))
            return jnp.where(terminal,0.,v.reshape(b,a))
        v = values(obs,done)
        actions = (batch['action'][:,None] if 'action' in batch else
                   jnp.broadcast_to(jnp.arange(17),r.shape))
        nxt = observed_successors(batch,actions)
        ix = jnp.arange(n)[:,None],actions
        actual_r = batch['reward']
        corrected_r = r.at[ix].set(actual_r)
        corrected_v = v.at[ix].set(values(nxt,batch['done']))
        logits = pi.logits[-1] + bonus_from_values(r,v,config['GAMMA'],1.)
        corrected = pi.logits[-1] + bonus_from_values(corrected_r,corrected_v,config['GAMMA'],1.)
        # Regret is zero for a tie or an unchanged best action. The smaller terms
        # also catch softmax changes and wrong reward/inventory forecasts before a flip.
        regret = corrected.max(-1)-corrected[jnp.arange(n),logits.argmax(-1)]
        logit_error = jnp.max(jnp.abs(corrected-logits),axis=-1)
        if report_ranking:
            return regret,logit_error
        reward_error = jnp.max(jnp.abs(r[ix]-actual_r),axis=-1)
        count_error = jnp.max(jnp.abs(obs[ix][...,1323:1339]-batch['player'][...,:16]),axis=(1,2))*10
        return (regret.clip(0,2) + .5*logit_error.clip(0,2) + .4*reward_error.clip(0,1)
                + .2*count_error.clip(0,1))
    return score


class ReplayPool:
    """Recheck cached hard cases alongside a rotating random sweep of training rows."""
    def __init__(self,ids,batch,scan_size,capacity,rng):
        self.ids = ids
        self.order = rng.permutation(ids)
        self.batch = batch
        self.scan_size = scan_size
        self.capacity = capacity
        self.cursor = 0
        self.cached = np.empty(0,dtype=ids.dtype)
        self.prob = None

    def refresh(self,params,score,rng):
        stop = self.cursor+self.scan_size
        candidates = self.order[self.cursor:stop]
        self.cursor += len(candidates)
        if self.cursor == len(self.order):
            self.order = rng.permutation(self.ids)
            self.cursor = 0
        candidates = np.unique(np.concatenate((candidates,self.cached)))
        rng.shuffle(candidates)
        errs = []
        for start in range(0,len(candidates),128):
            block = candidates[start:start+128]
            errs.extend(np.asarray(score(params,self.batch(np.resize(block,128))))[:len(block)])
        errs = np.asarray(errs)
        if not np.isfinite(errs).all():
            raise FloatingPointError('Nonfinite replay priority')
        # Shuffle above removes any systematic preference among equal errors.
        keep = np.argsort(-errs,kind='stable')[:self.capacity]
        keep = keep[errs[keep]>1e-6]
        self.cached = candidates[keep]
        w = errs[keep].astype(float)
        self.prob = w/w.sum() if len(w) else None
        return dict(scored=len(candidates),cached=len(keep),mean_priority=float(errs.mean()),
                    cached_mean=float(w.mean()) if len(w) else 0.)

    def draw(self,rng):
        if not len(self.cached):
            return rng.choice(self.ids,32)
        return np.concatenate((rng.choice(self.ids,24),rng.choice(self.cached,8,p=self.prob)))


class ErrorReplay:
    def __init__(self,roots,train_ids,traces,model,policy_dir):
        self.score = make_scorer(model,policy_dir)
        self.rng = np.random.default_rng(44321)
        self.branches = ReplayPool(train_ids,lambda ix:{k:x[ix] for k,x in roots.items()},
                                   4096,512,self.rng)
        self.factual = ReplayPool(traces.uniform,traces.batch,24576,1024,self.rng)
        self.stats = {}

    def sample(self,step,params,rng):
        # First 250 optimizer steps see ordinary rows while predictions initialize.
        if step>250 and (step-1)%250==0:
            self.stats = {name:pool.refresh(params,self.score,self.rng)
                          for name,pool in [('branches',self.branches),('factual',self.factual)]}
        return self.branches.draw(rng),self.factual.draw(rng)
