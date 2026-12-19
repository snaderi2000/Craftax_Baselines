"""Two-step public-observation forecasts and a residual judge for recurrent PPO."""

from flax import linen as nn
import jax
import jax.numpy as jnp

from models.ppo_lookahead import _children
from symbolic_motion_inputs import ACTION_COUNT, BASE_OBSERVATION_SIZE, MOTION_INPUT_SIZE


NUM_CANDIDATES = 3
VIEW_ROWS, VIEW_COLS, VIEW_CHANNELS = 7, 9, 21
MAP_SIZE = VIEW_ROWS * VIEW_COLS * VIEW_CHANNELS
STATUS_SIZE = BASE_OBSERVATION_SIZE - MAP_SIZE
# Per move: view channel counts, player status, dx/dy, reward and termination.
PER_MOVE = VIEW_CHANNELS + STATUS_SIZE + 2 + 2
FEATURE_SIZE = 2 * PER_MOVE


def _summary(obs):
    if obs.shape[-1] != BASE_OBSERVATION_SIZE + MOTION_INPUT_SIZE:
        raise ValueError("Two-step forecasts require Classic symbolic observations with motion inputs")
    scene = obs[..., :MAP_SIZE].reshape((*obs.shape[:-1], VIEW_ROWS * VIEW_COLS, VIEW_CHANNELS))
    # Scale by the square root of the number of cells, retaining small changes
    # (e.g. a single tree disappears) and keeping features manageable.
    counts = scene.sum(axis=-2) / (VIEW_ROWS * VIEW_COLS) ** .5
    return jnp.concatenate((counts, obs[..., MAP_SIZE:BASE_OBSERVATION_SIZE]), axis=-1)


def _effects(previous_summary, current_summary, current_obs, reward, done):
    return jnp.concatenate((
        current_summary - previous_summary, current_obs[..., -2:],
        reward[..., None], done[..., None].astype(reward.dtype),
    ), axis=-1)


CROP_SIZE = 3 * 3 * VIEW_CHANNELS
SPATIAL_MODES = ("spatial", "spatial_zero", "spatial_mask_crop")

def forecast_size(mode):
    return FEATURE_SIZE + 2 * CROP_SIZE if mode in SPATIAL_MODES else FEATURE_SIZE


def _local_crop(obs):
    view = obs[..., :MAP_SIZE].reshape((*obs.shape[:-1], VIEW_ROWS, VIEW_COLS, VIEW_CHANNELS))
    y, x = VIEW_ROWS // 2, VIEW_COLS // 2
    return view[..., y-1:y+2, x-1:x+2, :].reshape((*obs.shape[:-1], CROP_SIZE))


def make_two_step_forecast(env, net, mode="paired"):
    """Return a 6-transition forecaster for a batched, no-autoreset motion-wrapped env.

    Each lane receives its own planning key drawn independently of the real
    game's key. The three candidates share the same random draw at each depth.
    Branches use their own imagined observation and recurrent state. A terminal
    first move has no second outcome. Features returned here have storage
    precision on both the acting and learning paths.
    """
    batch_step = jax.vmap(env.step, in_axes=(0, 0, 0, None))

    def forecast(base_variables, state, obs, hidden_after_obs, logits, planning_keys):
        _, candidate_ids = jax.lax.top_k(logits, NUM_CANDIDATES)
        if mode == "spatial_zero":
            return candidate_ids, jnp.zeros((*candidate_ids.shape, forecast_size(mode)), jnp.float16)
        keys = jax.vmap(lambda key: jax.random.split(key, 2))(planning_keys)
        first_obs, first_state, first_reward, first_done, _ = batch_step(
            jnp.repeat(keys[:, 0], NUM_CANDIDATES, axis=0), _children(state, NUM_CANDIDATES),
            candidate_ids.reshape(-1), env.default_params,
        )
        branch_hidden = _children(hidden_after_obs, NUM_CANDIDATES)
        _, distribution, _ = net.apply(
            base_variables, branch_hidden,
            (first_obs[None], jnp.zeros((1, first_obs.shape[0]), dtype=bool)),
        )
        continuation = jnp.argmax(distribution.logits[0], axis=-1)
        second_obs, _, second_reward, second_done, _ = batch_step(
            jnp.repeat(keys[:, 1], NUM_CANDIDATES, axis=0), first_state,
            continuation, env.default_params,
        )
        initial_summary = jnp.repeat(_summary(obs), NUM_CANDIDATES, axis=0)
        first_summary = _summary(first_obs)
        first = _effects(initial_summary, first_summary, first_obs, first_reward, first_done)
        second = _effects(first_summary, _summary(second_obs), second_obs, second_reward, second_done)
        second = jnp.where(first_done[:, None], 0, second)
        parts = [first, second]
        if mode in SPATIAL_MODES:
            crop1 = _local_crop(first_obs)
            change1 = crop1 - jnp.repeat(_local_crop(obs), NUM_CANDIDATES, axis=0)
            change2 = jnp.where(first_done[:, None], 0, _local_crop(second_obs) - crop1)
            if mode == "spatial_mask_crop":
                change1, change2 = jnp.zeros_like(change1), jnp.zeros_like(change2)
            parts.extend((change1, change2))
        features = jnp.concatenate(parts, axis=-1).reshape((*candidate_ids.shape, forecast_size(mode)))
        return candidate_ids, jax.lax.stop_gradient(features.astype(jnp.float16))

    return forecast


class TwoStepJudge(nn.Module):
    """Use shared branch scoring to adjust the top three logits of a 17-action actor."""

    feature_size: int = FEATURE_SIZE

    @nn.compact
    def __call__(self, base_logits, memory, candidate_ids, features):
        if base_logits.shape[-1] != ACTION_COUNT or features.shape[-2:] != (NUM_CANDIDATES, self.feature_size):
            raise ValueError("Unexpected PPO action count or two-step branch features")
        context = nn.tanh(nn.Dense(32, name="context")(
            jnp.concatenate((memory, jax.nn.softmax(base_logits, axis=-1)), axis=-1)
        ))
        context = jnp.broadcast_to(context[..., None, :], (*candidate_ids.shape, context.shape[-1]))
        action_ids = jax.nn.one_hot(candidate_ids, ACTION_COUNT, dtype=base_logits.dtype)
        branches = jnp.concatenate((context, action_ids, features.astype(base_logits.dtype)), axis=-1)
        branches = nn.tanh(nn.Dense(64, name="branch")(branches))
        adjustment = nn.Dense(1, kernel_init=nn.initializers.zeros, bias_init=nn.initializers.zeros,
                              name="adjustment")(branches)[..., 0]
        bounded = 2 * jnp.tanh(adjustment / 2)
        return base_logits + jnp.sum(bounded[..., None] * action_ids, axis=-2)
