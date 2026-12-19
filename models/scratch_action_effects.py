"""Binary predicates and action-conditioned observed effects for scratch PPO."""

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np


NUM_PREDICATES = 16
NUM_CLAUSES = 8
LITERALS_PER_CLAUSE = 3
EFFECT_NAMES = (
    'gain_wood', 'gain_stone', 'gain_coal', 'gain_iron', 'gain_diamond', 'gain_sapling',
    'gain_wood_pickaxe', 'gain_stone_pickaxe', 'gain_iron_pickaxe', 'gain_wood_sword',
    'gain_stone_sword', 'gain_iron_sword', 'gain_health', 'gain_food', 'gain_drink',
    'gain_energy', 'lose_health', 'lose_food', 'lose_drink', 'lose_energy', 'moved',
    'stationary_facing_tile_changed',
)
NUM_EFFECTS = len(EFFECT_NAMES)


def _straight_through(hard, soft):
    # Exact discrete forward value, derivative of the differentiable surrogate.
    return hard + (soft - jax.lax.stop_gradient(soft))


def _one_literal_init(key, shape, dtype=jnp.float32):
    logits = nn.initializers.normal(0.05)(key, shape, dtype)
    # The 32 signed predicates retain their independent draws. Their argmax
    # selects the first literal uniformly, with either polarity equally likely.
    best_signed = jnp.max(logits[..., :-1], axis=-1)
    wildcard = logits[..., -1]
    first = jnp.minimum(wildcard[:, :1], best_signed[:, :1] - 0.01)
    optional = jnp.maximum(wildcard[:, 1:] + 0.2, best_signed[:, 1:] + 0.01)
    return logits.at[..., -1].set(jnp.concatenate((first, optional), axis=1))


class ActionEffectHead(nn.Module):
    """Decode effects of each possible action and learn their utility for PPO.

    In rules mode each clause is the conjunction of three selected literals.
    Each literal is a learned bit, its negation, or an always-true wildcard.
    The neural comparator has the same bits, consequent decoder, and policy
    connection, with a similarly sized tanh network in place of the clauses.
    """

    mode: str
    num_actions: int
    literal_init: str = 'random'

    @nn.compact
    def __call__(self, features, return_effects=True):
        bit_logits = nn.Dense(NUM_PREDICATES, name='predicates')(features)
        probabilities = jax.nn.sigmoid(bit_logits)
        bits = _straight_through((bit_logits > 0).astype(probabilities.dtype), probabilities)

        if self.mode == 'rules':
            literals = jnp.concatenate((bits, 1 - bits, jnp.ones_like(bits[..., :1])), axis=-1)
            if self.literal_init == 'random':
                initializer = nn.initializers.normal(0.05)
            elif self.literal_init == 'one_literal':
                initializer = _one_literal_init
            else:
                raise ValueError(f'Unknown literal initializer {self.literal_init!r}')
            selectors = self.param('literal_logits', initializer,
                                   (NUM_CLAUSES, LITERALS_PER_CLAUSE, literals.shape[-1]))
            selections = _straight_through(
                jax.nn.one_hot(jnp.argmax(selectors, axis=-1), literals.shape[-1]),
                jax.nn.softmax(selectors / 0.5, axis=-1),
            )
            slots = jnp.einsum('...l,csl->...cs', literals, selections)
            # Smoothing the backward product gives a selector gradient even when
            # more than one literal is false. The forward conjunction is exact.
            composed = _straight_through(jnp.prod(jax.lax.stop_gradient(slots), axis=-1),
                                         jnp.prod(0.1 + 0.8 * slots, axis=-1))
        elif self.mode == 'neural':
            hidden = nn.tanh(nn.Dense(32, name='hidden')(bits))
            composed = nn.tanh(nn.Dense(NUM_CLAUSES, name='composed')(hidden))
        else:
            raise ValueError(f'Unknown action-effect head mode {self.mode!r}')

        kernel = self.param('effect_kernel', nn.initializers.normal(NUM_CLAUSES ** -0.5),
                            (NUM_CLAUSES, self.num_actions, NUM_EFFECTS))
        bias = self.param('effect_bias', nn.initializers.zeros, (self.num_actions, NUM_EFFECTS))
        utility = self.param('effect_utility', nn.initializers.zeros, (NUM_EFFECTS,))
        # Associate before applying to the batch. Rollout only needs action
        # scores, so it need never materialize per-world, per-action effects.
        policy_delta = composed @ jnp.einsum('cae,e->ca', kernel, utility) + bias @ utility
        effects = None
        if return_effects:
            effects = jnp.einsum('...c,cae->...ae', composed, kernel) + bias
        return policy_delta, effects


def effect_targets(obs, next_obs, action, done):
    """Observed one-step effects, in renderer order, for Classic + motion.

    Positive inventory deltas (12), positive vital deltas (4), negative vital
    deltas (4), any displacement (1), and a terrain change to the tile initially
    faced while staying in place (1). Terminals carry dummy zero targets
    and must also be excluded from the loss since next_obs may be an autoreset.
    """
    del action  # The observed effects are identical labels for any chosen action.
    if obs.shape[-1] != 1364 or next_obs.shape != obs.shape:
        raise ValueError('Action-effect targets require matching 1364-entry Classic motion observations')
    stats = next_obs[..., 1323:1339] - obs[..., 1323:1339]
    moved = jnp.any(next_obs[..., -2:] != 0, axis=-1, keepdims=True)
    # Map layout is 7 x 9 x (17 terrain + 4 mob); directions are left/right/up/down.
    # Read only the same adjacent physical tile in both frames. A moving agent
    # sees a shifted coordinate frame, so this particular effect is then false.
    direction = jnp.argmax(obs[..., 1339:1343], axis=-1)
    tile = jnp.take(jnp.array([30, 32, 22, 40]), direction)
    channels = 21 * tile[..., None] + jnp.arange(17)
    before = jnp.take_along_axis(obs, channels, axis=-1)
    after = jnp.take_along_axis(next_obs, channels, axis=-1)
    tile_changed = ~moved & jnp.any(before != after, axis=-1, keepdims=True)
    targets = jnp.concatenate((stats > 0, stats[..., -4:] < 0, moved, tile_changed), axis=-1)
    return targets & ~done[..., None]


def effect_loss(effect_logits, action, targets, valid):
    """Weighted binary cross entropy on the factual action and valid successor."""
    factual = jnp.take_along_axis(effect_logits, action[..., None, None], axis=-2)[..., 0, :]
    errors = jnp.where(targets, 8.0 * jax.nn.softplus(-factual), jax.nn.softplus(factual))
    return (errors.mean(axis=-1) * valid).sum() / jnp.maximum(valid.sum(), 1)


def decode_rules(head_params):
    """Describe each hard clause and its largest learned decoder contributions.

    Pass the trained 'action_effects' parameter subtree. A consequence weight
    adds to an effect's logit for one candidate action when the clause fires.
    Actor contributions are exact logit deltas per action with other clauses
    held fixed; the range measures the possible change to relative preferences.
    """
    selectors = np.asarray(head_params['literal_logits']).argmax(axis=-1)
    decoder = np.asarray(head_params['effect_kernel'])
    actor_weights = decoder @ np.asarray(head_params['effect_utility'])
    rules = []
    for i, slots in enumerate(selectors):
        literals = [f'{"NOT " if slot >= NUM_PREDICATES else ""}bit_{slot % NUM_PREDICATES}'
                    for slot in slots if slot < 2 * NUM_PREDICATES]
        weights = decoder[i]
        action, effect = np.unravel_index(np.abs(weights).argmax(), weights.shape)
        rules.append(dict(clause=i, literals=literals or ['TRUE'],
                          strongest_consequence=dict(action=int(action), effect=EFFECT_NAMES[effect],
                                                     logit_weight=float(weights[action, effect])),
                          actor_logit_delta=actor_weights[i].tolist(),
                          actor_logit_range=float(np.ptp(actor_weights[i]))))
    return rules
