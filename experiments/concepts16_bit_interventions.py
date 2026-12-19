"""Measure the effect of changing one learned predicate on each factual decision."""
import numpy as np


def _apply_rulebook(bits, book, n_derived):
    facts = {f'C{i}': column for i, column in enumerate(bits.T)}

    def fires(terms):
        active = np.ones(len(bits), dtype=bool)
        for term in terms:
            if term == 'TRUE':
                continue
            name = term.removeprefix('NOT ')
            active &= ~facts[name] if name != term else facts[name]
        return active

    derived = np.zeros((len(bits), n_derived), dtype=bool)
    for rule in book['premises']:
        destination = int(rule['write'][1:])
        derived[:, destination] |= fires(rule['when'])
    facts.update({f'D{i}': column for i, column in enumerate(derived.T)})
    decisions = np.column_stack([fires(rule['when']) for rule in book['decisions']])
    return derived, decisions


def _action_probabilities(parent, decisions, votes):
    # p(a) is proportional to parent_p(a) * exp(sum of firing rules' logit votes).
    adjustment = np.einsum('nr,ra->na', decisions, votes)
    adjusted = parent * np.exp(adjustment - adjustment.max(axis=1, keepdims=True))
    return adjusted / adjusted.sum(axis=1, keepdims=True)


def bit_interventions(samples, rulebook):
    """Evaluate every flipped bit with the parent policy and the other bits fixed.

    Pass the flattened, active rows from audit_concepts16.summarize and the
    exported rulebook. All comparisons refer to a single decision.
    """
    bits = np.asarray(samples['bits'], dtype=bool)
    parent = np.asarray(samples['parent'], dtype=np.float64)
    if bits.ndim != 2 or bits.shape[1] != 16 or len(bits) == 0:
        raise ValueError('Expected at least one factual decision with 16 base bits')
    votes = np.asarray([r['action_votes'] for r in rulebook['decisions']])
    n_derived = samples['derived'].shape[1]
    derived, decisions = _apply_rulebook(bits, rulebook, n_derived)
    if not (np.array_equal(derived, samples['derived']) and np.array_equal(decisions, samples['fires'])):
        raise ValueError('Exported rules disagree with the recorded unmodified policy')
    factual = _action_probabilities(parent, decisions, votes)
    factual_error = float(np.max(np.abs(factual - samples['adapted'])))
    if not np.isfinite(factual_error) or factual_error > 1e-5:
        raise ValueError(f'Exported action probabilities differ from the policy by {factual_error}')

    # A flipped 16-bit pattern can be absent from every factual decision.
    # Record separate effects for patterns that occurred in this audit.
    codes = bits.astype(np.int32) @ (1 << np.arange(16, dtype=np.int32))
    observed = np.bincount(codes, minlength=1 << 16) > 0
    argmax = factual.argmax(axis=1)
    interventions = {}
    for i in range(16):
        flipped = bits.copy()
        flipped[:, i] ^= True
        new_derived, new_decisions = _apply_rulebook(flipped, rulebook, n_derived)
        new_policy = _action_probabilities(parent, new_decisions, votes)
        diff = new_policy - factual
        tv = .5 * np.abs(diff).sum(axis=1)
        supported = observed[codes ^ (1 << i)]
        decision_changed = np.any(new_decisions != decisions, axis=1)
        # Orient both flip directions as P(action | do(bit=1)) - P(action | do(bit=0)).
        set_on_delta = np.where(bits[:, i, None], -diff, diff).mean(axis=0)
        interventions[f'C{i}'] = dict(
            observations=len(bits), factual_on=int(bits[:, i].sum()),
            fraction_changing_derived=float(np.any(new_derived != derived, axis=1).mean()),
            fraction_changing_decision_rule=float(decision_changed.mean()),
            mean_action_tv=float(tv.mean()), p95_action_tv=float(np.quantile(tv, .95)),
            fraction_changing_top_action=float(np.mean(argmax != new_policy.argmax(axis=1))),
            mean_action_tv_given_decision_rule_change=(
                float(tv[decision_changed].mean()) if decision_changed.any() else None),
            observed_flipped_pattern_count=int(supported.sum()),
            mean_action_tv_given_observed_flipped_pattern=(
                float(tv[supported].mean()) if supported.any() else None),
            mean_set_on_minus_off_by_action=set_on_delta.tolist())
    return dict(unmodified_max_probability_error=factual_error, by_concept=interventions,
                scope='One-decision interventions. Observed flipped pattern means the full edited '
                      '16-bit vector occurs elsewhere in the same audit. Action indices follow field_legend.')
