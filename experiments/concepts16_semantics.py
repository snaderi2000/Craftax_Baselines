"""Post-training tests of single-bit interpretations on world-disjoint factual histories."""

import numpy as np


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def _support(truth, lanes):
    positive, negative = truth.sum(), (~truth).sum()
    pos_worlds = len(np.unique(lanes[truth]))
    neg_worlds = len(np.unique(lanes[~truth]))
    return dict(positive_frames=int(positive), negative_frames=int(negative),
                positive_worlds=pos_worlds, negative_worlds=neg_worlds,
                prevalence=_ratio(positive, len(truth)),
                low_support=bool(min(pos_worlds, neg_worlds) < 3 or min(positive, negative) < 20))


def _positive_rates(bits, subset, lanes):
    """Within a label class, average each represented world's firing rate equally."""
    if not np.any(subset):
        return None
    ids = lanes[subset]
    counts = np.bincount(ids)
    return np.average(bits[subset], weights=1. / counts[ids], axis=0)


def _balanced_accuracy(bits, truth, lanes):
    tpr = _positive_rates(bits, truth, lanes)
    fpr = _positive_rates(bits, ~truth, lanes)
    if tpr is None or fpr is None:
        return None
    return np.clip((1. + tpr - fpr) / 2., 0., 1.)


def _score(bits, truth, lanes):
    selected = bits & truth
    balanced = _balanced_accuracy(bits, truth, lanes)
    return dict(**_support(truth, lanes), balanced_accuracy=None if balanced is None else float(balanced),
                precision=_ratio(selected.sum(), bits.sum()), recall=_ratio(selected.sum(), truth.sum()))


def _bit_structure(bits):
    unique_rows = np.unique(bits, axis=0)
    rates = bits.mean(axis=0)
    constants = np.flatnonzero((rates == 1) | (rates == 0))
    varying = np.flatnonzero((rates > 0) & (rates < 1))
    exact_pairs = []
    for idx, a in enumerate(varying):
        for b in varying[idx+1:]:
            if np.array_equal(unique_rows[:, a], unique_rows[:, b]):
                exact_pairs.append([int(a), int(b), 'same'])
            elif np.array_equal(unique_rows[:, a], ~unique_rows[:, b]):
                exact_pairs.append([int(a), int(b), 'opposite'])
    return dict(constant_bits=constants.tolist(), exact_duplicate_or_complement=exact_pairs,
                distinct_joint_codes=len(unique_rows), on_rates=rates.tolist())


def audit_semantics(samples, seeds, initial_bits=None):
    """Interpret trained bits using only observed fields, optionally compare an initialized encoder."""
    seeds = list(map(int, seeds))
    if len(set(seeds)) != len(seeds):
        raise ValueError('Probe discovery and testing need unique world seeds')
    if len(seeds) < 2:
        return dict(status='insufficient_worlds', worlds=seeds)
    active = np.asarray(samples['active'], bool)
    if active.ndim != 2 or active.shape[1] != len(seeds) or not active.any():
        raise ValueError('Expected active decisions on time × worlds')
    lanes = np.where(active)[1]
    terrain = np.asarray(samples['terrain'])[active]
    player = np.asarray(samples['player'])[active]
    # Craftax Classic renderer: BlockType ids 10 / 15 / 16, and inventory.iron_pickaxe at offset 8.
    diamond = np.any(terrain == 10, axis=(-1,-2))
    unripe = np.any(terrain == 15, axis=(-1,-2))
    ripe = np.any(terrain == 16, axis=(-1,-2))
    crop = unripe | ripe
    pick = player[:, 8] > 0
    facts = dict(iron_pickaxe_owned=pick, diamond_visible=diamond, crop_visible=crop,
                 ripe_crop_visible=ripe, diamond_visible_with_iron_pickaxe=diamond & pick)
    conditions = dict(ripe_crop_visible=dict(any_crop_visible=crop),
                      diamond_visible_with_iron_pickaxe=dict(iron_pickaxe_owned=pick, diamond_visible=diamond))
    # The panel order is fixed before inspection. No adjacent frames from a world cross this split.
    discover = lanes % 2 == 0
    report = dict(discovery_worlds=seeds[::2], test_worlds=seeds[1::2],
                  selection='For each fact and bit bank, choose the bit and sign with greatest discovery balanced accuracy. Score that same choice on test worlds.',
                  scoring='Balanced accuracy averages sensitivity and specificity, weighting represented worlds equally within each class. Precision, recall and prevalence are frame-based. Low support flags either class below three worlds or twenty decisions.',
                  sources={})
    sources = {'learned_base': samples['bits']}
    if initial_bits is not None:
        sources['initialized_base'] = initial_bits
    if 'derived' in samples and np.asarray(samples['derived'])[active].any():
        sources['learned_derived'] = samples['derived']
    for name, values in sources.items():
        values = np.asarray(values, dtype=bool)
        if values.ndim != 3 or values.shape[:2] != active.shape or values.shape[-1] == 0:
            raise ValueError(f'Unexpected {name} bit tensor shape {values.shape}')
        bits = values[active]
        source = dict(structure=_bit_structure(bits), facts={})
        report['sources'][name] = source
        for label, truth in facts.items():
            acc = _balanced_accuracy(bits[discover], truth[discover], lanes[discover])
            fit_support = _support(truth[discover], lanes[discover])
            if acc is None:
                source['facts'][label] = dict(discovery=fit_support, status='missing_discovery_class',
                                               test_support=_support(truth[~discover], lanes[~discover]))
                continue
            signed_fitness = np.maximum(acc, 1. - acc)
            winner = int(np.flatnonzero(signed_fitness >= signed_fitness.max() - 1e-12)[0])
            inverted = bool(acc[winner] < .5)
            prediction = bits[:, winner] ^ inverted
            result = dict(bit=winner, inverted=inverted, discovery=_score(prediction[discover], truth[discover], lanes[discover]),
                          test=_score(prediction[~discover], truth[~discover], lanes[~discover]))
            for condition, eligible in conditions.get(label, {}).items():
                group = ~discover & eligible
                result.setdefault('conditional_test', {})[condition] = _score(prediction[group], truth[group], lanes[group])
            source['facts'][label] = result
    return report
