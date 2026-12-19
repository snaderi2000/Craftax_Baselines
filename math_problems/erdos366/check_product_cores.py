"""Check all cube-free parts of n(n+1) up to a given bound, at every height.

Requires PARI/GP. For example, use
python check_product_cores.py 10000 --gp gp --cache /tmp/cores_10000

At bound 10000 there are 26148 coefficient pairs. PARI/GP 2.19.1
completed the 11242 surviving equations and found no cubefull pair.
"""
import argparse
import ast
import json
import math
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def candidate_pairs(bound):
    factors = [[] for _ in range(bound + 1)]
    radical = [1] * (bound + 1)
    cubefree = bytearray([1]) * (bound + 1)
    for p in range(2, bound + 1):
        if factors[p]:
            continue
        for m in range(p, bound + 1, p):
            radical[m] *= p
            factors[m].append(p)
        for m in range(p**3, bound + 1, p**3):
            cubefree[m] = 0

    tables = {}
    for q in (7, 9):
        endpoints = [{a * x**3 % q for x in range(q)} for a in range(q)]
        tables[q] = {(a, b) for a in range(q) for b in range(q)
                     if any((n + 1) % q in endpoints[b] for n in endpoints[a])}
    # A positive a*x³ with a cube-free is 3-full exactly when rad(a) divides x.
    remainders = {q: [a * r**3 % q for a, r in enumerate(radical)] for q in tables}
    eligible = []
    total = 0
    # Equal cube-free parts force a=b=1. Two positive cubes cannot differ by one.
    for a in range(1, math.isqrt(bound) + 1):
        if not cubefree[a]:
            continue
        for b in range(a + 1, bound // a + 1):
            if not cubefree[b] or math.gcd(a, b) != 1:
                continue
            total += 1
            if any((r[a], r[b]) not in tables[q] for q, r in remainders.items()):
                continue
            # Modulo a coefficient prime, the other coefficient must be a cube.
            if any(p % 3 == 1 and pow(b, (p - 1) // 3, p) != 1 for p in factors[a]):
                continue
            if any(p % 3 == 1 and pow(a, (p - 1) // 3, p) != 1 for p in factors[b]):
                continue
            eligible.append((a, b))
    return total, eligible, radical


def solve_batch(gp, pairs):
    results = {}
    for precision in (96, 256, 512):
        pending = [pair for pair in pairs if pair not in results]
        if not pending:
            break
        # Negating both coordinates covers the other sign. Switching the
        # coefficients on a solver error sends (x,y) back to (-y,-x).
        commands = [
            f'default(realprecision,{precision});',
            'unitdiff(a,b)=iferr(thue(thueinit(a*x^3-b,1),1),E,'
            'apply(t->[-t[2],-t[1]],thue(thueinit(b*x^3-a,1),1)));',
            *(f'print([{a},{b},unitdiff({a},{b})])' for a, b in pending),
        ]
        proc = subprocess.run([gp, '-fq', '-s', '64000000'], text=True, check=True,
                              capture_output=True, input='\n'.join(commands) + '\n')
        missing = set(pending)
        for line in proc.stdout.splitlines():
            a, b, values = ast.literal_eval(line)
            missing.remove((a, b))
            results[a, b] = values
        if bool(missing) != bool(proc.stderr.strip()):
            raise RuntimeError(f'Unexpected solver output. Missing {missing}. {proc.stderr}')
    if len(results) != len(pairs):
        raise RuntimeError(f'Unsolved equations: {set(pairs) - results.keys()}')
    return [(a, b, results[a, b]) for a, b in pairs]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bound', type=int)
    parser.add_argument('--gp', default='gp')
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.cache:
        args.cache.mkdir(parents=True, exist_ok=True)
    total, pairs, radical = candidate_pairs(args.bound)
    controls = solve_batch(args.gp, [(1, 9), (1, 17)])
    if [-2, -1] not in controls[0][2] or [18, 7] not in controls[1][2]:
        raise RuntimeError('The solver missed a known signed solution')
    print(f'{total} coefficient pairs, {len(pairs)} modular survivors', flush=True)

    def check_batch(index):
        batch = pairs[index * 100:(index + 1) * 100]
        path = args.cache / f'{index:05}.json' if args.cache else None
        if path and path.exists():
            rows = json.loads(path.read_text())
        else:
            rows = solve_batch(args.gp, batch)
            if path:
                with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as f:
                    json.dump(rows, f)
                Path(f.name).replace(path)
        if [(a, b) for a, b, _ in rows] != batch:
            raise RuntimeError('Cache does not match this bound or batch')
        count = 0
        hits = set()
        for a, b, solutions in rows:
            for x, y in solutions:
                if a * x**3 - b * y**3 != 1:
                    raise RuntimeError(f'Invalid solver result for {a}, {b}')
                if x * y > 0:
                    count += 1
                    if x % radical[a] == 0 and y % radical[b] == 0:
                        hits.add(min(a * abs(x)**3, b * abs(y)**3))
        return count, hits

    count = 0
    hits = set()
    with ThreadPoolExecutor(args.workers) as pool:
        for size, found in pool.map(check_batch, range((len(pairs) + 99) // 100)):
            count += size
            hits.update(found)
    print(f'{count} positive unit differences, cubefull witnesses {sorted(hits)}')


if __name__ == '__main__':
    main()
