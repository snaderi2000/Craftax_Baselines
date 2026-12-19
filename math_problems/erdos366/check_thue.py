"""Check all cube-free parts up to 100, without a height bound. Requires PARI/GP."""
import argparse
import ast
import math
import subprocess
from itertools import combinations


def cube_free_parts(bound):
    parts = {}
    for a in range(1, bound + 1):
        residue, radical = a, 1
        for p in range(2, a + 1):
            exponent = 0
            while residue % p == 0:
                exponent += 1
                residue //= p
            if exponent >= 3:
                break
            if exponent:
                radical *= p
        else:
            parts[a] = radical
    return parts


def check(gp):
    parts = cube_free_parts(100)
    # Equal coefficients would force both to be 1; positive cubes are never consecutive.
    pairs = [(a, b) for a, b in combinations(parts, 2) if math.gcd(a, b) == 1]
    # Solving +1 suffices. Negating both coordinates negates a cubic.
    # In PARI 2.13.3 one orientation can raise a precision/domain error.
    # Swap the coefficients on error, then move (u,v) back to (-v,-u).
    commands = [
        'unitdiff(a,b)=iferr(thue(thueinit(a*x^3-b,1),1),E,'
        'apply(t->[-t[2],-t[1]],thue(thueinit(b*x^3-a,1),1)));'
    ]
    for a, b in pairs:
        commands.append(f'print([{a},{b},unitdiff({a},{b})])')
    result = subprocess.run([gp, '-fq', '-s', '64000000'], input='\n'.join(commands), text=True,
                            capture_output=True, check=True)
    rows = [ast.literal_eval(line) for line in result.stdout.splitlines()]
    if [(a, b) for a, b, _ in rows] != pairs:
        raise RuntimeError('Incomplete solver output: ' + result.stderr[-2000:])
    raw, hits = set(), []
    for a, b, solutions in rows:
        for x, y in solutions:
            assert a*x**3 - b*y**3 == 1
            if x * y <= 0:
                continue
            x, y = abs(x), abs(y)
            raw.add((a, b, x, y))
            if x % parts[a] == 0 and y % parts[b] == 0:
                hits.append((a*x**3, b*y**3))
    assert (1,9,2,1) in raw and (1,17,18,7) in raw
    print(f'{len(pairs)} coefficient pairs solved; {len(raw)} positive unit differences; cubefull pairs: {hits}')
    if result.stderr.strip():
        raise RuntimeError('Unexpected PARI diagnostics: ' + result.stderr.strip())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gp',default='gp')
    check(parser.parse_args().gp)
