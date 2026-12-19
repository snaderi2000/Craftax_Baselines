"""Check cubefull neighbours 16*u^3 and p^4*v^3 for primes in an interval."""
import argparse
import ast
import math
import subprocess


def primes_between(low, high):
    return [p for p in range(max(3, low), high + 1)
            if all(p % d for d in range(2, math.isqrt(p) + 1))]


def can_differ_by_one(p, modulus):
    cubes = {i**3 % modulus for i in range(modulus)}
    even_side = {16 * c % modulus for c in cubes}
    other_side = {pow(p, 4, modulus) * c % modulus for c in cubes}
    return any((n + sign) % modulus in other_side for n in even_side for sign in (-1, 1))


def survives(p):
    # Modulo p a witness would give 16*u^3 = +/-1, so 2 must be a cube mod p.
    return (can_differ_by_one(p, 9) and can_differ_by_one(p, 7) and
            (p % 3 != 1 or pow(2, (p-1)//3, p) == 1))


def check(low, high, gp):
    primes = primes_between(low, high)
    eligible = [p for p in primes if survives(p)]
    print(f'primes: {len(primes)}, survive: {len(eligible)}', flush=True)
    # For the +4 equation use Z=4u,Y=pv; negating Z,Y handles the -4 case.
    check_primes = list(dict.fromkeys([17, *eligible]))
    commands = ['default(realprecision,192);']
    commands.extend(f'print([{p},thue(thueinit(x^3-4*{p},1),4)])' for p in check_primes)
    result = subprocess.run([gp,'-fq','-s','64000000'],input='\n'.join(commands)+'\n',
                            capture_output=True, text=True, check=True)
    rows = [ast.literal_eval(line) for line in result.stdout.splitlines()]
    if [p for p,_ in rows] != check_primes or result.stderr.strip():
        missing = set(check_primes) - {p for p,_ in rows}
        raise RuntimeError(f'Missing {missing}. GP reported: {result.stderr[-3000:]}')
    assert [-4,-1] in rows[0][1]  # 16 and 17 check the sign and change of variables.
    hits = []
    for p, solutions in rows:
        for z, y in solutions:
            assert z**3 - 4*p*y**3 == 4
            if p not in eligible or z*y <= 0 or z % 4 or y % p:
                continue
            u, v = abs(z)//4, abs(y)//p
            even_side, other_side = 16*u**3, p**4*v**3
            assert abs(even_side - other_side) == 1
            hits.append((p,even_side,other_side))
    print(f'All {len(eligible)} surviving equations completed. Cubefull witnesses: {hits}')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--low', type=int, default=2000)
    parser.add_argument('--high', type=int, default=5000)
    parser.add_argument('--gp', default='gp')
    args = parser.parse_args()
    check(args.low, args.high, args.gp)
