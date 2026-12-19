"""Solve x²+1 = k*y³ for even x and cubefree k up to a specified bound.

Use e.g. python check_square_plus_one.py 1000 --gp /path/to/gp. All heights
are included. Write x+i = K*(u+iv)^3 in the Gaussian integers. Its
conjugate is coprime to it since x is even. Thus K has odd cubefree norm k
and coprime real and imaginary coordinates. Units are cubes and conjugating
and negating allows 0 <= Im(K) <= Re(K) when recovering |x|. For K=a+ib
the imaginary part gives the binary cubic form used below. Cubefullness of
k*y³ is equivalent to rad(k) dividing y. Odd x need no search since
x²+1 is 2 modulo 8. PARI's thueinit(pol,1) requests unconditional results.
"""
import argparse
import ast
from math import gcd, isqrt
import subprocess


def cubefree_radicals(bound):
    radicals = [1] * (bound + 1)
    for p in range(2, bound + 1):
        if radicals[p] != 1:
            continue
        for n in range(p, bound + 1, p):
            radicals[n] *= p
        for n in range(p**3, bound + 1, p**3):
            radicals[n] = 0
    return radicals


def gaussian_forms(bound, radicals):
    for a in range(1, isqrt(bound) + 1):
        for b in range(1, min(a, isqrt(bound - a*a)) + 1):
            k = a*a + b*b
            if k % 2 and radicals[k] and gcd(a, b) == 1:
                yield a, b


def check(bound, gp):
    if bound < 5:
        raise ValueError("use a bound of at least 5 to include the positive control")
    radicals = cubefree_radicals(bound)
    forms = list(gaussian_forms(bound, radicals))
    # For k=1, v*(3*u²-v²)=1 implies v=-1, u=0, hence x=0.
    commands = [
        'gaussthue(a,b)=thue(thueinit(b*x^3+3*a*x^2-3*b*x-a,1),1);'
    ]
    commands.extend(f'print([{a},{b},gaussthue({a},{b})])' for a, b in forms)
    result = subprocess.run([gp, '-fq', '-s', '128000000'], input='\n'.join(commands),
                            capture_output=True, text=True, check=True)
    if result.stderr.strip():
        raise RuntimeError(result.stderr[-4000:])
    rows = [ast.literal_eval(row) for row in result.stdout.splitlines()]
    if [(a, b) for a, b, _ in rows] != forms:
        raise RuntimeError('PARI returned an incomplete sequence of forms')
    raw, cubefull_successors = set(), set()
    for a, b, solutions in rows:
        k = a*a + b*b
        for u, v in solutions:
            real = u**3 - 3*u*v*v
            imag = 3*u*u*v - v**3
            x = abs(a*real - b*imag)
            y = u*u + v*v
            if a*imag + b*real != 1 or x*x + 1 != k*y**3:
                raise ArithmeticError((a, b, u, v))
            if x == 0 or x % 2:
                continue
            raw.add((x,k,y))
            if y % radicals[k] == 0:
                cubefull_successors.add(x)
    # Independently factor small x²+1. This checks the conjugation and sign
    # choices against every even x through 500, including nontrivial cubes.
    expected = set()
    for x in range(2, 501, 2):
        rest, k, y = x*x+1, 1, 1
        for p in range(2, isqrt(rest)+1):
            if p*p > rest:
                break
            exponent = 0
            while rest % p == 0:
                rest //= p
                exponent += 1
            k *= p**(exponent % 3)
            y *= p**(exponent // 3)
        k *= rest
        if k <= bound:
            expected.add((x,k,y))
    if {row for row in raw if row[0] <= 500} != expected:
        raise ArithmeticError('Gaussian enumeration disagrees with direct factorization through 500')
    if (2, 5, 1) not in raw:
        raise ArithmeticError('lost x=2, x²+1=5')
    if bound >= 37 and (68, 37, 5) not in raw:
        # 68²+1 = 37 * 5³.
        raise ArithmeticError('lost x=68, x²+1=37*5³')
    print(f'cubefree bound {bound}; Gaussian forms {len(forms)}; '
          f'positive even roots {len(raw)}; roots with cubefull x²+1 {sorted(cubefull_successors)}')
    return raw, cubefull_successors


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bound', type=int)
    parser.add_argument('--gp', default='gp')
    args = parser.parse_args()
    check(args.bound, args.gp)
