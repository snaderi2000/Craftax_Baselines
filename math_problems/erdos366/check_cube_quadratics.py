"""Test cube neighbors at any height with bounded cube-free part of x²-x+1.

Use signed x. The endpoints are |x³| and |x³+1|, so V=x²-x+1 divides
the second. A prime q other than 3 dividing V cannot divide x+1. If that
endpoint is 3-full, each such prime divides V at least three times.

Write V=k*w³ with k cube-free. In the Euclidean ring Z[ω], ω²+ω+1=0,
x+ω has norm V and is primitive. A split rational prime can occur on
only one side above it, since a rational prime cannot divide x+ω.
Inert primes cannot occur. The ramified prime above 3 has residue
degree one. Unique factorization therefore gives x+ω=(a+bω)(u+vω)³,
where a+bω is primitive of norm k. Enumerating every norm-k element
accounts for units as well. Its sign can be absorbed into the cube.
The case b=0 forces k=1. For k>3 a split prime with valuation one or two
in k makes the binary cubic irreducible. A rational root would make the ratio
of a+bω to its conjugate a cube in Q(ω), contradicting that valuation.

Setting the ω coefficient equal to one gives the Thue equation in solve().
If q divides k and q != 3, fullness forces q | u²-uv+v² and the same
prime above q divides both factors. Hence u/v = a/b modulo q, and the
coefficient equation becomes 3*(b-2a)*v³ = 1 modulo q. The denominator
v is nonzero because the ω coefficient is 1. Every such q is 1 modulo 3.

For k=1,3 use Nagell's and Ljunggren's theorems. See Lemmas 2 and 4 in
https://www.m-hikari.com/imf/imf-2013/17-20-2013/teraiIMF17-20-2013.pdf.
At k <= 100000 none of the 4470 surviving nonexceptional Thue equations
gave a V with all primes other than 3 occurring at least three times.
The exceptional norms give V=1,3,343. Their positive neighbors fail cubefullness.
"""
import argparse
import ast
import math
import subprocess
from concurrent.futures import ThreadPoolExecutor
from sympy import factorint


def cube(a, b):
    return a**3 - 3*a*b*b + b**3, 3*a*b*(a-b)


def coefficients(a, b, u, v):
    c, d = cube(u, v)
    return a*c - b*d, b*c + (a-b)*d


def parameters(bound):
    factors = [[] for _ in range(bound + 1)]
    cube_free = bytearray([1]) * (bound + 1)
    for p in range(2, bound + 1):
        if factors[p]:
            continue
        for i in range(p, bound + 1, p):
            factors[i].append(p)
        for i in range(p**3, bound + 1, p**3):
            cube_free[i] = 0

    local = {}
    for modulus in (2, 7, 9):
        cubes = {tuple(w % modulus for w in cube(i, j))
                 for i in range(modulus) for j in range(modulus)}
        local[modulus] = {(a, b) for a in range(modulus) for b in range(modulus)
                          if any((b*c + (a-b)*d) % modulus == 1 for c, d in cubes)}

    total = 0
    pairs = []
    for b in range(1, math.isqrt(4*bound // 3) + 1):
        width = math.isqrt(4*bound - 3*b*b)
        # Negative conjugation replaces (a,b) by (b-a,b) and x by 1-x.
        for a in range((b+1) // 2, (b+width) // 2 + 1):
            k = a*a - a*b + b*b
            if k in (1, 3) or not cube_free[k] or math.gcd(a, b) != 1:
                continue
            total += 1
            if any((a % m, b % m) not in allowed for m, allowed in local.items()):
                continue
            if any(q != 3 and pow(3*(b-2*a), (q-1)//3, q) != 1 for q in factors[k]):
                continue
            pairs.append((a, b))
    return total, pairs


def solve(args):
    gp, pairs = args
    commands = [
        'default(realprecision,128);',
        'sol(a,b)=thue(thueinit(b*x^3+3*(a-b)*x^2-3*a*x+b,1),1);',
        *(f'print([{a},{b},sol({a},{b})])' for a, b in pairs),
    ]
    process = subprocess.run([gp, '-fq', '-s', '100000000'], capture_output=True,
                             check=True, text=True, input='\n'.join(commands) + '\n')
    rows = [ast.literal_eval(line) for line in process.stdout.splitlines()]
    if process.stderr.strip() or [(a, b) for a, b, _ in rows] != pairs:
        raise RuntimeError(f'Incomplete solver run. {process.stderr[-1000:]}')
    values = set()
    for a, b, solutions in rows:
        norm = a*a - a*b + b*b
        for u, v in solutions:
            real, imag = coefficients(a, b, u, v)
            if imag != 1 or real*real-real+1 != norm * (u*u-u*v+v*v)**3:
                raise ValueError('Invalid returned solution')
            values.update((real, 1-real))
    return values


def check(bound, gp):
    if bound < 1:
        raise ValueError('The norm bound must be positive')
    total, params = parameters(bound)
    print(f'Bound {bound}, initial generators {total}, surviving {len(params)}', flush=True)
    chunks = [(gp, params[i:i+40]) for i in range(0, len(params), 40)]
    # The exceptional cube-free norms 1 and 3 have classical exact solutions.
    values = {0, 1, 19, -18}
    if bound >= 3:
        values.update((2, -1))
    with ThreadPoolExecutor(4) as pool:
        for i, found in enumerate(pool.map(solve, chunks), 1):
            values.update(found)
            if i % 50 == 0:
                print(f'Checked {i}/{len(chunks)} batches', flush=True)
    if bound >= 7 and not {3, -2} <= values:
        raise RuntimeError('Missing the norm-seven control x=3, x²-x+1=7')

    roots = {x for x in values if x != 0 and x**3+1 != 0}
    hits = []
    good_quadratics = set()
    for x in sorted(roots):
        quadratic = x*x-x+1
        if not all(p == 3 or e >= 3 for p, e in factorint(quadratic).items()):
            continue
        good_quadratics.add(quadratic)
        if all(e >= 3 for e in factorint(abs(x**3+1)).values()):
            hits.append((abs(x)**3, abs(x**3+1)))
    print('Quadratic values 3-full away from 3:', sorted(good_quadratics))
    print(f'{len(roots)} signed roots through filters, largest absolute root {max(map(abs, roots))}')
    print('Cubefull witnesses:', hits)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bound', type=int)
    parser.add_argument('gp', nargs='?', default='gp')
    args = parser.parse_args()
    check(args.bound, args.gp)
