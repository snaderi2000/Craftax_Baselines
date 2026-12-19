"""Search A*x^3 and B*y^3 for unit differences using exact rational convergents.

A is one of 16, 32, 81 and 243. Enumerate canonical cubefull B=b^4*c^5>A
with b,c coprime and squarefree. Let r=(B/A)^(1/3), Y be the denominator
bound, D=16*Y², and R=floor(D*r)/D. A unit difference gives

  |x/y - R| <= 1/(A*r²*y³) + 1/D < 1/(2*y²)  for 1 <= y <= Y.

Since x and y are coprime, Legendre's criterion makes x/y a convergent of
the rational R. All rounding, convergents and final equality tests use integers.
With B <= 10^24 and Y=10^60, 395661 coefficient pairs passed the
modular filters. None gave a unit difference in this denominator range.
"""
import argparse
import math
from concurrent.futures import ProcessPoolExecutor

from sympy import integer_nthroot


def allowed_roots(a, limit):
    allowed = bytearray([1]) * (limit + 1)
    prime = bytearray([1]) * (limit + 1)
    for p in range(2, limit + 1):
        if not prime[p]:
            continue
        if p*p <= limit:
            prime[p*p::p] = bytes(1 + (limit-p*p)//p)
        # If p divides B, the unit difference requires A to be a cube mod p.
        if a % p == 0 or (p % 3 == 1 and pow(a, (p-1)//3, p) != 1):
            allowed[p::p] = bytes(1 + (limit-p)//p)
        elif p*p <= limit:
            allowed[p*p::p*p] = bytes(1 + (limit-p*p)//(p*p))
    return [i for i in range(1, limit+1) if allowed[i]]


def convergent_hits(a, b, limit, scale):
    top = integer_nthroot(scale**3 * b // a, 3)[0]
    bottom = scale
    prev_x, x = 0, 1
    prev_y, y = 1, 0
    hits = []
    while bottom:
        digit, remainder = divmod(top, bottom)
        prev_y, y = y, digit*y + prev_y
        if y > limit:
            break
        prev_x, x = x, digit*x + prev_x
        if x and abs(a*x**3-b*y**3) == 1:
            hits.append((x, y))
        top, bottom = bottom, remainder
    return hits


def run_family(task):
    a, bound, limit = task
    scale = 16 * limit**2
    roots = allowed_roots(a, integer_nthroot(bound, 4)[0])
    tables = {}
    for modulus in (7, 9):
        first = {a*x**3 % modulus for x in range(modulus)}
        tables[modulus] = {b for b in range(modulus) if
                           any((b*y**3 + 1) % modulus in first for y in range(modulus))}
    # Taking both signs for x and y modulo m makes the +1 test sufficient.
    total = 0
    hits = []
    for c in roots:
        c5 = c**5
        if c5 > bound:
            break
        for b in roots:
            cofactor = b**4 * c5
            if cofactor > bound:
                break
            if cofactor <= a or math.gcd(b, c) != 1:
                continue
            if any(cofactor % m not in allowed for m, allowed in tables.items()):
                continue
            total += 1
            for x, y in convergent_hits(a, cofactor, limit, scale):
                hits.append((a, cofactor, x, y))
    return a, total, hits


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cofactor', type=int, default=10**24)
    parser.add_argument('--denominator', type=int, default=10**60)
    args = parser.parse_args()
    if min(args.cofactor, args.denominator) < 1:
        parser.error('Both bounds must be positive')
    if (18, 7) not in convergent_hits(1, 17, 7, 16*7**2):
        raise ValueError('Missing the 18^3-17*7^3=1 control at the denominator limit')
    if (1, 1) not in convergent_hits(16, 17, 7, 16*7**2):
        raise ValueError('Missing the opposite-sign unit difference')
    tasks = [(a, args.cofactor, args.denominator) for a in (16, 32, 81, 243)]
    with ProcessPoolExecutor(4) as pool:
        for a, count, hits in pool.map(run_family, tasks):
            print(f'A={a}, convergent searches={count}, cubefull witnesses={hits}', flush=True)
