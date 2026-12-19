"""Check restrictions on consecutive cubefull numbers using Pell sequences.

Run `python check_pell_indices.py` to check all squarefree D from 2 to 10000,
where n(n+1) = D z². A certificate for a given D implies n > 10^digits for
that D at every positive index that could give a pair. See PellIndices.lean
for the divisibility proof, the squarefree-index reduction, and the result at D = 2.

To replay the independent index bound, build the optional C++ accelerator
with `c++ -O3 -std=c++17 pell_seed_scan.cpp -o /tmp/pell_seed_scan`, then run
`python check_pell_indices.py --indices 10000000 1000 --seed-sieve /tmp/pell_seed_scan`.
The Python implementation alone can replay smaller ranges with `--indices`.

Write (A+B√D)^m = X_m+Y_m√D, using the least positive norm-one unit with
B even. Then (n,z) = ((X_m-1)/2,Y_m/2). All candidates for this D occur:
(2n+1,2z) solves Pell, and the even-Y solutions form the full sequence if
B of the usual fundamental solution is even, or its even powers otherwise.
In the latter case D is odd, A is even, and odd powers have odd Y modulo 2.

For odd p | D, cubefullness requires p | Y_m. Expansion modulo p gives
Y_m = m A^(m-1) B mod p, hence p | m if p does not divide B. At 2,
v2(Y_m) = v2(B) + v2(m), from the odd-power expansion and Y_(2j)=2 X_j Y_j.
If D is odd then 4 | B by the norm equation modulo 8. These facts give
seed_index(). For an odd p outside D, if p | Y_g but p² does not divide
Y_g, every successful multiple m=gk must have p | k. Indeed,
Y_m = k X_g^(k-1) Y_g mod p², p does not divide X_g, and the exponent of
p in n(n+1) is even and at least three. Verification uses this implication
only for divisors g of the previously forced squarefree index.

In fact the search can restrict to squarefree indices in EVERY field. For
an odd p outside D, let r be the least positive j with Y_j = 0 mod p. It
is the order of the unit modulo scalar units, and p | Y_j iff r | j. For
split p the norm-one group has order p-1, for inert p it has order p+1.
In particular gcd(p,r)=1. Suppose m is successful and s is its radical.
The seed still divides s. If p outside 2D divides Y_s just once, then the
lifting congruence forces p | m/s, so p | s. As r | s and p does not divide
r, we have r | s/p. Lifting once from s/p to s gives p² | Y_s, a
contradiction. Thus the product at s is cubefull, as are its two coprime
factors. Equivalently, start at the seed and repeatedly adjoin an odd prime
whose exponent in the current Y is one and which does not divide D. Such
a prime is new by the same rank argument. If any successful index exists,
each update divides it, so the process terminates at a successful index
which divides all the others. A finite run lacking a bad prime in its
search list cannot certify success. Full factorization or another proof of
cubefullness would be needed in that case.
"""
import argparse
from functools import cache
from math import gcd, isqrt, prod
import subprocess
from typing import NamedTuple


# Additional prime divisors found by trial division, modular searches and ECM.
# Every hint is rechecked for primality and its exact divisibility in Y_g.
HINTS = {
    17: 79153, 62: 36457, 257: 10630549, 1294: 14931467, 1299: 33773,
    1897: 2005943, 2678: 124513, 3426: 528137, 5006: 106103, 5178: 592019,
    5182: 264283, 5393: 1896505178021348827, 6114: 176371049, 7465: 889829,
    7906: 9963030689, 8318: 1225242593, 9497: 56983, 9665: 274407241,
    9806: 1130317, 9995: 334932692998441, 9998: 34983001,
    2023153: 26252957, 2707514: 223829,
}

# Lucas primality certificates for the only hints too large for quick trial division.
# Each row supplies a base of full order and the complete factorization of p-1.
LUCAS_CERTIFICATES = {
    1896505178021348827: (11, (2, 3, 31, 37, 15973, 109049, 158209)),
    334932692998441: (7, (2, 2, 2, 3, 5, 601, 1999, 2323213)),
}


def trial_factors(n):
    factors = []
    p = 2
    while p*p <= n:
        while n % p == 0:
            factors.append(p)
            n //= p
        p = 3 if p == 2 else p + 2
    if n > 1:
        factors.append(n)
    return factors


@cache
def prime(p):
    if p not in LUCAS_CERTIFICATES:
        return p >= 2 and trial_factors(p) == [p]
    a, factors = LUCAS_CERTIFICATES[p]
    return (prod(factors) == p-1 and all(prime(q) for q in factors)
            and pow(a, p-1, p) == 1
            and all(gcd(pow(a, (p-1)//q, p) - 1, p) == 1 for q in set(factors)))


def fundamental_unit(d, modulus=None):
    """First period of the continued fraction of √d. Optionally return residues."""
    root = isqrt(d)
    if d <= 1 or root*root == d:
        raise ValueError('expected a nonsquare radicand greater than one')
    if modulus is not None and modulus % 2:
        raise ValueError('the modulus must retain parity')
    shift, denominator, a = 0, 1, root
    x_prev, x, y_prev, y = 0, 1, 1, 0
    period = 0
    while True:
        x_prev, x = x, a*x + x_prev
        y_prev, y = y, a*y + y_prev
        if modulus is not None:
            x %= modulus
            y %= modulus
        period += 1
        shift = denominator*a - shift
        denominator = (d-shift*shift)//denominator
        a = (root+shift)//denominator
        if a == 2*root:
            break
    # An odd period first gives norm -1. An odd y requires another squaring.
    if period % 2:
        x, y = x*x+d*y*y, 2*x*y
    if y % 2:
        x, y = x*x+d*y*y, 2*x*y
    if modulus is not None:
        return x % modulus, y % modulus
    if x*x-d*y*y != 1 or x % 2 != 1 or y % 2:
        raise ArithmeticError(f'invalid fundamental unit for {d}')
    return x, y


def coefficients(d, x, y, index, modulus):
    a, b = 1, 0
    x %= modulus
    y %= modulus
    while index:
        if index % 2:
            a, b = (a*x+d*b*y) % modulus, (a*y+b*x) % modulus
        index //= 2
        x, y = (x*x+d*y*y) % modulus, 2*x*y % modulus
    return a, b


def seed_index(d, factors, y):
    dyadic = 1 if y % (4 if d % 2 == 0 else 8) == 0 else 2
    return dyadic * prod(p for p in factors if p != 2 and y % p != 0)


class Step(NamedTuple):
    divisor: int
    prime: int


def check_step(d, x, y, index, step):
    g, p = step
    if not (g > 0 and index % g == 0 and gcd(p, 2*d*index) == 1 and prime(p)):
        return False
    a, b = coefficients(d, x, y, g, p*p)
    return a % p != 0 and b % p == 0 and b != 0


def find_steps(d, x, y, initial, threshold, primes):
    index, steps = initial, []
    periods = {}
    for cutoff in (500, 5000, 20000):
        candidates = ([HINTS[d]] if d in HINTS else []) + [p for p in primes if p <= cutoff]
        while index < threshold:
            old_index = index
            for p in candidates:
                if index % p == 0 or d % p == 0:
                    continue
                if p not in periods:
                    symbol = 1 if pow(d, (p-1)//2, p) == 1 else -1
                    periods[p] = (p-symbol)//2
                # The order modulo scalar units divides (p-symbol)/2. This is
                # used to find divisors to try. check_step verifies each one.
                step = Step(gcd(index, periods[p]), p)
                if check_step(d, x, y, index, step):
                    steps.append(step)
                    index *= p
                    if index >= threshold:
                        break
            if old_index == index:
                break
        if index >= threshold:
            break
    return steps


def bits_needed(digits):
    # For b >= 10 ceil((digits+1)/3), 2^b > 10^(digits+1).
    return 10*((digits+3)//3)


def verify(d, factors, x, y, steps, digits):
    if prod(factors) != d or len(set(factors)) != len(factors) or not all(map(prime, factors)):
        raise ArithmeticError(f'invalid squarefree factorization for {d}')
    index = seed_index(d, factors, y)
    first_product = d*(y//2)**2
    if any(first_product % p != 0 or first_product % (p**3) == 0 for p in trial_factors(index)):
        raise ArithmeticError(f'invalid seed obstruction for D={d}')
    for step in steps:
        if not check_step(d, x, y, index, step):
            raise ArithmeticError(f'invalid step for D={d}, L={index}, {step}')
        index *= step.prime
    # X_m >= A^m >= 2^(m floor(log2 A)), while 2n+1 = X_m.
    return index * (x.bit_length()-1) >= bits_needed(digits)


# The 21 entries of list L1 in Andreas Reinhart's paper. Each prime invalidates
# the smallest index allowed by the ramified primes and parity for that D.
# https://imsc.uni-graz.at/reinhart/mordell.pdf
EXCEPTIONAL_PRIMES = {
    46: 3, 430: 3, 1817: 13, 58254: 163, 209991: 5, 1752299: 5,
    3124318: 53, 4099215: 701, 5374184665: 3, 6459560882: 10794723847,
    16466394154: 3, 20565608894: 3, 25666082990: 3, 117477414815: 3,
    125854178626: 7, 1004569189366: 3, 1188580642033: 3,
    15826129757609: 3, 18803675974841: 3, 20256129307923: 7,
    39028039587479: 5,
}


def check_exceptional_seeds():
    small = [p for p in range(3, 200, 2) if prime(p)]
    extra = {58254: [1193], 3124318: [739], 4099215: [1433]}
    for d, first in EXCEPTIONAL_PRIMES.items():
        candidates = list(dict.fromkeys([first, *small, *extra.get(d, [])]))
        modulus = 8*d*prod(p*p for p in candidates)
        x, y = fundamental_unit(d, modulus)
        initial = seed_index(d, trial_factors(d), y)
        if y % d or initial not in (1, 2) or not check_step(d, x, y, initial, Step(initial, first)):
            raise ArithmeticError(f'failed exceptional seed check for D={d}')
        index = initial
        while index <= 1000:
            p = next((p for p in candidates if check_step(d, x, y, index, Step(index, p))), None)
            if p is None:
                raise ArithmeticError(f'no further certificate for D={d} at index {index}')
            index *= p
    print(f'All {len(EXCEPTIONAL_PRIMES)} exceptional fields force index > 1000 at every height.')


def squarefree_count(limit):
    # Mobius inversion counts squarefree integers, including 1.
    count = 0
    for k in range(1, isqrt(limit)+1):
        factors = trial_factors(k)
        if len(factors) == len(set(factors)):
            count += (-1)**len(factors) * (limit//(k*k))
    return count - 1


def small_seed_fields(limit, cap, executable):
    if executable:
        result = subprocess.run([executable, str(limit), str(cap)], capture_output=True,
                                check=True, text=True)
        lines = result.stdout.splitlines()
        if not lines or lines[-1] != f'total {squarefree_count(limit)}':
            raise ArithmeticError('incomplete squarefree field scan')
        fields = [tuple(map(int, line.split())) for line in lines[:-1]]
        if any(not (2 <= d <= limit and 1 <= seed <= cap) for d, seed in fields):
            raise ArithmeticError('invalid field or seed in scan')
        if [d for d, _ in fields] != sorted({d for d, _ in fields}):
            raise ArithmeticError('duplicate or out-of-order field')
        return fields
    squarefree = bytearray([1]) * (limit+1)
    for k in range(2, isqrt(limit)+1):
        squarefree[k*k::k*k] = bytes(limit//(k*k))
    fields = []
    for d in range(2, limit+1):
        if squarefree[d]:
            _, y = fundamental_unit(d, 8*d)
            odd_part = d if d % 2 else d//2
            dyadic = 1 if y % (4 if d % 2 == 0 else 8) == 0 else 2
            seed = dyadic * (odd_part//gcd(odd_part, y))
            if seed <= cap:
                fields.append((d, seed))
    return fields


def check_index_range(limit, cap, executable, primes):
    fields = small_seed_fields(limit, cap, executable)
    missing = []
    for d, initial in fields:
        factors = trial_factors(d)
        x, y = fundamental_unit(d)
        if len(set(factors)) != len(factors) or initial != seed_index(d, factors, y):
            raise ArithmeticError(f'incorrect initial divisor for D={d}')
        steps = find_steps(d, x, y, initial, cap+1, primes)
        index = initial
        for step in steps:
            if not check_step(d, x, y, index, step):
                raise ArithmeticError(f'invalid index step for D={d}: {step}')
            index *= step.prime
        if index <= cap:
            missing.append(d)
    count = squarefree_count(limit)
    print(f'{len(fields)} of {count} squarefree D in [2, {limit}] had an initial divisor <= {cap}.')
    print(f'{count-len(missing)}/{count} force the squarefree radical of the Pell index > {cap} at every height.')
    if missing:
        print('No index certificate for', *missing)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--max-d', type=int, default=10000)
    parser.add_argument('--digits', type=int, default=1000000)
    parser.add_argument('--exceptional', action='store_true',
                        help='also check indices through 1000 in Reinhart’s 21 fields')
    parser.add_argument('--indices', type=int, nargs=2, metavar=('MAX_D', 'MAX_INDEX'),
                        help='also exclude positive indices through MAX_INDEX for D up to MAX_D')
    parser.add_argument('--seed-sieve', help='optional compiled pell_seed_scan executable')
    args = parser.parse_args()
    if args.max_d < 2 or args.digits < 1:
        parser.error('expected --max-d >= 2 and --digits >= 1')
    if args.seed_sieve and not args.indices:
        parser.error('--seed-sieve is used with --indices')
    if args.indices and (args.indices[0] < 2 or args.indices[1] < 1):
        parser.error('expected --indices MAX_D >= 2 and MAX_INDEX >= 1')
    primes = [p for p in range(3, 20001, 2) if prime(p)]
    total, covered, longest, uncovered = 0, 0, 0, []
    for d in range(2, args.max_d+1):
        factors = trial_factors(d)
        if len(factors) != len(set(factors)):
            continue
        total += 1
        x, y = fundamental_unit(d)
        initial = seed_index(d, factors, y)
        bits = x.bit_length()-1
        threshold = (bits_needed(args.digits)+bits-1)//bits
        steps = find_steps(d, x, y, initial, threshold, primes)
        longest = max(longest, len(steps))
        if verify(d, factors, x, y, steps, args.digits):
            covered += 1
        else:
            uncovered.append(d)
    print(f'{covered}/{total} squarefree D in [2, {args.max_d}] force n > 10^{args.digits}.')
    print(f'Longest certificate used {longest} additional primes.')
    if uncovered:
        print('No certificate at this bound for', *uncovered)
    if args.exceptional:
        check_exceptional_seeds()
    if args.indices:
        check_index_range(*args.indices, args.seed_sieve, primes)


if __name__ == '__main__':
    main()
