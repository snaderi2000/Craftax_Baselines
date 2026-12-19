"""Search consecutive numbers p^i*u^3 and q^j*v^3, with i,j in {4,5}.

The two primes range independently up to the supplied bound. The cube base
on the side with the larger coefficient is at most the denominator bound.
The other cube base has no separate bound. Both orientations are checked.

For coefficients A < B, a unit difference implies that u/v is in lowest
terms and differs from (B/A)^(1/3) by at most 1/(A*v^3), since B/A > 1.
All coefficients here are at least 16. The exact convergent routine includes
the error of rational approximation to the cube root in its Legendre bound.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import repeat

from sympy import primerange

from check_convergents import convergent_hits


def possible_residues(modulus):
    cubes = {pow(x, 3, modulus) for x in range(modulus)}
    residues = [{a * x % modulus for x in cubes} for a in range(modulus)]
    return {(a, b) for a, left in enumerate(residues) for b, right in enumerate(residues)
            if any((t + 1) % modulus in right for t in left)}


def admissible_exponents(p, q, tables):
    # At a coefficient prime the other prime must be a cube. Both exponents
    # are coprime to three, and -1 is itself a cube.
    if p % 3 == 1 and pow(q, (p - 1) // 3, p) != 1:
        return
    if q % 3 == 1 and pow(p, (q - 1) // 3, q) != 1:
        return
    for i in (4, 5):
        for j in (4, 5):
            if all((p**i % m, q**j % m) in allowed for m, allowed in tables):
                yield i, j


def search_rows(rows, primes, limit, tables):
    scale = 16 * limit**2
    candidates = 0
    hits = []
    for index in rows:
        p = primes[index]
        for q in primes[index + 1:]:
            for i, j in admissible_exponents(p, q, tables):
                a, b = sorted((p**i, q**j))
                candidates += 1
                for u, v in convergent_hits(a, b, limit, scale):
                    if not (1 <= v <= limit and u > 0 and abs(a*u**3 - b*v**3) == 1):
                        raise ArithmeticError('Convergent verification failed')
                    hits.append((a, u, b, v))
    return candidates, hits


def check_controls():
    for a, b, limit, expected in ((1, 17, 7, (18, 7)), (16, 17, 1, (1, 1))):
        if expected not in convergent_hits(a, b, limit, 16*limit**2):
            raise ArithmeticError('Missing a signed unit difference at the denominator bound')
    # Cross-check the convergent engine with exhaustive roots, on synthetic
    # coefficients as well as the coefficients used for the full search.
    for a, b in ((16, 17), (31, 32), (80, 81), (16, 81), (32, 243), (81, 625)):
        limit = 20
        direct = {(u, v) for v in range(1, limit+1) for u in range(1, 101)
                  if abs(a*u**3 - b*v**3) == 1}
        if set(convergent_hits(a, b, limit, 16*limit**2)) != direct:
            raise ArithmeticError('The exact search disagrees with direct enumeration')


def small_unit_differences(primes, root_limit):
    """Identify coefficient pairs excluded at every height by binomial Thue uniqueness.

    Bennett's theorem gives at most one positive solution to |A*u³-B*v³|=1
    for fixed positive A,B. Here A=p or p². Its side is cubefull exactly when
    p divides u. One ordinary solution failing that test excludes the entire
    pair of coefficients. See Theorem 1.1 of Bennett (2001):
    https://personal.math.ubc.ca/~bennett/B-Crelle2.pdf
    """
    cubes = [u**3 for u in range(1, root_limit+1)]
    coefficients = [(p**e, p) for p in primes for e in (1, 2)]
    values = {a * cube for a, _ in coefficients for cube in cubes}
    starts = {n for n in values if n+1 in values}
    endpoints = starts | {n+1 for n in starts}
    del values
    representations = {}
    for a, p in coefficients:
        for u, cube in enumerate(cubes, 1):
            n = a * cube
            if n in endpoints:
                representations[n] = (a, p, u)
    excluded = set()
    hits = []
    for n in sorted(starts):
        a, p, u = representations[n]
        b, q, v = representations[n+1]
        if p == q or b*v**3 - a*u**3 != 1:
            raise ArithmeticError('Inconsistent unit-difference certificate')
        if u % p == 0 and v % q == 0:
            hits.append(n)
        else:
            excluded.add(tuple(sorted((a, b))))
    if len(excluded) + len(hits) != len(starts):
        raise ArithmeticError('Two positive solutions have the same reduced coefficients')
    return len(excluded), hits


def all_heights(primes, smaller_limit, tables, gp, workers):
    from check_product_cores import solve_batch

    prime_bases = {}
    total = 0
    for i, p in enumerate(primes):
        if p > smaller_limit:
            break
        for q in primes[i+1:]:
            total += 4
            for e, f in admissible_exponents(p, q, tables):
                prime_bases[p**(e-3), q**(f-3)] = (p, q)
    pairs = list(prime_bases)
    batches = [pairs[i:i+10] for i in range(0, len(pairs), 10)]
    print(f'Smaller prime <= {smaller_limit}; larger prime <= {primes[-1]}; '
          f'{total} coefficient pairs; {len(pairs)} surviving cubic Thue equations.', flush=True)
    controls = solve_batch(gp, [(1, 9), (1, 17)])
    if [-2, -1] not in controls[0][2] or [18, 7] not in controls[1][2]:
        raise ArithmeticError('Missing a known signed Thue solution')
    count = 0
    hits = []
    with ThreadPoolExecutor(workers) as pool:
        for i, rows in enumerate(pool.map(solve_batch, repeat(gp), batches), 1):
            for a, b, solutions in rows:
                p, q = prime_bases[a, b]
                for u, v in solutions:
                    if a*u**3-b*v**3 != 1:
                        raise ArithmeticError('Invalid Thue solution')
                    if u*v <= 0:
                        continue
                    count += 1
                    if u % p == 0 and v % q == 0:
                        hits.append(tuple(sorted((a*abs(u)**3, b*abs(v)**3))))
            if i % 10 == 0:
                print(f'Completed {i}/{len(batches)} batches.', flush=True)
    print(f'All {len(pairs)} equations completed; {count} positive unit differences; '
          f'cubefull pairs: {sorted(hits)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prime_bound', type=int)
    parser.add_argument('--denominator', type=int, default=10**60)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--small-roots', type=int, default=128,
                        help='Bound on both roots when finding all-height exclusions')
    parser.add_argument('--thue-smaller-prime', type=int,
                        help='Solve without a root bound for smaller primes through this value')
    parser.add_argument('--gp', default='gp', help='PARI/GP executable for the Thue search')
    args = parser.parse_args()
    if args.prime_bound < 3 or min(args.denominator, args.workers, args.small_roots) < 1:
        parser.error('Use a prime bound of at least 3 and positive search bounds and worker count')
    check_controls()
    primes = list(primerange(2, args.prime_bound + 1))
    tables = [(m, possible_residues(m)) for m in (7, 9)]
    if args.thue_smaller_prime is not None:
        if args.thue_smaller_prime < 2:
            parser.error('The smaller prime bound must be at least 2')
        all_heights(primes, args.thue_smaller_prime, tables, args.gp, args.workers)
        raise SystemExit(0)
    batches = [range(i, min(i+12, len(primes))) for i in range(0, len(primes), 12)]
    candidates = 0
    hits = []
    print(f'Primes through {args.prime_bound}: {len(primes)}; '
          f'coefficient pairs: {2*len(primes)*(len(primes)-1)}; '
          f'denominator bound: {args.denominator}', flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for count, found in pool.map(search_rows, batches, repeat(primes),
                                     repeat(args.denominator), repeat(tables)):
            candidates += count
            hits.extend(found)
    print(f'Exact continued-fraction searches: {candidates}; cubefull pairs: {sorted(hits)}')
    excluded, raw_hits = small_unit_differences(primes, args.small_roots)
    print(f'Raw cube bases up to {args.small_roots}: {excluded} coefficient pairs excluded '
          f'at every height by uniqueness; cubefull pairs: {raw_hits}')
