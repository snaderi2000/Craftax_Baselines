"""Count the unit exponents surviving at 9, 31 and 43 in RayObstruction.lean."""
from collections import Counter
from fractions import Fraction
from itertools import product


def mul9(x, y):
    a, b, c = x
    d, e, f = y
    return ((a*d + 2*b*f + 2*c*e) % 9, (a*e + b*d + 2*c*f) % 9,
            (a*f + b*e + c*d) % 9)


def norm9(x):
    a, b, c = x
    return (a**3 + 2*b**3 + 4*c**3 - 6*a*b*c) % 9


def modulo_nine():
    elements = list(product(range(9), repeat=3))
    # Include nonunits. The exponent tests follow directly from the coefficient identity.
    cubes = {mul9(g, mul9(g, g)) for g in elements}
    counts = Counter()
    for pi in elements:
        if norm9(pi) != 8:
            continue
        allowed = set()
        for j in range(3):
            if any(a == 1 and c == 0 for a, b, c in (mul9(pi, g) for g in cubes)):
                allowed.add(j)
            pi = mul9(pi, (-1, 1, 0))
        counts[frozenset(allowed)] += 1
    return counts


def split_counts(q):
    roots = [r for r in range(q) if r**3 % q == 2]
    if len(roots) != 3:
        raise ValueError('Expected a completely split prime')

    def character(x):
        return pow(x % q, (q - 1) // 3, q)

    chars = {character(x) for x in range(1, q)}
    lines = [tuple(character(1+t*r) for r in roots) for t in range(q)]
    counts = Counter()
    for triple in product(chars, repeat=3):
        allowed = set()
        for j in range(3):
            target = tuple(z * character((r-1)**j) % q for z, r in zip(triple, roots))
            if any(all(x == 0 or x == y for x, y in zip(line, target)) for line in lines):
                allowed.add(j)
        counts[frozenset(allowed)] += 1
    return counts


if __name__ == '__main__':
    tables = [modulo_nine(), split_counts(31), split_counts(43)]
    for modulus, counts in zip((9, 31, 43), tables):
        print(modulus, {tuple(sorted(s)): n for s, n in counts.items()})
    excluded = total = 0
    for (a, i), (b, j), (c, k) in product(*(table.items() for table in tables)):
        total += i*j*k
        if not a & b & c:
            excluded += i*j*k
    print('Fraction with no common exponent:', Fraction(excluded, total))
