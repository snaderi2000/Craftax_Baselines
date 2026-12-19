"""Check both signs of A*(y+d)^3 - (A+h)*y^3 = 1 or -1.

For fixed positive gaps h,d the Lean lemma in CubePartGaps.lean proves that
g=3*y²+3*d*y+d² divides h²*d⁶+27. Recover 2*y+d from (4*g-d²)/3 and recover
A from (h*y³ ± 1)/(d*g). No bound on A or y is needed. If h and d have a
common prime it divides the left side, so that case cannot occur.

For canonical cube-free coefficients an adjacent cubefull pair would have
both gaps positive: equal coefficients force two positive cubes; equal bases
force both bases to be 1; a smaller coefficient and smaller base differ from
the other endpoint by more than 1.
"""
import argparse
import ast
import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import repeat
from math import gcd, isqrt, prod

from sympy import factorint, isprime


GP_FUNCTION = """
gaprow(h,d)={
  my(n=h^2*d^6+27, f=factorint(n), ds, g, w, t, y, numerator, a, result=List());
  if(factorback(f)!=n || !vecprod(vector(matsize(f)[1],i,isprime(f[i,1]))),
     error("uncertified factorization"));
  ds=divisors(f);
  for(i=1,#ds,
    g=ds[i]; w=4*g-d^2;
    if(w<=3*d^2 || w%3, next());
    if(!issquare(w/3,&t), next());
    if((t-d)%2, next());
    y=(t-d)/2;
    forstep(e=-1,1,2,
      numerator=h*y^3+e;
      if(numerator<=0 || numerator%(d*g), next());
      a=numerator/(d*g);
      listput(result,[h,d,a,y,e])));
  return(Vec(result))
};
gapbatch(h,dmax)={
  my(count=0, rows=List());
  for(d=1,dmax, if(gcd(h,d)==1,
      count++; foreach(gaprow(h,d),row,listput(rows,row))));
  print([h,count,Vec(rows)])
};
"""


def run_batch(gp, heights, dmax):
    commands = GP_FUNCTION + ''.join(f'gapbatch({h},{dmax})\n' for h in heights)
    proc = subprocess.run([gp, '-fq', '-s', '64000000'], input=commands, text=True,
                          capture_output=True, check=True)
    if proc.stderr.strip():
        raise ArithmeticError(proc.stderr[-2000:])
    rows = [ast.literal_eval(line) for line in proc.stdout.splitlines()]
    if [row[0] for row in rows] != list(heights):
        raise ArithmeticError('PARI did not complete every coefficient gap')
    for h, count, solutions in rows:
        if count != sum(gcd(h, d) == 1 for d in range(1, dmax+1)):
            raise ArithmeticError('Missing a coprime pair of gaps')
        for hh, d, a, y, e in solutions:
            if (hh != h or not 1 <= d <= dmax or min(a, y) <= 0 or abs(e) != 1
                    or a*(y+d)**3-(a+h)*y**3 != e):
                raise ArithmeticError('Invalid positive solution')
    return rows


def direct(h, d):
    result = set()
    for y in range(1, isqrt((h*h*d**6+27)//3)+1):
        difference = (y+d)**3-y**3
        for e in (-1, 1):
            a, remainder = divmod(h*y**3+e, difference)
            if a > 0 and remainder == 0:
                result.add((h, d, a, y, e))
    return result


def check_controls(gp):
    rows = run_batch(gp, range(1, 9), 8)
    actual = {tuple(row) for _, _, solutions in rows for row in solutions}
    expected = set().union(*(direct(h, d) for h in range(1, 9) for d in range(1, 9)))
    if actual != expected or (8, 1, 1, 1, -1) not in actual:
        raise ArithmeticError('The divisor enumeration disagrees with direct enumeration')
    rows = run_batch(gp, [16], 11)
    if [16, 11, 1, 7, 1] not in rows[0][2]:
        raise ArithmeticError('The method missed 18³−17·7³=1')


def analyze(a, base):
    factors = factorint(a)
    if prod(p**e for p, e in factors.items()) != a or not all(isprime(p) for p in factors):
        raise ArithmeticError('Invalid coefficient factorization')
    cubefree = all(e < 3 for e in factors.values())
    full = all(e >= 3 or base % p == 0 for p, e in factors.items())
    return cubefree, full


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('coefficient_gap', type=int)
    parser.add_argument('base_gap', type=int)
    parser.add_argument('--gp', default='gp')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if min(args.coefficient_gap, args.base_gap, args.workers) < 1:
        parser.error('Both gaps and the worker count must be positive')
    check_controls(args.gp)
    groups = [range(start, min(start+6, args.coefficient_gap+1))
              for start in range(1, args.coefficient_gap+1, 6)]
    total = raw = canonical = largest = 0
    hits = set()
    print(f'coefficient_gap_max={args.coefficient_gap} base_gap_max={args.base_gap}', flush=True)
    with ThreadPoolExecutor(args.workers) as pool:
        for index, rows in enumerate(pool.map(run_batch, repeat(args.gp), groups,
                                               repeat(args.base_gap)), 1):
            for _, count, solutions in rows:
                total += count
                for h, d, a, y, _ in solutions:
                    raw += 1
                    left_free, left_full = analyze(a, y+d)
                    right_free, right_full = analyze(a+h, y)
                    n = min(a*(y+d)**3, (a+h)*y**3)
                    if left_free and right_free:
                        canonical += 1
                        largest = max(largest, n)
                    if left_full and right_full:
                        hits.add(n)
            if index % 25 == 0:
                print(f'completed_groups={index}/{len(groups)}', flush=True)
    print(f'coprime_gap_pairs={total} positive_representations={raw} '
          f'canonical_representations={canonical} largest_canonical_lower_endpoint={largest} '
          f'cubefull_pairs={sorted(hits)}')
