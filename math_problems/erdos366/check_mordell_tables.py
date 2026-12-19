"""Check Bennett and Ghadermarzi's 20 published integral-point tables.

Download the PDFs linked at https://personal.math.ubc.ca/~bennett/BeGa-data.html
into one directory and pass its path as the argument. Original filenames and
mordell-00.pdf through mordell-19.pdf in index-page order are both supported.

For m = a*x³ and its neighbor t = d*y², put U = a*d*x and V = a*d²*y.
Then V² = U³ + k with k = (t-m)*a²*d³, U³ = |k|*m and V² = |k|*t.
This checks every listed positive consecutive pair recovered by this map.

The positive-k files list 1,336,138 curves with solutions. Table 1 in the
2015 paper reports 1,332,934. The negative-k files and Table 2 agree on
834,604 curves. The result below refers to the actual data files.
"""
import argparse
import re
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from sympy import factorint


STREAM = re.compile(rb'^stream\r?\n(.*?)\nendstream', re.S | re.M)
TEXT = re.compile(rb'BT(.*?)ET', re.S)
FRAGMENT = re.compile(rb'\(([^()]*)\)')
ROW = re.compile(rb'^(-?\d+)\s+(\d+)\s+(?=\[)')
POINT = re.compile(rb'\[(-?\d+),(-?\d+)\]')


def rows(path):
    data = path.read_bytes()
    pending = []
    text_pages = 0
    stream_count = 0
    for match in STREAM.finditer(data):
        stream_count += 1
        # The compressed data can itself end in a carriage return. Leave it
        # intact. zlib tolerates any trailing CR from a PDF line terminator.
        stream = zlib.decompress(match[1])
        if not TEXT.search(stream):
            continue
        text_pages += 1
        for block in TEXT.finditer(stream):
            line = b' '.join(FRAGMENT.findall(block[1])).strip()
            if line.startswith(b'['):
                if not pending:
                    raise ValueError(f'{path}: unexpected continuation')
            else:
                if pending:
                    yield b' '.join(pending)
                pending = []
            pending.append(line)
    if pending:
        yield b' '.join(pending)
    if stream_count != data.count(b'endstream') or text_pages != len(re.findall(rb'/Type\s*/Page\b', data)):
        raise ValueError(f'{path}: unaccounted PDF stream or page')


def check_file(item):
    directory, index = item
    band = index % 10
    sign = -1 if index < 10 else 1
    marks = ['0', '10^6', *(f'{n}*10^6' for n in range(2, 10)), '10^7']
    path = directory / f'{marks[band]}-{marks[band+1]}{"n" if sign > 0 else ""}.pdf'
    if not path.exists():
        path = directory / f'mordell-{index:02}.pdf'
    previous = band * 10**6
    nrows = npoints = 0
    neighbors = set()
    for row in rows(path):
        match = ROW.match(row)
        if not match:
            raise ValueError(f'{path}: malformed row {row[:100]}')
        k, count = map(int, match.groups())
        if not previous < k * sign <= (band + 1) * 10**6:
            raise ValueError(f'{path}: coefficient out of order at {k}')
        previous = k * sign
        point_text = row[match.end():]
        points = [(int(x), int(y)) for x, y in POINT.findall(point_text)]
        if len(points) != count or len(set(points)) != count or POINT.sub(b'', point_text).strip():
            raise ValueError(f'{path}: malformed list of points at {k}')
        if set(points) != {(x, -y) for x, y in points}:
            raise ValueError(f'{path}: missing a signed solution at {k}')
        for x, y in points:
            cube = x**3
            if y*y != cube + k:
                raise ValueError(f'{path}: invalid point {x}, {y} at {k}')
            if x > 0 and y > 0 and cube % abs(k) == 0:
                neighbors.add(min(y*y, cube) // abs(k))
        nrows += 1
        npoints += count
    return nrows, npoints, neighbors


def cubefull(n):
    return all(e >= 3 for e in factorint(n).values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    pairs = set()
    nrows = npoints = 0
    with ProcessPoolExecutor(4) as pool:
        for curves, points, neighbors in pool.map(check_file, [(args.directory, i) for i in range(20)]):
            pairs.update(neighbors)
            nrows += curves
            npoints += points
    if not {8, 12167} <= pairs:
        raise ValueError('Missing a known consecutive pair')
    hits = [n for n in sorted(pairs) if cubefull(n) and cubefull(n+1)]
    print(f'{nrows} curves, {npoints} signed points, {len(pairs)} distinct positive pairs')
    print(f'Largest lower endpoint {max(pairs)}, cubefull witnesses {hits}')


if __name__ == '__main__':
    main()
