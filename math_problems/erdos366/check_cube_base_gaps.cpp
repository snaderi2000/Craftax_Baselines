// c++ -O3 -std=c++17 -pthread check_cube_base_gaps.cpp -o /tmp/base-gaps
// /tmp/base-gaps --self-test
// /tmp/base-gaps 1000 4
// /tmp/base-gaps 10000 4 --fifth-powers
//
// If A*x^3 - B*y^3 = e, e = ±1, with A*C=x² and B*D=y², then
// C = e*x^5 modulo y³. Only divisors C of x² in that residue class matter.
// CubePartGaps.lean limits y for each positive d=x-y. Any positive pair
// found by the coefficient tests is itself cubefull on both sides.
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

using Word = std::uint64_t;
using Integer = unsigned __int128;
using Pair = std::pair<Integer, Integer>;

std::string decimal(Integer n) {
    std::string s;
    do {
        s.push_back(static_cast<char>('0' + n % 10));
        n /= 10;
    } while (n);
    std::reverse(s.begin(), s.end());
    return s;
}

template <class Emit>
void coefficients(Word x, Word y, Integer residue, Emit emit) {
    const Integer x2 = Integer(x)*x;
    const Integer x3 = x2*x;
    const Integer y3 = Integer(y)*y*y;
    for (int sign : {1, -1}) {
        const Integer r = sign == 1 ? residue : (residue ? y3-residue : 0);
        for (Integer c = r ? r : y3; c <= x2; c += y3) {
            if (x2 % c) continue;
            const Integer a = x2 / c;
            const Integer left = a*x3;
            const Integer right = sign == 1 ? left-1 : left+1;
            if (right == 0 || right % y3) continue;
            emit(a, right/y3, left, right);
        }
    }
}

struct Result {
    Word bases = 0;
    std::vector<Pair> hits;
};

Word floor_root(Word n) {
    Word low = 0, high = 1;
    while (high <= n/high) high *= 2;
    while (high-low > 1) {
        const Word middle = low+(high-low)/2;
        if (middle <= n/middle) low = middle;
        else high = middle;
    }
    return low;
}

void scan_gap(Word d, bool fifth_powers, Result& result) {
    const Word last = d == 1 ? 11 : fifth_powers ? floor_root(32*d*d*d-1) : 5*d*d-1;
    result.bases += last;
    const Integer d2 = Integer(d)*d;
    const Integer d3 = d2*d;
    for (Word y = 1; y <= last; ++y) {
        const Word x = y+d;
        const Integer y2 = Integer(y)*y;
        const Integer y3 = y2*y;
        const Integer x3 = Integer(x)*x*x;
        // B divides y², so B*y³ is at most y^5. The other side is at least x³.
        if (x3 > y2*y3+1) continue;
        // (y+d)^5 modulo y³. Both supported ranges keep x below 21,000,000.
        const Integer residue = (d3*(10*y2+5*Integer(d)*y+d2)) % y3;
        coefficients(x, y, residue, [&](Integer, Integer b, Integer left, Integer right) {
            if (y2 % b == 0)
                result.hits.emplace_back(std::min(left, right), std::max(left, right));
        });
    }
}

void self_test() {
    for (Word r : {1, 2, 17, 113, 2000, 5656854}) {
        if (floor_root(r*r-1) != r-1 || floor_root(r*r) != r || floor_root(r*r+1) != r)
            throw std::runtime_error("integer square-root boundary mismatch");
    }
    using Row = std::tuple<Integer, Integer, Integer, Integer>;
    for (Word x = 2; x <= 70; ++x) {
        for (Word y = 1; y < x; ++y) {
            const Word d = x-y;
            const Integer y3 = Integer(y)*y*y;
            const Integer x2 = Integer(x)*x;
            const Integer x5 = x2*x2*x;
            const Integer remainder = Integer(d)*d*d*(10*y*y+5*d*y+d*d) % y3;
            if (remainder != x5 % y3) throw std::runtime_error("binomial residue mismatch");
            std::vector<Row> exact, found;
            for (Word a = 1; a <= x2; ++a) {
                if (x2 % a) continue;
                const Integer left = a*x2*x;
                for (Integer right : {left-1, left+1})
                    if (right && right % y3 == 0) exact.emplace_back(a, right/y3, left, right);
            }
            coefficients(x, y, remainder, [&](Integer a, Integer b, Integer left, Integer right) {
                found.emplace_back(a,b,left,right);
            });
            std::sort(exact.begin(),exact.end());
            std::sort(found.begin(),found.end());
            if (found != exact) throw std::runtime_error("coefficient mismatch");
            if (x == 18 && y == 7 && !std::binary_search(found.begin(),found.end(),Row(1,17,5832,5831)))
                throw std::runtime_error("missing 18^3 - 17*7^3 = 1");
            if (x == 2 && y == 1 && !std::binary_search(found.begin(),found.end(),Row(1,9,8,9)))
                throw std::runtime_error("missing 8,9 with the opposite orientation");
        }
    }
    std::cout << "Exact coefficient and residue checks passed for all 1 <= y < x <= 70.\n";
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--self-test") {
        self_test();
        return 0;
    }
    const bool fifth_powers = argc == 4 && std::string(argv[3]) == "--fifth-powers";
    if (argc != 3 && !fifth_powers) return 1;
    const Word bound = std::stoull(argv[1]);
    const auto workers = std::stoul(argv[2]);
    if (bound < 1 || bound > (fifth_powers ? 10000u : 2000u) || workers < 1 || workers > 32) return 1;
    std::vector<Result> results(workers);
    std::atomic<Word> next(1);
    std::vector<std::thread> pool;
    for (unsigned i = 0; i < workers; ++i) {
        pool.emplace_back([&, i] {
            for (;;) {
                const Word d = next.fetch_add(1);
                if (d > bound) break;
                scan_gap(d, fifth_powers, results[i]);
            }
        });
    }
    for (auto& thread : pool) thread.join();
    Result total;
    for (const auto& result : results) {
        total.bases += result.bases;
        total.hits.insert(total.hits.end(),result.hits.begin(),result.hits.end());
    }
    std::sort(total.hits.begin(),total.hits.end());
    total.hits.erase(std::unique(total.hits.begin(),total.hits.end()),total.hits.end());
    for (auto [left,right] : total.hits)
        std::cout << "pair " << decimal(left) << ' ' << decimal(right) << '\n';
    std::cout << "region=" << (fifth_powers ? "fifth_power_gap_bound" : "general_gap_bound")
              << " max_base_gap=" << bound << " base_pairs=" << total.bases
              << " distinct_cubefull_pairs=" << total.hits.size() << '\n';
}
