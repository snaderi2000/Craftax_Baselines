// Search all positive s <= S for cubefull neighbors of s^3. Requires GMP.
// Build with g++ -O3 -std=c++17 check_cube_neighbors.cpp -lgmpxx -lgmp -o cube_scan.
// For either sign let L=s+1 or s-1 be the linear factor. The quadratic factor
// Q is L²-3L+3 or L²+3L+3. Their gcd divides 3. If 3 divides L, Q contains
// exactly one factor of 3. Thus L is cubefull, or L=9m with 3 not dividing
// the cubefull m. The exact coprime-factor tests are in CubeNeighbors.lean.
// At S=10^19 the search generated 9,718,457 cubefull m and 11,965,145
// distinct L. All 23,930,288 oriented cases were eliminated.
#include <gmpxx.h>
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using Word = std::uint64_t;
using Wide = unsigned __int128;

mpz_class integer(Wide value) {
    const Word words[] = {Word(value), Word(value >> 64)};
    mpz_class n;
    mpz_import(n.get_mpz_t(), 2, -1, sizeof(Word), 0, 0, words);
    return n;
}

Word root(Word n, unsigned e) {
    const mpz_class z = integer(n);
    mpz_class r;
    mpz_root(r.get_mpz_t(), z.get_mpz_t(), e);
    return r.get_ui();
}

struct Candidate {
    Word s;
    int sign;
    mpz_class quadratic;
};

class Search {
    Word limit;
    mpz_class primorial;
    std::vector<Candidate> batch;
    Word cubefull = 0, linear = 0, tested = 0, survivors = 0, possible = 0;

    bool possibly_full(const mpz_class& n, const mpz_class& remainder) const {
        const mpz_class small = gcd(n, remainder);
        const mpz_class cube = small*small*small;
        if (!mpz_divisible_p(n.get_mpz_t(), cube.get_mpz_t())) return false;
        mpz_class left = n;
        mpz_class common = small;
        while (common > 1) {
            mpz_divexact(left.get_mpz_t(), left.get_mpz_t(), common.get_mpz_t());
            common = gcd(left, common);
        }
        if (left == 1) return true;
        // Two distinct primes beyond the cutoff, both cubed, exceed n.
        // Any full residual is therefore a single prime to exponent >= 3.
        // Return a conservative candidate for exact factoring if it passes.
        if (!mpz_perfect_power_p(left.get_mpz_t())) return false;
        mpz_class base;
        unsigned long bits = mpz_sizeinbase(left.get_mpz_t(), 2);
        for (unsigned long e = 3; e <= bits; ++e) {
            if (mpz_root(base.get_mpz_t(), left.get_mpz_t(), e)) return true;
        }
        return false;
    }

    void flush() {
        if (batch.empty()) return;
        std::vector<std::vector<mpz_class>> tree(1);
        for (const auto& c : batch) tree.back().push_back(c.quadratic);
        while (tree.back().size() > 1) {
            const auto& previous = tree.back();
            std::vector<mpz_class> next;
            for (std::size_t i = 0; i < previous.size(); i += 2) {
                next.push_back(previous[i]);
                if (i + 1 < previous.size()) next.back() *= previous[i+1];
            }
            tree.push_back(std::move(next));
        }
        std::vector<mpz_class> residues{primorial % tree.back()[0]};
        for (std::size_t level = tree.size()-1; level > 0; --level) {
            const auto& children = tree[level-1];
            std::vector<mpz_class> next(children.size());
            for (std::size_t i = 0; i < children.size(); ++i)
                next[i] = residues[i/2] % children[i];
            residues = std::move(next);
        }
        for (std::size_t i = 0; i < batch.size(); ++i) {
            if (!possibly_full(batch[i].quadratic, residues[i])) continue;
            ++possible;
            std::cout << "candidate s=" << batch[i].s << " sign=" << batch[i].sign
                      << " normalized quadratic=" << batch[i].quadratic << std::endl;
        }
        batch.clear();
    }

    void test(Word s, int sign, Wide q) {
        if (s == 0 || s > limit || (s == 1 && sign < 0)) return;
        ++tested;
        if (q % 3 == 0) q /= 3;
        for (Word p : {7,13,19,31,37,43,61,67,73,79,97}) {
            if (q % p == 0 && q % (p*p*p) != 0) return;
        }
        ++survivors;
        batch.push_back({s, sign, integer(q)});
        if (batch.size() == 2048) flush();
    }

    void linear_factor(Word l) {
        ++linear;
        Wide square = Wide(l)*l;
        if (l < limit) test(l+1, -1, square + Wide(3)*l + 3);
        if (l >= 2) test(l-1, 1, square + 3 - Wide(3)*l);
    }

public:
    explicit Search(Word bound) : limit(bound) {
        if (bound < 2 || bound > 10000000000000000000ULL)
            throw std::invalid_argument("choose a root bound between 2 and 10^19");
        // (floor(cuberoot(S))+2)^6 > S^2+S+1, the maximum possible quadratic.
        Word cutoff = root(limit, 3) + 2;
        mpz_primorial_ui(primorial.get_mpz_t(), cutoff);
        mpz_class p = integer(cutoff);
        mpz_nextprime(p.get_mpz_t(), p.get_mpz_t());
        auto control = [this](const mpz_class& value, bool expected) {
            if (possibly_full(value, primorial % value) != expected)
                throw std::logic_error("perfect-power or small-prime control failed");
        };
        control(1, true);
        control(8*p*p*p, true);
        control(p*p*p*p, true);
        control(4*p*p*p, false);
        control(p*p, false);
    }

    void run() {
        const Word max_l = limit + 1;
        const Word max_b = root(max_l, 4);
        std::vector<bool> squarefree(max_b+1, true);
        for (Word p = 2; p*p <= max_b; ++p)
            for (Word m = p*p; m <= max_b; m += p*p) squarefree[m] = false;
        // Unique cubefull representation a^3 b^4 c^5 with b,c coprime squarefree.
        const Word max_c = root(max_l, 5);
        for (Word c = 1; c <= max_c; ++c) {
            if (!squarefree[c]) continue;
            Word c5 = c*c*c*c*c;
            Word bound_b = root(max_l/c5, 4);
            for (Word b = 1; b <= bound_b; ++b) {
                if (!squarefree[b] || std::gcd(b,c) != 1) continue;
                Word base = b*b*b*b*c5;
                Word bound_a = root(max_l/base, 3);
                for (Word a = 1; a <= bound_a; ++a) {
                    Word m = a*a*a*base;
                    ++cubefull;
                    linear_factor(m);
                    // The one additional possible exponent for the prime 3 in L is 2.
                    if (m % 3 != 0 && m <= max_l/9) linear_factor(9*m);
                }
            }
        }
        flush();
        std::cout << "S=" << limit << " cubefull values=" << cubefull
                  << " distinct linear factors=" << linear << " oriented candidates=" << tested
                  << " after small primes=" << survivors << " requiring factoring=" << possible << '\n';
    }
};

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: cube_scan ROOT_BOUND\n";
        return 2;
    }
    Search(std::stoull(argv[1])).run();
}
