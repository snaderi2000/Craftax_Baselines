// c++ -O3 -std=c++17 check_cubefull_pairs.cpp -o /tmp/cubefull-pairs
// /tmp/cubefull-pairs --self-test
// /tmp/cubefull-pairs 27
// /tmp/cubefull-pairs --upper-square 26
//
// Enumerate all positive cubefull integers up to 10^exponent + 1. There is
// exactly one representation a^3 b^4 c^5 with b,c coprime and squarefree:
// an exponent congruent to 1 or 2 modulo 3 contributes one factor of 4 or 5
// respectively in its prime's exponent. The remaining exponent is a multiple
// of 3. The base a can share primes with either b or c.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using Word = std::uint64_t;
using Integer = unsigned __int128;

std::string decimal(Integer n) {
    std::string digits;
    do {
        digits.push_back(static_cast<char>('0' + n % 10));
        n /= 10;
    } while (n != 0);
    std::reverse(digits.begin(), digits.end());
    return digits;
}

Integer power(Word base, unsigned exponent) {
    Integer value = 1;
    for (unsigned i = 0; i < exponent; ++i) value *= base;
    return value;
}

Word integer_root(Integer n, unsigned degree) {
    const double approximate = static_cast<double>(n);
    Word root = degree == 3 ? std::cbrt(approximate) : std::pow(approximate, 1.0 / degree);
    while (power(root + 1, degree) <= n) ++root;
    while (power(root, degree) > n) --root;
    return root;
}

struct Family {
    Integer coefficient;
    Word last_base;
};

std::vector<Family> families(Integer limit) {
    const Word max_b = integer_root(limit, 4);
    const Word max_c = integer_root(limit, 5);
    std::vector<bool> squarefree(max_b + 1, true);
    for (Word i = 2; i*i <= max_b; ++i) {
        for (Word j = i*i; j <= max_b; j += i*i) squarefree[j] = false;
    }
    std::vector<Family> result;
    for (Word c = 1; c <= max_c; ++c) {
        if (!squarefree[c]) continue;
        const Integer c5 = power(c, 5);
        const Word bound = integer_root(limit / c5, 4);
        for (Word b = 1; b <= bound; ++b) {
            if (!squarefree[b] || std::gcd(b, c) != 1) continue;
            const Integer coefficient = power(b, 4) * c5;
            result.push_back({coefficient, integer_root(limit / coefficient, 3)});
        }
    }
    return result;
}

// The even endpoint must be divisible by 8. For odd H and a, a^3 = a
// and H^2 = 1 modulo 8, so the two possible classes of a are ±H*gap.
template <class Emit>
void odd_neighbors(const std::vector<Family>& terms, Word gap, Integer limit, Emit emit) {
    for (const auto& family : terms) {
        const Integer h = family.coefficient;
        if (h % 2 == 0) continue;
        const Word residue = static_cast<Word>((h % 8) * (gap % 8) % 8);
        for (bool subtract : {true, false}) {
            const Word first = subtract ? residue : 8 - residue;
            for (Word a = first; a <= family.last_base; a += 8) {
                const Integer odd = h*a*a*a;
                if (subtract && odd <= gap) continue;
                const Integer even = subtract ? odd - gap : odd + gap;
                if (even > limit) continue;
                if (even % 3 == 0 && even % 27 != 0) continue;
                if (even % 5 == 0 && even % 125 != 0) continue;
                if (even % 7 == 0 && even % 343 != 0) continue;
                emit(even, odd);
            }
        }
    }
}

Word mix(Word n) {
    n ^= n >> 30;
    n *= 0xbf58476d1ce4e5b9ULL;
    n ^= n >> 27;
    n *= 0x94d049bb133111ebULL;
    return n ^ (n >> 31);
}

Word fingerprint(Integer n, Word mask) {
    const Word high = static_cast<Word>(n >> 64);
    const Word low = static_cast<Word>(n);
    const Word value = mix(low ^ mix(high + 0x9e3779b97f4a7c15ULL)) & mask;
    return value == 0 ? 1 : value;  // The table uses zero to denote an empty slot.
}

struct Result {
    Word full_count = 0, even_count = 0, odd_candidates = 0, fingerprint_matches = 0;
    std::vector<std::pair<Integer, Integer>> pairs;
};

// Both endpoints are in [1,limit]. A fingerprint can admit extra candidates.
// Exact full-width comparison on the last pass resolves every match.
Result search(Integer limit, Word gap, Word mask = UINT64_MAX) {
    const auto terms = families(limit);
    Result result;
    for (const auto& family : terms) result.full_count += family.last_base;
    odd_neighbors(terms, gap, limit, [&](Integer, Integer) { ++result.odd_candidates; });

    Word capacity = 4;
    while (capacity - capacity/4 < result.odd_candidates) capacity *= 2;
    std::vector<Word> table(capacity, 0);
    auto slot = [&](Word key) {
        Word i = key & (capacity - 1);
        while (table[i] != 0 && table[i] != key) i = (i + 1) & (capacity - 1);
        return i;
    };
    odd_neighbors(terms, gap, limit, [&](Integer even, Integer) {
        const Word key = fingerprint(even, mask);
        table[slot(key)] = key;
    });

    std::vector<Integer> possible;
    for (const auto& family : terms) {
        const Word step = family.coefficient % 2 ? 2 : 1;
        for (Word a = step; a <= family.last_base; a += step) {
            const Integer even = family.coefficient*a*a*a;
            ++result.even_count;
            if (table[slot(fingerprint(even, mask))] != 0) possible.push_back(even);
        }
    }
    result.fingerprint_matches = possible.size();
    if (!possible.empty()) {
        std::sort(possible.begin(), possible.end());
        odd_neighbors(terms, gap, limit, [&](Integer even, Integer odd) {
            if (std::binary_search(possible.begin(), possible.end(), even))
                result.pairs.emplace_back(std::min(even, odd), std::max(even, odd));
        });
    }
    std::sort(result.pairs.begin(), result.pairs.end());
    return result;
}


// When x is even, x-1 and x+1 are odd and coprime, so both must be cubefull.
// When x is odd, x^2-1 = 4*t*(t+1). Its factor of 2 is already cubed.
// The odd member of {t,t+1} and the odd part of the even member must be
// cubefull. Conversely these tests suffice. All values below fit in the root
// range even when x^2 is too large for a 128-bit integer.
std::vector<Integer> roots_with_cubefull_predecessor(Integer bound) {
    const auto terms = families(bound + 1);
    Word count = 0;
    for (const auto& term : terms)
        if (term.coefficient % 2) count += (term.last_base + 1) / 2;
    std::vector<Integer> odds;
    odds.reserve(count);
    for (const auto& term : terms) {
        if (term.coefficient % 2 == 0) continue;
        for (Word a = 1; a <= term.last_base; a += 2)
            odds.push_back(term.coefficient*a*a*a);
    }
    std::sort(odds.begin(), odds.end());

    std::vector<Integer> roots;
    for (std::size_t i = 1; i < odds.size(); ++i) {
        if (odds[i] - odds[i-1] == 2) roots.push_back(odds[i] - 1);
    }

    const Integer half = (bound + 1) / 2;
    const auto end = std::upper_bound(odds.begin(), odds.end(), half);
    for (Integer two_power = 2; two_power <= half; two_power *= 2) {
        const Integer max_odd_part = half / two_power;
        auto near = odds.begin();
        for (Integer odd_part : odds) {
            if (odd_part > max_odd_part) break;
            const Integer even = two_power * odd_part;
            if (two_power < 1024) {
                while (near != end && *near < even - 1) ++near;
            } else {
                near = std::lower_bound(near, end, even - 1);
            }
            for (auto it = near; it != end && *it <= even + 1; ++it) {
                const Integer x = even + *it;
                if (x <= bound) roots.push_back(x);
            }
        }
    }
    std::sort(roots.begin(), roots.end());
    return roots;
}

// Independent checks by ordinary factorization. Small fingerprints deliberately
// cause collisions. Testing gaps 5, 7, and 19 exercises both signs on real pairs.
bool cubefull_by_division(Word n) {
    for (Word p = 2; p*p <= n; ++p) {
        if (n % p != 0) continue;
        unsigned exponent = 0;
        do {
            n /= p;
            ++exponent;
        } while (n % p == 0);
        if (exponent < 3) return false;
    }
    return n == 1;
}

void self_test() {
    for (Word limit : {2, 8, 27, 32, 125, 1000, 100001, 250003}) {
        std::vector<bool> full(limit + 1);
        Word total = 0, even = 0;
        for (Word n = 1; n <= limit; ++n) {
            full[n] = cubefull_by_division(n);
            total += full[n];
            even += full[n] && n % 2 == 0;
        }
        for (Word gap : {1, 3, 5, 7, 19}) {
            std::vector<std::pair<Integer, Integer>> expected;
            for (Word n = 1; n + gap <= limit; ++n)
                if (full[n] && full[n+gap]) expected.emplace_back(n, n+gap);
            for (Word mask : {Word(3), Word(UINT64_MAX)}) {
                auto result = search(limit, gap, mask);
                if (result.pairs != expected || result.full_count != total || result.even_count != even)
                    throw std::runtime_error("self-test failed at limit " + std::to_string(limit));
            }
        }
    }
    for (Word bound : {2, 3, 4, 10, 99, 1000, 4097}) {
        std::vector<Integer> expected;
        for (Word x = 2; x <= bound; ++x)
            if (cubefull_by_division(x*x-1)) expected.push_back(x);
        if (roots_with_cubefull_predecessor(bound) != expected)
            throw std::runtime_error("upper-square test failed at " + std::to_string(bound));
    }
    std::cout << "Factorization, boundary, both signs, collision, and upper-square checks passed.\n";
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--self-test") {
        self_test();
        return 0;
    }
    if (argc == 3 && std::string(argv[1]) == "--upper-square") {
        const int exponent = std::stoi(argv[2]);
        if (exponent < 1 || exponent > 30) return 1;
        const Integer bound = power(10, exponent);
        const auto roots = roots_with_cubefull_predecessor(bound);
        for (Integer x : roots) std::cout << "root " << decimal(x) << '\n';
        std::cout << "root_bound " << decimal(bound) << " count " << roots.size() << '\n';
        return 0;
    }
    if (argc != 2) return 1;
    const int exponent = std::stoi(argv[1]);
    if (exponent < 1 || exponent > 30) return 1;
    const Integer bound = power(10, exponent);
    const auto result = search(bound + 1, 1);
    for (const auto& pair : result.pairs)
        std::cout << "pair " << decimal(pair.first) << " " << decimal(pair.second) << '\n';
    std::cout << "bound " << decimal(bound) << " total " << result.full_count
              << " even " << result.even_count << " odd_filtered " << result.odd_candidates
              << " fingerprint_matches " << result.fingerprint_matches
              << " exact_pairs " << result.pairs.size() << '\n';
}
