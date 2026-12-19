// Enumerate squarefree D whose necessary Pell index divisor is at most the cap.
// Build with c++ -O3 -std=c++17 pell_seed_scan.cpp -o /tmp/pell_seed_scan
// Replay with check_pell_indices.py --indices 10000000 1000 --seed-sieve /tmp/pell_seed_scan
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using Integer = std::uint64_t;
using Wide = unsigned __int128;

static std::pair<Integer, Integer> square_unit(Integer d, Integer x, Integer y, Integer modulus) {
    return {(Wide{x} * x + Wide{d} * y * y) % modulus, (Wide{2} * x * y) % modulus};
}

static Integer initial_divisor(Integer d) {
    const Integer modulus = 8 * d;
    Integer root = static_cast<Integer>(std::sqrt(d));
    while ((root + 1) * (root + 1) <= d) ++root;
    while (root * root > d) --root;

    Integer a = root, shift = 0, denominator = 1, period = 0;
    Integer prev_x = 0, x = 1, prev_y = 1, y = 0;
    do {
        // With d bounded by UINT32_MAX, each product here fits in 64 bits.
        Integer next_x = (a * x + prev_x) % modulus;
        Integer next_y = (a * y + prev_y) % modulus;
        prev_x = x;
        x = next_x;
        prev_y = y;
        y = next_y;
        ++period;
        shift = denominator * a - shift;
        denominator = (d - shift * shift) / denominator;
        a = (root + shift) / denominator;
    } while (a != 2 * root);

    if (period % 2) std::tie(x, y) = square_unit(d, x, y, modulus);
    if (y % 2) std::tie(x, y) = square_unit(d, x, y, modulus);
    const Integer odd_part = d % 2 ? d : d / 2;
    const Integer two_part = y % (d % 2 ? 8 : 4) ? 2 : 1;
    return two_part * (odd_part / std::gcd(y, odd_part));
}

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: pell_seed_scan MAX_D MAX_INDEX\n";
        return 1;
    }
    try {
        const Integer limit = std::stoull(argv[1]);
        const Integer cap = std::stoull(argv[2]);
        if (limit < 2 || limit > std::numeric_limits<std::uint32_t>::max() || cap == 0) {
            throw std::invalid_argument("expected 2 <= MAX_D <= UINT32_MAX and a positive MAX_INDEX");
        }
        std::vector<bool> squarefree(limit + 1, true);
        for (Integer k = 2; k * k <= limit; ++k) {
            for (Integer n = k * k; n <= limit; n += k * k) squarefree[n] = false;
        }
        Integer count = 0;
        for (Integer d = 2; d <= limit; ++d) {
            if (!squarefree[d]) continue;
            ++count;
            const Integer seed = initial_divisor(d);
            if (seed <= cap) std::cout << d << ' ' << seed << '\n';
        }
        std::cout << "total " << count << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
