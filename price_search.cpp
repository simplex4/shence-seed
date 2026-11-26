// C++17. Input columns: day, rice, salt, wine, followed by tab-separated text.
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

using Word = std::uint32_t;
using Wide = std::uint64_t;
using Triple = std::array<Word, 3>;
constexpr Triple widths{59, 45, 12};
constexpr Triple minimum{28, 18, 3};
constexpr Wide two32 = Wide{1} << 32;
constexpr unsigned fit_days = 8;
constexpr unsigned max_gap = 512;

struct Mulberry32 {
    static constexpr Wide modulus = two32;
    static Word step(Word x) { return x + 0x6d2b79f5u; }
    static Word output(Word x) {
        x = (x ^ (x >> 15)) * (x | 1u);
        x ^= x + (x ^ (x >> 7)) * (x | 61u);
        return x ^ (x >> 14);
    }
};
struct RawState {
    static Word output(Word x) { return x; }
};
struct Lcg32 : RawState {
    static constexpr Wide modulus = two32;
    static Word step(Word x) { return 1664525u * x + 1013904223u; }
};
struct Xorshift32 : RawState {
    static constexpr Wide modulus = two32;
    static Word step(Word x) {
        x ^= x << 13;
        x ^= x >> 17;
        return x ^ (x << 5);
    }
};
struct Lcg31 : RawState {
    static constexpr Wide modulus = two32 / 2;
    static Word step(Word x) { return (1103515245u * x + 12345u) & 0x7fffffffu; }
};
template <Word multiplier> struct ParkMiller : RawState {
    static constexpr Wide modulus = 2147483647;
    static Word step(Word x) { return (Wide{x} * multiplier) % modulus; }
};

std::vector<Triple> read_prices(const char* path) {
    std::ifstream file(path);
    std::string line;
    if (!std::getline(file, line) || line.find("day\trice\tsalt\twine\t") != 0)
        throw std::runtime_error("Cannot read TSV header");
    std::vector<Triple> result;
    while (result.size() < fit_days && std::getline(file, line)) {
        std::istringstream row(line);
        unsigned day;
        Triple price{};
        if (!(row >> day >> price[0] >> price[1] >> price[2]) || day != result.size() + 1)
            throw std::runtime_error("Invalid day or prices");
        for (unsigned j = 0; j < 3; ++j) {
            if (price[j] < minimum[j] || price[j] >= minimum[j] + widths[j])
                throw std::runtime_error("Price outside the observed range");
            price[j] -= minimum[j];
        }
        result.push_back(price);
    }
    if (result.size() != fit_days) throw std::runtime_error("Need eight consecutive days");
    return result;
}

template <class Generator, bool modulo>
bool matches(Word state, const Triple& target) {
    for (unsigned j = 0; j < 3; ++j) {
        Word output = Generator::output(state);
        Word bin = modulo ? output % widths[j] : Wide{output} * widths[j] / Generator::modulus;
        if (bin != target[j]) return false;
        state = Generator::step(state);
    }
    return true;
}

struct Path {
    Word current;
    Word first;
    bool operator<(const Path& b) const {
        return current != b.current ? current < b.current : first < b.first;
    }
    bool operator==(const Path& b) const { return current == b.current && first == b.first; }
};

template <class Generator, bool modulo>
std::vector<Path> search(const char* label, const std::vector<Triple>& days) {
    // current is the state *after* the advance for rice, before scrambling.
    Wide begin = 0, end = Generator::modulus, stride = 1;
    if constexpr (std::is_base_of_v<RawState, Generator>) {
        // For these comparison models output == state. Visit only the first rice bin.
        if constexpr (modulo) {
            begin = days[0][0];
            stride = widths[0];
        } else {
            auto lower = [](Wide bin) { return (bin * Generator::modulus + widths[0] - 1) / widths[0]; };
            begin = lower(days[0][0]);
            end = lower(days[0][0] + 1);
        }
    }
    std::vector<Path> paths;
    for (Wide s = begin; s < end; s += stride)
        if (matches<Generator, modulo>(static_cast<Word>(s), days[0]))
            paths.push_back({static_cast<Word>(s), static_cast<Word>(s)});
    std::cout << label << (modulo ? " modulo:" : " scale:") << ' ' << paths.size();
    for (unsigned d = 1; d < days.size() && !paths.empty(); ++d) {
        std::vector<Path> next;
        for (const auto& path : paths) {
            Word s = path.current;
            for (unsigned gap = 1; gap <= max_gap; ++gap) {
                s = Generator::step(s);
                if (gap >= 3 && matches<Generator, modulo>(s, days[d]))
                    next.push_back({s, path.first});
            }
        }
        std::sort(next.begin(), next.end());
        next.erase(std::unique(next.begin(), next.end()), next.end());
        // Distinct end states for the table. Keep every distinct origin for backtracking.
        std::size_t count = 0;
        for (std::size_t i = 0; i < next.size(); ++i)
            count += (i == 0 || next[i - 1].current != next[i].current);
        std::cout << ' ' << count;
        paths.swap(next);
    }
    std::cout << std::endl;
    return paths;
}

template <class Generator>
void compare(const char* name, const std::vector<Triple>& days) {
    search<Generator, false>(name, days);
    search<Generator, true>(name, days);
}

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3 || (argc == 3 && std::string(argv[2]) != "--all")) {
        std::cerr << "Usage: price_search observations.tsv [--all]\n";
        return 2;
    }
    try {
        auto days = read_prices(argv[1]);
        if (argc == 3) {
            compare<Lcg32>("LCG32", days);
            compare<Xorshift32>("xorshift32", days);
            compare<Lcg31>("LCG31", days);
            compare<ParkMiller<16807>>("Park-Miller/16807", days);
            compare<ParkMiller<48271>>("Park-Miller/48271", days);
            search<Mulberry32, true>("Mulberry32", days);
        }
        auto survivors = search<Mulberry32, false>("Mulberry32", days);
        if (survivors.size() != 1)
            throw std::runtime_error("Eight days did not identify one (first, last) state pair");
        std::cout << "first_rice_state=" << survivors[0].first << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
