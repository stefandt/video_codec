// Перевіряє арифметику GF(256). Номери розділів відповідають правилам у gf256.hpp.
// Збірка й запуск (з папки src/fec):
//   g++ -g -std=c++17 -Wall -D_GLIBCXX_ASSERTIONS -fsanitize=address,undefined test_gf256.cpp -o ../../build/test_gf256 && ../../build/test_gf256
// Те саме з виміром швидкості mulAdd():
//   g++ -O2 -std=c++17 -Wall test_gf256.cpp -o ../../build/test_gf256_fast && ../../build/test_gf256_fast
#include "gf256.hpp"
#include <chrono>
#include <cstdio>
#include <random>
#include <string>
#include <vector>
#include <unistd.h>

using Bytes = std::vector<uint8_t>;
bool failed = false;

// Колір лише в терміналі: у файлі чи після | залишається чистий текст.
const bool color = isatty(STDOUT_FILENO);
const char* const GREEN = color ? "\033[32m" : "";
const char* const RED = color ? "\033[1;31m" : "";
const char* const RESET = color ? "\033[0m" : "";

// wrong: порожньо, якщо все правильно, інакше перший приклад помилки.
void check(const std::string& wrong, const char* name) {
    failed |= !wrong.empty();
    printf("  %s%s%s   %s%s%s\n", wrong.empty() ? GREEN : RED, wrong.empty() ? "OK" : "НІ", RESET, name,
           wrong.empty() ? "" : ": ", wrong.c_str());
}

std::string differ(const std::string& what, int got, int want) {
    return got == want ? "" : what + " = " + std::to_string(got) + ", а має бути " + std::to_string(want);
}

std::string product(int a, int b) { return std::to_string(a) + " * " + std::to_string(b); }

// Те саме для добутку a * b; текст складає лише за помилки, бо пар десятки тисяч.
std::string differ(int a, int b, int got, int want) { return got == want ? "" : differ(product(a, b), got, want); }

std::string list(const Bytes& v) {
    std::string s;
    for (int x : v) s += (s.empty() ? "" : ", ") + std::to_string(x);
    return "(" + s + ")";
}

std::string differ(const Bytes& got, const Bytes& want) {
    return got == want ? "" : "вийшло " + list(got) + ", а має бути " + list(want);
}

// Перша помилка серед усіх пар байтів a = firstA...255, b = 0...255.
template <class F>
std::string allPairs(int firstA, F wrongFor) {
    for (int a = firstA; a < 256; ++a)
        for (int b = 0; b < 256; ++b)
            if (auto wrong = wrongFor(uint8_t(a), uint8_t(b)); !wrong.empty()) return wrong;
    return "";
}

// Добутки, пораховані в PDF, підрозділи 2 і 3.3.
struct Example { uint8_t a, b, want; };
const Example EXAMPLES[] = {{3, 7, 9}, {0x80, 2, 0x1D}, {253, 5, 46}, {126, 7, 103}, {255, 12, 112},
                            {127, 9, 160}, {217, 73, 27}, {196, 82, 30}};

template <class Mul>
std::string examples(Mul mul) {
    for (auto [a, b, want] : EXAMPLES)
        if (auto wrong = differ(a, b, mul(a, b), want); !wrong.empty()) return wrong;
    return "";
}

int finish() {
    printf("\n%s%s%s\n", failed ? RED : GREEN, failed ? "Є що виправити, далі поки не перевіряю" : "Усе правильно", RESET);
    return failed;
}

int main() {
    using namespace gf256;
    std::mt19937 rng(1);

    printf("Правило 2, mulSlow\n");
    check(examples(mulSlow), "приклади з PDF");
    check(allPairs(0, [](uint8_t, uint8_t b) {
              auto wrong = differ(0, b, mulSlow(0, b), 0);
              return wrong.empty() ? differ(1, b, mulSlow(1, b), b) : wrong; }), "0 * b = 0, 1 * b = b");
    check(allPairs(0, [](uint8_t, uint8_t b) {
              return differ(2, b, mulSlow(2, b), b < 128 ? 2 * b : (2 * b) ^ 0x11D); }), "множення на 2");
    check(allPairs(0, [](uint8_t a, uint8_t b) {
              return differ(a, b, mulSlow(a, b), mulSlow(b, a)); }), "a * b = b * a");
    check(allPairs(0, [](uint8_t a, uint8_t b) {
              const int got = mulSlow(2, mulSlow(a, b)), want = mulSlow(mulSlow(2, a), b);
              return got == want ? "" : differ("2 * (" + product(a, b) + ")", got, want); }),
          "2 * (a * b) = (2 * a) * b");
    check(allPairs(0, [](uint8_t a, uint8_t b) {
              std::string wrong;
              for (int bit = 1; bit < 256 && wrong.empty(); bit *= 2)
                  wrong = differ(a, b ^ bit, mulSlow(a, uint8_t(b ^ bit)), mulSlow(a, b) ^ mulSlow(a, uint8_t(bit)));
              return wrong; }), "a * (b ^ c) = a * b ^ a * c");
    if (failed) return finish();

    printf("Правило 3, таблиці\n");
    {   std::string wrongExp, wrongLog;
        uint8_t power = 1;
        for (size_t i = 0; i < 255; ++i, power = mulSlow(power, 2)) {
            if (wrongExp.empty()) wrongExp = differ("exp[" + std::to_string(i) + "]", TABLES.exp[i], power);
            if (wrongLog.empty()) wrongLog = differ("log[" + std::to_string(power) + "]", TABLES.log[power], int(i));
        }
        check(wrongExp, "exp[i] = 2^i, i = 0...254");
        check(wrongLog, "log[2^i] = i, i = 0...254"); }
    if (failed) return finish();

    printf("Правило 4, mul\n");
    check(examples(mul), "приклади з PDF");
    check(allPairs(0, [](uint8_t a, uint8_t b) { return differ(a, b, mul(a, b), mulSlow(a, b)); }),
          "збігається з mulSlow для всіх 65536 пар");
    if (failed) return finish();

    printf("Правило 5, inv\n");
    {   std::string wrong;
        for (int a = 1; a < 256 && wrong.empty(); ++a)
            wrong = differ(std::to_string(a) + " * inv(" + std::to_string(a) + ")", mulSlow(uint8_t(a), inv(uint8_t(a))), 1);
        check(wrong, "a * inv(a) = 1, a = 1...255");
        Bytes row;
        for (int j = 0; j < 4; ++j) row.push_back(inv(uint8_t(255 ^ j)));
        check(differ(row, {253, 126, 255, 127}), "перший рядок матриці P із PDF, 3.3"); }
    if (failed) return finish();

    printf("Правило 6, mulAdd\n");
    {   Bytes r(3);
        const Bytes d[] = {{5, 1, 9}, {7, 2, 4}, {12, 3, 8}, {9, 6, 2}};
        for (size_t j = 0; j < 4; ++j) mulAdd(r.data(), d[j].data(), 3, inv(uint8_t(255 ^ j)));
        check(differ(r, {153, 2, 246}), "пакет відновлення R0 із PDF, 3.3");

        const Bytes s0{73, 1, 163}, s1{82, 153, 122};
        Bytes restored(3);
        mulAdd(restored.data(), s0.data(), 3, 217);
        mulAdd(restored.data(), s1.data(), 3, 196);
        check(differ(restored, d[0]), "відновлений D0 із PDF, 3.3");

        std::string wrong, outside;
        for (int c = 0; c < 256; ++c)
            for (size_t size : {0, 1, 2, 15, 16, 17, 31, 32, 33, 100, 1202}) {
                Bytes src(size), dst(size + 8);          // 8 зайвих байтів після кінця мають лишитися цілими
                for (auto& x : src) x = uint8_t(rng());
                for (auto& x : dst) x = uint8_t(rng());
                const Bytes before = dst;
                mulAdd(dst.data(), src.data(), size, uint8_t(c));
                const std::string where = "c = " + std::to_string(c) + ", size = " + std::to_string(size) + ": dst[";
                for (size_t n = 0; n < dst.size(); ++n) {
                    const int want = n < size ? before[n] ^ mulSlow(uint8_t(c), src[n]) : before[n];
                    std::string& first = n < size ? wrong : outside;
                    if (dst[n] != want && first.empty()) first = differ(where + std::to_string(n) + "]", dst[n], want);
                }
            }
        check(wrong, "випадкові дані, усі c, довжини 0...1202");
        check(outside, "байти після size не змінено"); }

#ifdef __OPTIMIZE__
    if (!failed) {                                       // лише вимір, вимоги до швидкості немає
        Bytes src(1200), dst(1200);
        for (auto& x : src) x = uint8_t(rng());
        constexpr int CALLS = 200000;
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < CALLS; ++i) mulAdd(dst.data(), src.data(), src.size(), uint8_t(2 + i % 254));
        const std::chrono::duration<double> spent = std::chrono::steady_clock::now() - start;
        volatile uint8_t keep = dst[0];                  // щоб компілятор не викинув цикл
        (void)keep;
        printf("  швидкість mulAdd: %.0f МБ/с\n", double(CALLS) * double(src.size()) / 1e6 / spent.count());
    }
#endif
    return finish();
}
