// Перевіряє jitter buffer без мережі й без справжнього годинника.
// Збірка й запуск (з папки src/rtp):
//   g++ -g -std=c++17 -Wall -fsanitize=address,undefined test_jitter_buffer.cpp -o ../../build/test_jitter_buffer && ../../build/test_jitter_buffer
#include "jitter_buffer.hpp"
#include <algorithm>
#include <cstdio>
#include <random>
#include <string>
#include <vector>
#include <unistd.h>

using jitterbuffer::JitterBuffer;
using jitterbuffer::TimePoint;
using namespace std::chrono_literals;
using Ms = std::chrono::milliseconds;
bool failed = false;

// Колір лише в терміналі: у файлі чи після | залишається чистий текст.
const bool color = isatty(STDOUT_FILENO);
const char* const GREEN = color ? "\033[32m" : "";
const char* const RED = color ? "\033[1;31m" : "";
const char* const RESET = color ? "\033[0m" : "";

// Запускає буфер з maxWait = 50 мс і запам'ятовує, що й коли він віддав.
struct Rig {
    Rig() = default;
    Rig(const Rig&) = delete;                  // буфер тримає вказівник на this
    std::vector<int> got;                      // номери в порядку видачі
    std::vector<int> at;                       // коли видано, мс
    int now = 0;
    JitterBuffer jb{50ms, [this](const uint8_t* d, size_t n) {
        got.push_back(d[2] << 8 | d[3]);
        at.push_back(now);
        intact = intact && n == 20 && d[19] == uint8_t(d[3] ^ 0x5A);
    }};
    bool intact = true;                        // вміст пакета не змінився

    static TimePoint time(int ms) { return TimePoint{} + 1h + Ms(ms); }
    void push(int seq, int ms, uint32_t ssrc = 1, bool marker = false) {
        now = ms;
        std::vector<uint8_t> p(20);
        p[0] = 0x80; p[1] = uint8_t(96 | (marker ? 0x80 : 0)); p[2] = uint8_t(seq >> 8); p[3] = uint8_t(seq);
        for (int i = 0; i < 4; ++i) p[size_t(8 + i)] = uint8_t(ssrc >> (24 - 8 * i));
        p[19] = uint8_t(p[3] ^ 0x5A);
        jb.push(p.data(), p.size(), time(ms));
    }                                          // p знищено: буфер мусить мати власну копію
    void poll(int ms) { now = ms; jb.poll(time(ms)); }
};

std::string list(const std::vector<int>& v) {
    std::string s;
    for (int x : v) s += (s.empty() ? "" : " ") + std::to_string(x);
    return "[" + s + "]";
}

void check(bool ok, const char* name, const std::string& detail = "") {
    failed |= !ok;
    printf("  %s%s%s   %s%s%s\n", ok ? GREEN : RED, ok ? "OK" : "НІ", RESET, name, ok || detail.empty() ? "" : ": ", ok ? "" : detail.c_str());
}

struct Want { size_t lost = 0, late = 0, dup = 0, foreign = 0; };

void expect(const char* name, const Rig& r, const std::vector<int>& want, Want w = {}) {
    const auto& s = r.jb.stats();
    const auto four = [](size_t a, size_t b, size_t c, size_t d) {
        return std::to_string(a) + "/" + std::to_string(b) + "/" + std::to_string(c) + "/" + std::to_string(d); };
    const std::string have = four(s.lost, s.late, s.duplicate, s.foreign), need = four(w.lost, w.late, w.dup, w.foreign);
    std::string e;
    if (r.got != want) e = "видано " + list(r.got) + ", треба " + list(want);
    else if (!r.intact) e = "вміст пакета зіпсовано";
    else if (have != need) e = "lost/late/duplicate/foreign = " + have + ", треба " + need;
    check(e.empty(), name, e);
}

// Потік, що вже почався: пакети seq-1 і seq прийшли за 100 мс до нуля, стартове чекання минуло.
// Два пакети, бо одного для старту мало (п. 0). Перший зі списку прибираємо: далі перевіряємо від seq.
struct Started : Rig {
    explicit Started(int seq) {
        const int before = (seq + 65535) % 65536;
        push(before, -100); push(seq, -100); poll(-50);
        if (!got.empty() && got[0] == before) { got.erase(got.begin()); at.erase(at.begin()); }
    }
};

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    printf("Початок потоку\n");
    { Rig r; r.push(3, 0); r.push(1, 5); r.push(2, 9);
      check(r.got.empty() && r.jb.nextPollTime() == Rig::time(50), "перші 50 мс лише збираємо", "видано " + list(r.got));
      r.poll(49); expect("ще рано", r, {});
      r.poll(50); expect("відлік від найменшого номера, а не від першого, що прийшов", r, {1, 2, 3});
      r.push(4, 51); expect("далі без затримки", r, {1, 2, 3, 4}); }
    { Rig r; r.push(1, 0); r.push(65535, 1); r.push(0, 2); r.poll(50);
      expect("найменший номер на межі 65535 -> 0", r, {65535, 0, 1}); }
    { Rig r; r.push(3, 0); r.push(6, 10); r.poll(50);
      expect("пропуск на старті: на нього чекаємо окремо", r, {3});
      r.poll(60); expect("і списуємо у свій час", r, {3, 6}, {2}); }
    { Rig r; for (int i = 0; i < 5; ++i) r.push(10 * (i + 1), i, uint32_t(i + 1));
      r.push(33, 5, 3);
      check(r.got.empty() && r.jb.nextPollTime() == Rig::time(52), "5 різних SSRC, збігся лише 6-й: час від першого пакета цього SSRC",
            "видано " + list(r.got));
      r.poll(52); r.poll(55); r.jb.flush();
      expect("віддаємо лише його, номери не сусідні, решта чужі", r, {30, 33}, {2, 0, 0, 4}); }
    { Rig r; r.push(7, 0); r.poll(50); r.jb.flush();
      expect("один пакет ще не потік: не віддано, foreign", r, {}, {0, 0, 0, 1}); }
    { Rig r; r.push(7, 0); r.push(100, 60); r.push(101, 61); r.poll(110);
      expect("перший пакет чекав на пару довше за maxWait: викинуто у foreign", r, {100, 101}, {0, 0, 0, 1}); }
    // Додаткові тести. У дужках пункт опису з jitter_buffer.hpp, з якого випливає очікуване.
    { Rig r; r.push(1, 0); r.push(2, 1); r.push(2, 2); r.push(1, 3); r.poll(50);
      expect("повтори під час стартового чекання (п. 3)", r, {1, 2}, {0, 0, 2}); }
    { Started r(10); r.push(8, 1); r.push(11, 2);
      expect("номер, менший за перший відданий: late, lost не росте (п. 3, 6)", r, {10, 11}, {0, 1}); }
    { Rig r; r.push(7, 0); r.push(8, 50); r.poll(50);
      check(r.got.empty() && !r.jb.nextPollTime(), "другий пакет рівно через 50 мс: перший уже викинуто, не пара (п. 5.1)", "видано " + list(r.got));
      r.push(9, 51); r.poll(100); expect("а з третім уже пара", r, {8, 9}, {0, 0, 0, 1}); }
    { Rig r; r.push(7, 0); r.push(8, 49); r.poll(50);
      expect("другий пакет через 49 мс: пара, відлік від першого (п. 0, 5)", r, {7, 8}); }
    { Rig r; r.push(1, 0, 0); r.push(2, 1, 0); r.poll(50);
      expect("SSRC = 0 теж звичайний SSRC (п. 5)", r, {1, 2}); }
    { Rig r; r.poll(0); r.jb.flush(); r.poll(100);
      expect("poll() і flush() порожнього буфера нічого не роблять", r, {});
      check(!r.jb.nextPollTime(), "і чекати нічого"); }

    printf("Порядок\n");
    { Started r(99); for (int i = 0; i < 5; ++i) r.push(100 + i, i);
      expect("порядок правильний", r, {99, 100, 101, 102, 103, 104});
      check(r.at == std::vector<int>{-50, 0, 1, 2, 3, 4}, "без перестановок затримки немає", "видано в моменти " + list(r.at));
      check(!r.jb.nextPollTime(), "буфер порожній: чекати нічого"); }
    { Started r(1); r.push(3, 1); r.push(2, 2); r.push(4, 3);
      expect("сусідні помінялися місцями", r, {1, 2, 3, 4}); }
    { Started r(1); r.push(5, 1); r.push(4, 2); r.push(3, 3); r.push(2, 4);
      expect("чотири пакети задом наперед", r, {1, 2, 3, 4, 5}); }

    { Started r(65534); r.push(0, 1); r.push(65535, 2); r.push(2, 3); r.push(1, 4);
      expect("перестановка на межі 65535 -> 0", r, {65534, 65535, 0, 1, 2}); }
    { Started r(1); r.push(2, 1, 1, true); r.push(4, 2, 1, true); r.push(3, 3);
      expect("останній пакет кадру (біт marker) такий самий, як решта", r, {1, 2, 3, 4}); }
    { Rig r; r.push(0, 0); r.push(20000, 0); r.push(40000, 0); r.poll(50);
      check(!r.jb.nextPollTime(), "номери по колу: після poll() прострочених не лишилося (п. 0, 2)"); }

      

    printf("Втрати й повтори\n");
    { Started r(1); r.push(3, 10); r.push(4, 20);
      check(r.jb.nextPollTime() == Rig::time(60), "nextPollTime(): 50 мс від приходу найдавнішого затриманого");
      r.poll(59); expect("пропуск, ще чекаємо", r, {1});
      r.poll(60); expect("пропуск, час вийшов: рівно одна втрата", r, {1, 3, 4}, {1});
      r.push(2, 61); expect("загублений усе ж прийшов, але пізно", r, {1, 3, 4}, {1, 1});
      r.push(5, 62); expect("далі без затримки", r, {1, 3, 4, 5}, {1, 1}); }
    { Started r(1); r.push(3, 10); r.push(6, 30);
      r.poll(60); expect("два пропуски: перший списано, на другий чекаємо", r, {1, 3}, {1});
      r.poll(80); expect("другий списано у свій час", r, {1, 3, 6}, {3}); }
    // Найдавніший за ЧАСОМ, а не за номером: 5 прийшов раніше за 3.
    { Started r(1); r.push(5, 10); r.push(3, 40);
      r.poll(60); expect("чекання рахуємо від найдавнішого пакета", r, {1, 3, 5}, {2}); }
    { Started r(1); r.push(3, 10); r.push(4, 70); r.poll(70);
      expect("час вийшов під час приходу нового пакета", r, {1, 3, 4}, {1}); }
    { Started r(1); r.push(1, 1); r.push(3, 2); r.push(3, 3); r.push(2, 4);
      expect("повтори: виданого (late) і затриманого (duplicate)", r, {1, 2, 3}, {0, 1, 1}); }
    { Started r(7); r.push(9, 1); r.push(12, 2); r.jb.flush(); r.jb.flush();
      expect("flush() віддає все за порядком", r, {7, 9, 12}, {3}); }
    { Rig r; r.push(8, 0); r.push(7, 1); r.jb.flush();
      expect("flush() ще до кінця стартового чекання", r, {7, 8}); }
    { Started r(65534); r.push(1, 10); r.poll(60);
      expect("втрата на межі: 65535 і 0 (п. 2, 4)", r, {65534, 1}, {2});
      r.push(65535, 61); r.push(65534, 62);
      expect("запізнілі з-за межі: late (п. 3, 4)", r, {65534, 1}, {2, 2}); }
    { Started r(1); r.push(5, 10); r.push(3, 40);
      check(r.jb.nextPollTime() == Rig::time(60), "nextPollTime(): від найдавнішого за часом, а не за номером (п. 2)"); }
    { Started r(7); r.push(9, 1); r.jb.flush(); r.push(8, 2); r.push(10, 3);
      expect("після flush() відлік той самий: списаний 8 це late, 10 одразу (п. 1, 3)", r, {7, 9, 10}, {1, 1}); }

    printf("Чужий SSRC, свій потік іде\n");
    { Started r(500); r.push(501, 1); r.push(40000, 2, 2); r.push(502, 3); r.push(503, 4);
      r.jb.flush(); expect("один чужий пакет нічого не міняє", r, {500, 501, 502, 503}, {0, 0, 0, 1}); }
    { Started r(500); r.push(501, 1, 2); r.push(501, 2); r.push(502, 3);
      r.jb.flush(); expect("чужий пакет із нашим наступним номером", r, {500, 501, 502}, {0, 0, 0, 1}); }
    { Started r(500); std::vector<int> want{500};
      for (int i = 0; i < 100; ++i) { r.push(501 + i, i * 20); r.push(40000 + i, i * 20 + 5, 2); want.push_back(501 + i); }
      r.jb.flush(); expect("два відправники одночасно 2 с: лишаємося зі своїм", r, want, {0, 0, 0, 100}); }
    { Started r(500); r.push(40000, 10, 2); r.push(501, 11);
      expect("чужий пакет ще чекає: його немає в жодному лічильнику (п. 6)", r, {500, 501});
      check(!r.jb.nextPollTime(), "nextPollTime() чужих пакетів не враховує");
      r.push(50000, 60, 3); expect("прострочений викидаємо з приходом чужого з будь-яким SSRC (п. 5.1)", r, {500, 501}, {0, 0, 0, 1}); }
    // 1 і 0x01000001 мають однаковий молодший байт, 1 і 0x00010001 однакові молодші 16 бітів.
    { Started r(500); r.push(501, 1, 0x01000001); r.push(502, 2, 0x00010001); r.push(501, 3);
      r.jb.flush(); expect("SSRC порівнюємо цілком, усі 32 біти", r, {500, 501}, {0, 0, 0, 2}); }

    printf("Перехід на новий SSRC\n");
    { Started r(500); r.push(501, 0); r.push(40000, 500, 2); r.push(40001, 501, 2);
      expect("новий потік теж починається зі стартового чекання", r, {500, 501});
      check(r.jb.nextPollTime() == Rig::time(550), "nextPollTime(): від приходу його першого пакета");
      r.poll(550); expect("обидва його перші пакети збережено", r, {500, 501, 40000, 40001});
      r.push(40002, 551, 2); expect("далі без затримки", r, {500, 501, 40000, 40001, 40002});
      r.push(502, 552, 1); r.push(503, 553, 1); r.push(40003, 554, 2); r.jb.flush();
      expect("запізнілі пакети старого потоку нас не повертають", r, {500, 501, 40000, 40001, 40002, 40003}, {0, 0, 0, 2}); }
    { Started r(500); r.push(501, 0); r.push(40000, 498, 2); r.push(40001, 499, 2); r.push(502, 499); r.push(503, 510);
      r.jb.flush(); expect("мовчання 499 мс: ще рано", r, {500, 501, 502, 503}, {0, 0, 0, 2}); }
    
    { Started r(500); r.push(501, 0); r.push(40000, 498, 2); r.push(40001, 499, 2); r.push(40002, 500, 2);
      r.jb.flush(); expect("мовчання 500 мс: беремо всі затримані пакети нового", r, {500, 501, 40000, 40001, 40002}); }
    { Started r(500); r.push(1, 600, 2); r.push(0, 601, 2); r.push(3, 602, 2); r.push(2, 603, 2);
      r.jb.flush(); expect("перестановка на початку нового потоку", r, {500, 0, 1, 2, 3}); }
    { Started r(500); r.push(0, 600, 2); r.push(65535, 601, 2);
      r.jb.flush(); expect("лише два пакети, навпаки й на межі 65535 -> 0", r, {500, 65535, 0}); }
    { Started r(500); r.push(2, 600, 2); r.push(0, 601, 2); r.push(9, 602, 3); r.push(1, 603, 2);
      r.jb.flush(); expect("те саме, і посередині пакет третього відправника", r, {500, 0, 1, 2}, {0, 0, 0, 1}); }
    { Started r(500); r.push(40000, 600, 2); r.push(40002, 601, 2);
      r.jb.flush(); expect("два пакети, між ними втрата: переходимо", r, {500, 40000, 40002}, {1}); }
    { Started r(500); r.push(40000, 600, 2); r.push(40001, 601, 3); r.push(501, 602);
      r.jb.flush(); expect("два пакети, але SSRC різні: не переходимо", r, {500, 501}, {0, 0, 0, 2}); }
    { Started r(500); r.push(40000, 500, 2); r.push(40001, 600, 2); r.push(40002, 601, 2);
      r.jb.flush(); expect("чужий пакет старший за maxWait уже не рахується", r, {500, 40001, 40002}, {0, 0, 0, 1}); }
    { Started r(500); r.push(502, 1); r.push(40000, 600, 2); r.push(40001, 601, 2); r.jb.flush();
      expect("затримане зі старого потоку віддано першим", r, {500, 502, 40000, 40001}, {1}); }
    { Started r(500); r.push(501, 0); r.push(500, 300); r.push(40000, 600, 2); r.push(40001, 601, 2);
      r.jb.flush(); expect("запізнілий пакет свого SSRC теж перериває мовчання (п. 5б)", r, {500, 501}, {0, 1, 0, 2}); }
    { Started r(500); r.push(501, 0); r.push(40000, 440, 2); r.push(40001, 460, 2); r.push(40002, 500, 2);
      check(r.jb.nextPollTime() == Rig::time(510), "перенесені пакети зберігають справжній час приходу (п. 5)");
      r.poll(510); expect("з трьох пакетів нового SSRC прострочено один: викинуто лише його (п. 5.1)", r, {500, 501, 40001, 40002}, {0, 0, 0, 1}); }
    { Started r(500); r.push(501, 0); r.push(40000, 470, 2); r.push(40001, 480, 2); r.poll(505); r.push(502, 506);
      r.jb.flush(); expect("poll() на новий SSRC не переходить: свій потік ожив, лишаємося (п. 5)", r, {500, 501, 502}, {0, 0, 0, 2}); }
    { Started r(500); r.push(501, 0); r.push(40000, 600, 2); r.push(50000, 601, 3); r.push(50001, 602, 3); r.push(40001, 603, 2);
      r.jb.flush(); expect("два нові SSRC: беремо той, що перший набрав два пакети (п. 5)", r, {500, 501, 50000, 50001}, {0, 0, 0, 2}); }
    { Started r(500); r.push(40000, 600, 2); r.push(40001, 601, 2); r.poll(650);
      r.push(501, 1200); r.push(502, 1201); r.poll(1250);
      expect("старий SSRC повернувся, а новий замовк: те саме правило (п. 5)", r, {500, 40000, 40001, 501, 502}); }

    printf("Інше\n");
    { Started r(0); const uint8_t junk[11] = {0x80}; r.jb.push(junk, sizeof junk, Rig::time(0)); r.push(1, 1); r.push(2, 2);
      expect("обрізаний пакет відкинуто", r, {0, 1, 2}); }
    // Випадкова затримка 0-20 мс у кожного з 3000 пакетів, втрат немає, межу 65535 -> 0 пройдено.
    { Rig r; std::mt19937 gen(1); std::vector<std::pair<int, int>> a;    // (час приходу, номер)
      for (int i = 0; i < 3000; ++i) a.push_back({i + int(gen() % 21), i});
      std::stable_sort(a.begin(), a.end(), [](auto& x, auto& y) { return x.first < y.first; });
      for (auto [ms, i] : a) { r.poll(ms); r.push((64000 + i) % 65536, ms); }
      r.jb.flush();
      std::vector<int> want; for (int i = 0; i < 3000; ++i) want.push_back((64000 + i) % 65536);
      const auto& s = r.jb.stats();
      check(r.got == want && s.lost + s.late + s.duplicate + s.foreign == 0, "3000 пакетів із jitter 20 мс: усі, за порядком",
            "видано " + std::to_string(r.got.size()) + ", lost " + std::to_string(s.lost) + ", late " + std::to_string(s.late)); }
    // Усе разом: jitter 0-20 мс, 5 % втрат, 5 % повторів. poll() викликаємо так, як receiver.cpp: лише в nextPollTime().
    { Rig r; std::mt19937 gen(2); std::vector<std::pair<int, int>> a; std::vector<int> want, came(3000, -1); size_t lost = 0, copies = 0;
      for (int i = 0; i < 3000; ++i) {
          if (i > 20 && i < 2999 && gen() % 20 == 0) { ++lost; continue; }
          want.push_back((64000 + i) % 65536); a.push_back({i + int(gen() % 21), i});
          if (gen() % 20 == 0) { ++copies; a.push_back({i + int(gen() % 21), i}); }
      }
      std::stable_sort(a.begin(), a.end(), [](auto& x, auto& y) { return x.first < y.first; });
      bool moves = true;                       // після poll() наступний час пізніший: receiver.cpp не крутиться вхолосту
      const auto pollUntil = [&](int ms) {
          for (int t = r.now; t <= ms; ++t)
              if (auto next = r.jb.nextPollTime(); next && *next <= Rig::time(t)) {
                  r.poll(t); next = r.jb.nextPollTime(); moves = moves && (!next || *next > Rig::time(t)); }
      };
      for (auto [ms, i] : a) { pollUntil(ms); r.push((64000 + i) % 65536, ms); if (came[size_t(i)] < 0) came[size_t(i)] = ms; }
      pollUntil(r.now + 50);
      const auto& s = r.jb.stats();
      check(r.got == want && s.lost == lost, "jitter, втрати й повтори: усе, що дійшло, по одному разу й за порядком",
            "видано " + std::to_string(r.got.size()) + " із " + std::to_string(want.size()) + ", lost " + std::to_string(s.lost) + " із " + std::to_string(lost));
      check(s.late + s.duplicate == copies && s.foreign == 0, "кожен повтор рівно в одному лічильнику (п. 6)",
            "late + duplicate = " + std::to_string(s.late + s.duplicate) + " із " + std::to_string(copies) + ", foreign " + std::to_string(s.foreign));
      int longest = 0;
      for (size_t k = 0; k < r.got.size(); ++k) {
          const size_t i = size_t((r.got[k] - 64000 + 65536) % 65536);
          if (i < came.size()) longest = std::max(longest, r.at[k] - came[i]); }
      check(longest <= 50, "жоден пакет не затримано довше за maxWait (п. 2)", "найдовше " + std::to_string(longest) + " мс");
      check(moves, "після poll() наступний nextPollTime() пізніший або порожній"); }

    printf("\n%s%s%s\n", failed ? RED : GREEN, failed ? "Є що виправити" : "Усе правильно", RESET);
    return failed;
}
