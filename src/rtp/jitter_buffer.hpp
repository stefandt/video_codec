// Jitter buffer: відновлює порядок RTP-пакетів перед депакетизатором.
//   сокет -> push() -> [буфер] -> onPacket -> RtpH265Depacketizer::onUdpPacket
//
// Навіщо: депакетизатор вважає пакети впорядкованими. Якщо в мережі сусідні пакети помінялися
// місцями, він бачить пропуск і псує кадр, хоча нічого не загублено.
//
// Поведінка (саме її перевіряє test_jitter_buffer.cpp).
// Слова: свій SSRC   потік, який зараз віддаємо; на старті його ще немає.
//        буфер       затримані пакети свого SSRC.
//        чужий пакет пакет із будь-яким іншим SSRC; на старті чужі всі.
//        кандидат    чужий SSRC, від якого є хоч один затриманий пакет. Кандидатів може бути кілька,
//                    і в кожного кілька пакетів.
//        чекає       скільки минуло від приходу пакета: now - час приходу.
//
//   0. Початок потоку: однаково на старті й після переходу. SSRC щойно вибрано за п. 5, його пакети вже
//      в буфері. Поки нічого не віддаємо: раніші за номером могли запізнитися. Коли найдавніший пакет
//      чекає maxWait або довше, відлік починаємо з найменшого номера в буфері й віддаємо те, що йде
//      підряд. Без цього гине початок першого ключового кадру, а з ним уся перша секунда.
//   1. Прийшов номер, якого очікуємо: віддаємо одразу, а за ним усі з буфера, що йдуть підряд.
//      Без втрат і перестановок затримки немає.
//   2. Прийшов номер далі за очікуваний: кладемо в буфер і чекаємо на пропущені. Коли найдавніший за
//      ЧАСОМ приходу пакет у буфері чекає maxWait або довше, пропущені вважаємо втраченими (lost),
//      переходимо до найменшого номера в буфері й віддаємо те, що йде підряд, до наступного пропуску.
//   3. Номер уже віддано або списано: пакет запізнився, відкидаємо (late).
//      Такий номер уже лежить у буфері: повтор, відкидаємо (duplicate).
//   4. Порівнюємо номери за модулем 65536: після 65535 іде 0.
//   5. Вибір SSRC: одне правило для старту й для переходу на новий SSRC. Чужі пакети тримаємо окремо від
//      буфера, і всі, а не лише останній від кожного SSRC: доки не виконано б), їх може набратися кілька.
//      Коли прийшов чужий пакет:
//        1) викинути чужі пакети всіх SSRC, що чекають maxWait або довше;
//        2) зберегти новий;
//        3) перевірити умови для SSRC цього пакета:
//        а) від нього збережено два пакети або більше, номери будь-які: це потік, а не випадковий пакет.
//           (RFC 3550, A.1, вимагає сусідніх номерів, але тут порядок і втрати виправляє сам буфер);
//        б) свого SSRC ще немає, або від приходу останнього його пакета минуло SILENCE_BEFORE_SWITCH чи
//           більше. Доки наше відео йде, чужий відправник його не переб'є.
//      Виконано обидві: віддати все з буфера старого потоку (пропуски в lost); цей SSRC стає
//      своїм, усі його збережені пакети перенести в буфер зі справжнім часом приходу; чужі пакети решти
//      SSRC викинути; далі п. 0.
//      Не виконано: нічого не робимо до наступного чужого пакета. poll() SSRC не вибирає.
//      Після переходу пакети старого SSRC самі стають чужими.
//      Це не захист від підробки: SSRC іде відкрито. Для захисту є SRTP.
//   6. Статистика. Кожен прийнятий пакет або віддано, або він ще чекає, або рівно в одному лічильнику:
//        late       свій SSRC, але номер уже віддано або списано;
//        duplicate  свій SSRC, такий номер уже лежить у буфері;
//        foreign    викинутий чужий пакет: чекав maxWait, вибрано інший SSRC або flush().
//      lost рахує не пакети, а пропущені номери: додаємо в poll(), flush() і під час переходу.
//      Номери до першого відданого в потоці не рахуємо: чи були вони, невідомо.
//      Якщо такий пакет усе ж прийде, це late, а lost не зменшуємо.
//      Не RTP-пакети (коротші за 12 байтів тощо) не рахуємо ніде.
//
// Відоме обмеження: номеру віримо завжди. Один випадковий пакет свого SSRC з далеким номером (напр., 20000
// серед 100, 101, ...) стає новим відліком, і справжні пакети йдуть у late, доки номери його не наздоженуть.
// Ліки з RFC 3550, A.1: стрибок на 3000 і більше вперед або понад 100 назад приймати лише після другого
// пакета поспіль.
//
// Час передаємо ззовні (now), щоб тест не залежав від годинника.
#pragma once
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <map>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace jitterbuffer {

    using Clock = std::chrono::steady_clock;
    using TimePoint = Clock::time_point;
    using OnPacket = std::function<void(const uint8_t*, size_t)>;

    constexpr size_t RTP_HEADER = 12;

    // Розібраний заголовок RTP. Байти пакета не копіює. Якщо об'єкт отримано з parse(), він валідний.
    //   байт 0      V (2 біти) версія, завжди 2; решту (P, X, CC) буфер не використовує
    //   байт 1      M (1 біт) marker; PT (7 бітів) payload type, у нас 96
    //   байти 2-3   seq
    //   байти 4-7   ts
    //   байти 8-11  ssrc
    struct RtpHeader {
        uint16_t seq = 0;
        uint32_t ts = 0;
        uint32_t ssrc = 0;
        uint8_t payloadType = 0;

        // Порожньо, якщо це не RTP: коротше за 12 байтів або версія не 2.
        [[nodiscard]] static std::optional<RtpHeader> parse(const uint8_t* data, size_t size) {
            if (!data || size < RTP_HEADER || (data[0] >> 6) != 2) return std::nullopt;

            RtpHeader header;
            header.payloadType = data[1] & 0x7F;
            header.seq = readU16(data + 2);
            header.ts = readU32(data + 4);
            header.ssrc = readU32(data + 8);
            return header;
        }

    private:
        static uint16_t readU16(const uint8_t* p) { return uint16_t(p[0] << 8 | p[1]); }
        static uint32_t readU32(const uint8_t* p) { return uint32_t(readU16(p)) << 16 | readU16(p + 2); }
    };

    // Збережений пакет: власна копія байтів і час приходу. Створюємо, лише коли пакет має чекати.
    class Package {
    public:
        Package(const RtpHeader& header, const uint8_t* bytes, size_t size, TimePoint now)
            : seq(header.seq), ts(header.ts), ssrc(header.ssrc), arrival(now), data(bytes, bytes + size) {}

        uint16_t seq;
        uint32_t ts;
        uint32_t ssrc;
        TimePoint arrival;
        std::vector<uint8_t> data;
    };


    class JitterBuffer {
        
    public:
        // Скільки свій потік має мовчати, щоб вважати його мертвим і дозволити перехід на новий SSRC (п. 5.б).
        static constexpr std::chrono::milliseconds SILENCE_BEFORE_SWITCH{500};

        struct Stats { size_t lost = 0, late = 0, duplicate = 0, foreign = 0; };

        JitterBuffer(std::chrono::milliseconds maxWait, OnPacket onPacket)
            : maxWait_(maxWait), onPacket_(std::move(onPacket)) {}

        // Прийшла датаграма. Коротшу за 12 байтів (заголовок RTP) відкинути.
        void push(const uint8_t* data, size_t size, TimePoint now) {
            const auto header = RtpHeader::parse(data, size);
            if (!header || header->payloadType != 96) 
                return;

            if (isForeign(header->ssrc)) {
                stats_.foreign += ssrcCandidates.removeOlderThan(now - maxWait_);
                if (!canStartStream(now) || !ssrcCandidates.find(header->ssrc)) {
                    ssrcCandidates.add(Package(*header, data, size, now));
                    return;
                }
                // від цього SSRC уже є пакет, поточний другий: це потік
                startStream(header->ssrc, now);
            }

            // далі пакет точно свій
            stream_->lastArrival = now;
            if (stream_->lastSent) { // уже віддаємо
                const auto distance = seqDistance(*stream_->lastSent, header->seq);
                if (distance <= 0) { // уже віддано або списано
                    ++stats_.late;
                    return;
                }
                if (distance == 1) { // expected
                    deliver(header->seq, data, size);
                    poll(now); // можуть бути пакети що підхватяться за порядком
                    return;
                }
            }
            // ще збираємо або перед пакетом пропуск
            hold(header->seq, *header, data, size, now);
            poll(now); // можливо вже вийшов час
        }

        // Викликати, коли настав час nextPollTime(), навіть якщо нових пакетів немає (п. 0, 2).
        void poll(TimePoint now) {
            if (!stream_) return;
            auto& held = stream_->held;

            // 1. Знайти межу: від початку буфера до останнього простроченого пакета включно.
            const TimePoint deadline = now - maxWait_;
            auto expiredEnd = held.begin();  // перший пакет після межі
            for (auto it = held.begin(); it != held.end(); ++it) {
                if (it->second.arrival <= deadline)
                    expiredEnd = std::next(it);
            }

            // 2. Віддати все до межі, пропущені номери deliver() додасть до lost.
            auto it = held.begin();
            while (it != expiredEnd) {
                const auto& [seq, package] = *it;
                deliver(seq, package.data.data(), package.data.size());
                it = held.erase(it);
            }

            // 3. Віддати те, що йде одразу за останнім відданим, до першого пропуску.
            while (it != held.end() && stream_->lastSent && seqDistance(*stream_->lastSent, it->first) == 1) {
                const auto& [seq, package] = *it;
                deliver(seq, package.data.data(), package.data.size());
                it = held.erase(it);
            }
        }

        // Коли викликати poll(): прихід найдавнішого затриманого пакета + maxWait. Порожньо, якщо буфер порожній;
        // чужі пакети не враховуємо. receiver.cpp питає після кожного push() і poll() і стільки спить у recv().
        std::optional<TimePoint> nextPollTime() const {
            auto tp = oldestArrival();
            if (tp.has_value()) {
                *tp += maxWait_;  // чекаємо надлишок для збору пакетів
            }
            return tp;
        }

        // Кінець потоку: віддати все, що лишилося, за порядком номерів.
        void flush() {
            stats_.foreign += ssrcCandidates.removeAll();
            if (!stream_) return;
            auto& held = stream_->held;
            for (auto it = held.begin(); it != held.end(); it = held.erase(it)) {
                const auto& [seq, package] = *it;
                deliver(seq, package.data.data(), package.data.size());
            }
        }

        const Stats& stats() const { return stats_; }

    private:
        static int16_t seqDistance(uint16_t first, uint16_t second) {
            return int16_t(second - first);
        }

       
        // Порядок номерів за модулем 65536: 65535 менше за 0, бо відстань 65535 -> 0 дорівнює 1.
        // Правильно, доки всі номери в буфері вкладаються у 32767 підряд.
        struct SeqLess {
            bool operator()(uint16_t x, uint16_t y) const { return seqDistance(x, y) > 0; }
        };

        // Свій потік. Стан видно з даних:
        //   stream_ порожній               вибираємо SSRC (п. 5)
        //   stream_ є, lastSent порожній   збираємо перші maxWait, нічого не віддаємо (п. 0)
        //   stream_ є, lastSent є          віддаємо
        // Кандидати від цього не залежать: чужі пакети можуть чекати в будь-якому стані.
        struct Stream {
            uint32_t ssrc;
            TimePoint lastArrival;              // прихід останнього свого пакета, навіть запізнілого
            std::optional<uint16_t> lastSent;   // останній відданий номер
            std::map<uint16_t, Package, SeqLess> held;
        };

        // Пакет не з нашого потоку. Доки потоку немає, чужі всі (п. 5).
        bool isForeign(uint32_t ssrc) const { return !stream_ || ssrc != stream_->ssrc; }

        // Потоку немає або він замовк: можна починати новий (п. 5б).
        bool canStartStream(TimePoint now) const {
            return !stream_ || now >= stream_->lastArrival + SILENCE_BEFORE_SWITCH;
        }

        // Почати новий потік: віддати залишки старого, якщо він був, і перенести пакети кандидата в буфер.
        void startStream(uint32_t ssrc, TimePoint now) {
            auto pkgs = ssrcCandidates.take(ssrc);  // до flush(): він викидає всіх кандидатів
            flush();
            stream_ = Stream{ssrc, now, std::nullopt, {}};
            for (Package& p : pkgs) hold(p.seq, std::move(p));
        }

        // Віддати пакет. Лише тут з'являється lastSent, тобто перехід "збираємо" -> "віддаємо".
        void deliver(uint16_t seq, const uint8_t* data, size_t size) {
            if (stream_->lastSent) {
                const auto distance = seqDistance(*stream_->lastSent, seq);
                if (distance > 1) stats_.lost += size_t(distance - 1);
            }
            stream_->lastSent = seq;
            onPacket_(data, size);
        }

        // Покласти пакет у буфер свого потоку. args: усе, з чого будується Package. Якщо такий номер уже лежить,
        // try_emplace нічого не створює й не копіює: це повтор.
        template <typename... Args>
        void hold(uint16_t seq, Args&&... args) {
            if (!stream_->held.try_emplace(seq, std::forward<Args>(args)...).second) ++stats_.duplicate;
        }

        // Час приходу найдавнішого затриманого пакета, тобто найменший arrival.
        std::optional<TimePoint> oldestArrival() const {
            std::optional<TimePoint> oldest;
            if (!stream_) return oldest;
            for (const auto& [seq, p] : stream_->held) {
                if (!oldest || p.arrival < *oldest) oldest = p.arrival;
            }
            return oldest;
        }

        struct SSRCCandidate {
            uint32_t ssrc;
            std::vector<Package> pkgs;

            SSRCCandidate(uint32_t id, Package&& pkg) : ssrc(id) {
                pkgs.push_back(std::move(pkg));
            }
            void add(Package&& pkg) { pkgs.push_back(std::move(pkg)); }

            // Викинути всі пакети. Повертає, скільки викинуто.
            size_t removeAll() {
                const size_t removed = pkgs.size();
                pkgs.clear();
                return removed;
            }

            // Викинути пакети з arrival <= deadline. Повертає, скільки викинуто.
            size_t removeOlderThan(TimePoint deadline) {
                const auto it = std::remove_if(pkgs.begin(), pkgs.end(), [deadline](const Package& p) { return p.arrival <= deadline; });
                const auto removed = size_t(std::distance(it, pkgs.end()));
                pkgs.erase(it, pkgs.end());
                return removed;
            }
        };

        // Усі кандидати за SSRC. Таблиця закрита: назовні лише те, що потрібно push() і flush().
        class SSRCCandidates {
        public:
            // nullptr, якщо такого SSRC ще немає. Вказівник дійсний, доки кандидата не видалено.
            SSRCCandidate* find(uint32_t ssrc) {
                const auto it = candidates_.find(ssrc);
                return it == candidates_.end() ? nullptr : &it->second;
            }

            // Додати пакет кандидату з його SSRC; якщо кандидата немає, створити.
            void add(Package&& pkg) {
                if (SSRCCandidate* candidate = find(pkg.ssrc)) {
                    candidate->add(std::move(pkg));
                } else {
                    const uint32_t ssrc = pkg.ssrc;
                    candidates_.try_emplace(ssrc, ssrc, std::move(pkg));
                }
            }

            // Забрати всі пакети кандидата, а його самого видалити. Порожньо, якщо такого SSRC немає.
            [[nodiscard]] std::vector<Package> take(uint32_t ssrc) {
                const auto it = candidates_.find(ssrc);
                if (it == candidates_.end()) return {};
                std::vector<Package> pkgs = std::move(it->second.pkgs);
                candidates_.erase(it);
                return pkgs;
            }

            // Викинути пакети з arrival <= deadline і кандидатів, що лишилися без пакетів.
            // Повертає, скільки пакетів викинуто.
            [[nodiscard]] size_t removeOlderThan(TimePoint deadline) {
                size_t removed = 0;
                for (auto it = candidates_.begin(); it != candidates_.end(); ) {
                    removed += it->second.removeOlderThan(deadline);
                    if (it->second.pkgs.empty())
                        it = candidates_.erase(it);
                    else
                        ++it;
                }
                return removed;
            }

            // Викинути всіх кандидатів. Повертає, скільки пакетів викинуто.
            [[nodiscard]] size_t removeAll() {
                size_t removed = 0;
                for (auto& [ssrc, candidate] : candidates_) removed += candidate.removeAll();
                candidates_.clear();
                return removed;
            }

        private:
            std::unordered_map<uint32_t, SSRCCandidate> candidates_;
        };

        SSRCCandidates ssrcCandidates;
        std::optional<Stream> stream_;

        std::chrono::milliseconds maxWait_;
        OnPacket onPacket_;
        Stats stats_;
    };

}