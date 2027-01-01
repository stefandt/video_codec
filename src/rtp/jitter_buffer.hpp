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
// Час передаємо ззовні (now), щоб тест не залежав від годинника.
#pragma once
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <optional>
#include <queue>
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

            // TODO 2. Початок потоку (п. 0): покласти в буфер, відлік ще не починати.
            if (state_ == State::UnStarted || state_ == State::Starting) {
                stats_.foreign += ssrcCandidates.removeObsoleteCandidatesPkgs(now - maxWait_);
                auto ssrc = header->ssrc;
                if (const auto it = ssrcCandidates.find(ssrc); it == ssrcCandidates.end()) { // new ssrc
                    ssrcCandidates.try_emplace(ssrc, ssrc, Package(*header, data, size, now));
                    state_ = State::Starting; // first package
                } else {
                    // вже є пакет з таким ssrc
                    // stats_.foreign += it->second.removeObsolete(now - maxWait_); //свої відкинуті
                    if (it->second.pkgs.size() > 0) { 
                        // починаємо stream. у нас є мінімум 2 валідних пакети у вікні maxWait_
                        held_.insert(std::make_move_iterator(it->second.pkgs.begin()), std::make_move_iterator(it->second.pkgs.end()));
                        it->second.pkgs.clear();
                        actualSSRC_ = header->ssrc;
                        lastArrival_ = now;
                        lastSendedSeq_ = -1;
                        stats_.foreign += ssrcCandidates.removeObsoleteCandidatesPkgs(std::nullopt);
                        ssrcCandidates.clear(); // інші програють поточному за часом
                        state_ = State::Started;                        
                    } else { 
                        // попередні пакети застаріли
                        it->second.add(Package(*header, data, size, now));
                    }
                }
            }

            // TODO 5. Чужий SSRC (п. 5): тримаємо окремо від буфера; перевірити обидві умови переходу. 
            if (state_ == State::Started || state_ == State::Streamed) {
                if (header->ssrc != actualSSRC_) {
                    stats_.foreign += ssrcCandidates.removeObsoleteCandidatesPkgs(now - maxWait_);
                    // filter and story, на перший ніяк не реагуємо
                    auto itCandidate = ssrcCandidates.find(header->ssrc);
                    if (itCandidate == ssrcCandidates.end()) {
                        ssrcCandidates.try_emplace(header->ssrc, header->ssrc, Package(*header, data, size, now));
                        return;
                    } else {
                        // вже був кандидат 
                        if (now >= lastArrival_.value() + SILENCE_BEFORE_SWITCH) {
                            // перехід на новий потік
                            if (itCandidate->second.pkgs.size() > 0) {
                                decltype(itCandidate->second.pkgs) candidatePkgs;
                                candidatePkgs.swap(itCandidate->second.pkgs);
                                flush();
                                // починаємо новий стрім
                                held_.insert(std::make_move_iterator(candidatePkgs.begin()), std::make_move_iterator(candidatePkgs.end()));
                                actualSSRC_ = header->ssrc;
                                lastArrival_ = now;
                                lastSendedSeq_ = -1;
                                state_ = State::Started;
                                ssrcCandidates.clear(); // after push
                            } else {
                                itCandidate->second.add(Package(*header, data, size, now));
                                return;                                
                            }
                        } else {
                            itCandidate->second.add(Package(*header, data, size, now));
                            return;
                        }
                    } 
                }
            }
            
            if (state_ == State::Started || state_ == State::Streamed) { 
                // наш, обробка пакету
                if (header->ssrc == actualSSRC_) {
                    lastArrival_ = now;
                    if (state_ == State::Started) { // накопичуємо у буфер, проблеми поки не рахуємо
                        held_.push(Package(*header, data, size, now));
                        poll(now); // find expired and move to Streamed state if need
                    }
                    else if (state_ == State::Streamed) { // можна посилати у поток
                        const auto distance = seqDistance(lastSendedSeq_, header->seq);
                        if (distance == 1) { // expected
                            onPacket_(data, size);
                            lastSendedSeq_ = header->seq;
                            poll(now); // можуть бути пакети що підхватяться за порядком
                        } else if (distance <= 0) {
                                ++stats_.late;
                        } else { // with gap
                            held_.push(Package(*header, data, size, now));
                            poll(now); // можливо вже вийшов час і ланцюжок до цього seq вже заповнений
                        }
                    }                    
                }
            }
        }

        // Викликати, коли настав час nextPollTime(), навіть якщо нових пакетів немає. віддавати всі пакети старші за now
        void poll(TimePoint now) {
            // 4. Доки найдавніший затриманий пакет чекає maxWait або довше: додати пропущені
            //   номери до lost, перейти до найближчого наявного номера й віддати все, що йде підряд.
            //   На початку потоку те саме, але lost не росте: скільки пакетів було раніше, не знаємо.
            
            // шукаємо seq границю пакетів що потрібно послати за часом
            int maxSeqNeedToCheck = -1;
            TimePoint minTimeToSend = now - maxWait_;
            for ( const auto& p : held_) {
                if ( (p.arrival <= minTimeToSend) &&
                  ((seqDistance(maxSeqNeedToCheck, p.seq) >= 0) || (maxSeqNeedToCheck < 0) )) 
                {
                    maxSeqNeedToCheck = p.seq;
                }
            }

            while (!held_.empty()) {
                const Package& package = held_.top();
                if ( ((maxSeqNeedToCheck >= 0) && (seqDistance(package.seq, maxSeqNeedToCheck) >= 0 )) || // за часом
                     ((lastSendedSeq_ >= 0) && (seqDistance(lastSendedSeq_, package.seq) <= 1))  // або вже готова послідовність  
                    ) {
                        bool needSend = true;
                        if (lastSendedSeq_ < 0) {
                            state_ = State::Streamed;
                        } 
                        else if (lastSendedSeq_== package.seq) { 
                           ++stats_.duplicate;
                           needSend = false;
                        }
                        else if (seqDistance(lastSendedSeq_, package.seq) > 1) {
                            stats_.lost += seqDistance(lastSendedSeq_, package.seq) - 1;
                        }

                        lastSendedSeq_ = package.seq;
                        if (needSend)
                            onPacket_(package.data.data(), package.data.size());
                        held_.pop();                            
                } 
                else break;
            }
        }

        // Коли викликати poll(): прихід найдавнішого затриманого пакета + maxWait. Порожньо, якщо буфер порожній;
        // чужі пакети не враховуємо. receiver.cpp питає після кожного push() і poll() і стільки спить у recv().
        std::optional<TimePoint> nextPollTime() const {
            auto tp = held_.oldestArrival();
            if (tp.has_value()) {
                *tp += maxWait_;  // чекаємо надлишок для збору пакетів
            }
            return tp;
        }

        // Кінець потоку: віддати все, що лишилося, за порядком номерів.
        void flush() {
            stats_.foreign += ssrcCandidates.removeObsoleteCandidatesPkgs(std::nullopt);
            if (state_ < State::Started)
                return;
            while (!held_.empty()) {   
                const Package& package = held_.top();
                if (lastSendedSeq_ != package.seq) {
                    if (lastSendedSeq_ < 0) {
                        state_ = State::Streamed;
                    } else {
                        stats_.lost += seqDistance(lastSendedSeq_, package.seq) - 1;
                    }
                    onPacket_(package.data.data(), package.data.size());
                    lastSendedSeq_ = package.seq;
                } else {
                    ++stats_.duplicate;
                }
                held_.pop();
            }
        }

        const Stats& stats() const { return stats_; }

    private:
        enum class State : int {
            UnStarted = 0,
            Starting = 1, // only candidates
            Started, // one candidate selected
            Streamed, // віддаємо пакети
        };

        static int16_t seqDistance(uint16_t first, uint16_t second) {
            return int16_t(second - first);
        }

       
        // потрібна упорядкованість за seq
        struct OrderPkg {
            bool operator()(const Package& x, const Package& y) const
            {   // operator less для x,y 
                //  x < y, то 'y' вийде першим. Потрібно інвертувати
                // але 65535 повино бути менше 0, distance 65535 -> 0 = 1
                return seqDistance(x.seq, y.seq) < 0; 
            }
        };
        template <typename T, typename Compare>
        class HeldBuffer : public std::priority_queue<T, std::vector<T>, Compare> {
            using Base = std::priority_queue<T, std::vector<T>, Compare>;
        public:
            using const_iterator = typename Base::container_type::const_iterator;
            using Base::Base; // конструктор
            constexpr const_iterator begin() const noexcept { return this->c.begin(); }
            constexpr const_iterator end() const noexcept { return this->c.end(); }

            template <typename InputIt>
            void insert(InputIt first, InputIt last) {
                for (; first != last; ++first) {
                    this->push(*first);
                }
            }

            // Час приходу найдавнішого пакета, тобто найменший arrival.
            std::optional<TimePoint> oldestArrival() const {
                std::optional<TimePoint> tp;
                for (const auto& p : *this) {      
                    if (!tp) tp = p.arrival;
                    else if (p.arrival < *tp) tp = p.arrival; 
                }
                return tp;
            }
        };


        struct SSRCCandidate {
            uint32_t ssrc;
            std::vector<Package> pkgs;

            SSRCCandidate(uint32_t id, Package&& pkg) : ssrc(id) {
                pkgs.push_back(std::move(pkg));
            }
            void add(Package&& pkg) { pkgs.push_back(std::move(pkg)); }

            size_t removeObsolete(std::optional<TimePoint> tp) {
                auto it = std::remove_if(pkgs.begin(), pkgs.end(), [&tp](auto& el)->auto { return tp.has_value() ? el.arrival <= tp : true; });
                auto deleted = std::distance(it,  pkgs.end()); 
                pkgs.erase(it, pkgs.end());
                return deleted;
            }
        };

        struct SSRCCandidates : std::unordered_map<uint32_t, SSRCCandidate> {
            
            [[nodiscard]] size_t removeObsoleteCandidatesPkgs(std::optional<TimePoint> tp) {
                size_t s = 0;
                for (auto& c : *this) {
                    s += c.second.removeObsolete(tp);
                }
                return s;
            } 
        };

        SSRCCandidates ssrcCandidates;
        HeldBuffer<Package, OrderPkg> held_;

        std::chrono::milliseconds maxWait_;
        OnPacket onPacket_;
        Stats stats_;
        State state_{State::UnStarted};
        std::optional<uint32_t> actualSSRC_;
        int32_t lastSendedSeq_{-1};
        std::optional<TimePoint> lastArrival_;
    };

}