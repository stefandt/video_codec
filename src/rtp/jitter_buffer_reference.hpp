// Еталонний варіант jitter buffer, щоб порівняти з jitter_buffer.hpp. Правила ті самі, вони описані там (п. 0-6).
// Простір імен теж той самий, тому в одній програмі підключати лише один із двох файлів.
//
// Два класи, у кожного одна справа:
//   ReorderBuffer  порядок пакетів одного потоку. Знає номери й час, не знає про SSRC (п. 0-4).
//   JitterBuffer   вибирає, чий потік наш. Знає SSRC, не знає про порядок (п. 5).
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

struct Stats { size_t lost = 0, late = 0, duplicate = 0, foreign = 0; };

// Поля заголовка RTP, потрібні буферу. Байти пакета не копіює.
struct RtpHeader {
    static constexpr size_t SIZE = 12;

    uint8_t payloadType = 0;
    uint16_t seq = 0;
    uint32_t ssrc = 0;

    // Порожньо, якщо це не RTP: коротше за 12 байтів або версія не 2.
    [[nodiscard]] static std::optional<RtpHeader> parse(const uint8_t* data, size_t size) {
        if (!data || size < SIZE || data[0] >> 6 != 2) return std::nullopt;

        RtpHeader header;
        header.payloadType = data[1] & 0x7F;
        header.seq = uint16_t(data[2] << 8 | data[3]);
        header.ssrc = uint32_t(data[8]) << 24 | uint32_t(data[9]) << 16 | uint32_t(data[10]) << 8 | data[11];
        return header;
    }
};

// Власна копія пакета. Створюємо, лише коли пакет має чекати.
struct Packet {
    uint16_t seq;
    TimePoint arrival;
    std::vector<uint8_t> bytes;
};

// Порядок пакетів одного потоку.
//
// Номер RTP має 16 бітів і ходить по колу, тому впорядкувати його напряму не можна. Усередині номери
// 64-бітні: після 65535 іде 65536. Їх можна порівнювати звичайним <, а втрати рахувати відніманням.
class ReorderBuffer {
public:
    // onPacket і stats мають жити довше за цей об'єкт.
    ReorderBuffer(Clock::duration maxWait, const OnPacket& onPacket, Stats& stats)
        : maxWait_(maxWait), onPacket_(onPacket), stats_(stats) {}

    void push(uint16_t rtpSeq, const uint8_t* data, size_t size, TimePoint now) {
        const int64_t seq = unwrap(rtpSeq);
        if (lastDelivered_ && seq <= *lastDelivered_) {
            ++stats_.late;
            return;
        }
        if (isNext(seq)) {
            deliver(seq, data, size);  // без копії
        } else {
            hold(seq, Packet{rtpSeq, now, {data, data + size}});
        }
        poll(now);
    }

    // Пакет, що прийшов раніше, ніж створено цей буфер. Час приходу зберігаємо справжній.
    void addEarlier(Packet packet) {
        const int64_t seq = unwrap(packet.seq);
        hold(seq, std::move(packet));
    }

    void poll(TimePoint now) {
        // Прострочений пакет не чекає на пропущені перед ним: віддаємо все до останнього простроченого включно.
        const TimePoint deadline = now - maxWait_;
        auto expiredEnd = held_.begin();
        for (auto it = held_.begin(); it != held_.end(); ++it) {
            if (it->second.arrival <= deadline) expiredEnd = std::next(it);
        }

        auto it = held_.begin();
        while (it != expiredEnd) it = release(it);
        while (it != held_.end() && isNext(it->first)) it = release(it);
    }

    void flush() {
        for (auto it = held_.begin(); it != held_.end();) it = release(it);
    }

    std::optional<TimePoint> nextPollTime() const {
        if (held_.empty()) return std::nullopt;
        const auto oldest = std::min_element(held_.begin(), held_.end(), [](const auto& a, const auto& b) {
            return a.second.arrival < b.second.arrival;
        });
        return oldest->second.arrival + maxWait_;
    }

private:
    using Held = std::map<int64_t, Packet>;

    // 64-бітний номер, найближчий до вже відомого: не далі ніж на 32768 в обидва боки.
    int64_t unwrap(uint16_t rtpSeq) const {
        if (!lastDelivered_ && held_.empty()) return rtpSeq;
        const int64_t known = lastDelivered_ ? *lastDelivered_ : held_.begin()->first;
        return known + int16_t(rtpSeq - uint16_t(known));
    }

    bool isNext(int64_t seq) const { return lastDelivered_ && seq == *lastDelivered_ + 1; }

    void hold(int64_t seq, Packet packet) {
        const bool inserted = held_.try_emplace(seq, std::move(packet)).second;
        if (!inserted) ++stats_.duplicate;
    }

    // Віддати пакет із буфера й прибрати його. Як і erase(), повертає наступний.
    Held::iterator release(Held::iterator it) {
        const auto& [seq, packet] = *it;
        deliver(seq, packet.bytes.data(), packet.bytes.size());
        return held_.erase(it);
    }

    // Єдине місце, де змінюються lastDelivered_ і lost.
    void deliver(int64_t seq, const uint8_t* data, size_t size) {
        if (lastDelivered_) stats_.lost += size_t(seq - *lastDelivered_ - 1);
        lastDelivered_ = seq;
        onPacket_(data, size);
    }

    const Clock::duration maxWait_;
    const OnPacket& onPacket_;
    Stats& stats_;
    Held held_;
    std::optional<int64_t> lastDelivered_;  // порожньо: ще збираємо перші maxWait (п. 0)
};

class JitterBuffer {
public:
    static constexpr uint8_t VIDEO_PAYLOAD_TYPE = 96;
    // Скільки свій потік має мовчати, щоб дозволити перехід на новий SSRC (п. 5б).
    static constexpr std::chrono::milliseconds SILENCE_BEFORE_SWITCH{500};

    JitterBuffer(std::chrono::milliseconds maxWait, OnPacket onPacket)
        : maxWait_(maxWait), onPacket_(std::move(onPacket)) {}

    // ReorderBuffer посилається на onPacket_ і stats_, тому копіювати не можна.
    JitterBuffer(const JitterBuffer&) = delete;
    JitterBuffer& operator=(const JitterBuffer&) = delete;

    // Прийшла датаграма.
    void push(const uint8_t* data, size_t size, TimePoint now) {
        const auto header = RtpHeader::parse(data, size);
        if (!header || header->payloadType != VIDEO_PAYLOAD_TYPE) return;

        if (isForeign(header->ssrc)) {
            dropExpiredCandidates(now);
            const bool isSecondPacket = candidates_.count(header->ssrc) > 0;
            if (!isSecondPacket || !canStartStream(now)) {
                candidates_[header->ssrc].push_back(Packet{header->seq, now, {data, data + size}});
                return;
            }
            startStream(header->ssrc, now);
        }

        stream_->lastArrival = now;
        stream_->packets.push(header->seq, data, size, now);
    }

    // Викликати, коли настав час nextPollTime(), навіть якщо нових пакетів немає.
    void poll(TimePoint now) {
        if (stream_) stream_->packets.poll(now);
    }

    // Порожньо, якщо чекати нічого. Чужі пакети не враховуємо.
    std::optional<TimePoint> nextPollTime() const {
        return stream_ ? stream_->packets.nextPollTime() : std::nullopt;
    }

    // Кінець потоку: віддати все, що лишилося.
    void flush() {
        dropAllCandidates();
        if (stream_) stream_->packets.flush();
    }

    const Stats& stats() const { return stats_; }

private:
    struct Stream {
        uint32_t ssrc;
        TimePoint lastArrival;  // прихід останнього свого пакета, навіть запізнілого
        ReorderBuffer packets;
    };

    bool isForeign(uint32_t ssrc) const { return !stream_ || ssrc != stream_->ssrc; }

    bool canStartStream(TimePoint now) const {
        return !stream_ || now >= stream_->lastArrival + SILENCE_BEFORE_SWITCH;
    }

    // Віддати залишки старого потоку й почати новий із пакетів кандидата.
    void startStream(uint32_t ssrc, TimePoint now) {
        std::vector<Packet> earlier = std::move(candidates_.at(ssrc));
        candidates_.erase(ssrc);  // до flush(): решту кандидатів він порахує як foreign
        flush();

        stream_.emplace(Stream{ssrc, now, ReorderBuffer{maxWait_, onPacket_, stats_}});
        for (Packet& packet : earlier) stream_->packets.addEarlier(std::move(packet));
    }

    void dropExpiredCandidates(TimePoint now) {
        const TimePoint deadline = now - maxWait_;
        for (auto it = candidates_.begin(); it != candidates_.end();) {
            auto& packets = it->second;
            // Пакети лежать у порядку приходу, тому прострочені завжди спереду.
            const auto firstFresh = std::find_if(packets.begin(), packets.end(),
                                                 [deadline](const Packet& p) { return p.arrival > deadline; });
            stats_.foreign += size_t(std::distance(packets.begin(), firstFresh));
            packets.erase(packets.begin(), firstFresh);
            it = packets.empty() ? candidates_.erase(it) : std::next(it);
        }
    }

    void dropAllCandidates() {
        for (const auto& [ssrc, packets] : candidates_) stats_.foreign += packets.size();
        candidates_.clear();
    }

    const std::chrono::milliseconds maxWait_;
    const OnPacket onPacket_;
    Stats stats_;
    std::optional<Stream> stream_;                                // порожньо: свого SSRC ще немає
    std::unordered_map<uint32_t, std::vector<Packet>> candidates_;  // чужі пакети за SSRC
};

}  // namespace jitterbuffer
