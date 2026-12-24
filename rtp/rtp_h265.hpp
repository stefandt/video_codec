// Пакетизатор H.265 -> RTP (RFC 7798): цілий NAL в одному пакеті або нарізка FU.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

class RtpH265 {
public:
    using Send = std::function<void(const uint8_t*, size_t)>;   // напр. обгортка над sendto()

    // maxPayload: байти після заголовка RTP (12 байтів)
    RtpH265(uint32_t ssrc, size_t maxPayload, Send send)
        : ssrc_(ssrc), max_(maxPayload), send_(std::move(send)) {}

    // nal: один NAL, зі стартовим кодом 00 00 01 / 00 00 00 01 або без нього.
    // ts: час кадру в одиницях 1/90000 с, однаковий для всіх NAL кадру.
    // lastInFrame: true для останнього NAL кадру.
    void sendNal(const uint8_t* nal, size_t size, uint32_t ts, bool lastInFrame) {
        size_t z = 0;                                  // стартовий код у RTP не передають
        while (z < size && nal[z] == 0) ++z;
        if (z >= 2 && z < size && nal[z] == 1) { nal += z + 1; size -= z + 1; }
        if (size < 3) return;

        if (size <= max_) {                            // вміщується: NAL як є
            begin(ts, lastInFrame);
            buf_.insert(buf_.end(), nal, nal + size);
            flush();
            return;
        }

        const uint8_t type = (nal[0] >> 1) & 0x3F;     // тип NAL
        const uint8_t h0 = (nal[0] & 0x81) | (49 << 1);// той самий заголовок, але тип 49 = FU
        const uint8_t h1 = nal[1];
        const uint8_t* p = nal + 2;                    // 2 байти заголовка NAL не повторюємо
        size_t left = size - 2;
        bool first = true;
        while (left > 0) {
            const size_t n = std::min(left, max_ - 3); // 3 байти службових у кожному FU
            const bool last = n == left;
            begin(ts, lastInFrame && last);
            buf_.push_back(h0);
            buf_.push_back(h1);
            buf_.push_back((first ? 0x80 : 0) | (last ? 0x40 : 0) | type);
            buf_.insert(buf_.end(), p, p + n);
            flush();
            p += n; left -= n; first = false;
        }
    }

private:
    void begin(uint32_t ts, bool marker) {
        const uint16_t s = seq_++;
        buf_.assign({0x80, uint8_t((marker ? 0x80 : 0) | 96),     // версія 2; payload type 96
                     uint8_t(s >> 8), uint8_t(s),
                     uint8_t(ts >> 24), uint8_t(ts >> 16), uint8_t(ts >> 8), uint8_t(ts),
                     uint8_t(ssrc_ >> 24), uint8_t(ssrc_ >> 16), uint8_t(ssrc_ >> 8), uint8_t(ssrc_)});
    }
    void flush() { send_(buf_.data(), buf_.size()); }

    uint32_t ssrc_;
    size_t max_;
    Send send_;
    uint16_t seq_ = 0;
    std::vector<uint8_t> buf_;
};
