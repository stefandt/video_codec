// Депакетизатор RTP -> H.265 (RFC 7798): збирає з пакетів цілі кадри у форматі Annex B.
// Будова пакетів описана в rtp_h265_packetizer.hpp, п. 3 і 4.
// Тут пакети вважаємо впорядкованими: перестановки й повтори виправить jitter buffer (крок 2.3).
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <utility>
#include <vector>

struct RtpFrame {
    std::vector<uint8_t> data;                 // усі NAL кадру, перед кожним 00 00 00 01
    uint32_t ts = 0;                           // час кадру, 1/90000 с
    bool complete = true;                      // false: якийсь пакет кадру загублено
    bool lossBefore = false;                   // true: перед кадром був пропуск, могли зникнути цілі кадри
};

// Чи є в кадрі ключовий NAL (типи 16-21). Усередині NAL стартовий код трапитися не може.
inline bool isKeyFrame(const RtpFrame& f) {
    static const uint8_t code[] = {0, 0, 0, 1};
    for (auto nal = f.data.begin(); f.data.end() - nal > 4; ) {
        const int type = (nal[4] >> 1) & 0x3F;
        if (type >= 16 && type <= 21) return true;
        nal = std::search(nal + 4, f.data.end(), code, code + 4);
    }
    return false;
}

// Накопичує дані, доки не збере весь кадр, і лише тоді віддає його через onFrame.
//   Кадр = усі його NAL разом, в одному RtpFrame::data, перед кожним стартовий код:
//     ключовий кадр   [код][VPS] [код][SPS] [код][PPS] [код][IDR або CRA]
//     звичайний кадр  [код][TRAIL_R]
//   VPS, SPS і PPS окремо не віддаємо: у них той самий ts, що в ключового кадру, а без них
//   його не декодувати. Якщо кадр поділено на кілька слайсів, тут будуть вони всі.
//   Один виклик onUdpPacket() = одна UDP-датаграма = один RTP-пакет. У ньому цілий NAL або
//   фрагмент NAL (FU), тому на кадр потрібно багато викликів; між ними він росте у frame_.
//   Кінець кадру: marker = 1. Якщо пакет із marker загубився, то новий ts.
//   Чому кадр, а не окремий NAL: лише в кінці кадру відомо, чи він цілий, а час ts один на кадр.
class RtpH265Depacketizer {
public:
    using OnFrame = std::function<void(const RtpFrame&)>;

    explicit RtpH265Depacketizer(OnFrame onFrame) : onFrame_(std::move(onFrame)) {}
    
    // data, size: вміст однієї UDP-датаграми, від заголовка RTP. Прийти може будь-що, навіть сміття:
    // чужі й обрізані пакети мовчки відкидаємо.
    void onUdpPacket(const uint8_t* data, size_t size) {
        if (size < RTP_HEADER) return;
        const uint8_t version = data[0] >> 6;
        const bool hasPadding = data[0] & 0x20;       // P: у кінці пакета зайві байти
        const bool hasExtension = data[0] & 0x10;     // X: після заголовка є розширення
        const uint8_t csrcCount = data[0] & 0x0F;     // CC: скільки CSRC по 4 байти після заголовка
        if (version != 2) return;
        const bool marker = data[1] & 0x80;
        const uint8_t payloadType = data[1] & 0x7F;
        if (payloadType != PAYLOAD_TYPE) return;
        const uint16_t seq = readU16(data + 2);
        const uint32_t ts = readU32(data + 4);

        // Де лежать корисні дані:
        //   [заголовок RTP, 12][CSRC, 4 * CC][розширення, якщо X][корисні дані][доповнення, якщо P]
        size_t begin = RTP_HEADER + csrcCount * 4u;
        if (hasExtension) {                    // [профіль, 2][довжина в словах по 4 байти, 2][дані]
            if (size < begin + 4) return;
            begin += 4 + readU16(data + begin + 2) * 4u;
        }
        size_t end = size;
        if (hasPadding) {                      // останній байт: скільки байтів доповнення, разом із ним
            const uint8_t padding = data[size - 1];
            if (padding == 0 || padding > size) return;
            end -= padding;
        }
        if (end == begin) {                    // саме доповнення без даних: номер зайнято, але це не втрата
            if (lastSeq_ && seq == uint16_t(*lastSeq_ + 1)) lastSeq_ = seq;
            return;
        }
        if (end < begin + NAL_HEADER) return;
        const uint8_t* payload = data + begin;
        const size_t payloadSize = end - begin;

        if (hasGap(seq)) {
            if (frameOpen_) frame_.complete = false;
            insideNal_ = false;                // кінець NAL міг зникнути: далі не приклеюємо
            if (frameOpen_ && frame_.ts != ts) finishFrame();
            if (!frameOpen_) {
                openFrame(ts);
                frame_.lossBefore = true;
                frame_.complete = startsFrame(payload, payloadSize);
            }
        } else {
            if (frameOpen_ && frame_.ts != ts) finishFrame();   // відправник без marker: це не втрата
            if (!frameOpen_) openFrame(ts);
        }

        const uint8_t type = nalType(payload[0]);
        if (type < TYPE_AP) appendNal(payload, payloadSize);
        else if (type == TYPE_FU) appendFragment(payload, payloadSize);
        else frame_.complete = false;          // AP, PACI та інші не підтримуємо: їхні дані втрачено

        if (marker) finishFrame();
    }

    // Потік закінчився: віддати останній кадр, якщо його marker не прийшов.
    // Чи були після нього ще пакети, не знаємо, тому кадр неповний.
    void flush() {
        if (!frameOpen_) return;
        frame_.complete = false;
        finishFrame();
    }

private:
    static constexpr size_t RTP_HEADER = 12, NAL_HEADER = 2, FU_HEADER = 1;   // байти
    static constexpr uint8_t PAYLOAD_TYPE = 96;                               // H.265, як у відправнику
    static constexpr uint8_t TYPE_VPS = 32, TYPE_AUD = 35, TYPE_AP = 48, TYPE_FU = 49;

    // Числа в мережі йдуть старшим байтом уперед.
    static uint16_t readU16(const uint8_t* p) { return uint16_t(p[0] << 8 | p[1]); }
    static uint32_t readU32(const uint8_t* p) { return uint32_t(readU16(p)) << 16 | readU16(p + 2); }

    // Перший байт заголовка NAL: F (1), Type (6), старший біт LayerId (1).
    static uint8_t nalType(uint8_t byte0) { return (byte0 >> 1) & 0x3F; }

    // Чи міг перед цим пакетом зникнути інший. Для першого пакета не знаємо, тому true.
    bool hasGap(uint16_t seq) {
        const bool gap = !lastSeq_ || seq != uint16_t(*lastSeq_ + 1);   // після 65535 іде 0
        lastSeq_ = seq;
        return gap;
    }

    // Чи починає цей пакет кадр. Після втрати на межі кадрів номери не кажуть, чиї пакети зникли:
    // кінець старого кадру чи початок нового. Це видно з першого пакета, що прийшов:
    //   VPS або AUD                    початок
    //   перший слайс звичайного кадру  початок: біт first_slice_segment_in_pic_flag = 1
    //   ключовий слайс, SPS, PPS       не початок: перед ними мав бути VPS (bRepeatHeaders = 1)
    //   FU з S = 0                     не початок
    static bool startsFrame(const uint8_t* payload, size_t size) {
        uint8_t type = nalType(payload[0]);
        size_t body = NAL_HEADER;              // де починається тіло NAL
        if (type == TYPE_FU) {
            if (size < NAL_HEADER + FU_HEADER || !(payload[2] & 0x80)) return false;
            type = payload[2] & 0x3F;
            body += FU_HEADER;
        }
        if (type == TYPE_VPS || type == TYPE_AUD) return true;
        return type < 16 && size > body && (payload[body] & 0x80);
    }

    // Цілий NAL: [заголовок NAL, 2 байти][тіло]. Копіюємо як є.
    void appendNal(const uint8_t* payload, size_t size) {
        appendStartCode();
        frame_.data.insert(frame_.data.end(), payload, payload + size);
    }

    // Фрагмент NAL: [заголовок пакета, 2 байти: Type = 49][заголовок FU, 1 байт][тіло].
    //   Заголовок FU: S (1) перший фрагмент, E (1) останній, FuType (6) справжній тип NAL.
    //   Заголовок NAL відновлюємо з першого фрагмента: F, LayerId і TID із заголовка пакета, тип із FuType.
    void appendFragment(const uint8_t* payload, size_t size) {
        if (size < NAL_HEADER + FU_HEADER) { frame_.complete = false; return; }
        const uint8_t fuHeader = payload[2];
        const bool isFirst = fuHeader & 0x80;
        const bool isLast = fuHeader & 0x40;
        const uint8_t fuType = fuHeader & 0x3F;

        if (isFirst) {
            appendStartCode();
            frame_.data.push_back(uint8_t((payload[0] & 0x81) | fuType << 1));
            frame_.data.push_back(payload[1]);
            insideNal_ = true;
        }
        if (!insideNal_) { frame_.complete = false; return; }   // початок NAL загублено
        frame_.data.insert(frame_.data.end(), payload + NAL_HEADER + FU_HEADER, payload + size);
        if (isLast) insideNal_ = false;
    }

    void appendStartCode() { frame_.data.insert(frame_.data.end(), {0, 0, 0, 1}); }

    void openFrame(uint32_t ts) {
        frameOpen_ = true;
        frame_.ts = ts;
    }

    void finishFrame() {
        if (insideNal_) frame_.complete = false;                // останній NAL не дійшов до кінця
        insideNal_ = false;
        frameOpen_ = false;
        onFrame_(frame_);
        frame_ = {};
    }

    OnFrame onFrame_;
    RtpFrame frame_;                           // кадр, який зараз збираємо
    bool frameOpen_ = false;                   // кадр розпочато, але ще не віддано
    bool insideNal_ = false;                   // NAL розпочато фрагментом S, але E ще не було
    std::optional<uint16_t> lastSeq_;          // номер попереднього пакета
};
