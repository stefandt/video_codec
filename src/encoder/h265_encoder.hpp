// Кодер H.265 на основі x265: кадр OpenCV -> список NAL. Куди їх подіти, вирішує той, хто викликав.
// Збірка: заголовки OpenCV і x265, бібліотеки opencv_core, opencv_imgproc, x265.
//
// ===== Глосарій =====
//
// Потік
//   NAL      блок потоку H.265: заголовок 2 байти + дані. Один кадр = один або кілька NAL.
//   Annex B  запис NAL у файл один за одним; перед кожним стартовий код 00 00 01 або 00 00 00 01.
//            В RTP стартових кодів немає, межі задають пакети.
//   Тип NAL  6 бітів у першому байті заголовка: type = (byte0 >> 1) & 0x3F.
//
// Типи NAL (номер, назва)
//   0, 1     TRAIL    звичайний кадр (у нас P). 1: на нього посилаються інші, 0: не посилаються
//                     (у межах свого часового шару)
//   2-5      TSA/STSA перехід між часовими шарами (у нас немає)
//   6-9      RADL/RASL кадри, які показують перед ключовим, а передають після нього (у нас немає)
//   16-18    BLA      ключовий кадр у місці склейки потоків (у нас немає)
//   19, 20   IDR      ключовий кадр, повний старт: далі ніхто не посилається на кадри до нього
//   21       CRA      ключовий кадр, з якого теж можна почати, але без повного скидання
//   32       VPS      загальні налаштування потоку: шари, профіль, рівень
//   33       SPS      налаштування послідовності: розмір кадру, формат кольору, розмір блоків
//   34       PPS      налаштування кадрів: початковий QP, чи може QP мінятися всередині кадру
//   35       AUD      позначка початку кадру (у нас вимкнено)
//   36, 37   EOS/EOB  кінець послідовності / кінець потоку
//   39, 40   SEI      додаткові дані, для декодування не потрібні (версія кодера, час, HDR)
//   48, 49   AP/FU    є лише в RTP (RFC 7798): кілька малих NAL в одному пакеті / шматок великого NAL
//   Без VPS, SPS і PPS кадр не декодувати.
//
// Кадри
//   I        стиснений сам по собі, найбільший
//   P        зміни відносно попередніх кадрів, малий
//   B        може посилатися і на минулі, і на майбутні кадри; додає затримку, тому вимкнено
//   GOP      кадри від одного ключового до наступного (у нас до 30 кадрів = 1 с)
//   CTU      блоки, на які ділиться кадр (у H.265 до 64x64, у нас 32x32)
//   I420     вхід кодера: яскравість Y повного розміру, колір U і V удвічі менші по ширині й висоті
//
// Керування розміром
//   QP       грубість стиснення, 0..51: більше = гірша якість і менший розмір; +6 = удвічі грубіше
//   ABR      кодер сам підбирає QP під середній бітрейт
//   VBV      модель буфера приймача: обмежує сплески бітрейту
//   CBR      майже сталий бітрейт: ABR + VBV з максимумом, що дорівнює середньому
//   CQP      сталий QP, бітрейт не обмежений
//
// Запит ключового кадру через RTCP
//   RTP      несе відео від відправника до приймача; сам запитів не має
//   RTCP     супутній протокол зі службовими повідомленнями, зокрема від приймача назад
//   NACK     "не дійшли пакети з такими номерами": відправник повторює пакети (RFC 4585, PT 205, FMT 1)
//   PLI      "втратив картинку" (RFC 4585, PT 206, FMT 1, 12 байтів). Повідомлення про проблему:
//            як її виправити, вирішує відправник, зазвичай ключовим кадром
//   FIR      "дай повний кадр" (RFC 5104, PT 206, FMT 4, від 20 байтів). Команда: ключовий кадр
//            обов'язковий. Для нового глядача чи перемикання джерела, не для втрат. Має номер
//            запиту, щоб повтор того самого запиту не дав зайвий ключовий кадр
//   Шлях: приймач бачить втрату -> NACK; не допомогло -> PLI -> відправник викликає
//   requestKeyframe() -> наступний кадр ключовий, з VPS/SPS/PPS -> картинка відновлена.
//
// Intra refresh (у нас вимкнено)
//   Замість великого ключового кадру через P-кадри рухається смуга I-блоків, зліва направо:
//   за один період оновлюється вся картинка, а розмір кадрів майже рівний.
//   Увімкнути:  p->bIntraRefresh = 1;  період = keyframeMax; open GOP кодер вимикає сам.
//   Команда:    x265_encoder_intra_refresh(enc);  почати нову смугу з наступного P-кадру, не чекаючи
//               періоду (якщо смуга вже йде, після неї). Діє лише з bIntraRefresh = 1.
//   Навіщо: за заданого бітрейту кодер стримує розмір ключового кадру, тому QP у нього ВИЩИЙ, ніж
//   у сусідніх P, і якість раз на секунду просідає. 500 кбіт/с, картинка з папугами, без написів:
//                          QP ключового / сусідніх P   найгірший PSNR   найбільший кадр
//     ключові кадри        32 / 27                     37.9 дБ          8.5 КБ
//     intra refresh        ключових немає              40.0 дБ          3.7 КБ
//   Ціна (x265 4.1, один втрачений кадр, декодер ffmpeg): з ключовими кадрами картинка повністю
//   відновилася на наступному ключовому, з intra refresh не відновилася і за 108 кадрів, навіть
//   після команди. Новий глядач теж не має звідки почати. Тому на PLI і FIR і в цьому режимі
//   відповідаємо requestKeyframe(): вона працює, картинка відновлюється з того ж кадру.
#pragma once
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <x265.h>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

// Один NAL: вказівник на пам'ять кодера, дані не копіюються.
struct Nal {
    const uint8_t* data;                       // разом зі стартовим кодом 00 00 (00) 01
    size_t size;                               // байти
    int type;                                  // 32 VPS, 33 SPS, 34 PPS, 19-21 ключовий кадр, 1 P-кадр
};

// Результат кодування одного кадру.
struct EncodedFrame {
    std::vector<Nal> nals;
    double qp = 0;                             // середній QP, який кодер застосував насправді
    cv::Mat inY, outY;                         // яскравість: вхід кодера і те, що побачить декодер

    size_t bytes() const { size_t n = 0; for (const Nal& nal : nals) n += nal.size; return n; }
    bool key() const {                         // чи є серед NAL ключовий кадр
        for (const Nal& nal : nals) if (nal.type >= 16 && nal.type <= 21) return true;
        return false;
    }
};

// Лише кодує: кадр -> список NAL. Куди їх подіти (файл, RTP), вирішує той, хто викликав.
//
// Кодер і декодер у нас із різних бібліотек:
//                  кодер (цей файл)         декодер (src/rtp/h265_decoder.hpp)
//   бібліотека     libx265                  libavcodec (частина FFmpeg; програму ffmpeg не запускаємо)
//   створити       x265_encoder_open()      avcodec_find_decoder(), avcodec_alloc_context3(), avcodec_open2()
//   кадр           x265_encoder_encode()    avcodec_send_packet(), потім avcodec_receive_frame()
//   закрити        x265_encoder_close()     avcodec_free_context()
//   Чому різні: x265 вміє лише кодувати. Кодувати можна й через libavcodec (усередині буде та сама
//   x265), але напряму маємо QP кожного кадру, список NAL і відновлену картинку (outY).
//   Налаштування: кодеру задаємо розмір, частоту кадрів і бітрейт. Декодер розмір і формат читає
//   з VPS, SPS і PPS у потоці, тому без ключового кадру не почне.
class H265Encoder {
public:
    H265Encoder(int w, int h, int fps, int kbps) : w_(w), h_(h), param_(x265_param_alloc()) {
        // zerolatency: без B-кадрів і без lookahead
        if (!param_ || x265_param_default_preset(param_.get(), "ultrafast", "zerolatency") < 0)
            throw std::runtime_error("x265 preset");
        x265_param* p = param_.get();
        p->sourceWidth  = w;
        p->sourceHeight = h;
        p->fpsNum = fps;
        p->fpsDenom = 1;
        p->internalCsp = X265_CSP_I420;
        p->keyframeMax = fps;            // ключовий кадр раз на 1 с
        // VPS/SPS/PPS (налаштування, без яких кадр не декодувати) перед кожним ключовим кадром.
        // Потрібно, щоб приймач міг почати з будь-якого ключового кадру й пережити втрату пакетів.
        // PPS міняється між режимами бітрейту і QP: зі старим PPS картинка розсипається.
        // Тому для MP4 без перекодування: ffmpeg -c copy -tag:v hev1 (hvc1 лишає тільки перший PPS).
        p->bRepeatHeaders = 1;
        p->bAnnexB = 1;
        p->bEmitInfoSEI = 0;             // без текстового опису кодера (~2,4 КБ на ключовий кадр)
        p->logLevel = X265_LOG_WARNING;
        setBitrate(kbps);
        pic_.reset(x265_picture_alloc());
        x265_picture_init(p, pic_.get());
        info_.reset(x265_picture_alloc());
        x265_picture_init(p, info_.get());
    }

    // Новий бітрейт, кбіт/с. Кодер відкривається заново, тому наступний кадр буде ключовим.
    // x265_encoder_reconfig() тут не годиться: у x265 3.5 він повертає успіх,
    // але бітрейт не змінюється. Завдяки zerolatency незакодованих кадрів у черзі немає.
    void setBitrate(int kbps) {
        qp_ = -1;
        param_->rc.rateControlMode = X265_RC_ABR;
        param_->rc.bitrate       = kbps;
        param_->rc.vbvMaxBitrate = kbps;       // CBR: максимум = середнє
        param_->rc.vbvBufferSize = kbps / 4;   // буфер 250 мс
        restartEncoder();
    }

    // qp: 0..51, однаковий для всіх кадрів; бітрейт при цьому не обмежений.
    // VBV вимикаємо: інакше він змінює заданий QP. Назад до бітрейту: setBitrate().
    void setQp(int qp) {
        qp_ = qp;
        if (param_->rc.rateControlMode == X265_RC_CQP) return;   // далі QP міняється без перезапуску
        param_->rc.rateControlMode = X265_RC_CQP;
        param_->rc.qp            = qp;
        param_->rc.vbvMaxBitrate = 0;
        param_->rc.vbvBufferSize = 0;
        restartEncoder();
    }

    // Наступний кадр буде ключовим, без перезапуску кодера; діє на один кадр.
    // Викликати, коли від приймача прийшов RTCP PLI або FIR. Частоту запитів обмежує той,
    // хто викликає: ключові кадри великі й самі перевантажують слабкий канал.
    void requestKeyframe() { keyRequested_ = true; }

    // Повертає всі NAL кадру. Вони, а також inY і outY, дійсні лише до наступного виклику encode / flush / setBitrate / setQp.
    EncodedFrame encode(const cv::Mat& bgr) {
        // Площини нижче розраховано саме на w_ x h_: інший розмір означав би читання чужої пам'яті.
        if (bgr.type() != CV_8UC3 || bgr.cols != w_ || bgr.rows != h_)
            throw std::invalid_argument("encode: кадр " + std::to_string(bgr.cols) + "x" + std::to_string(bgr.rows) +
                                        " " + cv::typeToString(bgr.type()) + ", а потрібен " +
                                        std::to_string(w_) + "x" + std::to_string(h_) + " CV_8UC3");
        cv::cvtColor(bgr, yuv_, cv::COLOR_BGR2YUV_I420);
        x265_picture* pic = pic_.get();
        pic->planes[0] = yuv_.data;
        pic->planes[1] = yuv_.data + w_ * h_;
        pic->planes[2] = yuv_.data + w_ * h_ * 5 / 4;
        pic->stride[0] = w_;
        pic->stride[1] = pic->stride[2] = w_ / 2;
        pic->pts = pts_++;
        pic->forceqp = qp_ < 0 ? X265_QP_AUTO : qp_ + 1;   // у x265 тут QP + 1
        // просимо IDR, але з open GOP (типово для x265) кодер видає CRA; почати декодування можна з обох
        pic->sliceType = keyRequested_ ? X265_TYPE_IDR : X265_TYPE_AUTO;
        keyRequested_ = false;
        return encodePicture(pic);
    }

    // Кадри, що лишилися в черзі кодера. Викликати, доки nals не стане порожнім.
    EncodedFrame flush() { return encodePicture(nullptr); }

private:
    void restartEncoder() {
        enc_.reset();
        enc_.reset(x265_encoder_open(param_.get()));
        if (!enc_) throw std::runtime_error("x265_encoder_open");
    }

    EncodedFrame encodePicture(x265_picture* pic) {
        x265_nal* nal = nullptr;
        uint32_t n = 0;
        if (x265_encoder_encode(enc_.get(), &nal, &n, pic, info_.get()) < 0)
            throw std::runtime_error("x265 encode");
        EncodedFrame f;
        for (uint32_t i = 0; i < n; ++i)
            f.nals.push_back({nal[i].payload, nal[i].sizeBytes, int(nal[i].type)});
        if (n > 0) f.qp = info_->frameData.qp;
        if (n > 0 && pic) {                    // без черги (zerolatency) на виході той самий кадр, що на вході
            f.inY  = cv::Mat(h_, w_, CV_8U, pic->planes[0],   pic->stride[0]);
            f.outY = cv::Mat(h_, w_, CV_8U, info_->planes[0], info_->stride[0]);
        }
        return f;
    }

    struct Del {
        void operator()(x265_param* p)   const { x265_param_free(p); }
        void operator()(x265_encoder* e) const { x265_encoder_close(e); }
        void operator()(x265_picture* p) const { x265_picture_free(p); }
    };
    int w_, h_, qp_ = -1;
    int64_t pts_ = 0;
    bool keyRequested_ = false;
    cv::Mat yuv_;
    std::unique_ptr<x265_param, Del>   param_;
    std::unique_ptr<x265_encoder, Del> enc_;
    std::unique_ptr<x265_picture, Del> pic_;    // вхідний кадр
    std::unique_ptr<x265_picture, Del> info_;   // дані про закодований кадр: QP, відновлена картинка
};
