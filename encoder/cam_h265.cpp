// Камера -> H.265 зі зміною бітрейту та QP під час роботи.
// Збірка (OpenCV 5 у /usr/local):
//   g++ -O2 -std=c++17 cam_h265.cpp -o cam_h265 -I/usr/local/include/opencv5 -L/usr/local/lib -lopencv_core -lopencv_imgproc -lopencv_imgcodecs -lopencv_videoio $(pkg-config --cflags --libs x265)
// Запуск:  ./cam_h265        камера 0
//          ./cam_h265 test   синтетична картинка без камери
//          ./cam_h265 image ../images/kodim23.png   картинка з файлу, що рівномірно зміщується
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
#include <opencv2/opencv.hpp>
#include <x265.h>
#include <cstdio>
#include <iterator>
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

// Лише кодує: кадр -> список NAL. Куди їх подіти (файл, RTP), вирішує той, хто викликав.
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

    // Повертає всі NAL кадру. Вони дійсні лише до наступного виклику encode / flush / setBitrate / setQp.
    std::vector<Nal> encode(const cv::Mat& bgr) {
        cv::cvtColor(bgr, yuv_, cv::COLOR_BGR2YUV_I420);
        x265_picture* pic = pic_.get();
        pic->planes[0] = yuv_.data;
        pic->planes[1] = yuv_.data + w_ * h_;
        pic->planes[2] = yuv_.data + w_ * h_ * 5 / 4;
        pic->stride[0] = w_;
        pic->stride[1] = pic->stride[2] = w_ / 2;
        pic->pts = pts_++;
        pic->forceqp = qp_ < 0 ? X265_QP_AUTO : qp_ + 1;   // у x265 тут QP + 1
        return encodePicture(pic);
    }

    // Кадри, що лишилися в черзі кодера. Викликати, доки не поверне порожній список.
    std::vector<Nal> flush() { return encodePicture(nullptr); }

private:
    void restartEncoder() {
        enc_.reset();
        enc_.reset(x265_encoder_open(param_.get()));
        if (!enc_) throw std::runtime_error("x265_encoder_open");
    }

    std::vector<Nal> encodePicture(x265_picture* pic) {
        x265_nal* nal = nullptr;
        uint32_t n = 0;
        if (x265_encoder_encode(enc_.get(), &nal, &n, pic, nullptr) < 0)
            throw std::runtime_error("x265 encode");
        std::vector<Nal> nals;
        for (uint32_t i = 0; i < n; ++i)
            nals.push_back({nal[i].payload, nal[i].sizeBytes, int(nal[i].type)});
        return nals;
    }

    struct Del {
        void operator()(x265_param* p)   const { x265_param_free(p); }
        void operator()(x265_encoder* e) const { x265_encoder_close(e); }
        void operator()(x265_picture* p) const { x265_picture_free(p); }
    };
    int w_, h_, qp_ = -1;
    int64_t pts_ = 0;
    cv::Mat yuv_;
    std::unique_ptr<x265_param, Del>   param_;
    std::unique_ptr<x265_encoder, Del> enc_;
    std::unique_ptr<x265_picture, Del> pic_;
};

// Записує NAL у файл один за одним. Повертає кількість байтів.
size_t writeFile(const std::vector<Nal>& nals, FILE* out) {
    size_t bytes = 0;
    for (const Nal& nal : nals) bytes += fwrite(nal.data, 1, nal.size, out);
    return bytes;
}

// Етап показу: заданий бітрейт (kbps > 0) або фіксований QP (kbps = 0).
struct Stage { int kbps, qp; };
const Stage STAGES[] = {{4000, 0}, {2000, 0}, {1500, 0}, {1000, 0}, {500, 0},
                        {0, 10}, {0, 20}, {0, 40}, {0, 50}};
const int STAGE_SEC = 3;                       // тривалість кожного етапу, с

int main(int argc, char** argv) {
    const int W = 640, H = 480, FPS = 30;
    const std::string mode = argc > 1 ? argv[1] : "";
    const bool test = mode == "test", image = mode == "image";

    cv::VideoCapture cam;
    cv::Mat still;                             // картинка з файлу для режиму image
    if (image) {
        if (argc < 3) { fprintf(stderr, "Вкажіть файл: ./cam_h265 image файл.png\n"); return 1; }
        still = cv::imread(argv[2]);
        if (still.empty()) { fprintf(stderr, "Не вдалося відкрити %s\n", argv[2]); return 1; }
        // вирізаємо середину з пропорцією W:H, щоб картинка не розтягнулася
        const int cw = std::min(still.cols, still.rows * W / H);
        const int ch = std::min(still.rows, still.cols * H / W);
        const cv::Rect mid((still.cols - cw) / 2, (still.rows - ch) / 2, cw, ch);
        cv::resize(still(mid), still, {W, H}, 0, 0, cv::INTER_AREA);
    } else if (!test) {
        cam.open(0);
        if (!cam.isOpened()) { fprintf(stderr, "Камеру не знайдено\n"); return 1; }
        cam.set(cv::CAP_PROP_FRAME_WIDTH, W);
        cam.set(cv::CAP_PROP_FRAME_HEIGHT, H);
        cam.set(cv::CAP_PROP_FPS, FPS);
    }

    FILE* out = fopen("out.h265", "wb");
    if (!out) { perror("out.h265"); return 1; }

    H265Encoder enc(W, H, FPS, STAGES[0].kbps);
    cv::Mat frame, noise(H, W, CV_8UC3);
    size_t bytes = 0;
    std::string label;                         // поточний режим, напис на кадрі
    const int stageLen = STAGE_SEC * FPS;
    const int total = stageLen * int(std::size(STAGES));

    for (int i = 0; i < total; ++i) {
        if (test || image) {                   // рухома картинка: шум або файл
            if (test && i == 0) { cv::randu(noise, 0, 256); cv::GaussianBlur(noise, noise, {5, 5}, 0); }
            cv::Mat m = cv::Mat_<double>({2, 3}, 
                {  1.0, 0.0, i * 1.7,
                   0.0, 1.0, i * 0.9
                });
            cv::warpAffine(image ? still : noise, frame, m, {W, H}, cv::INTER_LINEAR, cv::BORDER_WRAP);
            if (test) {                        // свіжий шум, який не можна передбачити
                cv::Mat grain(H, W, CV_8UC3);
                cv::randn(grain, 0, 6);
                frame += grain;
            }
        } else {
            if (!cam.read(frame)) break;
            if (frame.cols != W || frame.rows != H) cv::resize(frame, frame, {W, H});
        }

        // Тут мали б бути звіти приймача про втрати; для прикладу діємо за часом.
        if (i % stageLen == 0) {
            const Stage& st = STAGES[i / stageLen];
            if (st.kbps > 0) { enc.setBitrate(st.kbps); label = std::to_string(st.kbps) + " kbps"; }
            else             { enc.setQp(st.qp);        label = "QP " + std::to_string(st.qp); }
            printf("--- %s\n", label.c_str());
        }

        // Напис до кодування: стає частиною картинки. Чорний контур, зверху білий текст.
        const std::string text = (mode.empty() ? "camera" : mode) + "  " + label + "  " + std::to_string(FPS) + " fps";
        cv::putText(frame, text, {12, 32}, cv::FONT_HERSHEY_SIMPLEX, 0.8, {0, 0, 0}, 5, cv::LINE_AA);
        cv::putText(frame, text, {12, 32}, cv::FONT_HERSHEY_SIMPLEX, 0.8, {255, 255, 255}, 2, cv::LINE_AA);

        const std::vector<Nal> nals = enc.encode(frame);   // 1. кодування
        bytes += writeFile(nals, out);                     // 2. запис; тут же можна віддати NAL в RTP
        if ((i + 1) % FPS == 0) {
            printf("%2d с: %5zu кбіт/с\n", (i + 1) / FPS, bytes * 8 / 1000);
            bytes = 0;
        }
    }
    for (auto nals = enc.flush(); !nals.empty(); nals = enc.flush()) writeFile(nals, out);
    fclose(out);
}
