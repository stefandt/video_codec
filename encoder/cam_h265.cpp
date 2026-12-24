// Камера -> H.265 зі зміною бітрейту та QP під час роботи.
// Збірка:  g++ -O2 -std=c++17 cam_h265.cpp -o cam_h265 $(pkg-config --cflags --libs opencv4 x265)
// Запуск:  ./cam_h265        камера 0
//          ./cam_h265 test   синтетична картинка без камери
#include <opencv2/opencv.hpp>
#include <x265.h>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>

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
        p->bRepeatHeaders = 1;           // VPS/SPS/PPS перед кожним ключовим кадром
        p->bAnnexB = 1;
        p->logLevel = X265_LOG_WARNING;
        p->rc.rateControlMode = X265_RC_ABR;
        setBitrate(kbps);
        pic_.reset(x265_picture_alloc());
        x265_picture_init(p, pic_.get());
    }

    // Новий бітрейт, кбіт/с. Кодер відкривається заново, тому наступний кадр буде ключовим.
    // x265_encoder_reconfig() тут не годиться: у x265 3.5 він повертає успіх,
    // але бітрейт не змінюється. Завдяки zerolatency незакодованих кадрів у черзі немає.
    void setBitrate(int kbps) {
        param_->rc.bitrate       = kbps;
        param_->rc.vbvMaxBitrate = kbps;       // CBR: максимум = середнє
        param_->rc.vbvBufferSize = kbps / 4;   // буфер 250 мс
        enc_.reset();
        enc_.reset(x265_encoder_open(param_.get()));
        if (!enc_) throw std::runtime_error("x265_encoder_open");
    }

    // qp: 0..51 фіксує QP з наступного кадру, без перезапуску; -1 повертає автоматичний вибір.
    void setQp(int qp) { qp_ = qp; }

    // Повертає кількість байтів, записаних у out.
    size_t encode(const cv::Mat& bgr, FILE* out) {
        cv::cvtColor(bgr, yuv_, cv::COLOR_BGR2YUV_I420);
        x265_picture* pic = pic_.get();
        pic->planes[0] = yuv_.data;
        pic->planes[1] = yuv_.data + w_ * h_;
        pic->planes[2] = yuv_.data + w_ * h_ * 5 / 4;
        pic->stride[0] = w_;
        pic->stride[1] = pic->stride[2] = w_ / 2;
        pic->pts = pts_++;
        pic->forceqp = qp_ < 0 ? X265_QP_AUTO : qp_ + 1;   // у x265 тут QP + 1
        return write(pic, out);
    }

    void flush(FILE* out) { while (write(nullptr, out) > 0) {} }

private:
    size_t write(x265_picture* pic, FILE* out) {
        x265_nal* nal = nullptr;
        uint32_t n = 0;
        if (x265_encoder_encode(enc_.get(), &nal, &n, pic, nullptr) < 0)
            throw std::runtime_error("x265 encode");
        size_t bytes = 0;
        for (uint32_t i = 0; i < n; ++i) {     // тут NAL можна віддати в RTP
            fwrite(nal[i].payload, 1, nal[i].sizeBytes, out);
            bytes += nal[i].sizeBytes;
        }
        return bytes;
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

int main(int argc, char** argv) {
    const int W = 640, H = 480, FPS = 30;
    const bool test = argc > 1 && std::string(argv[1]) == "test";

    cv::VideoCapture cam;
    if (!test) {
        cam.open(0);
        if (!cam.isOpened()) { fprintf(stderr, "Камеру не знайдено\n"); return 1; }
        cam.set(cv::CAP_PROP_FRAME_WIDTH, W);
        cam.set(cv::CAP_PROP_FRAME_HEIGHT, H);
        cam.set(cv::CAP_PROP_FPS, FPS);
    }

    FILE* out = fopen("out.h265", "wb");
    if (!out) { perror("out.h265"); return 1; }

    H265Encoder enc(W, H, FPS, 2000);
    cv::Mat frame, noise(H, W, CV_8UC3);
    size_t bytes = 0;

    for (int i = 0; i < 10 * FPS; ++i) {
        if (test) {                            // рухомий шум: важка картинка
            if (i == 0) { cv::randu(noise, 0, 256); cv::GaussianBlur(noise, noise, {5, 5}, 0); }
            cv::Mat m = (cv::Mat_<double>(2, 3) << 1, 0, i * 1.7 , 0, 1, i * 0.9);
            cv::warpAffine(noise, frame, m, noise.size(), cv::INTER_LINEAR, cv::BORDER_WRAP);
            cv::Mat grain(H, W, CV_8UC3);
            cv::randn(grain, 0, 6);
            frame += grain;
        } else {
            if (!cam.read(frame)) break;
            if (frame.cols != W || frame.rows != H) cv::resize(frame, frame, {W, H});
        }

        // Тут мали б бути звіти приймача про втрати; для прикладу діємо за часом.
        if (i == 3 * FPS) { printf("--- бітрейт 500\n"); enc.setBitrate(500); }
        if (i == 6 * FPS) { printf("--- QP = 40\n");      enc.setQp(40); }
        if (i == 8 * FPS) { printf("--- QP авто, бітрейт 1500\n"); enc.setQp(-1); enc.setBitrate(1500); }

        bytes += enc.encode(frame, out);
        if ((i + 1) % FPS == 0) {
            printf("%2d с: %5zu кбіт/с\n", (i + 1) / FPS, bytes * 8 / 1000);
            bytes = 0;
        }
    }
    enc.flush(out);
    fclose(out);
}
