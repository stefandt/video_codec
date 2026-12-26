// Камера -> H.265 зі зміною бітрейту та QP під час роботи.
// Збірка (OpenCV 5 у /usr/local):
//   g++ -O2 -std=c++17 cam_h265.cpp -o cam_h265 -I/usr/local/include/opencv5 -L/usr/local/lib -lopencv_core -lopencv_imgproc -lopencv_imgcodecs -lopencv_videoio $(pkg-config --cflags --libs x265)
// Запуск:  ./cam_h265        камера 0
//          ./cam_h265 test   синтетична картинка без камери
//          ./cam_h265 image ../../data/parrot.png   картинка з файлу, що рівномірно зміщується
//          ./cam_h265 video ../../data/test_h265_1080p30.mp4 6   відео з файлу, з 6-ї секунди;
//                            кожен етап стискає той самий відрізок (6 с) у розмірі оригіналу
//          ./cam_h265 video ../../data/test_h265_1080p30.mp4 6 640x480   те саме, зменшене до 640x480
// Результат: out.h265    відео
//            frames.csv  рядок на кадр: тип, байти, QP, PSNR, SSIM і їхні середні за вікно
// Ключ --no-text (у будь-якому місці): без написів на кадрі, для точних вимірів
//
// Глосарій (NAL, PPS, типи кадрів, QP, PLI і FIR): на початку h265_encoder.hpp.
//
// Якість (результат проти входу кодера)
//   PSNR     похибка пікселів у дБ, більше = краще; приблизно: 40 і вище відмінно, 30 помітні втрати
//   SSIM     схожість структури, до 1.0 = однакові; ближче до сприйняття ока, ніж PSNR
#include "h265_encoder.hpp"
#include <opencv2/opencv.hpp>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <iterator>
#include <string>
#include <vector>

// Записує NAL у файл один за одним. Повертає кількість байтів.
size_t writeFile(const std::vector<Nal>& nals, FILE* out) {
    size_t bytes = 0;
    for (const Nal& nal : nals) bytes += fwrite(nal.data, 1, nal.size, out);
    return bytes;
}

// SSIM двох картинок CV_8U: гаусове вікно 11x11, sigma 1.5 (Wang та ін., 2004).
// PSNR і SSIM рахуємо самі: x265 робить це лише з докладним журналом (X265_LOG_INFO).
double ssim(const cv::Mat& a8, const cv::Mat& b8) {
    const double C1 = 6.5025, C2 = 58.5225;    // (0.01 * 255)^2 і (0.03 * 255)^2
    cv::Mat a, b;
    a8.convertTo(a, CV_32F);
    b8.convertTo(b, CV_32F);
    auto blur = [](const cv::Mat& m) { cv::Mat r; cv::GaussianBlur(m, r, {11, 11}, 1.5); return r; };
    const cv::Mat ma = blur(a), mb = blur(b);                       // місцеві середні
    const cv::Mat maa = ma.mul(ma), mbb = mb.mul(mb), mab = ma.mul(mb);
    const cv::Mat va = blur(a.mul(a)) - maa, vb = blur(b.mul(b)) - mbb;   // дисперсії
    const cv::Mat cab = blur(a.mul(b)) - mab;                       // коваріація
    const cv::Mat num = (2 * mab + C1).mul(2 * cab + C2);
    const cv::Mat den = (maa + mbb + C1).mul(va + vb + C2);
    cv::Mat map;
    cv::divide(num, den, map);
    return cv::mean(map)[0];
}

// Середні за останні size кадрів (ковзне вікно).
class Window {
public:
    Window(size_t size, int fps) : size_(size), fps_(fps) {}
    void add(size_t bytes, double qp, double psnr, double ssim) {
        q_.push_back({double(bytes), qp, psnr, ssim});
        if (q_.size() > size_) q_.pop_front();
    }
    void clear() { q_.clear(); }
    bool empty() const { return q_.empty(); }
    bool full() const { return q_.size() == size_; }
    double kbps() const { return mean(&Item::bytes) * 8 * fps_ / 1000; }
    double qp()   const { return mean(&Item::qp); }
    double psnr() const { return mean(&Item::psnr); }
    double ssim() const { return mean(&Item::ssim); }

private:
    struct Item { double bytes, qp, psnr, ssim; };
    double mean(double Item::*field) const {
        double s = 0;
        for (const Item& it : q_) s += it.*field;
        return s / q_.size();
    }
    size_t size_;
    int fps_;
    std::deque<Item> q_;
};

// Білий текст із чорним контуром, видно на будь-якому тлі. y: нижній край рядка для кадру висотою
// 480 пікселів; на більшому кадрі текст і відступи пропорційно більші.
void drawText(cv::Mat& frame, const std::string& text, int y) {
    const double k = frame.rows / 480.0;
    const cv::Point at(cvRound(12 * k), cvRound(y * k));
    cv::putText(frame, text, at, cv::FONT_HERSHEY_SIMPLEX, 0.8 * k, {0, 0, 0}, cvRound(5 * k), cv::LINE_AA);
    cv::putText(frame, text, at, cv::FONT_HERSHEY_SIMPLEX, 0.8 * k, {255, 255, 255}, cvRound(2 * k), cv::LINE_AA);
}

// Вирізає середину з пропорцією W:H, щоб картинка не розтягнулася, і зводить до розміру W x H.
cv::Mat fitTo(const cv::Mat& src, int W, int H) {
    const int cw = std::min(src.cols, src.rows * W / H);
    const int ch = std::min(src.rows, src.cols * H / W);
    const cv::Rect mid((src.cols - cw) / 2, (src.rows - ch) / 2, cw, ch);
    cv::Mat out;
    cv::resize(src(mid), out, {W, H}, 0, 0, cv::INTER_AREA);
    return out;
}

// Відкриває відео і пропускає перші skip кадрів. Пропускаємо декодуванням, а не перемотуванням:
// перемотування може потрапити не точно в кадр, а етапи мають стискати однакові кадри.
bool openVideo(cv::VideoCapture& cap, const std::string& file, int skip) {
    if (!cap.open(file)) return false;
    for (int k = 0; k < skip; ++k) if (!cap.grab()) return false;
    return true;
}

// Етап показу: заданий бітрейт (kbps > 0) або фіксований QP (kbps = 0).
struct Stage { int kbps, qp; };
const Stage STAGES[] = {{4000, 0}, {2000, 0}, {1500, 0}, {1000, 0}, {500, 0},
                        {0, 10}, {0, 20}, {0, 40}, {0, 50}};
// Для відео від 720p. У 1080p пікселів у 6.75 раза більше, ніж у 640x480, тому й бітрейти вищі.
const Stage VIDEO_STAGES[] = {{12000, 0}, {8000, 0}, {4000, 0}, {2000, 0}, {1000, 0},
                              {0, 20}, {0, 30}, {0, 40}, {0, 50}};
const double WINDOW_SEC = 2.0;                 // вікно усереднення, с; кратне періоду ключових кадрів (1 с)
const double STAGE_SEC = 3 * WINDOW_SEC;       // тривалість кожного етапу, с

int main(int argc, char** argv) {
    int W = 640, H = 480, FPS = 30;            // у режимі video беремо з файлу
    bool showText = true;
    std::vector<std::string> args;             // аргументи без ключів
    for (int k = 1; k < argc; ++k) {
        if (std::string(argv[k]) == "--no-text") showText = false;
        else args.push_back(argv[k]);
    }
    const std::string mode = args.empty() ? "" : args[0];
    const bool test = mode == "test", image = mode == "image", video = mode == "video";

    cv::VideoCapture cam;
    cv::Mat still;                             // картинка з файлу для режиму image
    if (image) {
        if (args.size() < 2) { fprintf(stderr, "Вкажіть файл: ./cam_h265 image файл.png\n"); return 1; }
        still = cv::imread(args[1]);
        if (still.empty()) { fprintf(stderr, "Не вдалося відкрити %s\n", args[1].c_str()); return 1; }
        still = fitTo(still, W, H);
    } else if (video) {
        if (args.size() < 2) { fprintf(stderr, "Вкажіть файл: ./cam_h265 video файл.mp4 [початок, с] [640x480]\n"); return 1; }
        if (!cam.open(args[1])) { fprintf(stderr, "Не вдалося відкрити %s\n", args[1].c_str()); return 1; }
        W = int(cam.get(cv::CAP_PROP_FRAME_WIDTH));
        H = int(cam.get(cv::CAP_PROP_FRAME_HEIGHT));
        if (args.size() > 3 && sscanf(args[3].c_str(), "%dx%d", &W, &H) != 2) {
            fprintf(stderr, "Розмір треба писати так: 640x480\n");
            return 1;
        }
        W = W / 2 * 2;                         // парні: колір у I420 удвічі менший
        H = H / 2 * 2;
        FPS = cvRound(cam.get(cv::CAP_PROP_FPS));
        if (W <= 0 || H <= 0 || FPS <= 0) { fprintf(stderr, "Невідомий розмір або частота кадрів\n"); return 1; }
    } else if (!test) {
        cam.open(0);
        if (!cam.isOpened()) { fprintf(stderr, "Камеру не знайдено\n"); return 1; }
        cam.set(cv::CAP_PROP_FRAME_WIDTH, W);
        cam.set(cv::CAP_PROP_FRAME_HEIGHT, H);
        cam.set(cv::CAP_PROP_FPS, FPS);
    }

    FILE* out = fopen("out.h265", "wb");
    if (!out) { perror("out.h265"); return 1; }
    FILE* csv = fopen("frames.csv", "w");
    if (!csv) { perror("frames.csv"); return 1; }
    fprintf(csv, "frame,stage,type,bytes,qp,psnr_y,ssim,avg_kbps,avg_qp,avg_psnr,avg_ssim\n");

    const bool large = video && H >= 720;      // малі кадри: ті самі етапи, що в image і test
    const std::vector<Stage> stages = large ? std::vector<Stage>(std::begin(VIDEO_STAGES), std::end(VIDEO_STAGES))
                                            : std::vector<Stage>(std::begin(STAGES), std::end(STAGES));
    const int skip = video && args.size() > 2 ? cvRound(atof(args[2].c_str()) * FPS) : 0;   // кадрів до початку

    H265Encoder enc(W, H, FPS, stages[0].kbps);
    cv::Mat frame, noise(H, W, CV_8UC3);
    std::string label;                         // заданий режим, перший рядок напису
    std::string real;                          // виміряні бітрейт і QP, другий рядок
    const int stageLen = int(STAGE_SEC * FPS);
    const int windowLen = int(WINDOW_SEC * FPS);
    Window window(windowLen, FPS);
    const int total = stageLen * int(stages.size());

    // Scalar::all обов'язковий: з одним числом OpenCV 5.1 для решти каналів бере випадкову пам'ять.
    if (test) {
        cv::randu(noise, cv::Scalar::all(0), cv::Scalar::all(256));
        cv::GaussianBlur(noise, noise, {5, 5}, 0);
    }

    for (int i = 0; i < total; ++i) {
        // Номер кадру всередині етапу. Рух і шум щоразу з початку, щоб усі етапи
        // стискали однакові кадри і їх можна було порівнювати.
        const int j = i % stageLen;
        if (j == 0) cv::setRNGSeed(1);
        if (test || image) {                   // рухома картинка: шум або файл
            cv::Mat m = cv::Mat_<double>({2, 3}, 
                {  1.0, 0.0, j * 1.7,
                   0.0, 1.0, j * 0.9
                });
            cv::warpAffine(image ? still : noise, frame, m, {W, H}, cv::INTER_LINEAR, cv::BORDER_WRAP);
            if (test) {                        // свіжий шум, який не можна передбачити
                cv::Mat grain(H, W, CV_8UC3);
                cv::randn(grain, cv::Scalar::all(0), cv::Scalar::all(6));
                frame += grain;
            }
        } else if (video) {
            if ((j == 0 && !openVideo(cam, args[1], skip)) || !cam.read(frame)) {
                fprintf(stderr, "Відео закоротке: треба %d кадрів, починаючи з %d\n", stageLen, skip);
                return 1;
            }
            frame = args.size() > 3 ? fitTo(frame, W, H) : frame(cv::Rect(0, 0, W, H)).clone();
        } else {
            if (!cam.read(frame)) break;
            if (frame.cols != W || frame.rows != H) cv::resize(frame, frame, {W, H});
        }

        // Тут мали б бути звіти приймача про втрати; для прикладу діємо за часом.
        if (j == 0) {
            const Stage& st = stages[i / stageLen];
            if (st.kbps > 0) { enc.setBitrate(st.kbps); label = std::to_string(st.kbps) + " kbps"; }
            else             { enc.setQp(st.qp);        label = "QP " + std::to_string(st.qp); }
            printf("--- %s\n", label.c_str());
            window.clear();                    // не змішуємо сусідні етапи
        }

        // Реальні бітрейт і QP: середні за вже закодовані кадри, бо поточний ще не закодовано.
        // Оновлюємо раз на FPS кадрів, на ключовому: у середньому завжди цілі GOP, а зміна
        // тексту не здорожує P-кадри. Першу секунду етапу даних ще немає.
        if (i % FPS == 0) {
            char buf[64] = "real: ...";
            if (!window.empty()) snprintf(buf, sizeof buf, "real: %.0f kbps  QP %.1f", window.kbps(), window.qp());
            real = buf;
        }

        // Написи до кодування: стають частиною картинки.
        if (showText) {
            const int y = video ? 42 : 32;     // у тестовому відео вгорі вже є свій підпис
            drawText(frame, (mode.empty() ? "camera" : mode) + "  " + label + "  " + std::to_string(FPS) + " fps", y);
            drawText(frame, real, y + 30);
        }

        const EncodedFrame f = enc.encode(frame);   // 1. кодування
        writeFile(f.nals, out);                     // 2. запис; тут же можна віддати NAL в RTP

        // 3. облік; середні пишемо, лише коли вікно заповнене
        const double frPsnr = cv::PSNR(f.inY, f.outY), frSsim = ssim(f.inY, f.outY);
        window.add(f.bytes(), f.qp, frPsnr, frSsim);
        fprintf(csv, "%d,%s,%c,%zu,%.2f,%.2f,%.4f,", i, label.c_str(), f.key() ? 'I' : 'P',
                f.bytes(), f.qp, frPsnr, frSsim);
        if (window.full()) fprintf(csv, "%.1f,%.2f,%.2f,%.4f\n", window.kbps(), window.qp(), window.psnr(), window.ssim());
        else               fprintf(csv, ",,,\n");
        if ((j + 1) % windowLen == 0)
            printf("%5.1f с: %7.0f кбіт/с, QP %4.1f, PSNR %4.1f дБ, SSIM %.3f\n",
                   double(i + 1) / FPS, window.kbps(), window.qp(), window.psnr(), window.ssim());
    }
    for (auto f = enc.flush(); !f.nals.empty(); f = enc.flush()) writeFile(f.nals, out);
    fclose(csv);
    fclose(out);
}
