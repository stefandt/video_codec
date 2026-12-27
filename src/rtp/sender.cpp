// Відправник: картинка, що рухається -> H.265 -> RTP -> UDP на 127.0.0.1.
// Збірка (OpenCV 5 у /usr/local):
//   g++ -O2 -std=c++17 sender.cpp -o sender -I/usr/local/include/opencv5 -L/usr/local/lib -lopencv_core -lopencv_imgproc -lopencv_imgcodecs $(pkg-config --cflags --libs x265)
// Запуск:  ./sender ../../data/parrot.png [секунди = 5] [порт = 5004]
// Тест:    python3 test_sender.py ./sender ../../data/parrot.png
// Результат: sent.h265, копія закодованого потоку: з нею тест порівнює прийняте
#include "../encoder/h265_encoder.hpp"
#include "rtp_h265_packetizer.hpp"
#include <arpa/inet.h>
#include <opencv2/imgcodecs.hpp>
#include <sys/socket.h>
#include <unistd.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>

const int W = 640, H = 480, FPS = 30, KBPS = 1500;
const size_t MAX_PAYLOAD = 1188;               // байти після заголовка RTP: разом 1200 на пакет

// Кадр номер i: картинка, зсунута праворуч і вниз (як у cam_h265.cpp).
cv::Mat movingFrame(const cv::Mat& still, int i) {
    const cv::Mat m = cv::Mat_<double>({2, 3}, {1.0, 0.0, i * 1.7, 0.0, 1.0, i * 0.9});
    cv::Mat frame;
    cv::warpAffine(still, frame, m, {W, H}, cv::INTER_LINEAR, cv::BORDER_WRAP);
    return frame;
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "Запуск: ./sender картинка.png [секунди] [порт]\n"); return 1; }
    cv::Mat still = cv::imread(argv[1]);
    if (still.empty()) { fprintf(stderr, "Не вдалося відкрити %s\n", argv[1]); return 1; }
    cv::resize(still, still, {W, H}, 0, 0, cv::INTER_AREA);
    const int total = (argc > 2 ? atoi(argv[2]) : 5) * FPS;
    const int port = argc > 3 ? atoi(argv[3]) : 5004;

    const int sock = socket(AF_INET, SOCK_DGRAM, 0);
    sockaddr_in to{};
    to.sin_family = AF_INET;
    to.sin_port = htons(uint16_t(port));
    inet_pton(AF_INET, "127.0.0.1", &to.sin_addr);
    if (sock < 0 || connect(sock, reinterpret_cast<sockaddr*>(&to), sizeof to) < 0) { perror("socket"); return 1; }

    FILE* copy = fopen("sent.h265", "wb");
    if (!copy) { perror("sent.h265"); return 1; }

    size_t packets = 0;
    RtpH265Packetizer packetizer(0x12345678, MAX_PAYLOAD, [&](const uint8_t* data, size_t size) {
        if (send(sock, data, size, 0) == ssize_t(size)) ++packets;
    });
    H265Encoder enc(W, H, FPS, KBPS);

    // TODO 3а: чи треба щось запам'ятати до початку циклу, щоб витримати темп?

    for (int i = 0; i < total; ++i) {
        const EncodedFrame f = enc.encode(movingFrame(still, i));
        for (const Nal& nal : f.nals) fwrite(nal.data, 1, nal.size, copy);

        // TODO 1. Час кадру i для RTP.
        //   Одиниця: 1/90000 с. Тип uint32_t, після 2^32 починається з нуля, це нормально.
        //   Однаковий для всіх NAL одного кадру.
        const uint32_t ts = 0;

        // TODO 2. Віддати всі NAL кадру (f.nals) пакетизатору:
        //   packetizer.sendNal(вказівник, розмір, ts, lastInFrame);
        //   lastInFrame = true лише для останнього NAL кадру: так приймач дізнається, що кадр зібрано.
        (void)ts;                              // приберіть, коли ts буде використано

        // TODO 3. Дочекатися часу наступного кадру: FPS кадрів на секунду.
        //   Є std::this_thread::sleep_for (скільки чекати) і sleep_until (до якого моменту).
        //   Кодування теж займає час, і похибка не має накопичуватися від кадру до кадру.
    }

    fclose(copy);
    close(sock);
    printf("Кадрів %d, пакетів %zu\n", total, packets);
}
