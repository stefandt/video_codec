// Відправник: картинка, що рухається -> H.265 -> RTP -> UDP (типово на 127.0.0.1).
// Збірка (OpenCV 5 у /usr/local):
//   g++ -O2 -std=c++17 sender.cpp -o sender -I/usr/local/include/opencv5 -L/usr/local/lib -lopencv_core -lopencv_imgproc -lopencv_imgcodecs $(pkg-config --cflags --libs x265)
// Запуск:  ./sender ../../data/parrot.png [секунди = 5] [порт = 5004] [адреса = 127.0.0.1]
// Показ у VLC на Windows: спершу запустити відправник, потім відкрити у VLC файл vlc.sdp
// (без даних VLC чекає лише 10 с). Адреса Windows у режимі NAT = шлюз:
//   ./sender ../../data/parrot.png 60 5004 $(ip route show default | awk '{print $3}')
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
#include <chrono>
#include <iterator>
#include <optional>
#include <random>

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
    if (argc < 2) { fprintf(stderr, "Запуск: ./sender картинка.png [секунди] [порт] [адреса]\n"); return 1; }
    cv::Mat still = cv::imread(argv[1]);
    if (still.empty()) { fprintf(stderr, "Не вдалося відкрити %s\n", argv[1]); return 1; }
    cv::resize(still, still, {W, H}, 0, 0, cv::INTER_AREA);
    const int total = (argc > 2 ? atoi(argv[2]) : 5) * FPS;
    const int port = argc > 3 ? atoi(argv[3]) : 5004;
    const char* host = argc > 4 ? argv[4] : "127.0.0.1";

    const int sock = socket(AF_INET, SOCK_DGRAM, 0);
    sockaddr_in to{};
    to.sin_family = AF_INET;
    to.sin_port = htons(uint16_t(port));
    if (inet_pton(AF_INET, host, &to.sin_addr) != 1) { fprintf(stderr, "Неправильна адреса IPv4: %s\n", host); return 1; }
    if (sock < 0 || connect(sock, reinterpret_cast<sockaddr*>(&to), sizeof to) < 0) { perror("socket"); return 1; }

    FILE* copy = fopen("sent.h265", "wb");
    if (!copy) { perror("sent.h265"); return 1; }

    size_t packets = 0;
    const uint32_t ssrc = std::random_device{}();   // випадковий у кожному запуску (RFC 3550, 5.1)
    RtpH265Packetizer packetizer(ssrc, MAX_PAYLOAD, 
        [&](const uint8_t* data, size_t size) {
            if (send(sock, data, size, 0) == ssize_t(size)) ++packets; 
        }
    );
    H265Encoder enc(W, H, FPS, KBPS);

    // Момент відправки кадру 0. Від нього рахуємо час усіх кадрів, тому похибка не накопичується.
    // Ставимо після кодування першого кадру: воно не має з'їдати час до другого.
    using TP = std::chrono::time_point<std::chrono::steady_clock>;

     std::optional<TP> tp_start;

    const uint32_t ts_frame_delta =  90000 / FPS; // кількість одиниц на кадр

    for (int i = 0; i < total; ++i) {
        const EncodedFrame f = enc.encode(movingFrame(still, i));
        for (const Nal& nal : f.nals)
            fwrite(nal.data, 1, nal.size, copy);

        // Час кадру для RTP, 1/90000 с, однаковий для всіх його NAL. Після 2^32 іде з нуля:
        // так і задумано, приймач бере різницю двох ts.
        const uint32_t ts = i * ts_frame_delta;

        if (!tp_start) {
            tp_start = std::chrono::steady_clock::now();
        }
        // Чекаємо моменту кадру i. Множення 64-бітне: у 32 бітах воно переповнилося б
        // на 72-й секунді (int) або на 143-й (unsigned).
        TP tp_play = *tp_start;
        tp_play += std::chrono::microseconds( (int64_t(i) * 1000000ull) / FPS);
        std::this_thread::sleep_until(tp_play);
  
        // Останній NAL кадру отримує marker = 1: за ним приймач бачить, що кадр зібрано.
        for (auto it = f.nals.begin(); it != f.nals.end(); ++it ) {
            packetizer.sendNal(it->data, it->size, ts, it == std::prev(f.nals.end()));
        }
    }

    fclose(copy);
    close(sock);
    printf("Кадрів %d, пакетів %zu, SSRC 0x%08X\n", total, packets, ssrc);
}
