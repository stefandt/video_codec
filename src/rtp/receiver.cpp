// Приймач: UDP на 127.0.0.1 -> RTP -> цілі кадри H.265 -> received.h265 і received.mp4.
// Збірка (з папки src/rtp):  g++ -O2 -std=c++17 -Wall receiver.cpp -o ../../build/receiver $(pkg-config --cflags --libs libavformat libavcodec libavutil)
// Запуск:  ../../build/receiver [порт = 5004]     запускати раніше за відправник
// Тест:    python3 test_receiver.py ../../build/receiver ../../build/sender ../../data/parrot.png
// Завершується сам, коли після першого пакета 1 с нічого не приходить.
// Дивитися: received.mp4 у будь-якому плеєрі з H.265, напр. VLC
#include "mp4_writer.hpp"
#include "rtp_h265_depacketizer.hpp"
#include <arpa/inet.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#include <cerrno>
#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv) {
    const int port = argc > 1 ? atoi(argv[1]) : 5004;

    const int sock = socket(AF_INET, SOCK_DGRAM, 0);
    const int buffer = 4 << 20;                // черга сокета, байти: ключовий кадр приходить пачкою
    const timeval silence{1, 0};               // recv() чекає не довше за 1 с
    sockaddr_in me{};
    me.sin_family = AF_INET;
    me.sin_port = htons(uint16_t(port));
    inet_pton(AF_INET, "127.0.0.1", &me.sin_addr);
    if (sock < 0) { perror("socket"); return 1; }
    setsockopt(sock, SOL_SOCKET, SO_RCVBUF, &buffer, sizeof buffer);
    setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &silence, sizeof silence);
    if (bind(sock, reinterpret_cast<const sockaddr*>(&me), sizeof me) < 0) { perror("bind"); return 1; }

    FILE* out = fopen("received.h265", "wb");
    if (!out) { perror("received.h265"); return 1; }

    size_t packets = 0, written = 0, broken = 0, spoiled = 0;
    bool needKey = true;                       // картинка ненадійна: чекаємо цілий ключовий кадр
    Mp4Writer mp4("received.mp4");
    RtpH265Depacketizer depacketizer([&](const RtpFrame& f) {
        // Цілий P-кадр теж зіпсований, якщо зіпсовано або зник той, на який він спирається.
        // Тому після втрати не пишемо нічого до наступного цілого ключового кадру.
        if (!f.complete || f.lossBefore) needKey = true;      // тут згодом надсилати PLI (крок 6)
        if (f.complete && isKeyFrame(f)) needKey = false;
        if (!f.complete) { ++broken; return; }
        if (needKey) { ++spoiled; return; }
        ++written;
        fwrite(f.data.data(), 1, f.data.size(), out);
        mp4.write(f);
    });

    std::vector<uint8_t> packet(65536);        // більшої датаграми UDP не буває
    for (;;) {
        const ssize_t n = recv(sock, packet.data(), packet.size(), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            if (errno != EAGAIN && errno != EWOULDBLOCK) { perror("recv"); return 1; }
            if (packets > 0) break;            // потік закінчився
            continue;                          // ще не почався
        }
        ++packets;
        depacketizer.onUdpPacket(packet.data(), size_t(n));
    }
    depacketizer.flush();                      // останній кадр, якщо його marker загубився

    fclose(out);
    close(sock);
    printf("Пакетів %zu, кадрів записано %zu, неповних %zu, пропущено до ключового %zu\n", packets, written, broken, spoiled);
    if (!mp4.close()) return 1;
    printf("received.mp4: кадрів %zu\n", mp4.frames());
}
