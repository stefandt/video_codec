// Записує кадри з депакетизатора в MP4 без перекодування (бібліотека libavformat із FFmpeg).
// Збірка: додати $(pkg-config --cflags --libs libavformat libavcodec libavutil)
//
// MP4 відрізняється від .h265 (див. rtp_h265_packetizer.hpp, п. 10):
//   - перед NAL стоїть довжина, а не стартовий код: замінює сама libavformat
//   - у файлі є розмір картинки й копія VPS, SPS, PPS: беремо їх із першого ключового кадру,
//     тому все, що прийшло до нього, пропускаємо (декодувати це однаково не можна)
//   - у кожного кадру свій час: беремо ts з RTP. Якщо кадр загубився, попередній просто
//     показується довше, і тривалість відео лишається правильною
//   - зміст файлу (moov) пишеться в кінці: без close() файл не відкриється
#pragma once
#include "rtp_h265_depacketizer.hpp"
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
}
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

class Mp4Writer {
public:
    explicit Mp4Writer(std::string path) : path_(std::move(path)) {}
    ~Mp4Writer() { close(); }
    Mp4Writer(const Mp4Writer&) = delete;
    Mp4Writer& operator=(const Mp4Writer&) = delete;

    // Файл створюється на першому ключовому кадрі. false: помилка запису (причина в stderr).
    bool write(const RtpFrame& f) {
        if (failed_) return false;
        const Info info = inspect(f.data);
        if (!file_) {
            if (!info.key || info.params.empty()) return true;
            if (!open(info.params)) { failed_ = true; return false; }
        } else {
            // Різниця за модулем 2^32: перехід ts через нуль не заважає. Час у MP4 має зростати.
            const int64_t step = std::max<int64_t>(1, int32_t(f.ts - lastTs_));
            pts_ += step;
            frameStep_ = step;
        }
        lastTs_ = f.ts;

        AVPacket* p = packet_.get();
        if (!check(av_new_packet(p, int(f.data.size())), "пам'ять")) return false;
        memcpy(p->data, f.data.data(), f.data.size());
        p->stream_index = 0;
        p->pts = p->dts = pts_;                // B-кадрів немає: порядок показу = порядок декодування
        p->duration = frameStep_;              // потрібна лише останньому кадру: в інших є наступний
        if (info.key) p->flags |= AV_PKT_FLAG_KEY;   // сюди плеєр може перемотати
        av_packet_rescale_ts(p, {1, 90000}, file_->streams[0]->time_base);
        if (!check(av_interleaved_write_frame(file_.get(), p), "запис кадру")) return false;
        ++frames_;
        return true;
    }

    // Дописати зміст і закрити файл. Повторний виклик нічого не робить.
    bool close() {
        if (file_) {
            if (int e = av_write_trailer(file_.get()); e < 0) check(e, "завершення файлу");
            file_.reset();
        }
        return !failed_;
    }

    size_t frames() const { return frames_; }

private:
    struct Info { bool key = false; std::vector<uint8_t> params; };

    // Чи ключовий кадр (NAL типу 16-21) і його VPS, SPS, PPS (типи 32-34) разом зі стартовими кодами.
    static Info inspect(const std::vector<uint8_t>& d) {
        static const uint8_t code[] = {0, 0, 0, 1};   // депакетизатор завжди пише 4 байти
        Info info;
        for (auto nal = d.begin(); nal != d.end();) {
            const auto next = std::search(nal + 4, d.end(), code, code + 4);
            const int type = (nal[4] >> 1) & 0x3F;
            if (type >= 16 && type <= 21) info.key = true;
            if (type >= 32 && type <= 34) info.params.insert(info.params.end(), nal, next);
            nal = next;
        }
        return info;
    }

    bool open(const std::vector<uint8_t>& params) {
        // Декодер лише читає SPS: з нього дізнаємося розмір картинки. Кадрів він не декодує.
        const AVCodec* codec = avcodec_find_decoder(AV_CODEC_ID_HEVC);
        std::unique_ptr<AVCodecContext, Del> info(avcodec_alloc_context3(codec));
        if (!codec || !info) return check(AVERROR_DECODER_NOT_FOUND, "декодер H.265");
        info->extradata = static_cast<uint8_t*>(av_mallocz(params.size() + AV_INPUT_BUFFER_PADDING_SIZE));
        if (!info->extradata) return check(AVERROR(ENOMEM), "пам'ять");
        memcpy(info->extradata, params.data(), params.size());
        info->extradata_size = int(params.size());
        if (!check(avcodec_open2(info.get(), codec, nullptr), "розбір SPS")) return false;
        if (info->width <= 0) return check(AVERROR_INVALIDDATA, "розмір картинки в SPS");

        AVFormatContext* raw = nullptr;
        if (!check(avformat_alloc_output_context2(&raw, nullptr, "mp4", path_.c_str()), "формат MP4")) return false;
        std::unique_ptr<AVFormatContext, Del> file(raw);
        AVStream* s = avformat_new_stream(raw, nullptr);
        if (!s) return check(AVERROR(ENOMEM), "пам'ять");
        if (!check(avcodec_parameters_from_context(s->codecpar, info.get()), "параметри")) return false;
        // hev1: VPS, SPS і PPS лишаються в потоці; hvc1 узяв би тільки перші, а PPS у нас може мінятися.
        s->codecpar->codec_tag = MKTAG('h', 'e', 'v', '1');
        s->time_base = {1, 90000};
        if (!check(avio_open(&raw->pb, path_.c_str(), AVIO_FLAG_WRITE), path_.c_str())) return false;
        if (!check(avformat_write_header(raw, nullptr), "заголовок MP4")) return false;
        file_ = std::move(file);
        return true;
    }

    // Коди помилок FFmpeg від'ємні.
    bool check(int result, const char* what) {
        if (result >= 0) return true;
        char text[AV_ERROR_MAX_STRING_SIZE];
        av_strerror(result, text, sizeof text);
        fprintf(stderr, "MP4, %s: %s\n", what, text);
        failed_ = true;
        return false;
    }

    struct Del {
        void operator()(AVCodecContext* c)  const { avcodec_free_context(&c); }
        void operator()(AVPacket* p)        const { av_packet_free(&p); }
        void operator()(AVFormatContext* f) const { avio_closep(&f->pb); avformat_free_context(f); }
    };
    std::string path_;
    std::unique_ptr<AVFormatContext, Del> file_;
    std::unique_ptr<AVPacket, Del> packet_{av_packet_alloc()};
    int64_t pts_ = 0;                          // час від першого кадру, 1/90000 с, 64 біти
    int64_t frameStep_ = 3000;                 // останній крок між кадрами, 1/90000 с
    uint32_t lastTs_ = 0;
    size_t frames_ = 0;
    bool failed_ = false;
};
