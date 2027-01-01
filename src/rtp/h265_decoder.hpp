// Декодер H.265 на основі libavcodec: цілий кадр Annex B -> картинка BGR.
// Бібліотеки: libavcodec, libavutil, opencv_core, opencv_imgproc.
#pragma once
extern "C" {
#include <libavcodec/avcodec.h>
}
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

struct DecodedFrame {
    cv::Mat bgr;                               // власна копія
    cv::Mat y;                                 // яскравість, для PSNR
    uint32_t ts = 0;                           // той самий ts, що був у RTP
};

class H265Decoder {
public:
    H265Decoder() {
        const AVCodec* codec = avcodec_find_decoder(AV_CODEC_ID_HEVC);
        ctx_.reset(codec ? avcodec_alloc_context3(codec) : nullptr);
        pkt_.reset(av_packet_alloc());
        pic_.reset(av_frame_alloc());
        if (!ctx_ || !pkt_ || !pic_) throw std::runtime_error("libavcodec: HEVC");
        ctx_->thread_count = 1;                // кілька потоків за кадрами дають затримку в кілька кадрів
        ctx_->flags |= AV_CODEC_FLAG_LOW_DELAY;
        if (avcodec_open2(ctx_.get(), codec, nullptr) < 0) throw std::runtime_error("avcodec_open2");
    }

    // data: усі NAL одного кадру зі стартовими кодами (RtpFrame::data).
    // Порожньо, якщо картинки немає: наприклад, ще не було ключового кадру.
    std::optional<DecodedFrame> decode(const std::vector<uint8_t>& data, uint32_t ts) {
        if (data.empty()) return std::nullopt;
        // libavcodec читає трохи далі кінця даних, тому потрібен нульовий запас
        buf_.resize(data.size() + AV_INPUT_BUFFER_PADDING_SIZE);
        std::memcpy(buf_.data(), data.data(), data.size());
        std::memset(buf_.data() + data.size(), 0, AV_INPUT_BUFFER_PADDING_SIZE);
        pkt_->data = buf_.data();
        pkt_->size = int(data.size());
        pkt_->pts = ts;
        if (avcodec_send_packet(ctx_.get(), pkt_.get()) < 0) return std::nullopt;

        std::optional<DecodedFrame> out;
        while (avcodec_receive_frame(ctx_.get(), pic_.get()) == 0) out = convert();
        return out;
    }

private:
    DecodedFrame convert() const {
        const AVFrame* f = pic_.get();
        if (f->format != AV_PIX_FMT_YUV420P) throw std::runtime_error("очікували YUV 4:2:0, 8 біт");
        const int w = f->width, h = f->height;
        cv::Mat yuv(h * 3 / 2, w, CV_8UC1);
        auto copy = [&](int plane, uint8_t* dst, int pw, int ph) {   // рядки кодера мають запас у кінці
            for (int r = 0; r < ph; ++r) std::memcpy(dst + r * pw, f->data[plane] + r * f->linesize[plane], pw);
        };
        copy(0, yuv.data, w, h);
        copy(1, yuv.data + w * h, w / 2, h / 2);
        copy(2, yuv.data + w * h * 5 / 4, w / 2, h / 2);
        DecodedFrame d;
        cv::cvtColor(yuv, d.bgr, cv::COLOR_YUV2BGR_I420);            // обернене до BGR2YUV_I420 у кодері
        d.y = yuv.rowRange(0, h).clone();
        d.ts = uint32_t(f->pts);
        return d;
    }

    struct Del {
        void operator()(AVCodecContext* c) const { avcodec_free_context(&c); }
        void operator()(AVPacket* p)       const { av_packet_free(&p); }
        void operator()(AVFrame* f)        const { av_frame_free(&f); }
    };
    std::unique_ptr<AVCodecContext, Del> ctx_;
    std::unique_ptr<AVPacket, Del> pkt_;
    std::unique_ptr<AVFrame, Del> pic_;
    std::vector<uint8_t> buf_;
};
