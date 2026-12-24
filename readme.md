# video_codec: навчальні програми

Середовище: WSL Ubuntu.

    sudo apt install g++ pkg-config ffmpeg libopencv-dev libx265-dev \
      libgstreamer1.0-dev gstreamer1.0-tools gstreamer1.0-plugins-{good,bad,ugly} fonts-dejavu-core
    pip install numpy opencv-python scikit-image scipy pillow sewar pooch

| Файл | Що робить |
|---|---|
| encoder/cam_h265.cpp | Камера -> H.265, зміна бітрейту й QP під час роботи (`test` запускає без камери) |
| rtp/rtp_h265.hpp | Пакетизатор H.265 -> RTP (RFC 7798) |
| gstreamer/gst_control.cpp | H.264 -> RTP через GStreamer, керування командами b / m / f |
| quality/entropy_quality.py | Ентропія проти PSNR і SSIM: фото й текст |
| quality/codecs_mi.py | JPEG, H.264, H.265, AV1 за однакового розміру |
| quality/bitwise_info.py | Побітова втрата інформації |
| quality/diff_topbits.py | Ентропія різниці на старших n бітах (кілька хвилин) |

Команди збірки C++ записані на початку кожного .cpp.
