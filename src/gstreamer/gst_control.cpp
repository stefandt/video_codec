// Камера -> H.264 -> RTP через GStreamer, керування під час роботи.
// Збірка:  g++ -O2 -std=c++17 gst_control.cpp -o gst_control $(pkg-config --cflags --libs gstreamer-1.0)
// Запуск:  ./gst_control "v4l2src ! videoconvert"      камера
//          ./gst_control                               тестова картинка
// Як працює GStreamer: readme.md поруч.
#include <gst/gst.h>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    gst_init(&argc, &argv);
    const std::string src = argc > 1 ? argv[1] : "videotestsrc is-live=true ! videoconvert";
    const std::string desc = src +
        " ! videorate name=rate max-rate=30"
        " ! x264enc name=enc tune=zerolatency speed-preset=ultrafast bitrate=2000"
        " vbv-buf-capacity=250 key-int-max=30"
        " ! rtph264pay name=pay mtu=1200 config-interval=-1 pt=96"
        " ! udpsink host=127.0.0.1 port=5004";

    GError* err = nullptr;
    GstElement* pipe = gst_parse_launch(desc.c_str(), &err);
    if (err) { std::cerr << err->message << "\n"; return 1; }

    // name=... у рядку дає змогу дістати елемент і керувати ним
    GstElement* enc  = gst_bin_get_by_name(GST_BIN(pipe), "enc");
    GstElement* pay  = gst_bin_get_by_name(GST_BIN(pipe), "pay");
    GstElement* rate = gst_bin_get_by_name(GST_BIN(pipe), "rate");
    if (gst_element_set_state(pipe, GST_STATE_PLAYING) == GST_STATE_CHANGE_FAILURE) {
        std::cerr << "Не вдалося запустити\n"; return 1;
    }

    std::cout << "b 500 = бітрейт, кбіт/с; m 400 = розмір пакета; f 15 = частота; q = вихід\n";
    std::string cmd;
    int v;
    while (std::cin >> cmd && cmd != "q" && std::cin >> v) {
        if (v <= 0) continue;
        if (cmd == "b") g_object_set(enc,  "bitrate",  v, nullptr);
        if (cmd == "m") g_object_set(pay,  "mtu",      v, nullptr);
        if (cmd == "f") g_object_set(rate, "max-rate", v, nullptr);
    }

    gst_element_set_state(pipe, GST_STATE_NULL);
    for (GstElement* e : {enc, pay, rate, pipe}) gst_object_unref(e);
}
