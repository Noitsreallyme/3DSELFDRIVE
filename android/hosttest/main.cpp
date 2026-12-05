// Host-side check that the app's C++ preprocessing + decoder match Python.
//   g++ -O2 -std=c++17 -I<ncnn>/src -I<ncnn>/build/src ../perception/src/main/cpp/sdnet.cpp main.cpp <ncnn>/build/src/libncnn.a -fopenmp -lpthread
//   ./a.out model.param model.bin frame.rgba W H rotation imgsz nc
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>

#include "../perception/src/main/cpp/sdnet.h"

int main(int argc, char** argv) {
    if (argc < 9) { std::fprintf(stderr, "usage\n"); return 1; }
    int w = std::atoi(argv[4]), h = std::atoi(argv[5]), rot = std::atoi(argv[6]);
    int imgsz = std::atoi(argv[7]), nc = std::atoi(argv[8]);
    std::ifstream f(argv[3], std::ios::binary);
    std::vector<unsigned char> buf((size_t)w * h * 4);
    f.read((char*)buf.data(), buf.size());
    SDNet net;
    if (!net.loadFiles(argv[1], argv[2], imgsz, 4, nc, 4)) { std::fprintf(stderr, "load failed\n"); return 1; }
    auto dets = net.detect(buf.data(), w, h, w * 4, rot, 0.3f, 100);
    for (auto& d : dets) std::printf("%.1f %.1f %.1f %.1f %.3f %d\n", d.x1, d.y1, d.x2, d.y2, d.score, d.cls);
    std::printf("ms %.2f\n", net.lastInferMs());
    return 0;
}
