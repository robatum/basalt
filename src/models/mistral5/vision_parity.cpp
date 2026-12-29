// src/models/mistral5/vision_parity.cpp - the image encoder's rows for picture files, with the planar input they came from,
// as .npy files for tools/mistral5_vision_parity.py to hold against the torch reference: vision_parity PACK OUT_DIR IMAGE...
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "models/mistral5/pack.hpp"
#include "models/mistral5/vision.hpp"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {
using namespace basalt::models::mistral5;

void save_npy(const std::string& path, const std::vector<float>& v, const std::vector<size_t>& shape) {
    std::string dims;
    for (size_t d : shape) dims += std::to_string(d) + ",";
    std::string h = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + dims + "), }";
    while ((h.size() + 11) % 64) h += ' ';
    h += '\n';
    std::ofstream o(path, std::ios::binary);
    o.write("\x93NUMPY\x01\x00", 8);
    const uint16_t n = (uint16_t) h.size();
    o.write((const char*) &n, 2);
    o.write(h.data(), (std::streamsize) h.size());
    o.write((const char*) v.data(), (std::streamsize) (v.size() * 4));
}

std::vector<uint8_t> slurp(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: vision_parity PACK OUT_DIR IMAGE...\n");
        return 2;
    }
    Pack pack;
    std::string err;
    if (!open_pack(argv[1], pack, err)) return std::fprintf(stderr, "open: %s\n", err.c_str()), 1;
    const int fd = basalt::platform::open_fd_utf8(argv[1]);
    // the layers read from the pack for each picture, and held in RAM: the same rows
    ImageEncoder enc, held;
    basalt::platform::HostMemory none, ample;
    ample.host_available = ample.host_pinnable = ample.available = ample.pinnable = 64ull << 30;
    if (!enc.stage(pack, fd, err, 0, 0, &none) || !held.stage(pack, fd, err, 0, 0, &ample))
        return std::fprintf(stderr, "stage: %s\n", err.c_str()), 1;
    const bool both = !enc.layers_held() && held.layers_held();
    std::printf("layers read for each picture and held in RAM: %s\n", both ? "compared" : "not compared, no page-locked RAM for them");
    for (int i = 3; i < argc; ++i) {
        const std::vector<uint8_t> bytes = slurp(argv[i]);
        basalt::vision::Image img;
        std::string e;
        if (!basalt::vision::decode_image(bytes.data(), bytes.size(), img, e)) return std::fprintf(stderr, "%s: %s\n", argv[i], e.c_str()), 1;
        const ImagePlan p = plan_image(img.w, img.h, pack.geo.v_image);
        std::vector<float> planar, rows, held_rows;
        preprocess(img, p, planar);
        if (!enc.run(planar, p, rows, e) || (both && !held.run(planar, p, held_rows, e))) return std::fprintf(stderr, "run: %s\n", e.c_str()), 1;
        if (rows.empty() || (both && (rows.size() != held_rows.size() || std::memcmp(rows.data(), held_rows.data(), rows.size() * sizeof(float)) != 0)))
            return std::fprintf(stderr, "%s: the rows differ with the layers in RAM\n", argv[i]), 1;
        const std::string base = std::string(argv[2]) + "/img" + std::to_string(i - 3);
        save_npy(base + ".planar.npy", planar, {3, (size_t) p.h(), (size_t) p.w()});
        save_npy(base + ".rows.npy", rows, {(size_t) p.rows * p.cols, rows.size() / ((size_t) p.rows * p.cols)});
        std::printf("%s: %dx%d cells %dx%d\n", argv[i], img.w, img.h, p.cols, p.rows);
    }
    return 0;
}
