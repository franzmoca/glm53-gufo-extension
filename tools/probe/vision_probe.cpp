// GLM-5.3 Flash vision encoder probe.
//
//   glm53_vision_probe MMPROJ.gguf IMAGE OUT_DIR [--stages] [--repeat N]
//
// Decodes IMAGE, lays it out on its canvas and encodes it on the GPU.
// Writes OUT_DIR/embd.bin [rows][4096] F32 and, with --stages, the
// intermediates under llama.cpp's names (patch_bias, layer_out-<i>,
// vit_out, after_fc_proj, after_ffn_proj) for tools/oracle comparisons.
// --repeat times N further encodes of the same canvas.

#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <gufo/ext/image.hpp>
#include <string>
#include <vector>

#include "vision/encoder.hpp"

namespace vision = gufo::models::glm53::vision;

namespace {

void Write(const std::string& path, const float* data, std::size_t count) {
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(data),
            static_cast<std::streamsize>(count * sizeof(float)));
  if (!out)
    throw std::runtime_error("cannot write " + path);
}

int Run(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr,
                 "usage: %s MMPROJ IMAGE OUT_DIR [--stages] [--repeat N]\n",
                 argv[0]);
    return 2;
  }
  const std::string dir = argv[3];
  bool stages = false;
  int repeat = 0;
  for (int i = 4; i < argc; ++i) {
    if (std::strcmp(argv[i], "--stages") == 0)
      stages = true;
    else if (std::strcmp(argv[i], "--repeat") == 0 && i + 1 < argc)
      repeat = std::stoi(argv[++i]);
  }
  vision::Encoder encoder(argv[1], 4096);
  const auto image =
      gufo::core::DecodeImage(gufo::core::ReadImageFile(argv[2]));
  const vision::Layout layout = encoder.LayoutOf(image.width, image.height);
  const auto canvas = vision::Canvas(image, layout);
  std::printf("image %ux%u content %ux%u canvas %ux%u rows %u\n", image.width,
              image.height, layout.content_width, layout.content_height,
              layout.canvas_width, layout.canvas_height, layout.rows());
  encoder.Upload();
  vision::Encoder::Observer observer;
  if (stages) {
    observer = [&](std::string_view stage, std::span<const float> data) {
      Write(dir + "/" + std::string(stage) + ".bin", data.data(), data.size());
    };
  }
  auto start = std::chrono::steady_clock::now();
  const auto embedding = encoder.Encode(canvas, observer);
  auto ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start)
                .count();
  std::printf("encode %.1f ms (first)\n", ms);
  std::vector<float> host(std::size_t{embedding->rows()} * embedding->width());
  if (hipMemcpy(host.data(), embedding->data(), host.size() * sizeof(float),
                hipMemcpyDeviceToHost) != hipSuccess)
    throw std::runtime_error("cannot read the embedding");
  Write(dir + "/embd.bin", host.data(), host.size());
  if (repeat > 0) {
    start = std::chrono::steady_clock::now();
    for (int r = 0; r < repeat; ++r)
      (void)encoder.Encode(canvas);
    ms = std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - start)
             .count();
    std::printf("encode %.1f ms (mean of %d)\n", ms / repeat, repeat);
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return Run(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "glm53_vision_probe: %s\n", e.what());
    return 1;
  }
}
