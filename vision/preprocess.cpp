#include "vision/preprocess.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "vision/weights.hpp"

namespace gufo::models::glm53::vision {
namespace {

/// Pillow's fixed-point fraction: 32 bits less a pixel and two of headroom.
constexpr int kPrecision = 22;

double Cubic(double x) {
  constexpr double a = -0.5;
  x = std::abs(x);
  if (x < 1)
    return ((a + 2) * x - (a + 3)) * x * x + 1;
  if (x < 2)
    return (((x - 5) * x + 8) * x - 4) * a;
  return 0;
}

struct Filter {
  int begin{0};
  std::vector<std::int32_t> weights;
};

/// Pillow's precompute_coeffs for one axis.
std::vector<Filter> Filters(int input, int output) {
  const double scale = static_cast<double>(input) / output;
  const double filter_scale = std::max(scale, 1.0);
  const double support = 2.0 * filter_scale;
  std::vector<Filter> filters(static_cast<std::size_t>(output));
  std::vector<double> weights;
  for (int i = 0; i < output; ++i) {
    const double center = (i + 0.5) * scale;
    const int begin = std::max(0, static_cast<int>(center - support + 0.5));
    const int end = std::min(input, static_cast<int>(center + support + 0.5));
    weights.clear();
    double sum = 0;
    for (int j = begin; j < end; ++j) {
      const double w = Cubic((j - center + 0.5) / filter_scale);
      weights.push_back(w);
      sum += w;
    }
    Filter& filter = filters[static_cast<std::size_t>(i)];
    filter.begin = begin;
    for (double w : weights) {
      if (sum != 0)
        w /= sum;
      // Pillow adds +/- 0.5 and truncates toward zero.
      filter.weights.push_back(static_cast<std::int32_t>(w * (1 << kPrecision) +
                                                         (w < 0 ? -0.5 : 0.5)));
    }
  }
  return filters;
}

std::uint8_t Clip(std::int32_t value) {
  return static_cast<std::uint8_t>(std::clamp(value >> kPrecision, 0, 255));
}

/// One separable pass over packed RGB8: `horizontal` resamples columns.
std::vector<std::uint8_t> Pass(const std::vector<std::uint8_t>& in,
                               std::uint32_t width, std::uint32_t height,
                               std::uint32_t size, bool horizontal) {
  const auto filters = Filters(static_cast<int>(horizontal ? width : height),
                               static_cast<int>(size));
  const std::uint32_t out_width = horizontal ? size : width;
  const std::uint32_t out_height = horizontal ? height : size;
  std::vector<std::uint8_t> out(std::size_t{out_width} * out_height * 3);
  for (std::uint32_t y = 0; y < out_height; ++y) {
    for (std::uint32_t x = 0; x < out_width; ++x) {
      const Filter& f = filters[horizontal ? x : y];
      std::int32_t sum[3] = {1 << (kPrecision - 1), 1 << (kPrecision - 1),
                             1 << (kPrecision - 1)};
      for (std::size_t j = 0; j < f.weights.size(); ++j) {
        const std::size_t sx = horizontal ? f.begin + j : x;
        const std::size_t sy = horizontal ? y : f.begin + j;
        const std::uint8_t* p = &in[(sy * width + sx) * 3];
        for (int c = 0; c < 3; ++c)
          sum[c] += p[c] * f.weights[j];
      }
      std::uint8_t* q = &out[(std::size_t{y} * out_width + x) * 3];
      for (int c = 0; c < 3; ++c)
        q[c] = Clip(sum[c]);
    }
  }
  return out;
}

}  // namespace

std::uint32_t Layout::rows() const noexcept {
  return (canvas_width / kSideMultiple) * (canvas_height / kSideMultiple);
}

Layout LayoutFor(std::uint32_t width, std::uint32_t height,
                 std::uint64_t min_pixels, std::uint64_t max_pixels) {
  if (width == 0 || height == 0)
    throw std::invalid_argument("empty image");
  const std::int64_t factor = kSideMultiple;
  const auto align = [&](std::int64_t v) {
    return (v + factor - 1) / factor * factor;
  };
  const std::int64_t w = width, h = height;
  const auto min_px = static_cast<std::int64_t>(min_pixels);
  const auto max_px = static_cast<std::int64_t>(max_pixels);
  std::int64_t canvas_h = align(h), canvas_w = align(w);
  if (canvas_h * canvas_w < min_px) {
    const double s =
        std::sqrt(static_cast<double>(min_px) / static_cast<double>(h * w));
    canvas_h = align(std::max<std::int64_t>(
        1, static_cast<std::int64_t>(std::ceil(static_cast<double>(h) * s))));
    canvas_w = align(std::max<std::int64_t>(
        1, static_cast<std::int64_t>(std::ceil(static_cast<double>(w) * s))));
  }
  if (canvas_h * canvas_w > max_px) {
    // The largest content height whose aligned canvas fits.
    std::int64_t lo = 1, hi = h, best_h = factor, best_w = factor;
    while (lo <= hi) {
      const std::int64_t ch = (lo + hi) / 2;
      const std::int64_t cw = std::max<std::int64_t>(1, w * ch / h);
      if (align(ch) * align(cw) <= max_px) {
        best_h = align(ch);
        best_w = align(cw);
        lo = ch + 1;
      } else {
        hi = ch - 1;
      }
    }
    canvas_h = best_h;
    canvas_w = best_w;
  }
  double scale =
      std::min(static_cast<double>(canvas_h) / static_cast<double>(h),
               static_cast<double>(canvas_w) / static_cast<double>(w));
  if (h * w >= min_px)
    scale = std::min(1.0, scale);
  const auto content = [&](std::int64_t side, std::int64_t canvas) {
    return static_cast<std::uint32_t>(std::max<std::int64_t>(
        1, std::min<std::int64_t>(
               canvas, static_cast<std::int64_t>(
                           std::floor(static_cast<double>(side) * scale)))));
  };
  return Layout{static_cast<std::uint32_t>(canvas_w),
                static_cast<std::uint32_t>(canvas_h), content(w, canvas_w),
                content(h, canvas_h)};
}

core::Image ResizeBicubic(const core::Image& image, std::uint32_t width,
                          std::uint32_t height) {
  if (image.width == 0 || image.height == 0 || width == 0 || height == 0 ||
      image.pixels.size() != std::size_t{image.width} * image.height * 3) {
    throw std::invalid_argument("invalid image resize");
  }
  std::vector<std::uint8_t> pixels = image.pixels;
  std::uint32_t w = image.width;
  if (width != image.width) {
    pixels = Pass(pixels, w, image.height, width, true);
    w = width;
  }
  if (height != image.height)
    pixels = Pass(pixels, w, image.height, height, false);
  return core::Image{width, height, std::move(pixels)};
}

core::Image Canvas(const core::Image& image, const Layout& layout) {
  const core::Image content =
      ResizeBicubic(image, layout.content_width, layout.content_height);
  core::Image canvas{
      layout.canvas_width, layout.canvas_height,
      std::vector<std::uint8_t>(
          std::size_t{layout.canvas_width} * layout.canvas_height * 3, 0)};
  for (std::uint32_t y = 0; y < content.height; ++y) {
    std::copy_n(&content.pixels[std::size_t{y} * content.width * 3],
                std::size_t{content.width} * 3,
                &canvas.pixels[std::size_t{y} * canvas.width * 3]);
  }
  return canvas;
}

}  // namespace gufo::models::glm53::vision
