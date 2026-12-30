#include "image_internal.hpp"
#include "color_math.hpp"
#include "canvas_internal.hpp"
#include "context_internal.hpp"
#include <util.hpp>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace regfx {

namespace {

std::atomic<uint32_t> g_next_image_id {1};

} // namespace

auto bytesPerPixel(ColorType ct) -> uint32_t {
  switch (ct) {
    case ColorType::RGBA8888:
    case ColorType::BGRA8888:
    case ColorType::RGBX8888:
    case ColorType::RGBA1010102: return 4;
    case ColorType::RGB888: return 3;
    case ColorType::Gray8:
    case ColorType::Alpha8: return 1;
    case ColorType::RGBA16:
    case ColorType::RGBA_F16: return 8;
    case ColorType::RGBA_F32: return 16;
  }
  return 0;
}

// ---------------------------------------------------------------------------------------------
// Pixel conversion (to/from a float RGBA working row)
// ---------------------------------------------------------------------------------------------

namespace {

auto gpuBytesPerPixel(PixelFormat f) -> uint32_t {
  return static_cast<uint32_t>(regfx::bytesPerPixel(f)); // util.hpp
}

/// Source layouts whose bytes are already exactly the GPU layout (no swizzle or expansion).
auto sameLayoutAsGpu(ColorType ct) -> bool {
  switch (ct) {
    case ColorType::RGBX8888:
    case ColorType::RGB888: return false;
    default: return true;
  }
}

// Reads a source pixel (as given by the user) into unpremultiplied-or-premultiplied float RGBA,
// exactly as stored (no alpha conversion).
void loadSource(ColorType ct, const uint8_t* p, float out[4]) {
  switch (ct) {
    case ColorType::RGBA8888:
    case ColorType::RGBX8888:
      for (int i = 0; i < 4; i++) {
        out[i] = p[i] / 255.0f;
      }
      if (ct == ColorType::RGBX8888) {
        out[3] = 1.0f;
      }
      break;
    case ColorType::BGRA8888:
      out[0] = p[2] / 255.0f;
      out[1] = p[1] / 255.0f;
      out[2] = p[0] / 255.0f;
      out[3] = p[3] / 255.0f;
      break;
    case ColorType::RGB888:
      out[0] = p[0] / 255.0f;
      out[1] = p[1] / 255.0f;
      out[2] = p[2] / 255.0f;
      out[3] = 1.0f;
      break;
    case ColorType::Gray8:
    case ColorType::Alpha8:
      out[0] = out[1] = out[2] = out[3] = p[0] / 255.0f;
      break;
    case ColorType::RGBA1010102: {
      uint32_t v;
      std::memcpy(&v, p, 4);
      out[0] = (v & 0x3FF) / 1023.0f;
      out[1] = ((v >> 10) & 0x3FF) / 1023.0f;
      out[2] = ((v >> 20) & 0x3FF) / 1023.0f;
      out[3] = ((v >> 30) & 0x3) / 3.0f;
      break;
    }
    case ColorType::RGBA16: {
      uint16_t v[4];
      std::memcpy(v, p, 8);
      for (int i = 0; i < 4; i++) {
        out[i] = v[i] / 65535.0f;
      }
      break;
    }
    case ColorType::RGBA_F16: {
      uint16_t v[4];
      std::memcpy(v, p, 8);
      for (int i = 0; i < 4; i++) {
        out[i] = detail::halfToFloat(v[i]);
      }
      break;
    }
    case ColorType::RGBA_F32:
      std::memcpy(out, p, 16);
      break;
  }
}

/// std::lround for a value that is not negative and fits an int, without the call: this runs
/// several times per texel of every image uploaded. Truncation and the remainder are both
/// exact, so halves round up exactly as lround rounds them.
inline auto roundPositive(float v) -> int {
  const int i = static_cast<int>(v);
  return i + (v - static_cast<float>(i) >= 0.5f ? 1 : 0);
}

void storeGpu(PixelFormat f, const float in[4], uint8_t* p) {
  auto u8 = [](float v) { return static_cast<uint8_t>(roundPositive(std::clamp(v, 0.0f, 1.0f) * 255.0f)); };
  switch (f) {
    case PixelFormat::R8Unorm: p[0] = u8(in[0]); break;
    case PixelFormat::R8G8B8A8Unorm:
      for (int i = 0; i < 4; i++) {
        p[i] = u8(in[i]);
      }
      break;
    case PixelFormat::B8G8R8A8Unorm:
      p[0] = u8(in[2]);
      p[1] = u8(in[1]);
      p[2] = u8(in[0]);
      p[3] = u8(in[3]);
      break;
    case PixelFormat::R10G10B10A2Unorm: {
      auto q = [](float v, float m) { return static_cast<uint32_t>(roundPositive(std::clamp(v, 0.0f, 1.0f) * m)); };
      const uint32_t v = q(in[0], 1023) | (q(in[1], 1023) << 10) | (q(in[2], 1023) << 20) | (q(in[3], 3) << 30);
      std::memcpy(p, &v, 4);
      break;
    }
    case PixelFormat::R16G16B16A16Unorm: {
      uint16_t v[4];
      for (int i = 0; i < 4; i++) {
        v[i] = static_cast<uint16_t>(roundPositive(std::clamp(in[i], 0.0f, 1.0f) * 65535.0f));
      }
      std::memcpy(p, v, 8);
      break;
    }
    case PixelFormat::R16G16B16A16Float: {
      uint16_t v[4];
      for (int i = 0; i < 4; i++) {
        v[i] = detail::floatToHalf(in[i]);
      }
      std::memcpy(p, v, 8);
      break;
    }
    case PixelFormat::R32G32B32A32Float: std::memcpy(p, in, 16); break;
    default: break;
  }
}

void loadGpu(PixelFormat f, const uint8_t* p, float out[4]) {
  switch (f) {
    case PixelFormat::R8Unorm: out[0] = out[1] = out[2] = out[3] = p[0] / 255.0f; break;
    case PixelFormat::R8G8B8A8Unorm: loadSource(ColorType::RGBA8888, p, out); break;
    case PixelFormat::B8G8R8A8Unorm: loadSource(ColorType::BGRA8888, p, out); break;
    case PixelFormat::R10G10B10A2Unorm: loadSource(ColorType::RGBA1010102, p, out); break;
    case PixelFormat::R16G16B16A16Unorm: loadSource(ColorType::RGBA16, p, out); break;
    case PixelFormat::R16G16B16A16Float: loadSource(ColorType::RGBA_F16, p, out); break;
    case PixelFormat::R32G32B32A32Float: loadSource(ColorType::RGBA_F32, p, out); break;
    default: out[0] = out[1] = out[2] = out[3] = 0.0f; break;
  }
}

auto gpuFormatFor(ColorType ct) -> PixelFormat {
  switch (ct) {
    case ColorType::RGBA8888:
    case ColorType::RGBX8888:
    case ColorType::RGB888: return PixelFormat::R8G8B8A8Unorm;
    case ColorType::BGRA8888: return PixelFormat::B8G8R8A8Unorm;
    case ColorType::Gray8:
    case ColorType::Alpha8: return PixelFormat::R8Unorm;
    case ColorType::RGBA1010102: return PixelFormat::R10G10B10A2Unorm;
    case ColorType::RGBA16: return PixelFormat::R16G16B16A16Unorm;
    case ColorType::RGBA_F16: return PixelFormat::R16G16B16A16Float;
    case ColorType::RGBA_F32: return PixelFormat::R32G32B32A32Float;
  }
  return PixelFormat::Unknown;
}

auto makePrivate(const ImageInfo& info, const ImageOptions& options) -> ImagePrivate* {
  auto* p = new ImagePrivate();
  p->info = info;
  p->options = options;
  p->orientation = options.orientation;
  p->unique_id = g_next_image_id.fetch_add(1);
  p->gpu_format = gpuFormatFor(info.color_type);
  p->alpha_only = info.color_type == ColorType::Alpha8;
  p->gray = info.color_type == ColorType::Gray8;
  p->opaque = info.alpha_type == AlphaType::Opaque || info.color_type == ColorType::RGBX8888 ||
              info.color_type == ColorType::RGB888 || info.color_type == ColorType::Gray8;
  if (options.mipmaps) {
    uint32_t levels = 1;
    uint32_t s = std::max(info.width, info.height);
    while (s > 1) {
      s >>= 1;
      levels++;
    }
    p->mip_levels = levels;
  }
  p->shared = std::make_shared<ImagePrivate::Shared>();
  return p;
}

} // namespace

// ---------------------------------------------------------------------------------------------
// Level building
// ---------------------------------------------------------------------------------------------

auto ImagePrivate::buildLevels(uint32_t max_levels) const -> std::vector<ImageLevel> {
  const uint32_t level_count = std::min(mip_levels, std::max(max_levels, 1u));
  std::vector<ImageLevel> levels;
  const uint32_t w = info.width;
  const uint32_t h = info.height;
  const uint32_t src_bpp = bytesPerPixel(info.color_type);
  const uint32_t dst_bpp = gpuBytesPerPixel(gpu_format);
  if (!w || !h || !src_bpp || !dst_bpp || shared->source.size() < static_cast<size_t>(w) * h * src_bpp) return levels;

  const bool premultiply = info.alpha_type == AlphaType::Unpremul && !alpha_only && !gray && !opaque;
  const bool linearize = !alpha_only && info.color_space.transfer.kind == TransferFunction::Kind::Parametric &&
                         !info.color_space.transfer.isLinear();
  const TransferFunction& tf = info.color_space.transfer;

  // 8-bit decode through a LUT (the common case for photos); its inverse (a binary search,
  // exact for 8-bit outputs) encodes the mips without a pow per channel.
  float lut[256];
  if (linearize) {
    for (int i = 0; i < 256; i++) {
      lut[i] = tf.toLinear(i / 255.0f);
    }
  }
  const bool eight_bit = src_bpp <= 4 && info.color_type != ColorType::RGBA1010102;
  const bool eight_bit_out = gpu_format == PixelFormat::R8G8B8A8Unorm || gpu_format == PixelFormat::B8G8R8A8Unorm ||
                             gpu_format == PixelFormat::R8Unorm;
  // The search starts from a table: where it would end for the bottom of the slice of [0, 1)
  // the value is in, which is at most a code or two short. A binary search per channel of
  // every mip texel was most of the time an upload took.
  constexpr int ENCODE_SLICES = 4096;
  std::vector<uint8_t> encode_start;
  const bool build_mips = level_count > 1;
  if (linearize && eight_bit_out && build_mips) {
    encode_start.resize(ENCODE_SLICES);
    int code = 0;
    for (int i = 0; i < ENCODE_SLICES; i++) {
      const float bottom = static_cast<float>(i) / ENCODE_SLICES;
      while (code < 255 && lut[code] < bottom) {
        code++;
      }
      encode_start[static_cast<size_t>(i)] = static_cast<uint8_t>(code);
    }
  }
  /// The 8-bit code whose decoded value is nearest to `v`.
  auto encodeCode = [&](float v) -> int {
    const int slice = v > 0.0f ? std::min(static_cast<int>(v * ENCODE_SLICES), ENCODE_SLICES - 1) : 0;
    int code = encode_start[static_cast<size_t>(slice)];
    while (code < 256 && lut[code] < v) {
      code++; // the first code that decodes to >= v
    }
    if (code == 256 || (code > 0 && v - lut[code - 1] < lut[code] - v)) {
      code--;
    }
    return code;
  };
  auto encode = [&](float v) -> float {
    if (!eight_bit_out) return tf.fromLinear(v);
    return static_cast<float>(encodeCode(v)) / 255.0f;
  };

  // 8-bit RGBA or BGRA in and out: what nearly every image is, and what the per-texel short
  // cuts below are for. `red` is where the stored red is (the working copy is always RGBA).
  const bool bytes4 = dst_bpp == 4 && eight_bit && eight_bit_out;
  const int red = gpu_format == PixelFormat::B8G8R8A8Unorm ? 2 : 0;

  // Level 0: straight conversion, or a plain copy when the bytes already match.
  ImageLevel level0;
  level0.size = {w, h};
  const size_t count = static_cast<size_t>(w) * h;
  const uint8_t* src = shared->source.data();
  if (!premultiply && sameLayoutAsGpu(info.color_type)) {
    level0.pixels.assign(src, src + count * dst_bpp);
  } else {
    level0.pixels.resize(count * dst_bpp);
    // Straight 8-bit RGBA / BGRA, as decoders give it: premultiplied in integers. c * a / 255
    // is never half way between two codes (255 is odd), so this is the rounding of the
    // general path below.
    const bool premultiply_bytes = premultiply && src_bpp == 4 && dst_bpp == 4 && eight_bit && eight_bit_out &&
                                   sameLayoutAsGpu(info.color_type);
    for (size_t i = 0; premultiply_bytes && i < count; i++) {
      const uint8_t* sp = src + i * 4;
      uint8_t* dp = level0.pixels.data() + i * 4;
      const uint32_t a = sp[3];
      if (a == 255) {
        std::memcpy(dp, sp, 4);
        continue;
      }
      for (int c = 0; c < 3; c++) {
        dp[c] = static_cast<uint8_t>((sp[c] * a * 2 + 255) / 510);
      }
      dp[3] = sp[3];
    }
    for (size_t i = 0; !premultiply_bytes && i < count; i++) {
      float px[4];
      loadSource(info.color_type, src + i * src_bpp, px);
      if (premultiply) {
        px[0] *= px[3];
        px[1] *= px[3];
        px[2] *= px[3];
      }
      storeGpu(gpu_format, px, level0.pixels.data() + i * dst_bpp);
    }
  }

  // Mips are filtered on a float, premultiplied, linear copy of the stored level 0.
  std::vector<float> work;
  if (level_count > 1) {
    work.resize(count * 4);
    const bool stored_premul = premultiply || info.alpha_type == AlphaType::Premul;
    // An opaque texel of an 8-bit colour image is the table (or the byte) and nothing else,
    // and most texels of most images are opaque.
    float unit[256];
    for (int i = 0; i < 256; i++) {
      unit[i] = static_cast<float>(i) / 255.0f;
    }
    const float* decode = linearize ? lut : unit;
    for (size_t i = 0; i < count; i++) {
      if (bytes4) {
        const uint8_t* sp = level0.pixels.data() + i * 4;
        if (sp[3] == 255 || gray || opaque) {
          float* wp = &work[i * 4];
          wp[0] = decode[sp[red]];
          wp[1] = decode[sp[1]];
          wp[2] = decode[sp[2 - red]];
          wp[3] = 1.0f;
          continue;
        }
      }
      float q[4];
      loadGpu(gpu_format, level0.pixels.data() + i * dst_bpp, q);
      if (gray || opaque) {
        q[3] = 1.0f;
      }
      const float a = alpha_only ? q[0] : q[3];
      if (linearize) {
        for (int c = 0; c < 3; c++) {
          const float v = stored_premul && a > 0.0f ? q[c] / a : q[c];
          q[c] = (eight_bit ? lut[std::clamp(roundPositive(v * 255.0f), 0, 255)] : tf.toLinear(v)) * a;
        }
      } else if (!stored_premul && !alpha_only) {
        for (int c = 0; c < 3; c++) {
          q[c] *= a;
        }
      }
      float* wp = &work[i * 4];
      wp[0] = q[0];
      wp[1] = q[1];
      wp[2] = q[2];
      wp[3] = a;
    }
  }
  levels.push_back(std::move(level0));

  // Mips: a box in linear premultiplied space. Texel i of a level stands for the span
  // [i, i + 1) / size of the image -- that is what sampling assumes -- so on an odd size the box
  // is area weighted (2 < width < 3 source texels, at a fractional offset) rather than 2x2 with
  // the leftover folded into the last texel: that would stretch the last texel and slide every
  // other one off its place, by a third of a pixel once a 300 px image is drawn at 24.
  struct AxisTap {
    uint32_t first = 0;
    uint32_t count = 0;
    float weight[4] = {0, 0, 0, 0};
  };
  auto axisTaps = [](uint32_t src, uint32_t dst) {
    std::vector<AxisTap> taps(dst);
    const double scale = static_cast<double>(src) / dst;
    for (uint32_t i = 0; i < dst; i++) {
      const double a = i * scale;
      const double b = std::min((i + 1) * scale, static_cast<double>(src));
      AxisTap& tap = taps[i];
      tap.first = std::min(static_cast<uint32_t>(a), src - 1);
      for (uint32_t k = tap.first; k < src && tap.count < 4; k++) {
        const double cover = std::min(b, k + 1.0) - std::max(a, static_cast<double>(k));
        if (cover <= 1e-9) break;
        tap.weight[tap.count++] = static_cast<float>(cover / (b - a));
      }
    }
    return taps;
  };

  uint32_t lw = w;
  uint32_t lh = h;
  for (uint32_t l = 1; l < level_count; l++) {
    const uint32_t nw = std::max(lw / 2, 1u);
    const uint32_t nh = std::max(lh / 2, 1u);
    const std::vector<AxisTap> tx = axisTaps(lw, nw);
    const std::vector<AxisTap> ty = axisTaps(lh, nh);
    std::vector<float> next(static_cast<size_t>(nw) * nh * 4, 0.0f);
    for (uint32_t y = 0; y < nh; y++) {
      const AxisTap& ay = ty[y];
      for (uint32_t x = 0; x < nw; x++) {
        const AxisTap& ax = tx[x];
        float acc[4] = {0, 0, 0, 0};
        for (uint32_t dy = 0; dy < ay.count; dy++) {
          const float* row = &work[(static_cast<size_t>(ay.first + dy) * lw + ax.first) * 4];
          for (uint32_t dx = 0; dx < ax.count; dx++) {
            const float wgt = ay.weight[dy] * ax.weight[dx];
            for (int c = 0; c < 4; c++) {
              acc[c] += row[dx * 4 + c] * wgt;
            }
          }
        }
        float* dp = &next[(static_cast<size_t>(y) * nw + x) * 4];
        for (int c = 0; c < 4; c++) {
          dp[c] = acc[c];
        }
      }
    }

    ImageLevel level;
    level.size = {nw, nh};
    level.pixels.resize(static_cast<size_t>(nw) * nh * dst_bpp);
    const bool store_premul = premultiply || info.alpha_type == AlphaType::Premul;
    for (size_t i = 0; i < static_cast<size_t>(nw) * nh; i++) {
      const float* wp = &next[i * 4];
      if (bytes4 && wp[3] == 1.0f) {
        // Opaque: the codes are the bytes, with no trip through floats in [0, 1] and back.
        uint8_t* dp = level.pixels.data() + i * 4;
        if (linearize) {
          dp[red] = static_cast<uint8_t>(encodeCode(wp[0]));
          dp[1] = static_cast<uint8_t>(encodeCode(wp[1]));
          dp[2 - red] = static_cast<uint8_t>(encodeCode(wp[2]));
        } else {
          dp[red] = static_cast<uint8_t>(roundPositive(std::clamp(wp[0], 0.0f, 1.0f) * 255.0f));
          dp[1] = static_cast<uint8_t>(roundPositive(std::clamp(wp[1], 0.0f, 1.0f) * 255.0f));
          dp[2 - red] = static_cast<uint8_t>(roundPositive(std::clamp(wp[2], 0.0f, 1.0f) * 255.0f));
        }
        dp[3] = 255;
        continue;
      }
      float px[4] = {wp[0], wp[1], wp[2], wp[3]};
      if (alpha_only) {
        px[0] = px[1] = px[2] = px[3] = wp[3];
      } else {
        const float a = wp[3];
        for (int c = 0; c < 3; c++) {
          float v = a > 0.0f ? wp[c] / a : 0.0f;
          if (linearize) {
            v = encode(v);
          }
          px[c] = store_premul ? v * a : v;
        }
        if (gray) {
          px[3] = 1.0f;
        }
      }
      storeGpu(gpu_format, px, level.pixels.data() + i * dst_bpp);
    }
    levels.push_back(std::move(level));
    work.swap(next);
    lw = nw;
    lh = nh;
  }
  return levels;
}

auto ImagePrivate::prepare(ContextPrivate* context, const Arc<Image>& self) -> Arc<Texture> {
  if (shared->ready.load(std::memory_order_acquire)) return shared->texture;
  std::lock_guard lock(shared->mutex);
  if (shared->lost) return nullptr;
  if (!shared->texture) {
    if (gpu_format == PixelFormat::Unknown) return nullptr;
    TextureDesc desc;
    desc.size = {info.width, info.height};
    desc.pixel_format = gpu_format;
    desc.mip_levels = mip_levels;
    desc.usage = RG_TEXTURE_USAGE_SHADER_READ;
    desc.label = options.label.empty() ? std::string("Image") : options.label;
    shared->texture = context->getDevice()->createTexture(desc);
    if (!shared->texture) return nullptr;
  }
  if (!shared->uploaded && !shared->upload_scheduled) {
    shared->upload_scheduled = true;
    context->scheduleImageUpload(self);
  }
  return shared->texture;
}

auto ImagePrivate::mipsOnGpu(ContextPrivate* context) const -> bool {
  if (mip_levels <= 1) return false;
  // REGFX_IMAGE_CPU_MIPS=1: build every mip on the CPU, as devices that cannot copy between
  // textures do. For comparing the two.
  static const bool cpu_only = std::getenv("REGFX_IMAGE_CPU_MIPS") != nullptr;
  if (cpu_only) return false;
  // 8-bit colour, which is what images are. The rest (coverage, gray, deep and float formats)
  // is rare and small enough to stay on the CPU.
  if (gpu_format != PixelFormat::R8G8B8A8Unorm && gpu_format != PixelFormat::B8G8R8A8Unorm) return false;
  return context->getProgramFxEffect() != nullptr && context->getDevice()->getFeatures().texture_level_copy;
}

auto ImagePrivate::upload(ContextPrivate* context, BlitPassEncoder* blit) -> bool {
  std::lock_guard lock(shared->mutex);
  shared->upload_scheduled = false;
  if (shared->uploaded || !shared->texture) return false;
  const bool gpu_mips = mipsOnGpu(context);
  std::vector<ImageLevel> levels;
  // Pixels that are stored as they were given, with no mips to make from them here, are not
  // copied to be uploaded: the upload takes them, since they are dropped after it anyway.
  const bool premultiply = info.alpha_type == AlphaType::Unpremul && !alpha_only && !gray && !opaque;
  const size_t source_bytes = static_cast<size_t>(info.width) * info.height * gpuBytesPerPixel(gpu_format);
  const bool as_given = !premultiply && sameLayoutAsGpu(info.color_type) &&
                        regfx::bytesPerPixel(info.color_type) == gpuBytesPerPixel(gpu_format) && shared->source.size() >= source_bytes;
  if ((gpu_mips || mip_levels == 1) && as_given && !options.retain_pixels) {
    levels.resize(1);
    levels[0].size = {info.width, info.height};
    levels[0].pixels = std::move(shared->source);
    shared->source.clear();
  } else {
    levels = buildLevels(gpu_mips ? 1 : UINT32_MAX);
  }
  if (levels.empty()) return false;
  if (gpu_mips && opaque) {
    // The alpha bytes of an opaque image are not looked at when it is drawn, but the passes
    // that make its mips read them.
    std::vector<uint8_t>& pixels = levels[0].pixels;
    for (size_t i = 3; i < pixels.size(); i += 4) {
      pixels[i] = 255;
    }
  }
  // One staging buffer for the whole chain. Rows are pitched to the backend row alignment
  // (D3D12, WebGPU) and every level starts at a 512-byte boundary (D3D12 placement alignment, also a
  // multiple of any texel size for the other backends).
  Device* device = context->getDevice();
  const size_t row_alignment = uploadRowAlignment(*device);
  constexpr size_t LEVEL_ALIGNMENT = 512;
  const uint32_t bpp = gpuBytesPerPixel(gpu_format);
  struct Placement {
    size_t offset, pitch, size;
  };
  std::vector<Placement> placements;
  size_t total = 0;
  for (const ImageLevel& level : levels) {
    const size_t row = static_cast<size_t>(level.size.width) * bpp;
    const size_t pitch = alignUp(row, row_alignment);
    total = alignUp(total, LEVEL_ALIGNMENT);
    placements.push_back({total, pitch, pitch * level.size.height});
    total += pitch * level.size.height;
  }
  // The staging memory is a piece of a buffer the context keeps and hands out again once the
  // GPU has read it: making and destroying a buffer per image cost as much as the upload.
  const BufferView staging = context->acquireStaging(total);
  if (!staging) return false;
  const size_t base = staging.range.offset;
  // Straight into the buffer where it stays mapped; through a packed copy where it does not.
  std::vector<uint8_t> staging_bytes;
  uint8_t* mapped = staging.buffer->getMappedData();
  if (mapped) {
    mapped += base;
  } else {
    staging_bytes.resize(total);
    mapped = staging_bytes.data();
  }
  for (size_t l = 0; l < levels.size(); l++) {
    const ImageLevel& level = levels[l];
    const size_t row = static_cast<size_t>(level.size.width) * bpp;
    if (placements[l].pitch == row) {
      std::memcpy(mapped + placements[l].offset, level.pixels.data(), row * level.size.height);
      continue;
    }
    for (uint32_t y = 0; y < level.size.height; y++) {
      std::memcpy(mapped + placements[l].offset + y * placements[l].pitch, level.pixels.data() + y * row, row);
    }
  }
  if (!staging_bytes.empty()) {
    staging.buffer->copyHostBuffer(base, staging_bytes);
  }
  for (uint32_t l = 0; l < levels.size(); l++) {
    blit->copyBufferToTextureLevel(BufferView {staging.buffer, Range {base + placements[l].offset, placements[l].size}},
                                   shared->texture, l, levels[l].size);
  }
  shared->uploaded = true;
  shared->ready.store(true, std::memory_order_release);
  if (!options.retain_pixels) {
    shared->source.clear();
    shared->source.shrink_to_fit();
  }
  return gpu_mips;
}

void ImagePrivate::buildMipsOnGpu(ContextPrivate* context, CommandBuffer* cmd, ImageMipTargets& targets) const {
  std::lock_guard lock(shared->mutex);
  if (!shared->texture || mip_levels <= 1) return;

  std::vector<Size> sizes(mip_levels);
  sizes[0] = {info.width, info.height};
  for (uint32_t l = 1; l < mip_levels; l++) {
    sizes[l] = {std::max(sizes[l - 1].width / 2, 1u), std::max(sizes[l - 1].height / 2, 1u)};
  }

  // A level is rendered from the one before it, and a texture is not read while it is drawn
  // into: the odd levels live in one texture and the even ones in another. In each, the
  // largest sits at the origin and the rest in a column to its right.
  struct Slot {
    uint32_t x = 0, y = 0;
  };
  std::vector<Slot> slots(mip_levels);
  Size atlas[2] = {};
  for (uint32_t first = 1; first <= 2 && first < mip_levels; first++) {
    const uint32_t column_x = sizes[first].width;
    uint32_t column_y = 0;
    uint32_t column_w = 0;
    for (uint32_t l = first + 2; l < mip_levels; l += 2) {
      slots[l] = {column_x, column_y};
      column_y += sizes[l].height;
      column_w = std::max(column_w, sizes[l].width);
    }
    atlas[first & 1] = {column_x + column_w, std::max(sizes[first].height, column_y)};
  }

  auto ensure = [&](Arc<Texture>& texture, Size size, PixelFormat format) -> bool {
    if (texture) {
      const TextureDesc& desc = texture->getDesc();
      if (desc.pixel_format == format && desc.size.width >= size.width && desc.size.height >= size.height) return true;
    }
    texture = context->acquireTransientTarget(size, format);
    return texture != nullptr;
  };
  // Half float, like every other intermediate of the canvas: linear light does not fit 8 bits.
  constexpr PixelFormat LINEAR_FORMAT = PixelFormat::R16G16B16A16Float;
  for (int parity = 0; parity < 2; parity++) {
    if (atlas[parity].width == 0) continue;
    if (!ensure(targets.lin[parity], atlas[parity], LINEAR_FORMAT) || !ensure(targets.out[parity], atlas[parity], gpu_format)) return;
  }

  fx::FxContext ctx;
  ctx.context = context;
  ctx.cmd = cmd;
  const BackendType backend = context->getDevice()->getBackendType();
  ctx.flip_offscreen = backend == BackendType::OpenGL || backend == BackendType::OpenGLES;

  // The filter runs on what buildLevels runs it on: linear light where the image has a
  // transfer curve to undo, the stored values where it has not.
  const bool linearize = info.color_space.transfer.kind == TransferFunction::Kind::Parametric && !info.color_space.transfer.isLinear();
  ColorSpace linear_space = info.color_space;
  linear_space.transfer = TransferFunction::Linear();
  ColorXformGpu decode, encode;
  if (linearize) {
    fx::xformToGpu(info.color_space, linear_space, 80.0f, 1.0f, decode);
    fx::xformToGpu(linear_space, info.color_space, 80.0f, 1.0f, encode);
  }

  auto fullRect = [](Size size) { return fx::FRect {0.0f, 0.0f, static_cast<float>(size.width), static_cast<float>(size.height)}; };

  // Where a level (or a band of its rows) is in a texture: its row `first_row` is the texel
  // row `y`, and rows up to `end_row` are there.
  struct Region {
    Arc<Texture> texture;
    uint32_t x = 0, y = 0;
    uint32_t first_row = 0, end_row = 0;
    Size size; // of the whole level
  };
  // Rows [r0, r1) of `dst` from `src`, one bilinear tap per texel. The pass works in the
  // texels of the level it writes.
  auto pass = [&](const Region& src, const Region& dst, uint32_t r0, uint32_t r1, const ColorXformGpu* xform, LoadOp load) {
    const float kx = static_cast<float>(src.size.width) / static_cast<float>(dst.size.width);
    const float ky = static_cast<float>(src.size.height) / static_cast<float>(dst.size.height);
    fx::FxImage to;
    to.texture = dst.texture;
    to.ox = -static_cast<float>(dst.x);
    to.oy = static_cast<float>(dst.first_row) - static_cast<float>(dst.y);
    to.content = {0.0f, static_cast<float>(r0), static_cast<float>(dst.size.width), static_cast<float>(r1)};
    fx::FxImage from;
    from.texture = src.texture;
    from.sx = kx;
    from.sy = ky;
    from.ox = -static_cast<float>(src.x) / kx;
    from.oy = (static_cast<float>(src.first_row) - static_cast<float>(src.y)) / ky;
    from.content = {0.0f, static_cast<float>(src.first_row) / ky, static_cast<float>(dst.size.width), static_cast<float>(src.end_row) / ky};
    from.edge = TileMode::Clamp;
    fx::EffectParams params;
    params.tile = TileMode::Clamp;
    params.load = load;
    params.xform = xform;
    fx::runEffect(ctx, to, from, params);
  };
  // One tap is the box filter exactly when a size halves exactly (the tap lands between two
  // texels) or stays. An odd size does neither, and one tap would skip texels: it is first
  // brought to twice the size of the next level, which is a texel short and loses nothing,
  // and halved from there.
  auto oneTap = [](uint32_t from, uint32_t to) { return from == to * 2 || from == to; };
  auto evenSize = [&](Size from, Size to) -> Size {
    return {oneTap(from.width, to.width) ? from.width : to.width * 2, oneTap(from.height, to.height) ? from.height : to.height * 2};
  };
  bool written[2] = {false, false};

  // Level 1, in bands: level 0 is decoded a band at a time, so that a huge image does not
  // need a half-float copy of all of itself.
  {
    const Size s0 = sizes[0];
    const Size s1 = sizes[1];
    const Size even = evenSize(s0, s1);
    const bool direct = even.width == s0.width && even.height == s0.height;
    const uint32_t even_rows = even.height / s1.height; // rows of `even` per row of level 1
    const double ratio_y = static_cast<double>(s0.height) / s1.height;
    constexpr uint32_t BAND_TEXELS = 4u << 20; // of level 0: 32 MB of half floats
    const uint32_t band = std::max(BAND_TEXELS / s0.width / 2, 16u);
    Region stored;
    stored.texture = shared->texture;
    stored.end_row = s0.height;
    stored.size = s0;
    for (uint32_t t0 = 0; t0 < s1.height; t0 += band) {
      const uint32_t t1 = std::min(t0 + band, s1.height);
      // The rows of level 0 the band reads, and one more on each side for the filter.
      const uint32_t first = static_cast<uint32_t>(std::floor(t0 * ratio_y));
      const uint32_t y0 = first > 0 ? first - 1 : 0;
      const uint32_t y1 = std::min(static_cast<uint32_t>(std::ceil(t1 * ratio_y)) + 1, s0.height);
      if (!ensure(targets.strip, {s0.width, y1 - y0}, LINEAR_FORMAT)) return;
      Region strip;
      strip.texture = targets.strip;
      strip.first_row = y0;
      strip.end_row = y1;
      strip.size = s0;
      pass(stored, strip, y0, y1, linearize ? &decode : nullptr, LoadOp::DontCare);

      Region level1;
      level1.texture = targets.lin[1];
      level1.end_row = s1.height;
      level1.size = s1;
      const LoadOp load = written[1] ? LoadOp::Load : LoadOp::DontCare;
      if (direct) {
        pass(strip, level1, t0, t1, nullptr, load);
      } else {
        if (!ensure(targets.even, {even.width, (t1 - t0) * even_rows}, LINEAR_FORMAT)) return;
        Region mid;
        mid.texture = targets.even;
        mid.first_row = t0 * even_rows;
        mid.end_row = t1 * even_rows;
        mid.size = even;
        pass(strip, mid, mid.first_row, mid.end_row, nullptr, LoadOp::DontCare);
        pass(mid, level1, t0, t1, nullptr, load);
      }
      written[1] = true;
    }
  }

  for (uint32_t l = 2; l < mip_levels; l++) {
    Region src;
    src.texture = targets.lin[(l - 1) & 1];
    src.x = slots[l - 1].x;
    src.y = slots[l - 1].y;
    src.size = sizes[l - 1];
    src.end_row = src.size.height;
    Region dst;
    dst.texture = targets.lin[l & 1];
    dst.x = slots[l].x;
    dst.y = slots[l].y;
    dst.size = sizes[l];
    dst.end_row = dst.size.height;
    const LoadOp load = written[l & 1] ? LoadOp::Load : LoadOp::DontCare;
    const Size even = evenSize(src.size, dst.size);
    if (even.width == src.size.width && even.height == src.size.height) {
      pass(src, dst, 0, dst.size.height, nullptr, load);
    } else {
      if (!ensure(targets.even, even, LINEAR_FORMAT)) return;
      Region mid;
      mid.texture = targets.even;
      mid.size = even;
      mid.end_row = even.height;
      pass(src, mid, 0, even.height, nullptr, LoadOp::DontCare);
      pass(mid, dst, 0, dst.size.height, nullptr, load);
    }
    written[l & 1] = true;
  }

  // Back to the image's own encoding, every level of a texture in one pass.
  for (int parity = 0; parity < 2; parity++) {
    if (!written[parity]) continue;
    fx::FxImage dst;
    dst.texture = targets.out[parity];
    dst.content = fullRect(atlas[parity]);
    fx::FxImage src;
    src.texture = targets.lin[parity];
    src.content = fullRect(atlas[parity]);
    src.edge = TileMode::Clamp;
    fx::EffectParams to_stored;
    to_stored.tile = TileMode::Clamp;
    to_stored.load = LoadOp::DontCare;
    to_stored.xform = linearize ? &encode : nullptr;
    fx::runEffect(ctx, dst, src, to_stored);
  }

  BlitPassEncoder* blit = cmd->beginBlitPass();
  for (uint32_t l = 1; l < mip_levels; l++) {
    blit->copyTextureToTextureLevel(targets.out[l & 1], slots[l].x, slots[l].y, shared->texture, l, sizes[l]);
  }
  cmd->endBlitPass(blit);
}

void orientationToUv(Orientation o, float sw, float sh, float m0[3], float m1[3]) {
  // Display size: (W, H) = swapped for 5..8. Map display (x, y) to stored (u, v) in pixels,
  // then normalize by the stored size.
  const bool swap = static_cast<uint8_t>(o) >= 5;
  const float dw = swap ? sh : sw;
  const float dh = swap ? sw : sh;
  float a = 1, b = 0, c = 0, d = 0, e = 1, f = 0; // u = a*x + b*y + c, v = d*x + e*y + f
  switch (o) {
    case Orientation::TopLeft: break;
    case Orientation::TopRight: a = -1; c = dw; break;
    case Orientation::BottomRight: a = -1; c = dw; e = -1; f = dh; break;
    case Orientation::BottomLeft: e = -1; f = dh; break;
    case Orientation::LeftTop: a = 0; b = 1; d = 1; e = 0; break;
    case Orientation::RightTop: a = 0; b = 1; c = 0; d = -1; e = 0; f = dw; break;
    case Orientation::RightBottom: a = 0; b = -1; c = dh; d = -1; e = 0; f = dw; break;
    case Orientation::LeftBottom: a = 0; b = -1; c = dh; d = 1; e = 0; f = 0; break;
  }
  m0[0] = a / sw;
  m0[1] = b / sw;
  m0[2] = c / sw;
  m1[0] = d / sh;
  m1[1] = e / sh;
  m1[2] = f / sh;
}

// ---------------------------------------------------------------------------------------------
// Image
// ---------------------------------------------------------------------------------------------

Image::Image(ImagePrivate* p) : pimpl(p) {}
Image::~Image() { delete pimpl; }

auto Image::MakeRaster(const ImageInfo& info, const void* pixels, size_t row_bytes, const ImageOptions& options) -> Arc<Image> {
  if (!pixels || !info.width || !info.height) return nullptr;
  const size_t row = info.minRowBytes();
  if (row_bytes == 0) {
    row_bytes = row;
  }
  if (row == 0 || row_bytes < row) return nullptr;
  if (info.height > SIZE_MAX / row) return nullptr; // (row * height would wrap, on 32 bits above all)
  std::vector<uint8_t> packed(row * info.height);
  const auto* src = static_cast<const uint8_t*>(pixels);
  for (uint32_t y = 0; y < info.height; y++) {
    std::memcpy(packed.data() + y * row, src + y * row_bytes, row);
  }
  return MakeRaster(info, std::move(packed), options);
}

auto Image::MakeRaster(const ImageInfo& info, std::vector<uint8_t>&& pixels, const ImageOptions& options) -> Arc<Image> {
  if (!info.width || !info.height) return nullptr;
  const size_t row = info.minRowBytes();
  if (row == 0 || info.height > SIZE_MAX / row || pixels.size() < row * info.height) return nullptr;
  auto* p = makePrivate(info, options);
  p->shared->source = std::move(pixels);
  return std::make_shared<Image>(p);
}

auto Image::MakeFromTexture(Arc<Texture> texture, AlphaType alpha_type, ColorSpace color_space, Orientation orientation) -> Arc<Image> {
  if (!texture) return nullptr;
  const TextureDesc& desc = texture->getDesc();
  ImageInfo info;
  info.width = desc.size.width;
  info.height = desc.size.height;
  info.alpha_type = alpha_type == AlphaType::Unpremul ? AlphaType::Premul : alpha_type;
  info.color_space = color_space;
  switch (desc.pixel_format) {
    case PixelFormat::R8Unorm: info.color_type = ColorType::Alpha8; break;
    case PixelFormat::B8G8R8A8Unorm:
    case PixelFormat::B8G8R8A8UnormSrgb: info.color_type = ColorType::BGRA8888; break;
    case PixelFormat::R10G10B10A2Unorm:
    case PixelFormat::B10G10R10A2Unorm: info.color_type = ColorType::RGBA1010102; break;
    case PixelFormat::R16G16B16A16Unorm: info.color_type = ColorType::RGBA16; break;
    case PixelFormat::R16G16B16A16Float: info.color_type = ColorType::RGBA_F16; break;
    case PixelFormat::R32G32B32A32Float: info.color_type = ColorType::RGBA_F32; break;
    default: info.color_type = ColorType::RGBA8888; break;
  }
  ImageOptions options;
  options.orientation = orientation;
  auto* p = makePrivate(info, options);
  p->gpu_format = desc.pixel_format;
  p->mip_levels = std::max(desc.mip_levels, 1u);
  p->shared->texture = std::move(texture);
  p->shared->uploaded = true;
  return std::make_shared<Image>(p);
}

auto Image::width() const -> uint32_t { return pimpl->swapsAxes() ? pimpl->info.height : pimpl->info.width; }
auto Image::height() const -> uint32_t { return pimpl->swapsAxes() ? pimpl->info.width : pimpl->info.height; }
auto Image::info() const -> const ImageInfo& { return pimpl->info; }
auto Image::orientation() const -> Orientation { return pimpl->orientation; }
auto Image::hasMipmaps() const -> bool { return pimpl->mip_levels > 1; }
auto Image::isOpaque() const -> bool { return pimpl->opaque; }
auto Image::isAlphaOnly() const -> bool { return pimpl->alpha_only; }
auto Image::uniqueId() const -> uint32_t { return pimpl->unique_id; }

auto Image::peekTexture() const -> Arc<Texture> {
  std::lock_guard lock(pimpl->shared->mutex);
  return pimpl->shared->uploaded ? pimpl->shared->texture : nullptr;
}

auto Image::releaseTexture() -> bool {
  ImagePrivate::Shared& shared = *pimpl->shared;
  std::lock_guard lock(shared.mutex);
  shared.ready.store(false, std::memory_order_release);
  shared.texture = nullptr;
  shared.uploaded = false;
  // An upload scheduled on the context of the old device went with that context.
  shared.upload_scheduled = false;
  if (shared.lost) return false;
  shared.lost = shared.source.empty();
  return !shared.lost;
}

auto Image::withOrientation(Orientation orientation) const -> Arc<Image> {
  auto* p = new ImagePrivate(*pimpl);
  p->orientation = orientation;
  p->options.orientation = orientation;
  return std::make_shared<Image>(p);
}

auto Image::withHeadroom(float headroom) const -> Arc<Image> {
  auto* p = new ImagePrivate(*pimpl);
  p->info.headroom = std::isfinite(headroom) ? std::max(headroom, 0.0f) : 0.0f;
  return std::make_shared<Image>(p);
}

// ---------------------------------------------------------------------------------------------
// EXIF
// ---------------------------------------------------------------------------------------------

auto ParseExifOrientation(std::span<const uint8_t> block) -> Orientation {
  // Accept a leading "Exif\0\0" too.
  if (block.size() >= 6 && std::memcmp(block.data(), "Exif\0\0", 6) == 0) {
    block = block.subspan(6);
  }
  if (block.size() < 8) return Orientation::TopLeft;
  const uint8_t* exif = block.data();
  const size_t size = block.size();
  bool le;
  if (exif[0] == 'I' && exif[1] == 'I') {
    le = true;
  } else if (exif[0] == 'M' && exif[1] == 'M') {
    le = false;
  } else {
    return Orientation::TopLeft;
  }
  auto rd16 = [&](size_t off) -> uint32_t {
    return le ? (exif[off] | (exif[off + 1] << 8)) : ((exif[off] << 8) | exif[off + 1]);
  };
  auto rd32 = [&](size_t off) -> uint32_t {
    return le ? (exif[off] | (exif[off + 1] << 8) | (exif[off + 2] << 16) | (uint32_t(exif[off + 3]) << 24))
              : ((uint32_t(exif[off]) << 24) | (exif[off + 1] << 16) | (exif[off + 2] << 8) | exif[off + 3]);
  };
  if (rd16(2) != 42) return Orientation::TopLeft;
  const size_t ifd = rd32(4);
  if (ifd > size || size - ifd < 2) return Orientation::TopLeft; // (ifd + 2 wraps on 32 bits)
  const uint32_t count = rd16(ifd);
  for (uint32_t i = 0; i < count; i++) {
    const size_t entry = ifd + 2 + i * 12;
    if (entry + 12 > size) break;
    if (rd16(entry) == 0x0112 && rd16(entry + 2) == 3 /* SHORT */) {
      const uint32_t v = rd16(entry + 8);
      if (v >= 1 && v <= 8) return static_cast<Orientation>(v);
    }
  }
  return Orientation::TopLeft;
}

} // namespace regfx
