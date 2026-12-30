#pragma once

#include <regfx/canvas.hpp>
#include "context_internal.hpp"
#include <shaders.hpp>
#include "effects_internal.hpp"
#include <algorithm>
#include <cmath>

namespace regfx::fx {

/// Float rectangle in device pixels.
struct FRect {
  float l = 0, t = 0, r = 0, b = 0;

  auto empty() const -> bool { return !(r > l && b > t); }
  auto width() const -> float { return r - l; }
  auto height() const -> float { return b - t; }
  auto outset(float dx, float dy) const -> FRect { return {l - dx, t - dy, r + dx, b + dy}; }
  auto offset(float dx, float dy) const -> FRect { return {l + dx, t + dy, r + dx, b + dy}; }
  auto intersect(const FRect& o) const -> FRect {
    return {std::max(l, o.l), std::max(t, o.t), std::min(r, o.r), std::min(b, o.b)};
  }
  auto join(const FRect& o) const -> FRect {
    if (empty()) return o;
    if (o.empty()) return *this;
    return {std::min(l, o.l), std::min(t, o.t), std::max(r, o.r), std::max(b, o.b)};
  }
  auto roundOut() const -> FRect {
    return {std::floor(l), std::floor(t), std::ceil(r), std::ceil(b)};
  }
};

/// A texture holding (part of) an image in device space:
///   texel coordinate = (device - origin) * scale
/// Outside `content` the image extends according to `edge` (transparent by default).
struct FxImage {
  Arc<Texture> texture;
  float ox = 0.0f, oy = 0.0f;
  float sx = 1.0f, sy = 1.0f;
  FRect content;
  TileMode edge = TileMode::Decal;

  explicit operator bool() const { return texture != nullptr && !content.empty(); }

  auto texW() const -> float { return static_cast<float>(texture->getDesc().size.width); }
  auto texH() const -> float { return static_cast<float>(texture->getDesc().size.height); }
  auto u(float device_x) const -> float { return (device_x - ox) * sx / texW(); }
  auto v(float device_y) const -> float { return (device_y - oy) * sy / texH(); }
  auto shifted(float dx, float dy) const -> FxImage {
    FxImage r = *this;
    r.ox += dx;
    r.oy += dy;
    r.content = content.offset(dx, dy);
    return r;
  }
};

/// Maps texel rectangles of a render target to clip space and scissors. This is the only place
/// that knows the OpenGL convention: offscreen targets are rendered bottom-up so that, when
/// sampled, texel row 0 is the top of the image on every backend.
struct TargetMap {
  float tw = 1.0f;
  float th = 1.0f;
  bool flip = false;

  TargetMap(const Texture& texture, bool flip_in)
      : tw(static_cast<float>(texture.getDesc().size.width)),
        th(static_cast<float>(texture.getDesc().size.height)),
        flip(flip_in) {}

  /// clip = device * xy + zw, for a target whose texel (0, 0) sits at device (ox, oy).
  auto rtMatrix(float ox, float oy) const -> vec4 {
    return flip ? vec4 {2.0f / tw, 2.0f / th, -1.0f - 2.0f * ox / tw, -1.0f - 2.0f * oy / th}
                : vec4 {2.0f / tw, -2.0f / th, -1.0f - 2.0f * ox / tw, 1.0f + 2.0f * oy / th};
  }

  /// clip = a_pos * xy + zw for a unit quad covering texels [x0, x1) x [y0, y1).
  auto quadXform(float x0, float y0, float x1, float y1) const -> vec4 {
    return flip ? vec4 {2.0f * (x1 - x0) / tw, 2.0f * (y1 - y0) / th, -1.0f + 2.0f * x0 / tw, -1.0f + 2.0f * y0 / th}
                : vec4 {2.0f * (x1 - x0) / tw, -2.0f * (y1 - y0) / th, -1.0f + 2.0f * x0 / tw, 1.0f - 2.0f * y0 / th};
  }

  /// Scissor for texels [x0, x1) x [y0, y1) (top-left origin), clamped to the target.
  auto scissor(float x0, float y0, float x1, float y1) const -> Scissor {
    x0 = std::clamp(std::floor(x0), 0.0f, tw);
    y0 = std::clamp(std::floor(y0), 0.0f, th);
    x1 = std::clamp(std::ceil(x1), x0, tw);
    y1 = std::clamp(std::ceil(y1), y0, th);
    const float y = flip ? th - y1 : y0;
    return {static_cast<uint16_t>(x0), static_cast<uint16_t>(y), static_cast<uint16_t>(x1 - x0), static_cast<uint16_t>(y1 - y0)};
  }

  /// The render area of a pass that clears and then writes texels [x0, x1) x [y0, y1): those
  /// and one texel around them. Pooled targets are larger than what is drawn into them (sizes
  /// are bucketed, and a larger idle texture is used again), and everything that samples one
  /// stays within its content but for the reach of a bilinear fetch at the edge - the
  /// transparent border the targets are made with. What lies beyond is never read, so it
  /// needs no clear, and on a tile-based GPU no store.
  auto clearArea(float x0, float y0, float x1, float y1) const -> Scissor {
    return scissor(x0 - 1.0f, y0 - 1.0f, x1 + 1.0f, y1 + 1.0f);
  }

  auto viewport() const -> Viewport {
    return {0, 0, static_cast<uint16_t>(tw), static_cast<uint16_t>(th)};
  }
};

struct FxContext {
  ContextPrivate* context = nullptr;
  CommandBuffer* cmd = nullptr;
  PixelFormat format = PixelFormat::R8G8B8A8Unorm; // intermediate format
  bool flip_offscreen = false;                     // OpenGL: offscreen rows are bottom-up
  bool dither = true;                              // SurfaceProps::dither
  bool linear = false;                             // the working space is linear
  Matrix2D ctm;                                    // maps filter parameters to device space
  FRect limit;                                     // nothing outside matters
};

/// Device-space bounds of the filter output for content inside `src`.
auto filterOutputBounds(const ImageFilter* filter, const FRect& src, const Matrix2D& ctm, const FRect& limit) -> FRect;

/// Device-space extent of input needed around the output (for layer sizing).
auto filterInputOutset(const ImageFilter* filter, const Matrix2D& ctm) -> Point;

/// Makes the data images of the runtime filters in the graph ready for the GPU: called where the
/// filter is recorded, so their uploads go in before the passes that read them.
void prepareFilterImages(ContextPrivate* context, const ImageFilter* filter);

/// Runs the filter graph; `src` is what null inputs refer to.
auto evaluateFilter(FxContext& ctx, const ImageFilter* filter, const FxImage& src) -> FxImage;

/// Allocates an offscreen target covering `content` at `scale`, with a transparent border.
auto makeTarget(FxContext& ctx, const FRect& content, float scale_x = 1.0f, float scale_y = 1.0f) -> FxImage;

struct EffectParams {
  const FxImage* src1 = nullptr;
  int blend_mode = static_cast<int>(BlendMode::SrcOver);
  TileMode tile = TileMode::Decal;
  const ColorFilterGpu* color_filter = nullptr;
  const ColorXformGpu* xform = nullptr;
  bool tint = false;
  /// The target is a quarter the size of src0 on both axes: every texel of it is the mean of
  /// 4x4 texels of src0 (FX_BOX4) instead of the 2x2 a single bilinear tap covers.
  bool box4 = false;
  Color tint_premul;
  float dither_scale = 0.0f;
  LoadOp load = LoadOp::Clear;
  BlendMode pipeline_blend = BlendMode::Src;
  bool target_is_offscreen = true;
};

/// Draws `src0` through the effect shader into `target` (only its content rect is written).
void runEffect(FxContext& ctx, const FxImage& target, const FxImage& src0, const EffectParams& params);

auto blendModeToColorDesc(BlendMode mode, PixelFormat format) -> ColorAttachmentDesc;

/// Blend state for a coverage-sensitive Porter-Duff mode drawn with a dual-source shader
/// (see dualSourceFactor in shaders/color.hlsl). Only valid for the modes that
/// isCoverageUnsafeBlendMode() accepts.
auto dualSourceColorDesc(BlendMode mode, PixelFormat format) -> ColorAttachmentDesc;

auto tileToShader(TileMode mode) -> int;

/// Packs a transfer function for the shader (see shaders/color.hlsl).
void transferToGpu(const TransferFunction& tf, float sdr_white_nits, vec4& tf0, vec4& tf1);

/// Packs src -> dst (decode, gamut, scale linear light, encode) for the image / effect shaders.
void xformToGpu(const ColorSpace& src, const ColorSpace& dst, float sdr_white_nits, float linear_scale, ColorXformGpu& out);

/// One LSB of a target format for dithering (0 = no dither; negative = sRGB-encoded format).
auto ditherScaleFor(PixelFormat format) -> float;

} // namespace regfx::fx
