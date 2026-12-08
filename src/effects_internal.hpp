#pragma once

#include <regfx/backend.hpp>
#include <regfx/effects.hpp>
#include <shaders.hpp>
#include <vector>

namespace regfx {

/// One fused color filter stage (see shaders/color.hlsl).
struct ColorFilterStage {
  int type = CF_NONE;
  ColorMatrix matrix;               // CF_MATRIX
  Color color;                      // CF_BLEND (unpremultiplied)
  BlendMode mode = BlendMode::SrcOver;
};

class ColorFilterPrivate {
public:
  std::vector<ColorFilterStage> stages; // applied in order

  /// Evaluates on an unpremultiplied color, exactly like the shader.
  auto apply(Color c) const -> Color;
  /// Packs stages for the GPU. Returns false if the filter needs more than CF_MAX_STAGES.
  auto toGpu(ColorFilterGpu& out) const -> bool;
};

/// Appends `stage`, fusing consecutive matrices.
void appendColorFilterStage(std::vector<ColorFilterStage>& stages, const ColorFilterStage& stage);

inline auto premulColor(const Color& c) -> Color {
  return {c.r * c.a, c.g * c.a, c.b * c.a, c.a};
}

inline auto unpremulColor(const Color& c) -> Color {
  if (c.a <= 0.0f) return {0, 0, 0, 0};
  return {c.r / c.a, c.g / c.a, c.b / c.a, c.a};
}

/// Linear value of SDR reference white for HLG (75% signal, ITU-R BT.2408).
auto hlgReferenceWhite() -> double;

/// CPU version of the shader's blendPremul (premultiplied in/out).
auto blendPremulCpu(BlendMode mode, Color src, Color dst) -> Color;

enum class ImageFilterKind : uint8_t {
  Blur,
  DropShadow,
  ColorFilter,
  Offset,
  Morphology,
  Compose,
  Merge,
  Blend,
  Runtime,
};

class FilterProgramPrivate {
public:
  Arc<Program> program;
  uint32_t uniform_size = 0; // of the parameters, after fx::RuntimeUBO
  uint32_t input_mask = 0;   // bit i: the shader samples input i
};

class ImageFilterPrivate {
public:
  ImageFilterKind kind = ImageFilterKind::Blur;
  std::vector<Arc<ImageFilter>> inputs; // null = source
  float sx = 0.0f, sy = 0.0f;           // sigma / radius / offset
  float dx = 0.0f, dy = 0.0f;
  TileMode tile = TileMode::Decal;
  Color color;
  bool shadow_only = false;
  bool dilate = true;
  BlendMode mode = BlendMode::SrcOver;
  Arc<ColorFilter> color_filter;
  RuntimeFilter runtime;

  auto input(size_t i) const -> const ImageFilter* {
    return i < inputs.size() ? inputs[i].get() : nullptr;
  }
};

} // namespace regfx
