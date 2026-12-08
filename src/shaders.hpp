#pragma once

#include <vec.hpp>

#define SHAPE_RECT 0
#define SHAPE_CIRCLE 1
#define SHAPE_LINE 2

#define LINE_CAP_BUTT 0
#define LINE_CAP_ROUND 1
#define LINE_CAP_SQUARE 2

// Fill mode and gradient
#define FM_SOLID 0
#define FM_LINEAR 1
#define FM_RADIAL 2
// With FM_LINEAR / FM_RADIAL: colors from the gradient ramp texture (shaders/sdf_fill.hlsl).
#define FM_LUT 4

// Blend mode between fill and texture
#define BM_IGNORE 0 // Texture replaces fill
#define BM_REPLACE 1 // Fill replaces texture
#define BM_MULTIPLY 2 // Fill * texture
#define BM_OVERLAY 3 // Fill overlays texture
#define BM_FILL_AS_ALPHA 4  // Fill used as alpha mask for texture
#define BM_FILL_OVER_TEXTURE 5 // Fill rendered over texture (normal alpha blending)
#define BM_TEXTURE_ALPHA_MASK 6 // Texture alpha masks fill color

#define PAD_CONCATENATE_DETAIL(x, y) x##y
#define PAD_CONCATENATE(x, y) PAD_CONCATENATE_DETAIL(x, y)
#define PAD(N) char PAD_CONCATENATE(_pad_, __LINE__)[N];

#define std140 alignas(16)

namespace regfx {

namespace font_alpha {

#pragma pack(push, 1)
struct Instance {
  vec3 a_transform0;
  vec3 a_transform1;
  vec2 a_bounds;
  vec4 a_color;
  vec4 a_uv;
};
#pragma pack(pop)

struct std140 VertexUBO {
  vec4 u_rtMatrix;
  vec4 u_maskMatrix0;
  vec4 u_maskMatrix1;
  vec4 u_textParams {-1.0f, 0.0f, 0.0f, 0.0f}; // filled from the fragment UBO when bound
};

struct std140 FragmentUBO {
  int u_fillMode;
  int u_useMask;
  float u_textContrast = -1.0f; // see TextCoverage() in font_alpha.frag.hlsl, < 0: off
  PAD(4);
  vec4 u_gradientData; // xy is start, zw is direction
  vec4 u_gradientColor;
};

constexpr uint8_t Vertex_UBO = 0;
constexpr uint8_t Fragment_UBO = 1;
constexpr uint8_t s_texture = 2;
constexpr uint8_t s_mask = 3;

} // namespace font_alpha

namespace sdf_color {

#pragma pack(push, 1)
struct Instance {
  vec3 a_transform0;
  vec3 a_transform1;
  vec2 a_bounds;
  float a_thickness = 0;
  vec4 a_rounding;
  vec4 a_color;
  int32_t a_shape = 0;
  /// The part of the shape this instance draws, in its local space (min.xy, max.zw):
  /// a large fill goes out as its inside and the four strips of its edge. A negative
  /// a_thickness marks the inside, where the coverage is 1 and is not evaluated.
  vec4 a_clip {-1e30f, -1e30f, 1e30f, 1e30f};
};
#pragma pack(pop)

struct std140 VertexUBO {
  vec4 u_rtMatrix;
  vec4 u_maskMatrix0;
  vec4 u_maskMatrix1;
};

struct std140 FragmentUBO {
  int u_fillMode;
  int u_blendMode;
  int u_useMask;
  float u_ditherScale = 0.0f;
  int u_pdBlendMode = 0; // regfx::BlendMode, only read by the dual-source variant
  PAD(12);
  vec4 u_gradientData; // xy is start, zw is direction
  vec4 u_gradientColor;
};

constexpr uint8_t Vertex_UBO = 0;
constexpr uint8_t Fragment_UBO = 1;
constexpr uint8_t s_mask = 2;
constexpr uint8_t s_lut = 3; // gradient ramps, FM_LUT

} // namespace sdf_color

/// A fill and its border as one shape (shaders/sdf_border.*.hlsl): the uniforms and bindings of
/// sdf_color, and an instance with the border colour. The border is a_thickness wide and lies
/// inside the rect, as a stroke does. There is no a_shape: it is always a rect.
namespace sdf_border {

#pragma pack(push, 1)
struct Instance {
  vec3 a_transform0;
  vec3 a_transform1;
  vec2 a_bounds;
  float a_thickness = 0;
  vec4 a_rounding;
  vec4 a_color; // the fill
  vec4 a_clip {-1e30f, -1e30f, 1e30f, 1e30f};
  vec4 a_border_color;
};
#pragma pack(pop)
static_assert(sizeof(Instance) == 100);

using VertexUBO = sdf_color::VertexUBO;
using FragmentUBO = sdf_color::FragmentUBO;

constexpr uint8_t Vertex_UBO = sdf_color::Vertex_UBO;
constexpr uint8_t Fragment_UBO = sdf_color::Fragment_UBO;
constexpr uint8_t s_mask = sdf_color::s_mask;
constexpr uint8_t s_lut = sdf_color::s_lut;

} // namespace sdf_border

namespace sdf_texture {

#pragma pack(push, 1)
struct Instance {
  vec3 a_transform0;
  vec3 a_transform1;
  vec2 a_bounds;
  float a_thickness = 0;
  vec4 a_rounding;
  vec4 a_color;
  vec4 a_uv;
  int32_t a_shape = 0;
};
#pragma pack(pop)

struct std140 VertexUBO {
  vec4 u_rtMatrix;
  vec4 u_maskMatrix0;
  vec4 u_maskMatrix1;
};

struct std140 FragmentUBO {
  int u_fillMode;
  int u_blendMode;
  int u_useMask;
  float u_ditherScale = 0.0f;
  vec4 u_gradientData; // xy is start, zw is direction
  vec4 u_gradientColor;
};

constexpr uint8_t Vertex_UBO = 0;
constexpr uint8_t Fragment_UBO = 1;
constexpr uint8_t s_texture = 2;
constexpr uint8_t s_mask = 3;

} // namespace sdf_texture

// Color filter stage types (shaders/color.hlsl).
#define CF_NONE 0
#define CF_MATRIX 1
#define CF_BLEND 2
#define CF_TO_LINEAR 3
#define CF_TO_SRGB 4
#define CF_MAX_STAGES 4

/// GPU form of a color filter: up to 4 stages of 5 vec4 each.
struct ColorFilterGpu {
  int32_t types[4] = {0, 0, 0, 0};
  vec4 data[20] = {};
};

/// GPU form of a color space transform.
struct ColorXformGpu {
  vec4 src_tf0;
  vec4 src_tf1;
  vec4 dst_tf0;
  vec4 dst_tf1;
  vec4 gamut[3];
};

namespace image {

#define IMG_MASK 1
#define IMG_CUBIC 2
#define IMG_ALPHA_ONLY 4
#define IMG_GRAY 8
#define IMG_CLAMP 16
#define IMG_XFORM 32
#define IMG_DST_READ 64
#define IMG_DECAL_X 128
#define IMG_DECAL_Y 256
#define IMG_OPAQUE 512
#define IMG_MIPMAP 1024
#define IMG_MASK_COVERAGE 2048
#define IMG_BSPLINE 4096

#pragma pack(push, 1)
struct Instance {
  vec3 a_transform0;
  vec3 a_transform1;
  vec2 a_bounds;
  vec4 a_rounding;
  vec3 a_uvMatrix0;
  vec3 a_uvMatrix1;
  vec4 a_clamp;
  vec4 a_color;
  /// The part of the rect this instance draws, in its local space (min.xy, max.zw):
  /// a rect on pixel boundaries is drawn as exactly its pixels. A negative
  /// a_rounding.x marks such a part: its edge coverage is 1 and is not evaluated.
  vec4 a_clip {-1e30f, -1e30f, 1e30f, 1e30f};
};
#pragma pack(pop)
static_assert(sizeof(Instance) == 120);

struct std140 VertexUBO {
  vec4 u_rtMatrix;
  vec4 u_maskMatrix0;
  vec4 u_maskMatrix1;
};

struct std140 FragmentUBO {
  int32_t u_flags = 0;
  int32_t u_blendMode = 0;
  float u_lodBias = 0.0f;
  float u_ditherScale = 0.0f;
  vec4 u_texSize;
  vec4 u_cubic;
  vec4 u_dstXform;
  ColorXformGpu u_xform;
  ColorFilterGpu u_cf;
};
static_assert(sizeof(FragmentUBO) == 512);

constexpr uint8_t Vertex_UBO = 0;
constexpr uint8_t Fragment_UBO = 1;
constexpr uint8_t s_texture = 2;
constexpr uint8_t s_mask = 3;
constexpr uint8_t s_dst = 4;

} // namespace image

namespace shadow {

#define SHADOW_MODE_NORMAL 0
#define SHADOW_MODE_OUTER_CLIP 1
#define SHADOW_MODE_INSET 2
#define SHADOW_MODE_SOLID 3
#define SHADOW_MODE_OUTER 4
#define SHADOW_MODE_INNER 5

#pragma pack(push, 1)
struct Instance {
  vec3 a_transform0;
  vec3 a_transform1;
  vec4 a_quad;
  vec4 a_box;
  vec4 a_boxRounding;
  vec4 a_shadow;
  vec4 a_shadowRounding;
  vec4 a_color;
};
#pragma pack(pop)
static_assert(sizeof(Instance) == 120);

struct std140 VertexUBO {
  vec4 u_rtMatrix;
  vec4 u_maskMatrix0;
  vec4 u_maskMatrix1;
};

struct std140 FragmentUBO {
  int32_t u_useMask = 0;
  float u_pad[3] = {};
};

constexpr uint8_t Vertex_UBO = 0;
constexpr uint8_t Fragment_UBO = 1;
constexpr uint8_t s_mask = 2;

} // namespace shadow

namespace path {

// Extends FM_SOLID / FM_LINEAR / FM_RADIAL for the path shader.
#define FM_TEXTURE 3

constexpr uint32_t SEG_TEX_SHIFT = 11; // segment texture is 2048 texels wide
constexpr uint32_t SEG_TEX_WIDTH = 1u << SEG_TEX_SHIFT;
constexpr uint32_t EVEN_ODD_BIT = 0x80000000u;

/// One tile quad (see src/path_raster.hpp), device pixels.
#pragma pack(push, 1)
struct Instance {
  int32_t a_rect[4];  // x, y, size, backdrop; size = w | h << 16 | tile x << 21 | tile y << 26
  uint32_t a_segs[2]; // first segment, count | EVEN_ODD_BIT
  vec4 a_color;
};
#pragma pack(pop)
static_assert(sizeof(Instance) == 40);

struct std140 VertexUBO {
  vec4 u_rtMatrix;
  vec4 u_maskMatrix0;
  vec4 u_maskMatrix1;
  vec4 u_fillMatrix0; // device -> gradient / texture space
  vec4 u_fillMatrix1;
};

struct std140 FragmentUBO {
  int32_t u_fillMode = 0;
  int32_t u_useMask = 0;
  float u_ditherScale = 0.0f;
  int32_t u_pdBlendMode = 0; // regfx::BlendMode, only read by the dual-source variant
  vec4 u_stopColors[2];      // the two ends of a gradient without FM_LUT
  vec4 u_texClamp;           // FM_TEXTURE: uv rect; FM_LUT: ramp u = t * x + y, v = z
};
static_assert(sizeof(FragmentUBO) == 64);

constexpr uint8_t Vertex_UBO = 0;
constexpr uint8_t Fragment_UBO = 1;
constexpr uint8_t s_mask = 3;
constexpr uint8_t s_texture = 4;
// Not shared with any other program: it is bound with a nearest sampler, and sampler bindings
// stick to their slot for the rest of the pass.
constexpr uint8_t s_segments = 5;

} // namespace path

namespace fx {

#define FX_TINT 1
#define FX_SRC1 2
#define FX_XFORM 4
#define FX_DITHER 8
#define FX_BICUBIC 16
#define FX_BOX4 32

#define TILE_CLAMP 0
#define TILE_REPEAT 1
#define TILE_MIRROR 2
#define TILE_DECAL 3

constexpr int BLUR_MAX_TAPS = 48;

struct std140 VertexUBO {
  vec4 u_pos_xform;
  vec4 u_tex_xform;
};

struct std140 BlurUBO {
  vec4 u_rect;
  vec4 u_texel;  // 1/w, 1/h, tile mode, tap count
  vec4 u_params; // x: dither scale (one LSB of the target, 0: none)
  vec4 u_taps[BLUR_MAX_TAPS];
};
static_assert(sizeof(BlurUBO) == 816);

struct std140 MorphUBO {
  vec4 u_rect;
  vec4 u_step;
};

struct std140 EffectUBO {
  int32_t u_flags = 0;
  int32_t u_blendMode = 0;
  int32_t u_tile0 = TILE_DECAL;
  float u_ditherScale = 0.0f;
  vec4 u_rect0;
  vec4 u_texel0;
  vec4 u_rect1;
  vec4 u_xform1;
  vec4 u_tint;
  ColorXformGpu u_xform;
  ColorFilterGpu u_cf;
};
static_assert(sizeof(EffectUBO) == 544);

constexpr uint8_t Vertex_UBO = 0;
constexpr uint8_t Fragment_UBO = 1;
constexpr uint8_t s_src0 = 2;
constexpr uint8_t s_src1 = 3;

// ImageFilter::Runtime: fx_runtime.vert and a fragment stage of the application, made with
// include/regfx/shaders/filter.hlsl.

constexpr int RUNTIME_INPUTS = 4;
/// Binding of the first input; the others follow.
constexpr uint8_t s_input0 = 2;

struct std140 RuntimeVertexUBO {
  vec4 u_clip;   // clip = device * xy + zw
  vec4 u_axes;   // device = a_pos.x * xy + a_pos.y * zw + u_origin.xy
  vec4 u_origin;
};

/// The start of the fragment stage's FragmentUBO; the parameters of the filter follow it.
struct std140 RuntimeUBO {
  vec4 u_localFromDevice0;
  vec4 u_localFromDevice1;
  vec4 u_filterInfo; // xy: device pixels per local unit, z: linear working space, w: inputs
  vec4 u_inputUv[RUNTIME_INPUTS];
  vec4 u_inputRect[RUNTIME_INPUTS];
  vec4 u_inputTexel[RUNTIME_INPUTS]; // 1/w, 1/h, edge (0 decal, 1 clamp), 1 if given
};
static_assert(sizeof(RuntimeUBO) == 240);

} // namespace fx

} // namespace regfx

#undef PAD
#undef PAD_CONCATENATE
#undef PAD_CONCATENATE_DETAIL

#undef std140
