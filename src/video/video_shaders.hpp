#pragma once

// Uniform layouts of shaders/video/*.hlsl. Only float4/int4 members, so DX and std140
// layouts match.

#include <cstdint>

namespace regfx::video::detail {

struct alignas(16) f4 {
  float x = 0.0f, y = 0.0f, z = 0.0f, w = 0.0f;
};

struct alignas(16) i4 {
  int32_t x = 0, y = 0, z = 0, w = 0;
};

static_assert(sizeof(f4) == 16 && sizeof(i4) == 16);

constexpr uint8_t BIND_VERTEX_UBO = 0;
constexpr uint8_t BIND_FRAGMENT_UBO = 1;
constexpr uint8_t BIND_TEX0 = 2;
constexpr uint8_t BIND_TEX1 = 3;
constexpr uint8_t BIND_TEX2 = 4;
constexpr uint8_t BIND_TEX3 = 5;
constexpr uint8_t BIND_TEX4 = 6;

constexpr int32_t SPACE_NONLINEAR = 0;
constexpr int32_t SPACE_LINEAR = 1;
constexpr int32_t SPACE_SIGMOID = 2;

constexpr int32_t DECODE_STANDARD = 0;
constexpr int32_t DECODE_BT2020_CL = 1;
constexpr int32_t DECODE_ICTCP_PQ = 2;
constexpr int32_t DECODE_ICTCP_HLG = 3;
constexpr int32_t DECODE_DOLBY_VISION = 4;

constexpr int32_t OUT_FLAG_PEAK_DETECT = 1;
constexpr int32_t OUT_FLAG_PREMULTIPLY_OUT = 2;
constexpr int32_t OUT_FLAG_TONE_MAP = 4;
constexpr int32_t OUT_FLAG_SRC_GAMUT_WIDER = 8;
constexpr int32_t OUT_FLAG_BLACK_POINT = 16;

struct QuadVertexUBO {
  f4 pos_xform;
  f4 tex_xform;
};

struct DecodeUBO {
  f4 plane_size[4];
  f4 plane_xform[4];
  i4 plane_map[4];
  f4 plane_scale;
  f4 plane_filter;
  f4 rows[3];
  f4 alpha;
  i4 mode;
  f4 transfer;
  f4 lum;
  f4 cl;
  f4 itp_to_lms[3];
  f4 lms_to_rgb[3];
};

// Of the DOLBY_VISION variant of video_decode.
struct DolbyVisionUBO {
  DecodeUBO decode;
  f4 pivots[3 * 3];     // Per component: the 9 pivots, the unused ones above any sample
  f4 range;             // Per component: the last pivot
  f4 pieces[3 * 8];     // Polynomial, or the constant in x; w = MMR order
  f4 mmr[3 * 8 * 3 * 2]; // Per order: x, y, z, 0 | xy, xz, yz, xyz
};

struct OrthoUBO {
  f4 src_size;
  f4 xform;
  i4 params;
  f4 antiring;
};

struct PolarUBO {
  f4 src_size;
  f4 xform;
  f4 support;
  i4 extent;
};

struct PeakUBO {
  i4 mode;
  f4 src_size;
  f4 region;
  f4 transfer;
  f4 lum;
  f4 temporal;
  f4 src_to_dst[3];
};

struct OutputUBO {
  f4 src_size;
  f4 xform;
  i4 spaces;
  i4 mapping;
  f4 src_tp;
  f4 dst_tp;
  f4 src_lum;
  f4 dst_lum;
  f4 src_to_dst[3];
  f4 src_to_lms[3];
  f4 lms_to_dst[3];
  f4 dst_to_lms[3];
  f4 lms_to_src[3];
  f4 tone;
  f4 tone2;
  f4 peak;
};

// Sizes reflected by rgshader --dump.
static_assert(sizeof(QuadVertexUBO) == 32);
static_assert(sizeof(DecodeUBO) == 448);
static_assert(sizeof(DolbyVisionUBO) == 3296);
static_assert(sizeof(OrthoUBO) == 64);
static_assert(sizeof(PolarUBO) == 64);
static_assert(sizeof(PeakUBO) == 144);
static_assert(sizeof(OutputUBO) == 416);
} // namespace regfx::video::detail
