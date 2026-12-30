#include <regfx/video.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include "../context_internal.hpp"
#include "color_math.hpp"
#include "filter_kernels.hpp"
#include "video_shaders.hpp"

namespace regfx::video {

using namespace detail;

auto Frame::size() const -> Size {
  Size best = {};
  int best_shift = 1 << 30;
  for (uint8_t i = 0; i < num_planes && i < planes.size(); i++) {
    const Plane& p = planes[i];
    if (!p.texture) continue;
    const int shift = p.shift_x + p.shift_y;
    if (shift < best_shift) {
      best_shift = shift;
      const Size s = p.texture->getDesc().size;
      best = {s.width << p.shift_x, s.height << p.shift_y};
    }
  }
  return best;
}

namespace layout {

void semiPlanar420(Frame& frame, Arc<Texture> luma, Arc<Texture> chroma, bool swap_uv) {
  frame.planes = {};
  frame.planes[0].texture = std::move(luma);
  frame.planes[0].components = {COMP_Y, COMP_NONE, COMP_NONE, COMP_NONE};
  frame.planes[0].msb_aligned = true;
  frame.planes[1].texture = std::move(chroma);
  frame.planes[1].components = swap_uv ? std::array<int8_t, 4> {COMP_CR, COMP_CB, COMP_NONE, COMP_NONE}
                                       : std::array<int8_t, 4> {COMP_CB, COMP_CR, COMP_NONE, COMP_NONE};
  frame.planes[1].shift_x = 1;
  frame.planes[1].shift_y = 1;
  frame.planes[1].msb_aligned = true;
  frame.num_planes = 2;
}

void planar(Frame& frame, Arc<Texture> y, Arc<Texture> cb, Arc<Texture> cr, uint8_t shift_x, uint8_t shift_y) {
  frame.planes = {};
  frame.planes[0].texture = std::move(y);
  frame.planes[0].components = {COMP_Y, COMP_NONE, COMP_NONE, COMP_NONE};
  frame.planes[1].texture = std::move(cb);
  frame.planes[1].components = {COMP_CB, COMP_NONE, COMP_NONE, COMP_NONE};
  frame.planes[1].shift_x = shift_x;
  frame.planes[1].shift_y = shift_y;
  frame.planes[2].texture = std::move(cr);
  frame.planes[2].components = {COMP_CR, COMP_NONE, COMP_NONE, COMP_NONE};
  frame.planes[2].shift_x = shift_x;
  frame.planes[2].shift_y = shift_y;
  frame.num_planes = 3;
}

void packedRGBA(Frame& frame, Arc<Texture> rgba, bool use_alpha) {
  frame.planes = {};
  frame.planes[0].texture = std::move(rgba);
  frame.planes[0].components = {COMP_R, COMP_G, COMP_B, use_alpha ? COMP_A : COMP_NONE};
  frame.num_planes = 1;
  if (frame.repr.matrix == Matrix::Unknown) {
    frame.repr.matrix = Matrix::RGB;
  }
}

} // namespace layout

auto resolveColor(const Frame& frame) -> std::pair<ColorSpace, ColorRepr> {
  ColorSpace c = frame.color;
  ColorRepr r = frame.repr;
  if (frame.dolby_vision) {
    c.primaries = Primaries::BT2020;
    c.transfer = Transfer::PQ;
    r.matrix = Matrix::ICtCp; // What the curves give is closest to
    r.range = Range::Full;
  }
  const Size size = frame.size();
  const bool hdr = c.transfer == Transfer::PQ || c.transfer == Transfer::HLG;

  if (r.matrix == Matrix::Unknown) {
    if (c.primaries == Primaries::BT2020 || hdr) {
      r.matrix = Matrix::BT2020_NCL;
    } else if (size.width >= 1280 || size.height > 576) {
      r.matrix = Matrix::BT709;
    } else {
      r.matrix = Matrix::BT601;
    }
  }
  if (r.range == Range::Unknown) {
    r.range = r.matrix == Matrix::RGB ? Range::Full : Range::Limited;
  }
  if (c.primaries == Primaries::Unknown) {
    switch (r.matrix) {
      case Matrix::BT2020_NCL:
      case Matrix::BT2020_CL:
      case Matrix::ICtCp: c.primaries = Primaries::BT2020; break;
      case Matrix::BT601:
        c.primaries = (size.height == 576 || size.height == 288) ? Primaries::BT601_625 : Primaries::BT601_525;
        break;
      default: c.primaries = hdr ? Primaries::BT2020 : Primaries::BT709; break;
    }
  }
  if (c.transfer == Transfer::Unknown) {
    c.transfer = r.matrix == Matrix::RGB ? Transfer::SRGB : (r.matrix == Matrix::ICtCp ? Transfer::PQ : Transfer::BT1886);
  }
  return {c, r};
}

auto RenderParams::highQuality() -> RenderParams {
  RenderParams p;
  p.upscaler = filters::ewaLanczosSharp();
  p.downscaler = filters::lanczos(3.0f);
  p.downscaler.antiring = 0.5f;
  p.chroma_upscaler = filters::catmullRom();
  p.color_map.gamut_mapping = GamutMapping::Perceptual;
  return p;
}

auto RenderParams::fast() -> RenderParams {
  RenderParams p;
  p.upscaler = filters::bilinear();
  p.downscaler = filters::bilinear();
  p.chroma_upscaler = filters::bilinear();
  p.fast_scaling = true;
  p.color_map.gamut_mapping = GamutMapping::Clip;
  p.color_map.peak_detect.enabled = false;
  return p;
}

namespace {

constexpr PixelFormat INTERMEDIATE_FORMAT = PixelFormat::R16G16B16A16Float;
constexpr uint32_t POOL_EVICT_AFTER = 8;
// White over black of an SDR display, as BT.1886 displays are taken to have.
constexpr double SDR_CONTRAST = 1000.0;

auto toF4(double x, double y = 0.0, double z = 0.0, double w = 0.0) -> f4 {
  return {static_cast<float>(x), static_cast<float>(y), static_cast<float>(z), static_cast<float>(w)};
}

void setRows(f4 (&rows)[3], const Mat3& m, const double* t = nullptr) {
  for (int i = 0; i < 3; i++) {
    rows[i] = toF4(m.m[i][0], m.m[i][1], m.m[i][2], t ? t[i] : 0.0);
  }
}

auto containerBits(PixelFormat f) -> int {
  switch (f) {
    case PixelFormat::R8Unorm:
    case PixelFormat::R8G8Unorm:
    case PixelFormat::R8G8B8A8Unorm:
    case PixelFormat::R8G8B8A8UnormSrgb:
    case PixelFormat::B8G8R8A8Unorm:
    case PixelFormat::B8G8R8A8UnormSrgb: return 8;
    case PixelFormat::R10G10B10A2Unorm:
    case PixelFormat::B10G10R10A2Unorm: return 10;
    case PixelFormat::R16Unorm:
    case PixelFormat::R16G16Unorm:
    case PixelFormat::R16G16B16A16Unorm: return 16;
    default: return 0;
  }
}

auto ditherBits(PixelFormat f) -> int {
  switch (f) {
    case PixelFormat::R8Unorm:
    case PixelFormat::R8G8Unorm:
    case PixelFormat::R8G8B8A8Unorm:
    case PixelFormat::R8G8B8A8UnormSrgb:
    case PixelFormat::B8G8R8A8Unorm:
    case PixelFormat::B8G8R8A8UnormSrgb: return 8;
    case PixelFormat::R10G10B10A2Unorm:
    case PixelFormat::B10G10R10A2Unorm: return 10;
    default: return 0;
  }
}

auto sameFunction(const FilterFunction& a, const FilterFunction& b) -> bool {
  return a.kernel == b.kernel && a.params[0] == b.params[0] && a.params[1] == b.params[1];
}

auto sameFilter(const FilterConfig& a, const FilterConfig& b) -> bool {
  if (!sameFunction(a.kernel, b.kernel)) return false;
  if (a.window.has_value() != b.window.has_value()) return false;
  if (a.window && !sameFunction(*a.window, *b.window)) return false;
  return a.radius == b.radius && a.blur == b.blur && a.taper == b.taper && a.clamp == b.clamp && a.polar == b.polar;
}

auto isBilinear(const FilterConfig& c) -> bool {
  return c.kernel.kernel == FilterKernel::Triangle && !c.window && !c.polar && (c.radius == 0.0f || c.radius == 1.0f) &&
         c.blur == 1.0f && c.taper == 0.0f;
}

auto transferParams(float hlg_peak_nits, const SigmoidParams& sig) -> f4 {
  const double peak = hlg_peak_nits > 0.0f ? hlg_peak_nits : 1000.0;
  return toF4(peak / SDR_WHITE_NITS, hlgSystemGamma(peak), sig.center, sig.slope);
}

auto lightSpace(ScalingLight light) -> int32_t {
  switch (light) {
    case ScalingLight::Linear: return SPACE_LINEAR;
    case ScalingLight::Sigmoid: return SPACE_SIGMOID;
    default: return SPACE_NONLINEAR;
  }
}

// The brightest the stream gets, whatever the frame.
auto sourcePeakNits(const HdrMetadata& hdr, Transfer trc, double hlg_peak) -> double {
  if (trc == Transfer::Linear) {
    // Linear light has no ceiling of its own: extended range content (an HDR frame already
    // linearized, scRGB) is as bright as its metadata says, and SDR without any.
    const double peak = hdr.max_cll > 0.0f ? hdr.max_cll : (hdr.max_luma > 0.0f ? hdr.max_luma : hdr.scene_max);
    return std::clamp(peak, SDR_WHITE_NITS, PQ_MAX_NITS);
  }
  if (!isHdr(trc)) return SDR_WHITE_NITS;
  double peak = nominalPeak(trc) * SDR_WHITE_NITS;
  if (hdr.max_cll > 0.0f) {
    peak = hdr.max_cll;
  } else if (hdr.max_luma > 0.0f) {
    peak = hdr.max_luma;
  } else if (hdr.scene_max > 0.0f) {
    peak = hdr.scene_max;
  } else if (trc == Transfer::PQ) {
    peak = 1000.0;
  } else if (trc == Transfer::HLG) {
    peak = hlg_peak;
  }
  return std::clamp(peak, SDR_WHITE_NITS, PQ_MAX_NITS);
}

auto targetPeakNits(const Target& target, Transfer trc, double hlg_peak) -> double {
  double peak = SDR_WHITE_NITS;
  if (trc == Transfer::PQ) {
    peak = target.peak_luma > 0.0f ? target.peak_luma : 1000.0;
  } else if (trc == Transfer::HLG) {
    peak = hlg_peak;
  } else if (trc == Transfer::Linear && target.peak_luma > 0.0f) {
    peak = target.peak_luma;
  } else if (isHdr(trc)) {
    peak = nominalPeak(trc) * SDR_WHITE_NITS;
  }
  return std::clamp(peak, 1.0, PQ_MAX_NITS);
}

auto toMat3(const float (&m)[3][3]) -> Mat3 {
  Mat3 out;
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) out.m[i][j] = m[i][j];
  }
  return out;
}

void setDolbyVision(DolbyVisionUBO& u, const DolbyVision& in, const RawPrimaries& src_prim) {
  constexpr float UNREACHABLE = 2.0f; // Above any sample
  for (int c = 0; c < 3; c++) {
    const DolbyVision::Curve& curve = in.curves[c];
    const int pivots = std::clamp<int>(curve.num_pivots, 0, 9);
    // The last pivot bounds the samples and starts no piece.
    float inner[12];
    for (int i = 0; i < 12; i++) inner[i] = i + 1 < pivots ? curve.pivots[i] : UNREACHABLE;
    if (pivots < 2) inner[0] = 0.0f;
    for (int i = 0; i < 3; i++) {
      u.pivots[c * 3 + i] = {inner[i * 4], inner[i * 4 + 1], inner[i * 4 + 2], inner[i * 4 + 3]};
    }
    (&u.range.x)[c] = pivots < 2 ? 1.0f : curve.pivots[pivots - 1];
    if (pivots < 2) u.pieces[c * 8] = {0.0f, 1.0f, 0.0f, 0.0f};
    for (int i = 0; i + 1 < pivots; i++) {
      const DolbyVision::Piece& piece = curve.pieces[i];
      const int order = std::min<int>(piece.mmr_order, 3);
      if (order == 0) {
        u.pieces[c * 8 + i] = {piece.polynomial[0], piece.polynomial[1], piece.polynomial[2], 0.0f};
        continue;
      }
      u.pieces[c * 8 + i] = {piece.mmr_constant, 0.0f, 0.0f, static_cast<float>(order)};
      for (int k = 0; k < order; k++) {
        const float* m = piece.mmr[k];
        f4* row = &u.mmr[((c * 8 + i) * 3 + k) * 2];
        row[0] = {m[0], m[1], m[2], 0.0f};
        row[1] = {m[3], m[4], m[5], m[6]};
      }
    }
  }

  u.decode.mode.x = DECODE_DOLBY_VISION;
  double offset[3];
  for (int i = 0; i < 3; i++) {
    offset[i] = 0.0;
    for (int j = 0; j < 3; j++) offset[i] -= static_cast<double>(in.nonlinear[i][j]) * in.nonlinear_offset[j];
  }
  setRows(u.decode.itp_to_lms, toMat3(in.nonlinear), offset);
  // The Hunt-Pointer-Estevez cone response to BT.2020: bt2020ToLms() without its crosstalk.
  constexpr Mat3 LMS_TO_BT2020 = {{{3.06439677, -2.16596123, 0.10155741},
                                   {-0.65613131, 1.78556941, -0.12943951},
                                   {0.01736063, -0.04724453, 1.02988947}}};
  setRows(u.decode.lms_to_rgb, primariesConversion(rawPrimaries(Primaries::BT2020), src_prim) * LMS_TO_BT2020 * toMat3(in.linear));
}

auto halfBytes(std::span<const float> values) -> std::vector<uint8_t> {
  std::vector<uint8_t> out(values.size() * sizeof(uint16_t));
  for (size_t i = 0; i < values.size(); i++) {
    const uint16_t h = floatToHalf(values[i]);
    std::memcpy(out.data() + i * sizeof(uint16_t), &h, sizeof(h));
  }
  return out;
}

struct LutSlot {
  bool valid = false;
  FilterConfig cfg = {};
  double scale = 0.0;
  Arc<Texture> texture;
  int taps = 0;
  int rows = 0;
  int width = 0;
};

struct PooledTexture {
  Arc<Texture> texture;
  bool in_use = false;
  uint32_t last_used = 0;
};

struct PassTarget {
  Arc<Texture> texture;
  int x = 0, y = 0, w = 0, h = 0;       // Covered region, pixels
  float cx = 0, cy = 0, cw = 0, ch = 0; // TEXCOORD0 range over the region
  bool flip = false;
  bool clear = false;
  Color clear_color = {};
};

} // namespace

class RendererPrivate {
public:
  ContextPrivate* ctx = nullptr;
  Device* device = nullptr;
  ErrorCallback error = {};
  bool is_gl = false;

  Arc<Program> prog_decode;
  Arc<Program> prog_decode_dovi; // Loaded for the first frame that needs it
  bool decode_dovi_tried = false;
  Resources resources = {};
  Arc<Program> prog_ortho;
  Arc<Program> prog_polar;
  Arc<Program> prog_peak;
  Arc<Program> prog_output;

  std::vector<PooledTexture> pool;
  uint32_t render_index = 0;

  LutSlot lut_chroma;
  LutSlot lut_h;
  LutSlot lut_v;
  LutSlot lut_polar;

  PeakHistory own_peak_history;

  FrameInfo info = {};

  auto loadDecodeDovi() -> bool {
    if (!decode_dovi_tried) {
      decode_dovi_tried = true;
      prog_decode_dovi = ctx->createRenderProgram(resources, error, "video_quad.vert.rgsh",
                                                                "video_decode_dovi.frag.rgsh", "video_decode_dovi");
    }
    return prog_decode_dovi != nullptr;
  }

  void report(std::string_view msg) const {
    if (error.proc) {
      error.proc(error.context, msg);
    }
  }

  auto acquire(uint32_t w, uint32_t h, std::string_view label) -> Arc<Texture> {
    for (auto& e : pool) {
      if (e.in_use) continue;
      const auto& d = e.texture->getDesc();
      if (d.size.width == w && d.size.height == h) {
        e.in_use = true;
        e.last_used = render_index;
        return e.texture;
      }
    }
    TextureDesc desc;
    desc.size = {w, h};
    desc.pixel_format = INTERMEDIATE_FORMAT;
    desc.usage = RG_TEXTURE_USAGE_SHADER_READ | RG_TEXTURE_USAGE_RENDER_TARGET;
    desc.label = std::string(label);
    auto tex = device->createTexture(desc);
    if (!tex) return nullptr;
    pool.push_back({tex, true, render_index});
    return tex;
  }

  void releaseAll() {
    for (auto& e : pool) {
      e.in_use = false;
    }
    std::erase_if(pool, [&](const PooledTexture& e) { return render_index - e.last_used > POOL_EVICT_AFTER; });
  }

  auto createLutTexture(uint32_t w, uint32_t h, std::span<const float> rgba, std::string_view label) -> Arc<Texture> {
    TextureDesc desc;
    desc.size = {w, h};
    desc.pixel_format = PixelFormat::R16G16B16A16Float;
    desc.usage = RG_TEXTURE_USAGE_SHADER_READ;
    desc.label = std::string(label);
    return ctx->createTexture(desc, halfBytes(rgba));
  }

  auto orthoLut(LutSlot& slot, const FilterConfig& cfg, double scale, std::string_view label) -> LutSlot* {
    if (slot.valid && slot.texture && sameFilter(slot.cfg, cfg) && std::max(1.0, slot.scale) == std::max(1.0, scale)) return &slot;
    OrthoLut lut = buildOrthoLut(cfg, scale);
    const int width = (lut.taps + 3) / 4;
    auto tex = createLutTexture(static_cast<uint32_t>(width), static_cast<uint32_t>(lut.rows), lut.weights, label);
    if (!tex) return nullptr;
    slot = {true, cfg, scale, tex, lut.taps, lut.rows, width};
    return &slot;
  }

  auto polarLut(const FilterConfig& cfg) -> LutSlot* {
    if (lut_polar.valid && lut_polar.texture && sameFilter(lut_polar.cfg, cfg)) return &lut_polar;
    PolarLut lut = buildPolarLut(cfg);
    std::vector<float> rgba(lut.values.size() * 4);
    for (size_t i = 0; i < lut.values.size(); i++) {
      rgba[i * 4 + 0] = rgba[i * 4 + 1] = rgba[i * 4 + 2] = rgba[i * 4 + 3] = lut.values[i];
    }
    auto tex = createLutTexture(static_cast<uint32_t>(lut.values.size()), 1, rgba, "video_polar_lut");
    if (!tex) return nullptr;
    lut_polar = {true, cfg, 0.0, tex, 0, 1, static_cast<int>(lut.values.size())};
    return &lut_polar;
  }

  // Four taps, wider kernels are truncated.
  auto chromaLut(const FilterConfig& cfg) -> LutSlot* {
    if (lut_chroma.valid && lut_chroma.texture && sameFilter(lut_chroma.cfg, cfg)) return &lut_chroma;
    const int rows = ORTHO_LUT_ROWS;
    std::vector<float> rgba(static_cast<size_t>(rows) * 4);
    for (int r = 0; r < rows; r++) {
      const double f = static_cast<double>(r) / (rows - 1);
      double w[4], sum = 0.0;
      for (int i = 0; i < 4; i++) {
        w[i] = evalFilter(cfg, static_cast<double>(i - 1) - f);
        sum += w[i];
      }
      if (std::abs(sum) < 1e-9) {
        w[0] = w[3] = 0.0;
        w[1] = f < 0.5 ? 1.0 : 0.0;
        w[2] = f < 0.5 ? 0.0 : 1.0;
        sum = 1.0;
      }
      for (int i = 0; i < 4; i++) {
        rgba[r * 4 + i] = static_cast<float>(w[i] / sum);
      }
    }
    auto tex = createLutTexture(1, static_cast<uint32_t>(rows), rgba, "video_chroma_lut");
    if (!tex) return nullptr;
    lut_chroma = {true, cfg, 0.0, tex, 4, rows, 1};
    return &lut_chroma;
  }

  auto ensurePeakState(PeakHistory& history) -> bool {
    for (auto& s : history.state_) {
      if (s) continue;
      TextureDesc desc;
      desc.size = {1, 1};
      desc.pixel_format = INTERMEDIATE_FORMAT;
      desc.usage = RG_TEXTURE_USAGE_SHADER_READ | RG_TEXTURE_USAGE_RENDER_TARGET;
      desc.label = "video_peak_state";
      s = device->createTexture(desc);
      if (!s) return false;
      history.fresh_ = true;
    }
    return true;
  }

  template<class Bind>
  void runPass(CommandBuffer* cmd, const Arc<Program>& program, const PassTarget& t, Bind&& bind) {
    RenderPassDesc rp;
    rp.color_attachment.texture = t.texture;
    rp.color_attachment.load_op = t.clear ? LoadOp::Clear : (t.w == static_cast<int>(t.texture->getDesc().size.width) && t.h == static_cast<int>(t.texture->getDesc().size.height) && t.x == 0 && t.y == 0 ? LoadOp::DontCare : LoadOp::Load);
    rp.color_attachment.clear_color = t.clear_color;
    RenderPassEncoder* pass = cmd->beginRenderPass(rp);
    if (!pass) return;

    const Size ts = t.texture->getDesc().size;
    const float tw = static_cast<float>(ts.width);
    const float th = static_cast<float>(ts.height);

    ColorAttachmentDesc color;
    color.pixel_format = t.texture->getDesc().pixel_format;
    color.blending_enabled = false;
    pass->setPipeline(ctx->getPipelineCache().getPipeline(RenderPipelineDesc {
        .program = program,
        .color_desc = color,
        .primitive_mode = PrimitiveMode::Triangle,
    }));

    pass->setViewport({0, 0, static_cast<uint16_t>(ts.width), static_cast<uint16_t>(ts.height)});
    const int sx0 = std::clamp(t.x, 0, static_cast<int>(ts.width));
    const int sy0 = std::clamp(t.y, 0, static_cast<int>(ts.height));
    const int sx1 = std::clamp(t.x + t.w, 0, static_cast<int>(ts.width));
    const int sy1 = std::clamp(t.y + t.h, 0, static_cast<int>(ts.height));
    // With `flip` rows are counted from the bottom edge.
    const int scissor_y = t.flip ? static_cast<int>(ts.height) - sy1 : sy0;
    pass->setScissor({static_cast<uint16_t>(sx0), static_cast<uint16_t>(std::max(scissor_y, 0)),
                      static_cast<uint16_t>(std::max(sx1 - sx0, 0)), static_cast<uint16_t>(std::max(sy1 - sy0, 0))});

    QuadVertexUBO vubo;
    vubo.pos_xform.x = 2.0f * static_cast<float>(t.w) / tw;
    vubo.pos_xform.z = 2.0f * static_cast<float>(t.x) / tw - 1.0f;
    if (t.flip) {
      vubo.pos_xform.y = 2.0f * static_cast<float>(t.h) / th;
      vubo.pos_xform.w = 2.0f * static_cast<float>(t.y) / th - 1.0f;
    } else {
      vubo.pos_xform.y = -2.0f * static_cast<float>(t.h) / th;
      vubo.pos_xform.w = 1.0f - 2.0f * static_cast<float>(t.y) / th;
    }
    vubo.tex_xform = {t.cw, t.ch, t.cx, t.cy};

    pass->setVertexBuffer(ctx->getPositiveQuadVertex());
    pass->setIndexBuffer(ctx->getPositiveQuadIndex());
    pass->setIndexType(IndexType::UInt16);
    pass->setElementCount(6);
    pass->setInstanceCount(1);
    pass->bindUniform(BIND_VERTEX_UBO, ctx->getTransientUniformBuffer().emplaceUniform(vubo));
    bind(pass);
    pass->draw();
    cmd->endRenderPass(pass);
    info.passes++;
  }

  auto intermediate(const Arc<Texture>& tex, float cw, float ch) const -> PassTarget {
    PassTarget t;
    t.texture = tex;
    t.w = static_cast<int>(tex->getDesc().size.width);
    t.h = static_cast<int>(tex->getDesc().size.height);
    t.cw = cw;
    t.ch = ch;
    t.flip = is_gl; // Texel row 0 is the top of the image on every backend
    return t;
  }

  auto render(CommandBuffer* cmd, const Frame& frame, const Target& target, const RenderParams& params) -> bool;
};

auto RendererPrivate::render(CommandBuffer* cmd, const Frame& frame, const Target& target, const RenderParams& params) -> bool {
  info = {};
  if (!cmd || !target.texture) {
    report("video: render() requires a command buffer and a target texture");
    return false;
  }
  if (frame.num_planes == 0 || frame.num_planes > 4) {
    report("video: frame must have 1..4 planes");
    return false;
  }
  for (uint8_t i = 0; i < frame.num_planes; i++) {
    if (!frame.planes[i].texture) {
      report("video: frame plane texture is null");
      return false;
    }
  }

  for (uint8_t i = 0; i < frame.num_planes; i++) {
    // 1 << shift is the subsampling factor: 4:1:0 is a shift of 2.
    if (frame.planes[i].shift_x > 4 || frame.planes[i].shift_y > 4) {
      report("video: frame plane subsampling shift is out of range");
      return false;
    }
  }
  auto finiteRect = [](const Rect& r) {
    constexpr float MAX_VALUE = 1.0e6f;
    return std::abs(r.x0) <= MAX_VALUE && std::abs(r.y0) <= MAX_VALUE && std::abs(r.x1) <= MAX_VALUE && std::abs(r.y1) <= MAX_VALUE; // false for NaN
  };
  if (!finiteRect(frame.crop) || !finiteRect(target.rect)) {
    report("video: frame crop or target rect is not finite");
    return false;
  }

  const Size src_size = frame.size();
  if (src_size.width == 0 || src_size.height == 0) return false;

  if (frame.dolby_vision && !loadDecodeDovi()) {
    report("video: Dolby Vision frame drawn as its base layer, video_decode_dovi.frag.rgsh is not in resources");
    Frame base = frame;
    base.dolby_vision = nullptr;
    return render(cmd, base, target, params);
  }

  render_index++;
  auto [color, repr] = resolveColor(frame);
  const SigmoidParams& sig = params.sigmoid;

  const RawPrimaries src_prim = rawPrimaries(color.primaries);
  // The mastering display gamut bounds the content more tightly than the container.
  const RawPrimaries gamut_prim = isValid(color.hdr.mastering_primaries) ? color.hdr.mastering_primaries : src_prim;
  const RawPrimaries dst_prim = rawPrimaries(target.color.primaries == Primaries::Unknown ? Primaries::BT709 : target.color.primaries);
  const Transfer src_trc = color.transfer;
  const Transfer dst_trc = target.color.transfer == Transfer::Unknown ? Transfer::SRGB : target.color.transfer;
  const auto src_lum = luminanceCoeffs(src_prim);
  const auto dst_lum = luminanceCoeffs(dst_prim);

  // Clamped to what PQ can carry: an absurd peak gives a negative or infinite HLG system gamma.
  const float src_hlg_peak = src_trc == Transfer::HLG && color.hdr.max_luma > 0.0f ? std::clamp(color.hdr.max_luma, 100.0f, 10000.0f) : 1000.0f;
  const float dst_hlg_peak = dst_trc == Transfer::HLG && target.peak_luma > 0.0f ? std::clamp(target.peak_luma, 100.0f, 10000.0f) : 1000.0f;
  const double src_peak_nits = sourcePeakNits(color.hdr, src_trc, src_hlg_peak);
  const bool scene_known = color.hdr.scene_max > 0.0f;
  const double dst_peak_nits = targetPeakNits(target, dst_trc, dst_hlg_peak);
  // A linear source or target is HDR when it reaches above SDR white.
  const bool src_hdr = isHdr(src_trc) || src_peak_nits > SDR_WHITE_NITS * 1.005;
  const bool dst_hdr = isHdr(dst_trc) || dst_peak_nits > SDR_WHITE_NITS * 1.005;

  Rect crop = frame.crop;
  if (crop.empty()) {
    crop = {0.0f, 0.0f, static_cast<float>(src_size.width), static_cast<float>(src_size.height)};
  }
  const Size target_size = target.texture->getDesc().size;
  Rect drect = target.rect;
  if (drect.empty()) {
    drect = {0.0f, 0.0f, static_cast<float>(target_size.width), static_cast<float>(target_size.height)};
  }
  const int dx0 = static_cast<int>(std::lround(drect.x0));
  const int dy0 = static_cast<int>(std::lround(drect.y0));
  const int dw = std::max(1, static_cast<int>(std::lround(drect.x1)) - dx0);
  const int dh = std::max(1, static_cast<int>(std::lround(drect.y1)) - dy0);

  const double sx = crop.width() / dw;
  const double sy = crop.height() / dh;
  auto isInt = [](float v) { return std::abs(v - std::round(v)) < 1e-4f; };
  const bool identity_x = std::abs(sx - 1.0) < 1e-5 && isInt(crop.x0);
  const bool identity_y = std::abs(sy - 1.0) < 1e-5 && isInt(crop.y0);
  const bool upscaling = sx * sy < 1.0;
  const FilterConfig& scaler = upscaling ? params.upscaler : params.downscaler;
  const bool use_scaler = !(identity_x && identity_y) && !params.fast_scaling;
  const bool polar = use_scaler && scaler.polar;

  int space = SPACE_NONLINEAR;
  if (use_scaler) {
    ScalingLight light = params.scaling_light;
    if (light == ScalingLight::Auto) {
      light = upscaling ? (src_hdr ? ScalingLight::Nonlinear : ScalingLight::Sigmoid) : ScalingLight::Linear;
    }
    if (light == ScalingLight::Sigmoid && src_hdr) {
      light = ScalingLight::Linear;
    }
    space = lightSpace(light);
  }

  const ColorMapParams& cm = params.color_map;
  // The black level stays below the peak: the tone curve needs a range to map.
  const double src_min_nits = src_hdr ? std::clamp(static_cast<double>(color.hdr.min_luma), 0.0, src_peak_nits * 0.5) : 0.0;
  double dst_min_nits = std::clamp(static_cast<double>(target.min_luma), 0.0, dst_peak_nits * 0.5);

  const bool needs_compress = src_peak_nits > dst_peak_nits * 1.005;
  const bool needs_expand = cm.inverse_tone_mapping && src_peak_nits * 1.005 < dst_peak_nits;
  ToneMapping tm = cm.tone_mapping;
  const bool tone_active = (needs_compress || needs_expand) && tm != ToneMapping::Clip;
  if (tm == ToneMapping::Auto) {
    tm = needs_expand ? ToneMapping::Spline : (dst_hdr ? ToneMapping::BT2390 : ToneMapping::Spline);
  }
  float tm_param = cm.tone_mapping_param;
  if (tm_param == 0.0f) {
    switch (tm) {
      case ToneMapping::Linear: tm_param = 1.0f; break;
      case ToneMapping::Spline: tm_param = 0.5f; break;
      case ToneMapping::BT2390: tm_param = 1.0f; break;
      case ToneMapping::Reinhard: tm_param = 0.5f; break;
      case ToneMapping::Mobius: tm_param = 0.3f; break;
      default: break;
    }
  }
  // An SDR display that does not say has a black of a thousandth of its white. The spline fits the
  // shadows in above it; mapped as if it were 0 they are lost in it.
  const bool black_point = tone_active && tm == ToneMapping::Spline && !dst_hdr && target.min_luma <= 0.0f;
  if (black_point) dst_min_nits = dst_peak_nits / SDR_CONTRAST;
  const bool peak_detect = tone_active && needs_compress && src_hdr && cm.peak_detect.enabled && !scene_known;

  const bool src_wider = !gamutContains(dst_prim, gamut_prim);
  GamutMapping gamut = cm.gamut_mapping;
  if (!src_wider && !tone_active && gamut != GamutMapping::Highlight) {
    gamut = GamutMapping::Clip;
  }

  // Whether to tone map is the stream's peak to say, so that a dark scene does not switch it off. The
  // curve is the frame's own, down to one that has nothing to compress.
  const double curve_floor_nits = std::max(static_cast<double>(cm.peak_detect.minimum_peak) * SDR_WHITE_NITS, dst_peak_nits);
  const double curve_peak_nits = scene_known && needs_compress
                                     ? std::clamp(static_cast<double>(color.hdr.scene_max), std::min(curve_floor_nits, src_peak_nits), src_peak_nits)
                                     : src_peak_nits;

  info.color = color;
  info.repr = repr;
  info.chroma_location = frame.chroma_location == ChromaLocation::Unknown ? ChromaLocation::Left : frame.chroma_location;
  info.src_peak_nits = static_cast<float>(curve_peak_nits);
  info.dst_peak_nits = static_cast<float>(dst_peak_nits);
  info.tone_mapping = tone_active ? tm : ToneMapping::Clip;
  info.scaled = use_scaler;
  info.polar = polar;

  const auto& sampler_nearest = ctx->getSampler(FilterMode::Nearest);
  const auto& sampler_linear = ctx->getSampler(FilterMode::Linear);
  auto& ubuf = ctx->getTransientUniformBuffer();

  // Decode
  Arc<Texture> decoded = acquire(src_size.width, src_size.height, "video_decoded");
  if (!decoded) {
    releaseAll();
    return false;
  }
  {
    const int bits = repr.bit_depth > 0 ? repr.bit_depth : std::max(8, containerBits(frame.planes[0].texture->getDesc().pixel_format));
    DolbyVisionUBO dv = {};
    DecodeUBO& u = dv.decode;
    bool has_alpha = false;
    const ChromaLocation loc = info.chroma_location;

    const FilterConfig& chroma_cfg = params.chroma_upscaler;
    const bool chroma_nearest = chroma_cfg.isNearest();
    const bool chroma_bilinear = isBilinear(chroma_cfg) || chroma_cfg.polar;
    LutSlot* clut = nullptr;
    bool any_subsampled = false;
    for (uint8_t i = 0; i < frame.num_planes; i++) {
      any_subsampled |= frame.planes[i].shift_x > 0 || frame.planes[i].shift_y > 0;
    }
    if (any_subsampled && !chroma_nearest && !chroma_bilinear) {
      clut = chromaLut(chroma_cfg);
    }

    float plane_scale[4] = {1, 1, 1, 1};
    float plane_filter[4] = {0, 0, 0, 0};
    Arc<Sampler> plane_samplers[4];
    for (uint8_t i = 0; i < 4; i++) {
      plane_samplers[i] = sampler_nearest;
      u.plane_map[i] = {-1, -1, -1, -1};
      u.plane_size[i] = toF4(1, 1, 1, 1);
      u.plane_xform[i] = toF4(1, 1, 0, 0);
      if (i >= frame.num_planes) continue;
      const Plane& p = frame.planes[i];
      const Size ps = p.texture->getDesc().size;
      u.plane_size[i] = toF4(ps.width, ps.height, 1.0 / ps.width, 1.0 / ps.height);
      float ox = 0.0f, oy = 0.0f;
      if (p.shift_x || p.shift_y) {
        chromaOffset(loc, p.shift_x, p.shift_y, ox, oy);
      }
      u.plane_xform[i] = toF4(1.0 / (1u << p.shift_x), 1.0 / (1u << p.shift_y), ox, oy);
      u.plane_map[i] = {p.components[0], p.components[1], p.components[2], p.components[3]};
      for (int8_t c : p.components) {
        has_alpha |= c == COMP_A;
      }

      const int container = p.container_bits ? p.container_bits : containerBits(p.texture->getDesc().pixel_format);
      if (container == 0) {
        plane_scale[i] = static_cast<float>(std::ldexp(1.0, bits) - 1.0);
      } else {
        double scale = std::ldexp(1.0, container) - 1.0;
        if (p.msb_aligned && container > bits) {
          scale /= std::ldexp(1.0, container - bits);
        }
        plane_scale[i] = static_cast<float>(scale);
      }
      if (p.shift_x || p.shift_y) {
        if (clut) {
          plane_filter[i] = 1.0f;
        } else if (!chroma_nearest) {
          plane_samplers[i] = sampler_linear;
        }
      }
    }
    u.plane_scale = {plane_scale[0], plane_scale[1], plane_scale[2], plane_scale[3]};
    u.plane_filter = {plane_filter[0], plane_filter[1], plane_filter[2], plane_filter[3]};

    const Affine3 dm = decodeMatrix(repr.matrix, repr.range, bits);
    setRows(u.rows, dm.mat, dm.t);
    u.alpha = toF4(1.0 / (std::ldexp(1.0, bits) - 1.0), 0.0, has_alpha ? 1.0 : 0.0, repr.premultiplied_alpha ? 1.0 : 0.0);

    int mode = DECODE_STANDARD;
    if (repr.matrix == Matrix::BT2020_CL) {
      mode = DECODE_BT2020_CL;
    }
    if (repr.matrix == Matrix::ICtCp) {
      mode = src_trc == Transfer::HLG ? DECODE_ICTCP_HLG : DECODE_ICTCP_PQ;
    }
    u.mode = {mode, static_cast<int32_t>(src_trc), space, frame.num_planes};
    u.transfer = transferParams(src_hlg_peak, sig);
    u.lum = toF4(src_lum[0], src_lum[1], src_lum[2], clut ? clut->rows : 1);
    double kr = 0.2627, kb = 0.0593;
    matrixCoeffs(Matrix::BT2020_CL, kr, kb);
    u.cl = toF4(kr, kb, 1.0 - kr - kb);
    setRows(u.itp_to_lms, lmsToIctcp(mode == DECODE_ICTCP_HLG).inverse());
    const RawPrimaries bt2020 = rawPrimaries(Primaries::BT2020);
    setRows(u.lms_to_rgb, primariesConversion(bt2020, src_prim) * bt2020ToLms().inverse());

    const DolbyVision* reshape = frame.dolby_vision.get();
    if (reshape != nullptr) setDolbyVision(dv, *reshape, src_prim);

    PassTarget t = intermediate(decoded, static_cast<float>(src_size.width), static_cast<float>(src_size.height));
    runPass(cmd, reshape != nullptr ? prog_decode_dovi : prog_decode, t, [&](RenderPassEncoder* pass) {
      if (reshape != nullptr) {
        pass->bindUniform(BIND_FRAGMENT_UBO, ubuf.emplaceUniform(dv));
      } else {
        pass->bindUniform(BIND_FRAGMENT_UBO, ubuf.emplaceUniform(u));
      }
      const uint8_t binds[4] = {BIND_TEX0, BIND_TEX1, BIND_TEX2, BIND_TEX3};
      for (uint8_t i = 0; i < 4; i++) {
        pass->bindTexture(binds[i], i < frame.num_planes ? frame.planes[i].texture : ctx->getDummyTexture());
        pass->bindSampler(binds[i], plane_samplers[i]);
      }
      pass->bindTexture(BIND_TEX4, clut ? clut->texture : ctx->getDummyTexture());
      pass->bindSampler(BIND_TEX4, sampler_linear);
    });
  }

  // Peak detection
  bool peak_valid = false;
  PeakHistory& peak_history = params.peak_history != nullptr ? *params.peak_history : own_peak_history;
  if (scene_known) peak_history.reset(); // Of frames before the ones that say themselves
  if (peak_detect && ensurePeakState(peak_history)) {
    const int rx0 = std::clamp(static_cast<int>(std::floor(crop.x0)), 0, static_cast<int>(src_size.width) - 1);
    const int ry0 = std::clamp(static_cast<int>(std::floor(crop.y0)), 0, static_cast<int>(src_size.height) - 1);
    const int rx1 = std::clamp(static_cast<int>(std::ceil(crop.x1)), rx0 + 1, static_cast<int>(src_size.width));
    const int ry1 = std::clamp(static_cast<int>(std::ceil(crop.y1)), ry0 + 1, static_cast<int>(src_size.height));

    PeakUBO base = {};
    base.transfer = transferParams(src_hlg_peak, sig);
    base.lum = toF4(src_lum[0], src_lum[1], src_lum[2]);
    const float period = cm.peak_detect.smoothing_period;
    base.temporal = toF4(period > 1.0f ? 1.0 - std::exp(-1.0 / period) : 1.0,
                         cm.peak_detect.scene_threshold_low, cm.peak_detect.scene_threshold_high);
    setRows(base.src_to_dst, primariesConversion(src_prim, dst_prim));

    Arc<Texture> cur = decoded;
    uint32_t w = static_cast<uint32_t>((rx1 - rx0 + 7) / 8);
    uint32_t h = static_cast<uint32_t>((ry1 - ry0 + 7) / 8);
    bool first = true;
    bool reduced = false;
    while (true) {
      Arc<Texture> out = acquire(w, h, "video_peak_reduce");
      if (!out) break;
      PeakUBO u = base;
      const Size cs = cur->getDesc().size;
      u.mode = {first ? 0 : 1, space, static_cast<int32_t>(src_trc), 0};
      u.src_size = toF4(cs.width, cs.height, 1.0 / cs.width, 1.0 / cs.height);
      u.region = toF4(rx0, ry0, rx1, ry1);
      runPass(cmd, prog_peak, intermediate(out, static_cast<float>(w), static_cast<float>(h)), [&](RenderPassEncoder* pass) {
        pass->bindUniform(BIND_FRAGMENT_UBO, ubuf.emplaceUniform(u));
        pass->bindTexture(BIND_TEX0, cur);
        pass->bindSampler(BIND_TEX0, sampler_nearest);
        pass->bindTexture(BIND_TEX1, ctx->getDummyTexture());
        pass->bindSampler(BIND_TEX1, sampler_nearest);
      });
      cur = out;
      first = false;
      if (w == 1 && h == 1) {
        reduced = true;
        break;
      }
      w = (w + 7) / 8;
      h = (h + 7) / 8;
    }

    if (reduced) {
      const int next = peak_history.current_ ^ 1;
      PeakUBO u = base;
      u.mode = {2, space, static_cast<int32_t>(src_trc), peak_history.fresh_ ? 1 : 0};
      u.src_size = toF4(1, 1, 1, 1);
      runPass(cmd, prog_peak, intermediate(peak_history.state_[next], 1.0f, 1.0f), [&](RenderPassEncoder* pass) {
        pass->bindUniform(BIND_FRAGMENT_UBO, ubuf.emplaceUniform(u));
        pass->bindTexture(BIND_TEX0, cur);
        pass->bindSampler(BIND_TEX0, sampler_nearest);
        pass->bindTexture(BIND_TEX1, peak_history.state_[peak_history.current_]);
        pass->bindSampler(BIND_TEX1, sampler_nearest);
      });
      peak_history.current_ = next;
      peak_history.fresh_ = false;
      peak_valid = true;
    } else {
      report("video: failed to allocate peak detection resources");
    }
  }

  // Scaling. map_* maps destination pixels to texels of `scaled`.
  Arc<Texture> scaled = decoded;
  double map_sx = sx, map_sy = sy, map_ox = crop.x0, map_oy = crop.y0;

  if (use_scaler && polar) {
    double stx = 1.0, sty = 1.0;
    polarStretch(scaler, sx, sy, stx, sty);
    LutSlot* lut = polarLut(scaler);
    Arc<Texture> out = acquire(static_cast<uint32_t>(dw), static_cast<uint32_t>(dh), "video_scaled");
    if (lut && out) {
      const double radius = filterRadius(scaler);
      const Size ss = scaled->getDesc().size;
      PolarUBO u = {};
      u.src_size = toF4(ss.width, ss.height, 1.0 / ss.width, 1.0 / ss.height);
      u.xform = toF4(sx, sy, crop.x0, crop.y0);
      u.support = toF4(1.0 / (radius * stx), 1.0 / (radius * sty), lut->width, scaler.antiring);
      u.extent = {std::clamp(static_cast<int>(std::ceil(radius * stx)), 1, POLAR_MAX_RADIUS_PX),
                  std::clamp(static_cast<int>(std::ceil(radius * sty)), 1, POLAR_MAX_RADIUS_PX), 0, 0};
      Arc<Texture> src = scaled;
      runPass(cmd, prog_polar, intermediate(out, static_cast<float>(dw), static_cast<float>(dh)), [&](RenderPassEncoder* pass) {
        pass->bindUniform(BIND_FRAGMENT_UBO, ubuf.emplaceUniform(u));
        pass->bindTexture(BIND_TEX0, src);
        pass->bindSampler(BIND_TEX0, sampler_nearest);
        pass->bindTexture(BIND_TEX1, lut->texture);
        pass->bindSampler(BIND_TEX1, sampler_linear);
      });
      scaled = out;
      map_sx = map_sy = 1.0;
      map_ox = map_oy = 0.0;
    } else {
      report("video: failed to allocate polar scaler resources");
    }
  } else if (use_scaler) {
    auto axisPass = [&](bool vertical) {
      const double scale = vertical ? sy : sx;
      LutSlot* lut = orthoLut(vertical ? lut_v : lut_h, scaler, scale, vertical ? "video_lut_v" : "video_lut_h");
      const Size ss = scaled->getDesc().size;
      const uint32_t ow = vertical ? ss.width : static_cast<uint32_t>(dw);
      const uint32_t oh = vertical ? static_cast<uint32_t>(dh) : ss.height;
      Arc<Texture> out = acquire(ow, oh, vertical ? "video_scaled_v" : "video_scaled_h");
      if (!lut || !out) {
        report("video: failed to allocate scaler resources");
        return;
      }
      OrthoUBO u = {};
      u.src_size = toF4(ss.width, ss.height, 1.0 / ss.width, 1.0 / ss.height);
      u.xform = toF4(scale, vertical ? map_oy : map_ox, lut->rows, lut->width);
      u.params = {lut->taps, vertical ? 1 : 0, 0, 0};
      u.antiring = toF4(scaler.antiring);
      Arc<Texture> src = scaled;
      runPass(cmd, prog_ortho, intermediate(out, static_cast<float>(ow), static_cast<float>(oh)), [&](RenderPassEncoder* pass) {
        pass->bindUniform(BIND_FRAGMENT_UBO, ubuf.emplaceUniform(u));
        pass->bindTexture(BIND_TEX0, src);
        pass->bindSampler(BIND_TEX0, sampler_nearest);
        pass->bindTexture(BIND_TEX1, lut->texture);
        pass->bindSampler(BIND_TEX1, sampler_linear);
      });
      scaled = out;
      if (vertical) {
        map_sy = 1.0;
        map_oy = 0.0;
      } else {
        map_sx = 1.0;
        map_ox = 0.0;
      }
    };
    // The axis with the larger reduction goes first.
    const bool v_first = sy > sx;
    if (v_first) {
      if (!identity_y) {
        axisPass(true);
      }
      if (!identity_x) {
        axisPass(false);
      }
    } else {
      if (!identity_x) {
        axisPass(false);
      }
      if (!identity_y) {
        axisPass(true);
      }
    }
  }

  // Output
  {
    OutputUBO u = {};
    const Size ss = scaled->getDesc().size;
    u.src_size = toF4(ss.width, ss.height, 1.0 / ss.width, 1.0 / ss.height);
    u.xform = toF4(map_sx, map_sy, map_ox, map_oy);

    int flags = 0;
    if (peak_valid) {
      flags |= OUT_FLAG_PEAK_DETECT;
    }
    if (target.premultiply_alpha) {
      flags |= OUT_FLAG_PREMULTIPLY_OUT;
    }
    if (tone_active) {
      flags |= OUT_FLAG_TONE_MAP;
    }
    if (src_wider) {
      flags |= OUT_FLAG_SRC_GAMUT_WIDER;
    }
    if (black_point) {
      flags |= OUT_FLAG_BLACK_POINT;
    }
    u.spaces = {space, static_cast<int32_t>(src_trc), static_cast<int32_t>(dst_trc), flags};

    const int dither = params.dithering ? ditherBits(target.texture->getDesc().pixel_format) : 0;
    u.mapping = {static_cast<int32_t>(tm), static_cast<int32_t>(gamut), dither, 0};

    u.src_tp = transferParams(src_hlg_peak, sig);
    u.dst_tp = transferParams(dst_hlg_peak, sig);
    const double out_scale = dst_trc == Transfer::Linear && target.linear_white_nits > 0.0f ? SDR_WHITE_NITS / target.linear_white_nits : 1.0;
    u.src_lum = toF4(src_lum[0], src_lum[1], src_lum[2], cm.exposure);
    u.dst_lum = toF4(dst_lum[0], dst_lum[1], dst_lum[2], out_scale);

    const RawPrimaries bt2020 = rawPrimaries(Primaries::BT2020);
    const Mat3 to_lms = bt2020ToLms();
    const Mat3 from_lms = to_lms.inverse();
    setRows(u.src_to_dst, primariesConversion(src_prim, dst_prim));
    setRows(u.src_to_lms, to_lms * primariesConversion(src_prim, bt2020));
    setRows(u.lms_to_dst, primariesConversion(bt2020, dst_prim) * from_lms);
    setRows(u.dst_to_lms, to_lms * primariesConversion(dst_prim, bt2020));
    setRows(u.lms_to_src, primariesConversion(bt2020, gamut_prim) * from_lms);

    u.tone = toF4(pqEncode(src_min_nits), pqEncode(curve_peak_nits), pqEncode(dst_min_nits), pqEncode(dst_peak_nits));
    const double scene_avg = color.hdr.scene_avg > 0.0f ? pqEncode(std::min(static_cast<double>(color.hdr.scene_avg), curve_peak_nits)) : 0.0;
    u.tone2 = toF4(tm_param, scene_avg, cm.saturation, std::clamp(cm.perceptual_knee, 0.0f, 0.99f));
    u.peak = toF4(pqEncode(std::min(curve_floor_nits, src_peak_nits)), pqEncode(src_peak_nits), dst_peak_nits / SDR_WHITE_NITS,
                  std::clamp(cm.highlight_saturation, 0.0f, 1.0f));

    PassTarget t;
    t.texture = target.texture;
    t.x = dx0;
    t.y = dy0;
    t.w = dw;
    t.h = dh;
    t.cw = static_cast<float>(dw);
    t.ch = static_cast<float>(dh);
    t.flip = target.flip_y;
    t.clear = target.clear;
    t.clear_color = target.background;

    // Hardware bilinear whenever the remaining mapping is not 1:1 (fast path or scaler failure).
    const bool linear_fetch = map_sx != 1.0 || map_sy != 1.0 || std::round(map_ox) != map_ox || std::round(map_oy) != map_oy;
    Arc<Texture> src = scaled;
    Arc<Texture> state = (flags & OUT_FLAG_PEAK_DETECT) ? peak_history.state_[peak_history.current_] : ctx->getDummyTexture();
    runPass(cmd, prog_output, t, [&](RenderPassEncoder* pass) {
      pass->bindUniform(BIND_FRAGMENT_UBO, ubuf.emplaceUniform(u));
      pass->bindTexture(BIND_TEX0, src);
      pass->bindSampler(BIND_TEX0, linear_fetch ? sampler_linear : sampler_nearest);
      pass->bindTexture(BIND_TEX1, state);
      pass->bindSampler(BIND_TEX1, sampler_nearest);
    });
  }

  releaseAll();
  return true;
}

Renderer::Renderer(RendererPrivate* p) : pimpl(p) {}

Renderer::~Renderer() {
  delete pimpl;
}

auto Renderer::Create(Context* context, Resources resources, ErrorCallback error_callback) -> Renderer* {
  if (!context || !resources.proc) return nullptr;
  auto* p = new RendererPrivate();
  p->ctx = context->getPrivate();
  p->device = context->getDevice();
  p->error = error_callback;
  p->resources = resources;
  const BackendType bt = p->device->getBackendType();
  p->is_gl = bt == BackendType::OpenGL || bt == BackendType::OpenGLES;

  constexpr std::string_view VERT = "video_quad.vert.rgsh";
  p->prog_decode = context->createRenderProgram(resources, error_callback, VERT, "video_decode.frag.rgsh", "video_decode");
  p->prog_ortho = context->createRenderProgram(resources, error_callback, VERT, "video_scale_ortho.frag.rgsh", "video_scale_ortho");
  p->prog_polar = context->createRenderProgram(resources, error_callback, VERT, "video_scale_polar.frag.rgsh", "video_scale_polar");
  p->prog_peak = context->createRenderProgram(resources, error_callback, VERT, "video_peak.frag.rgsh", "video_peak");
  p->prog_output = context->createRenderProgram(resources, error_callback, VERT, "video_output.frag.rgsh", "video_output");

  if (!p->prog_decode || !p->prog_ortho || !p->prog_polar || !p->prog_peak || !p->prog_output) {
    p->report("video: failed to create programs (are video_*.rgsh bundled in resources?)");
    delete p;
    return nullptr;
  }
  return new Renderer(p);
}

auto Renderer::render(CommandBuffer* cmd, const Frame& frame, const Target& target, const RenderParams& params) -> bool {
  return pimpl->render(cmd, frame, target, params);
}

auto Renderer::canReshape() -> bool {
  return pimpl->loadDecodeDovi();
}

void Renderer::resetState() {
  pimpl->own_peak_history.reset();
}

auto Renderer::lastFrameInfo() const -> const FrameInfo& {
  return pimpl->info;
}

void Renderer::releaseCaches() {
  pimpl->pool.clear();
  pimpl->lut_chroma = {};
  pimpl->lut_h = {};
  pimpl->lut_v = {};
  pimpl->lut_polar = {};
  pimpl->own_peak_history = {};
}

} // namespace regfx::video
