// GPU evaluation of ImageFilter graphs (layer filters and backdrops).
//
// Every intermediate is an FxImage: a pooled texture plus the affine map from device space to
// its texels. Offsets are free (the map moves, pixels don't), large blurs run on a downsampled
// pyramid whose extra variance is subtracted from the Gaussian, and results stay at reduced
// resolution until a consumer samples them with bilinear filtering.

#include "canvas_internal.hpp"
#include "image_internal.hpp"
#include <algorithm>
#include <array>
#include <cstring>
#include <cmath>

namespace regfx::fx {

auto tileToShader(TileMode mode) -> int {
  switch (mode) {
    case TileMode::Clamp: return TILE_CLAMP;
    case TileMode::Repeat: return TILE_REPEAT;
    case TileMode::Mirror: return TILE_MIRROR;
    case TileMode::Decal: return TILE_DECAL;
  }
  return TILE_DECAL;
}

auto blendModeToColorDesc(BlendMode mode, PixelFormat format) -> ColorAttachmentDesc {
  ColorAttachmentDesc desc;
  desc.pixel_format = format;
  desc.blending_enabled = true;
  auto set = [&](BlendFactor sc, BlendFactor dc, BlendFactor sa, BlendFactor da) {
    desc.src_color_blend_factor = sc;
    desc.dst_color_blend_factor = dc;
    desc.src_alpha_blend_factor = sa;
    desc.dst_alpha_blend_factor = da;
  };
  using F = BlendFactor;
  switch (mode) {
    case BlendMode::Clear: set(F::Zero, F::Zero, F::Zero, F::Zero); break;
    case BlendMode::Src: desc.blending_enabled = false; set(F::One, F::Zero, F::One, F::Zero); break;
    case BlendMode::Dst: set(F::Zero, F::One, F::Zero, F::One); break;
    case BlendMode::DstOver: set(F::OneMinusDstAlpha, F::One, F::OneMinusDstAlpha, F::One); break;
    case BlendMode::SrcIn: set(F::DstAlpha, F::Zero, F::DstAlpha, F::Zero); break;
    case BlendMode::DstIn: set(F::Zero, F::SrcAlpha, F::Zero, F::SrcAlpha); break;
    case BlendMode::SrcOut: set(F::OneMinusDstAlpha, F::Zero, F::OneMinusDstAlpha, F::Zero); break;
    case BlendMode::DstOut: set(F::Zero, F::OneMinusSrcAlpha, F::Zero, F::OneMinusSrcAlpha); break;
    case BlendMode::SrcATop: set(F::DstAlpha, F::OneMinusSrcAlpha, F::DstAlpha, F::OneMinusSrcAlpha); break;
    case BlendMode::DstATop: set(F::OneMinusDstAlpha, F::SrcAlpha, F::OneMinusDstAlpha, F::SrcAlpha); break;
    case BlendMode::Xor: set(F::OneMinusDstAlpha, F::OneMinusSrcAlpha, F::OneMinusDstAlpha, F::OneMinusSrcAlpha); break;
    case BlendMode::Plus: set(F::One, F::One, F::One, F::One); break;
    case BlendMode::Modulate: set(F::DstColor, F::Zero, F::DstAlpha, F::Zero); break;
    // Advanced modes reach the pipeline only as dst-read draws, which write with Src; anything
    // else falls back to SrcOver.
    default: set(F::One, F::OneMinusSrcAlpha, F::One, F::OneMinusSrcAlpha); break;
  }
  return desc;
}

auto dualSourceColorDesc(BlendMode mode, PixelFormat format) -> ColorAttachmentDesc {
  ColorAttachmentDesc desc;
  desc.pixel_format = format;
  desc.blending_enabled = true;
  using F = BlendFactor;
  // Output 1 carries the coverage (or a per-channel factor), so the destination keeps whatever
  // the shape does not cover. The table is in shaders/color.hlsl next to dualSourceFactor().
  auto set = [&](F src, F dst_color, F dst_alpha) {
    desc.src_color_blend_factor = src;
    desc.src_alpha_blend_factor = src;
    desc.dst_color_blend_factor = dst_color;
    desc.dst_alpha_blend_factor = dst_alpha;
  };
  switch (mode) {
    case BlendMode::Clear: set(F::Zero, F::OneMinusSrc1Color, F::OneMinusSrc1Alpha); break;
    case BlendMode::Src: set(F::One, F::OneMinusSrc1Color, F::OneMinusSrc1Alpha); break;
    case BlendMode::SrcIn: set(F::DstAlpha, F::OneMinusSrc1Color, F::OneMinusSrc1Alpha); break;
    case BlendMode::SrcOut: set(F::OneMinusDstAlpha, F::OneMinusSrc1Color, F::OneMinusSrc1Alpha); break;
    case BlendMode::DstIn: set(F::Zero, F::Src1Color, F::Src1Alpha); break;
    case BlendMode::DstATop: set(F::OneMinusDstAlpha, F::Src1Color, F::Src1Alpha); break;
    case BlendMode::Modulate: set(F::Zero, F::Src1Color, F::Src1Alpha); break;
    default: return blendModeToColorDesc(mode, format);
  }
  return desc;
}

void transferToGpu(const TransferFunction& tf, float sdr_white_nits, vec4& tf0, vec4& tf1) {
  tf0 = {tf.g, tf.a, tf.b, tf.c};
  tf1 = {tf.d, tf.e, tf.f, 0.0f};
  if (tf.kind == TransferFunction::Kind::PQ) {
    tf0 = {1, 1, 0, 0};
    tf1 = {0, sdr_white_nits / 10000.0f, 0, 1.0f};
  } else if (tf.kind == TransferFunction::Kind::HLG) {
    tf0 = {1, 1, 0, 0};
    tf1 = {0, static_cast<float>(1.0 / hlgReferenceWhite()), 0, 2.0f};
  }
}

void xformToGpu(const ColorSpace& src, const ColorSpace& dst, float sdr_white_nits, float linear_scale, ColorXformGpu& out) {
  const ColorSpaceXform xform(src, dst);
  transferToGpu(src.transfer, sdr_white_nits, out.src_tf0, out.src_tf1);
  transferToGpu(dst.transfer, sdr_white_nits, out.dst_tf0, out.dst_tf1);
  const ColorMatrix3& g = xform.gamut;
  for (int i = 0; i < 3; i++) {
    out.gamut[i] = {g.m[i][0], g.m[i][1], g.m[i][2], i == 0 ? linear_scale : 0.0f};
  }
}

auto ditherScaleFor(PixelFormat format) -> float {
  switch (format) {
    case PixelFormat::R8G8B8A8Unorm:
    case PixelFormat::B8G8R8A8Unorm: return 1.0f / 255.0f;
    case PixelFormat::R8G8B8A8UnormSrgb:
    case PixelFormat::B8G8R8A8UnormSrgb: return -1.0f / 255.0f;
    case PixelFormat::R10G10B10A2Unorm:
    case PixelFormat::B10G10R10A2Unorm: return 1.0f / 1023.0f;
    default: return 0.0f;
  }
}

// ---------------------------------------------------------------------------------------------
// Bounds
// ---------------------------------------------------------------------------------------------

namespace {

auto deviceSigma(const Matrix2D& m, float sx, float sy) -> Point {
  const float kx = std::sqrt(m.a * m.a + m.b * m.b);
  const float ky = std::sqrt(m.c * m.c + m.d * m.d);
  if (std::abs(m.b) < 1e-5f && std::abs(m.c) < 1e-5f) return {sx * kx, sy * ky};
  // Rotated: an axis-aligned device blur approximates the rotated one; use the average scale
  // on both axes when anisotropic so rotation does not swap the axes.
  const float k = std::sqrt(std::abs(m.a * m.d - m.b * m.c));
  return {std::max(sx, sy) * k, std::max(sx, sy) * k};
}

/// Device-space half extents of a local radius.
auto deviceRadius(const Matrix2D& m, Point r) -> Point {
  const Point x = m.mapVector({r.x, 0.0f});
  const Point y = m.mapVector({0.0f, r.y});
  return {std::ceil(std::abs(x.x) + std::abs(y.x)), std::ceil(std::abs(x.y) + std::abs(y.y))};
}

/// The device corners of a runtime filter's region: min, (max.x, min.y), (min.x, max.y), max.
auto regionCorners(const RuntimeFilter::Region& region, const Matrix2D& m) -> std::array<Point, 4> {
  return {m.mapPoint(region.min), m.mapPoint({region.max.x, region.min.y}), m.mapPoint({region.min.x, region.max.y}), m.mapPoint(region.max)};
}

auto pointsBounds(const std::array<Point, 4>& p) -> FRect {
  FRect r {p[0].x, p[0].y, p[0].x, p[0].y};
  for (const Point& q : p) r = {std::min(r.l, q.x), std::min(r.t, q.y), std::max(r.r, q.x), std::max(r.b, q.y)};
  return r;
}

/// Where a runtime filter's shader may draw, given where its inputs are.
auto runtimeReach(const RuntimeFilter& rf, const Matrix2D& ctm, const FRect& inputs, const FRect& limit) -> FRect {
  const Point rad = deviceRadius(ctm, rf.read_radius);
  FRect r = rf.transparent_stays_transparent ? inputs.outset(rad.x, rad.y) : limit;
  if (rf.region) r = r.intersect(pointsBounds(regionCorners(*rf.region, ctm)));
  return r.intersect(limit);
}

} // namespace

auto filterOutputBounds(const ImageFilter* filter, const FRect& src, const Matrix2D& ctm, const FRect& limit) -> FRect {
  if (!filter) return src;
  const ImageFilterPrivate& f = *filter->getPrivate();
  auto in = [&](size_t i) { return filterOutputBounds(f.input(i), src, ctm, limit); };
  FRect r;
  switch (f.kind) {
    case ImageFilterKind::Blur: {
      const Point s = deviceSigma(ctm, f.sx, f.sy);
      r = in(0);
      if (f.tile == TileMode::Decal) {
        r = r.outset(std::ceil(3 * s.x), std::ceil(3 * s.y));
      }
      break;
    }
    case ImageFilterKind::DropShadow: {
      const Point s = deviceSigma(ctm, f.sx, f.sy);
      const Point d = ctm.mapVector({f.dx, f.dy});
      const FRect base = in(0);
      const FRect shadow = base.outset(std::ceil(3 * s.x), std::ceil(3 * s.y)).offset(d.x, d.y);
      r = f.shadow_only ? shadow : base.join(shadow);
      break;
    }
    case ImageFilterKind::ColorFilter:
      r = f.color_filter && f.color_filter->affectsTransparentBlack() ? limit : in(0);
      break;
    case ImageFilterKind::Offset: {
      const Point d = ctm.mapVector({f.dx, f.dy});
      r = in(0).offset(d.x, d.y);
      break;
    }
    case ImageFilterKind::Morphology: {
      const Point s = deviceSigma(ctm, f.sx, f.sy);
      r = f.dilate ? in(0).outset(std::ceil(s.x), std::ceil(s.y)) : in(0);
      break;
    }
    case ImageFilterKind::Compose: {
      const FRect inner = filterOutputBounds(f.input(1), src, ctm, limit);
      r = filterOutputBounds(f.input(0), inner, ctm, limit);
      break;
    }
    case ImageFilterKind::Merge:
      if (f.inputs.empty()) return {};
      for (size_t i = 0; i < f.inputs.size(); i++) {
        r = r.join(in(i));
      }
      break;
    case ImageFilterKind::Blend:
      r = in(0).join(in(1));
      break;
    case ImageFilterKind::Runtime: {
      FRect inputs;
      for (size_t i = 0; i < f.inputs.size(); i++) inputs = inputs.join(in(i));
      const RuntimeFilter& rf = f.runtime;
      r = runtimeReach(rf, ctm, inputs, limit);
      if (rf.region && rf.outside == RuntimeFilter::Outside::Input) r = in(0).join(r);
      break;
    }
  }
  return r.intersect(limit);
}

auto filterInputOutset(const ImageFilter* filter, const Matrix2D& ctm) -> Point {
  if (!filter) return {0, 0};
  const ImageFilterPrivate& f = *filter->getPrivate();
  Point acc {0, 0};
  for (const auto& input : f.inputs) {
    const Point p = filterInputOutset(input.get(), ctm);
    acc.x = std::max(acc.x, p.x);
    acc.y = std::max(acc.y, p.y);
  }
  switch (f.kind) {
    case ImageFilterKind::Blur:
    case ImageFilterKind::DropShadow: {
      const Point s = deviceSigma(ctm, f.sx, f.sy);
      const Point d = f.kind == ImageFilterKind::DropShadow ? ctm.mapVector({f.dx, f.dy}) : Point {0, 0};
      acc.x += std::ceil(3 * s.x) + std::abs(d.x);
      acc.y += std::ceil(3 * s.y) + std::abs(d.y);
      break;
    }
    case ImageFilterKind::Offset: {
      const Point d = ctm.mapVector({f.dx, f.dy});
      acc.x += std::abs(d.x);
      acc.y += std::abs(d.y);
      break;
    }
    case ImageFilterKind::Morphology: {
      const Point s = deviceSigma(ctm, f.sx, f.sy);
      acc.x += std::ceil(s.x);
      acc.y += std::ceil(s.y);
      break;
    }
    case ImageFilterKind::Compose: {
      const Point a = filterInputOutset(f.input(0), ctm);
      const Point b = filterInputOutset(f.input(1), ctm);
      acc = {a.x + b.x, a.y + b.y};
      break;
    }
    case ImageFilterKind::Runtime: {
      const Point rad = deviceRadius(ctm, f.runtime.read_radius);
      acc.x += rad.x;
      acc.y += rad.y;
      break;
    }
    default: break;
  }
  return acc;
}

// ---------------------------------------------------------------------------------------------
// Pass execution
// ---------------------------------------------------------------------------------------------

auto makeTarget(FxContext& ctx, const FRect& content_in, float scale_x, float scale_y) -> FxImage {
  FxImage img;
  const FRect content = content_in.intersect(ctx.limit);
  if (content.empty()) return img;
  // Align the texel grid to device pixels / scale so repeated passes do not drift.
  const float tl = std::floor(content.l * scale_x);
  const float tt = std::floor(content.t * scale_y);
  const float tr = std::ceil(content.r * scale_x);
  const float tb = std::ceil(content.b * scale_y);
  const uint32_t w = static_cast<uint32_t>(tr - tl) + 2;
  const uint32_t h = static_cast<uint32_t>(tb - tt) + 2;
  img.texture = ctx.context->acquireTransientTarget({w, h}, ctx.format);
  if (!img.texture) return {};
  img.sx = scale_x;
  img.sy = scale_y;
  img.ox = (tl - 1.0f) / scale_x;
  img.oy = (tt - 1.0f) / scale_y;
  img.content = content;
  return img;
}

namespace {

template<class Bind>
void runQuad(FxContext& ctx, const FxImage& target, const FxImage& src, const Arc<Program>& program,
             const ColorAttachmentDesc& color, LoadOp load, bool offscreen, Bind&& bind) {
  const TargetMap map(*target.texture, offscreen && ctx.flip_offscreen);
  // Texel rectangle of the target content.
  const Scissor sc = map.scissor((target.content.l - target.ox) * target.sx, (target.content.t - target.oy) * target.sy,
                                 (target.content.r - target.ox) * target.sx, (target.content.b - target.oy) * target.sy);
  if (sc.width == 0 || sc.height == 0) return;
  const float x0 = sc.x;
  const float x1 = x0 + sc.width;
  const float y0 = map.flip ? map.th - sc.y - sc.height : sc.y;
  const float y1 = y0 + sc.height;

  RenderPassDesc rp;
  rp.color_attachment.texture = target.texture;
  rp.color_attachment.load_op = load;
  rp.color_attachment.clear_color = Color {0, 0, 0, 0};
  // A pass that keeps what the target holds only has to load and store what it draws over;
  // one that clears, what is read back of it (TargetMap::clearArea); one that does neither
  // writes what it draws and has nothing else to keep.
  if (load == LoadOp::Clear) {
    rp.render_area = map.clearArea((target.content.l - target.ox) * target.sx, (target.content.t - target.oy) * target.sy,
                                   (target.content.r - target.ox) * target.sx, (target.content.b - target.oy) * target.sy);
  } else {
    rp.render_area = sc;
  }
  RenderPassEncoder* pass = ctx.cmd->beginRenderPass(rp);
  if (!pass) return;

  pass->setPipeline(ctx.context->getPipelineCache().getPipeline(RenderPipelineDesc {
      .program = program,
      .color_desc = color,
      .primitive_mode = PrimitiveMode::Triangle,
  }));
  pass->setViewport(map.viewport());
  pass->setScissor(sc);

  fx::VertexUBO vubo;
  vubo.u_pos_xform = map.quadXform(x0, y0, x1, y1);
  // Source uv at the quad corners (device position of the target texel edges).
  const float dx0 = target.ox + x0 / target.sx;
  const float dx1 = target.ox + x1 / target.sx;
  const float dy0 = target.oy + y0 / target.sy;
  const float dy1 = target.oy + y1 / target.sy;
  if (src.texture) {
    vubo.u_tex_xform = {src.u(dx1) - src.u(dx0), src.v(dy1) - src.v(dy0), src.u(dx0), src.v(dy0)};
  }

  auto& ub = ctx.context->getTransientUniformBuffer();
  pass->setVertexBuffer(ctx.context->getPositiveQuadVertex());
  pass->setIndexBuffer(ctx.context->getPositiveQuadIndex());
  pass->setIndexType(IndexType::UInt16);
  pass->setElementCount(6);
  pass->setInstanceCount(1);
  pass->bindUniform(fx::Vertex_UBO, ub.emplaceUniform(vubo));
  bind(pass, ub);
  pass->draw();
  ctx.cmd->endRenderPass(pass);
}

auto contentUvRect(const FxImage& img) -> vec4 {
  return {img.u(img.content.l), img.v(img.content.t), img.u(img.content.r), img.v(img.content.b)};
}

auto linearSampler(FxContext& ctx) -> Arc<Sampler> {
  return ctx.context->getSampler(FilterMode::Linear);
}

} // namespace

void runEffect(FxContext& ctx, const FxImage& target, const FxImage& src0, const EffectParams& params) {
  if (!target || !src0.texture) return;
  fx::EffectUBO ubo;
  ubo.u_blendMode = params.blend_mode;
  ubo.u_tile0 = tileToShader(src0.edge != TileMode::Decal ? src0.edge : params.tile);
  ubo.u_rect0 = contentUvRect(src0);
  ubo.u_texel0 = {1.0f / src0.texW(), 1.0f / src0.texH(), 0, 0};
  if (params.tint) {
    ubo.u_flags |= FX_TINT;
    ubo.u_tint = {params.tint_premul.r, params.tint_premul.g, params.tint_premul.b, params.tint_premul.a};
  }
  if (params.color_filter) {
    ubo.u_cf = *params.color_filter;
  }
  if (params.xform) {
    ubo.u_flags |= FX_XFORM;
    ubo.u_xform = *params.xform;
  }
  if (params.dither_scale != 0.0f) {
    ubo.u_flags |= FX_DITHER;
    ubo.u_ditherScale = params.dither_scale;
  }
  if (params.box4) {
    ubo.u_flags |= FX_BOX4;
  } else if (src0.sx < target.sx * 0.75f || src0.sy < target.sy * 0.75f) {
    // Upsampling a reduced-resolution intermediate: smooth B-spline instead of bilinear.
    ubo.u_flags |= FX_BICUBIC;
  }
  const FxImage* s1 = params.src1;
  if (s1 && s1->texture) {
    ubo.u_flags |= FX_SRC1;
    ubo.u_rect1 = contentUvRect(*s1);
    // uv1 = uv0 * xy + zw (through device space)
    const float kx = (src0.texW() / src0.sx) * (s1->sx / s1->texW());
    const float ky = (src0.texH() / src0.sy) * (s1->sy / s1->texH());
    ubo.u_xform1 = {kx, ky, (src0.ox - s1->ox) * s1->sx / s1->texW(), (src0.oy - s1->oy) * s1->sy / s1->texH()};
  }
  const ColorAttachmentDesc color = blendModeToColorDesc(params.pipeline_blend, target.texture->getDesc().pixel_format);
  runQuad(ctx, target, src0, ctx.context->getProgramFxEffect(), color, params.load, params.target_is_offscreen,
          [&](RenderPassEncoder* pass, TransientBuffer& ub) {
            pass->bindUniform(fx::Fragment_UBO, ub.emplaceUniform(ubo));
            pass->bindTexture(fx::s_src0, src0.texture);
            pass->bindSampler(fx::s_src0, linearSampler(ctx));
            pass->bindTexture(fx::s_src1, s1 && s1->texture ? s1->texture : ctx.context->getDummyTexture());
            pass->bindSampler(fx::s_src1, linearSampler(ctx));
          });
}

// ---------------------------------------------------------------------------------------------
// Blur
// ---------------------------------------------------------------------------------------------

namespace {

void buildGaussian(float sigma, float du, float dv, fx::BlurUBO& ubo) {
  // (Clamped as a float: the cast of a huge or non-finite sigma is undefined.)
  const float max_radius = static_cast<float>(2 * (fx::BLUR_MAX_TAPS / 2) - 2);
  const float wanted_radius = std::ceil(3.0f * sigma);
  const int radius = wanted_radius >= 0.0f ? static_cast<int>(std::min(wanted_radius, max_radius)) : 0;
  sigma = std::isfinite(sigma) ? std::max(sigma, 1.0e-6f) : max_radius / 3.0f;
  std::vector<float> w(static_cast<size_t>(radius) + 2, 0.0f);
  float sum = 0.0f;
  for (int i = 0; i <= radius; i++) {
    w[i] = std::exp(-0.5f * static_cast<float>(i * i) / (sigma * sigma));
    sum += i == 0 ? w[i] : 2.0f * w[i];
  }
  int n = 0;
  ubo.u_taps[n++] = {0.0f, 0.0f, w[0] / sum, 0.0f};
  for (int i = 1; i <= radius && n + 2 <= fx::BLUR_MAX_TAPS; i += 2) {
    const float a = w[i];
    const float b = i + 1 <= radius ? w[i + 1] : 0.0f;
    const float weight = a + b;
    if (weight <= 0.0f) break;
    // Bilinear fetch between texels i and i+1 returns (a*t_i + b*t_{i+1}) / (a + b).
    const float off = (static_cast<float>(i) * a + static_cast<float>(i + 1) * b) / weight;
    ubo.u_taps[n++] = {off * du, off * dv, weight / sum, 0.0f};
    ubo.u_taps[n++] = {-off * du, -off * dv, weight / sum, 0.0f};
  }
  ubo.u_texel.w = static_cast<float>(n);
}

/// `dither`: this is the last pass, so an 8-bit target gets its result dithered.
auto blurPass(FxContext& ctx, const FxImage& src, float sigma_texels, bool horizontal, TileMode tile, bool dither) -> FxImage {
  FRect content = src.content;
  if (tile == TileMode::Decal) {
    const float grow = std::ceil(3.0f * sigma_texels) / (horizontal ? src.sx : src.sy);
    content = horizontal ? content.outset(grow, 0) : content.outset(0, grow);
  }
  FxImage dst = makeTarget(ctx, content, src.sx, src.sy);
  if (!dst) return {};
  fx::BlurUBO ubo {};
  ubo.u_rect = contentUvRect(src);
  ubo.u_texel = {1.0f / src.texW(), 1.0f / src.texH(), static_cast<float>(tileToShader(tile)), 0.0f};
  buildGaussian(sigma_texels, horizontal ? 1.0f / src.texW() : 0.0f, horizontal ? 0.0f : 1.0f / src.texH(), ubo);
  if (dither && ctx.dither) {
    ubo.u_params.x = ditherScaleFor(dst.texture->getDesc().pixel_format);
  }
  ColorAttachmentDesc color = blendModeToColorDesc(BlendMode::Src, dst.texture->getDesc().pixel_format);
  runQuad(ctx, dst, src, ctx.context->getProgramFxBlur(), color, LoadOp::Clear, true,
          [&](RenderPassEncoder* pass, TransientBuffer& ub) {
            pass->bindUniform(fx::Fragment_UBO, ub.emplaceUniform(ubo));
            pass->bindTexture(fx::s_src0, src.texture);
            pass->bindSampler(fx::s_src0, linearSampler(ctx));
          });
  return dst;
}

auto blurImage(FxContext& ctx, const FxImage& in, float sigma_x, float sigma_y, TileMode tile) -> FxImage {
  if (!in) return in;
  if (sigma_x < 0.05f && sigma_y < 0.05f) return in;
  // An input that defines its own edge (e.g. a backdrop) overrides the filter's tile mode.
  if (in.edge != TileMode::Decal) {
    tile = in.edge;
  }

  // Downsample while the Gaussian would be wider than ~3 texels at the current level. The
  // pyramid itself blurs (each 2x box adds 0.25 texel^2, the final B-spline upsample 1/3), so
  // that variance is subtracted from the Gaussian run at the bottom level.
  constexpr float MAX_SIGMA_TEXELS = 3.0f;
  constexpr int MAX_LEVELS = 6;
  int lx = 0, ly = 0;
  while (lx < MAX_LEVELS && sigma_x / static_cast<float>(1 << lx) > MAX_SIGMA_TEXELS) {
    lx++;
  }
  while (ly < MAX_LEVELS && sigma_y / static_cast<float>(1 << ly) > MAX_SIGMA_TEXELS) {
    ly++;
  }

  FxImage cur = in;
  float var_x = sigma_x * sigma_x;
  float var_y = sigma_y * sigma_y;
  const int levels = std::max(lx, ly);
  for (int l = 0; l < levels;) {
    // Two levels at once where both axes go down twice more: a 4x4 box in one pass is what
    // two 2x2 boxes are in two, and the target in between - the first one is a quarter of
    // the picture, by far the largest of the pyramid - is never made.
    const int steps = (l + 1 < lx && l + 1 < ly) ? 2 : 1;
    float fx = 1.0f;
    float fy = 1.0f;
    for (int k = l; k < l + steps; k++) {
      if (k < lx) {
        var_x -= 0.25f / (cur.sx * fx * cur.sx * fx);
        fx *= 0.5f;
      }
      if (k < ly) {
        var_y -= 0.25f / (cur.sy * fy * cur.sy * fy);
        fy *= 0.5f;
      }
    }
    FxImage next = makeTarget(ctx, cur.content, cur.sx * fx, cur.sy * fy);
    if (!next) return {};
    EffectParams p;
    p.tile = tile;
    p.box4 = steps == 2;
    runEffect(ctx, next, cur, p);
    cur = next;
    l += steps;
  }
  // The consumer upsamples with a cubic B-spline (variance 1/3 texel^2).
  if (lx > 0) {
    var_x -= (1.0f / 3.0f) / (cur.sx * cur.sx);
  }
  if (ly > 0) {
    var_y -= (1.0f / 3.0f) / (cur.sy * cur.sy);
  }

  const float gx = std::sqrt(std::max(var_x, 0.0f)) * cur.sx;
  const float gy = std::sqrt(std::max(var_y, 0.0f)) * cur.sy;

  // A blur without a pyramid stays in the format of what it blurs when that is 8 bits: its
  // two passes are the size of the picture, and half float would double what they read and
  // write. The half float of the pyramid is there because a level that is enlarged 16 or 32
  // times shows every step of 8 bits as a band; nothing is enlarged here. The first pass
  // rounds to 8 bits, but the second averages those roundings away again, and dithers what
  // it writes, so that a smooth picture stays smooth.
  struct FormatScope {
    FxContext& ctx;
    PixelFormat saved;
    ~FormatScope() { ctx.format = saved; }
  } format_scope {ctx, ctx.format};
  if (levels == 0) {
    const PixelFormat in_format = in.texture->getDesc().pixel_format;
    if (in_format == PixelFormat::R8G8B8A8Unorm || in_format == PixelFormat::B8G8R8A8Unorm) {
      ctx.format = in_format;
    }
  }
  const bool blur_y = gy > 0.05f;
  // After the first pass the image no longer has a meaningful "edge" for clamp/mirror/repeat:
  // those modes keep the content rect, decal grows it.
  if (gx > 0.05f) {
    FxImage next = blurPass(ctx, cur, gx, true, tile, !blur_y);
    if (!next) return {};
    cur = std::move(next);
  }
  if (blur_y) {
    FxImage next = blurPass(ctx, cur, gy, false, tile, true);
    if (!next) return {};
    cur = std::move(next);
  }
  if (tile == TileMode::Decal) {
    // The downsampled pyramid only grows by box radii; make sure the advertised content covers
    // the full Gaussian support.
    cur.content = cur.content.join(in.content.outset(std::ceil(3 * sigma_x), std::ceil(3 * sigma_y))).intersect(ctx.limit);
  } else {
    // Blurring an image extended by clamp / mirror / repeat gives an image extended the same way;
    // without this the (fractional) edge of a low-resolution level would fade to transparent.
    cur.edge = tile;
  }
  return cur;
}

auto morphImage(FxContext& ctx, const FxImage& in, float rx, float ry, bool dilate) -> FxImage {
  FxImage cur = in;
  for (int axis = 0; axis < 2; axis++) {
    const float r = axis == 0 ? rx * cur.sx : ry * cur.sy;
    const int radius = r >= 0.5f ? static_cast<int>(std::min(std::round(r), 64.0f)) : 0; // (0 for NaN)
    if (radius <= 0) continue;
    FRect content = cur.content;
    if (dilate) {
      const float grow = static_cast<float>(radius) / (axis == 0 ? cur.sx : cur.sy);
      content = axis == 0 ? content.outset(grow, 0) : content.outset(0, grow);
    }
    FxImage next = makeTarget(ctx, content, cur.sx, cur.sy);
    if (!next) return {};
    fx::MorphUBO ubo;
    ubo.u_rect = contentUvRect(cur);
    ubo.u_step = {axis == 0 ? 1.0f / cur.texW() : 0.0f, axis == 1 ? 1.0f / cur.texH() : 0.0f,
                  static_cast<float>(radius), dilate ? 1.0f : 0.0f};
    ColorAttachmentDesc color = blendModeToColorDesc(BlendMode::Src, next.texture->getDesc().pixel_format);
    runQuad(ctx, next, cur, ctx.context->getProgramFxMorph(), color, LoadOp::Clear, true,
            [&](RenderPassEncoder* pass, TransientBuffer& ub) {
              pass->bindUniform(fx::Fragment_UBO, ub.emplaceUniform(ubo));
              pass->bindTexture(fx::s_src0, cur.texture);
              pass->bindSampler(fx::s_src0, ctx.context->getSampler(FilterMode::Nearest));
            });
    cur = next;
  }
  return cur;
}

auto colorFilterImage(FxContext& ctx, const FxImage& in, const ColorFilter& cf) -> FxImage {
  const ColorFilterPrivate& p = *cf.getPrivate();
  if (p.stages.empty()) return in;
  const bool unbounded = cf.affectsTransparentBlack();
  FxImage cur = in;
  for (size_t first = 0; first < p.stages.size(); first += CF_MAX_STAGES) {
    ColorFilterPrivate chunk;
    chunk.stages.assign(p.stages.begin() + static_cast<ptrdiff_t>(first),
                        p.stages.begin() + static_cast<ptrdiff_t>(std::min(first + CF_MAX_STAGES, p.stages.size())));
    ColorFilterGpu gpu;
    chunk.toGpu(gpu);
    FxImage next = makeTarget(ctx, unbounded ? ctx.limit : cur.content);
    if (!next) return {};
    EffectParams params;
    params.color_filter = &gpu;
    runEffect(ctx, next, cur, params);
    cur = next;
  }
  return cur;
}

/// One pass of a runtime filter's shader into `target`, over `area` (device): the region's
/// parallelogram when it has one.
void runtimePass(FxContext& ctx, const FxImage& target, const FRect& area, LoadOp load, const RuntimeFilter& rf,
                 const FxImage* inputs, size_t count) {
  const FilterProgramPrivate& prog = *rf.program->getPrivate();
  const TargetMap map(*target.texture, ctx.flip_offscreen);
  const auto texels = [&](const FRect& r) {
    return std::array<float, 4> {(r.l - target.ox) * target.sx, (r.t - target.oy) * target.sy, (r.r - target.ox) * target.sx,
                                 (r.b - target.oy) * target.sy};
  };
  const auto [x0, y0, x1, y1] = texels(area.intersect(target.content));
  const Scissor sc = map.scissor(x0, y0, x1, y1);
  if (sc.width == 0 || sc.height == 0) return;

  RenderPassDesc rp;
  rp.color_attachment.texture = target.texture;
  rp.color_attachment.load_op = load;
  rp.color_attachment.clear_color = Color {0, 0, 0, 0};
  if (load == LoadOp::Clear) {
    const auto [cx0, cy0, cx1, cy1] = texels(target.content);
    rp.render_area = map.clearArea(cx0, cy0, cx1, cy1);
  } else {
    rp.render_area = sc;
  }
  RenderPassEncoder* pass = ctx.cmd->beginRenderPass(rp);
  if (!pass) return;
  pass->setPipeline(ctx.context->getPipelineCache().getPipeline(RenderPipelineDesc {
      .program = prog.program,
      .color_desc = blendModeToColorDesc(BlendMode::Src, target.texture->getDesc().pixel_format),
      .primitive_mode = PrimitiveMode::Triangle,
  }));
  pass->setViewport(map.viewport());
  pass->setScissor(sc);

  fx::RuntimeVertexUBO vubo;
  vubo.u_clip = map.rtMatrix(target.ox, target.oy);
  if (rf.region) {
    const std::array<Point, 4> c = regionCorners(*rf.region, ctx.ctm);
    vubo.u_axes = {c[1].x - c[0].x, c[1].y - c[0].y, c[2].x - c[0].x, c[2].y - c[0].y};
    vubo.u_origin = {c[0].x, c[0].y, 0.0f, 0.0f};
  } else {
    vubo.u_axes = {area.width(), 0.0f, 0.0f, area.height()};
    vubo.u_origin = {area.l, area.t, 0.0f, 0.0f};
  }

  fx::RuntimeUBO head {};
  Matrix2D inv = ctx.ctm;
  if (!inv.invert()) inv = Matrix2D();
  head.u_localFromDevice0 = {inv.a, inv.c, inv.tx, 0.0f};
  head.u_localFromDevice1 = {inv.b, inv.d, inv.ty, 0.0f};
  const Point ax = ctx.ctm.mapVector({1.0f, 0.0f});
  const Point ay = ctx.ctm.mapVector({0.0f, 1.0f});
  head.u_filterInfo = {std::hypot(ax.x, ax.y), std::hypot(ay.x, ay.y), ctx.linear ? 1.0f : 0.0f, static_cast<float>(count)};
  for (size_t i = 0; i < count; i++) {
    const FxImage& in = inputs[i];
    if (!in) continue;
    const float tw = in.texW(), th = in.texH();
    head.u_inputUv[i] = {in.sx / tw, in.sy / th, -in.ox * in.sx / tw, -in.oy * in.sy / th};
    head.u_inputRect[i] = contentUvRect(in);
    head.u_inputTexel[i] = {1.0f / tw, 1.0f / th, in.edge == TileMode::Decal ? 0.0f : 1.0f, 1.0f};
  }
  // Data images in place of inputs: read by texel, so only their size is told.
  std::array<Arc<Texture>, fx::RUNTIME_INPUTS> data {};
  for (size_t i = 1; i < static_cast<size_t>(fx::RUNTIME_INPUTS) && i < rf.textures.size(); i++) {
    if (!rf.textures[i]) continue;
    data[i] = rf.textures[i]->getPrivate()->prepare(ctx.context, rf.textures[i]);
    if (!data[i]) continue;
    const auto& size = data[i]->getDesc().size;
    head.u_inputUv[i] = {0.0f, 0.0f, 0.0f, 0.0f};
    head.u_inputRect[i] = {0.0f, 0.0f, 1.0f, 1.0f};
    head.u_inputTexel[i] = {1.0f / static_cast<float>(size.width), 1.0f / static_cast<float>(size.height), 1.0f, 1.0f};
  }
  std::vector<uint8_t> ubo(sizeof(head) + prog.uniform_size, 0);
  std::memcpy(ubo.data(), &head, sizeof(head));
  std::copy(rf.uniforms.begin(), rf.uniforms.end(), ubo.begin() + sizeof(head));

  auto& ub = ctx.context->getTransientUniformBuffer();
  pass->setVertexBuffer(ctx.context->getPositiveQuadVertex());
  pass->setIndexBuffer(ctx.context->getPositiveQuadIndex());
  pass->setIndexType(IndexType::UInt16);
  pass->setElementCount(6);
  pass->setInstanceCount(1);
  pass->bindUniform(fx::Vertex_UBO, ub.emplaceUniform(vubo));
  pass->bindUniform(fx::Fragment_UBO, ub.emplace(ByteView(ubo.data(), ubo.size()), alignof(fx::RuntimeUBO)));
  const Arc<Sampler> sampler = linearSampler(ctx);
  for (size_t i = 0; i < static_cast<size_t>(fx::RUNTIME_INPUTS); i++) {
    if (!(prog.input_mask & (1u << i))) continue;
    const auto binding = static_cast<uint8_t>(fx::s_input0 + i);
    const bool given = i < count && inputs[i];
    pass->bindTexture(binding, data[i] ? data[i] : given ? inputs[i].texture : ctx.context->getDummyTexture());
    pass->bindSampler(binding, data[i] ? ctx.context->getSampler(FilterMode::Nearest) : sampler);
  }
  pass->draw();
  ctx.cmd->endRenderPass(pass);
}

auto runtimeImage(FxContext& ctx, const RuntimeFilter& rf, const FxImage* inputs, size_t count) -> FxImage {
  const FxImage& first = inputs[0];
  if (!rf.program || !rf.program->getPrivate()->program) return first;
  FRect given;
  for (size_t i = 0; i < count; i++) {
    if (inputs[i]) given = given.join(inputs[i].content);
  }
  const FRect draw = runtimeReach(rf, ctx.ctm, given, ctx.limit);
  const bool keep = rf.region && rf.outside == RuntimeFilter::Outside::Input && first;
  if (draw.empty()) return keep ? first : FxImage {};
  FxImage out = makeTarget(ctx, keep ? first.content.join(draw) : draw);
  if (!out) return {};
  LoadOp load = LoadOp::Clear;
  if (keep) {
    runEffect(ctx, out, first, EffectParams {});
    load = LoadOp::Load;
  }
  runtimePass(ctx, out, draw, load, rf, inputs, count);
  return out;
}

} // namespace

void prepareFilterImages(ContextPrivate* context, const ImageFilter* filter) {
  if (!filter || !context) return;
  const ImageFilterPrivate& f = *filter->getPrivate();
  for (const Arc<Image>& image : f.runtime.textures) {
    if (image) image->getPrivate()->prepare(context, image);
  }
  for (const Arc<ImageFilter>& input : f.inputs) prepareFilterImages(context, input.get());
}

auto evaluateFilter(FxContext& ctx, const ImageFilter* filter, const FxImage& src) -> FxImage {
  if (!filter) return src;
  if (!src.texture) return {};
  const ImageFilterPrivate& f = *filter->getPrivate();
  auto in = [&](size_t i) { return evaluateFilter(ctx, f.input(i), src); };

  switch (f.kind) {
    case ImageFilterKind::Blur: {
      const Point s = deviceSigma(ctx.ctm, f.sx, f.sy);
      return blurImage(ctx, in(0), s.x, s.y, f.tile);
    }
    case ImageFilterKind::DropShadow: {
      FxImage base = in(0);
      if (!base) return base;
      const Point s = deviceSigma(ctx.ctm, f.sx, f.sy);
      const Point d = ctx.ctm.mapVector({f.dx, f.dy});
      FxImage blurred = blurImage(ctx, base, s.x, s.y, TileMode::Decal);
      if (!blurred) return {};
      const FxImage shadow = blurred.shifted(d.x, d.y);
      FxImage out = makeTarget(ctx, f.shadow_only ? shadow.content : shadow.content.join(base.content));
      if (!out) return {};
      EffectParams p;
      p.tint = true;
      p.tint_premul = premulColor(f.color);
      if (!f.shadow_only) {
        p.src1 = &base;
        p.blend_mode = static_cast<int>(BlendMode::DstOver); // base over shadow
      }
      runEffect(ctx, out, shadow, p);
      return out;
    }
    case ImageFilterKind::ColorFilter: {
      FxImage base = in(0);
      if (!f.color_filter || !base.texture) return base;
      return colorFilterImage(ctx, base, *f.color_filter);
    }
    case ImageFilterKind::Offset: {
      FxImage base = in(0);
      const Point d = ctx.ctm.mapVector({f.dx, f.dy});
      return base.texture ? base.shifted(d.x, d.y) : base;
    }
    case ImageFilterKind::Morphology: {
      FxImage base = in(0);
      if (!base) return base;
      const Point r = deviceSigma(ctx.ctm, f.sx, f.sy);
      return morphImage(ctx, base, r.x, r.y, f.dilate);
    }
    case ImageFilterKind::Compose: {
      FxImage inner = evaluateFilter(ctx, f.input(1), src);
      if (!inner.texture) return inner;
      return evaluateFilter(ctx, f.input(0), inner);
    }
    case ImageFilterKind::Merge: {
      FxImage acc;
      for (size_t i = 0; i < f.inputs.size(); i++) {
        FxImage layer = in(i);
        if (!layer) continue;
        if (!acc) {
          acc = layer;
          continue;
        }
        FxImage out = makeTarget(ctx, acc.content.join(layer.content));
        if (!out) return acc;
        EffectParams p;
        p.src1 = &acc;
        p.blend_mode = static_cast<int>(BlendMode::SrcOver);
        runEffect(ctx, out, layer, p);
        acc = out;
      }
      return acc;
    }
    case ImageFilterKind::Blend: {
      FxImage bg = in(0);
      const FxImage fg = in(1);
      if (!fg) return bg;
      // A missing background is transparent: same pass with an empty src1.
      FxImage empty = fg;
      empty.content = {};
      const FxImage& dst = bg ? bg : empty;
      FxImage out = makeTarget(ctx, bg ? bg.content.join(fg.content) : fg.content);
      if (!out) return {};
      EffectParams p;
      p.src1 = &dst;
      p.blend_mode = static_cast<int>(f.mode);
      runEffect(ctx, out, fg, p);
      return out;
    }
    case ImageFilterKind::Runtime: {
      std::array<FxImage, fx::RUNTIME_INPUTS> inputs;
      const size_t count = std::min(f.inputs.size(), inputs.size());
      for (size_t i = 0; i < count; i++) inputs[i] = in(i);
      return runtimeImage(ctx, f.runtime, inputs.data(), count);
    }
  }
  return src;
}

} // namespace regfx::fx
