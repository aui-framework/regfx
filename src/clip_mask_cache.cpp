#include "trace.hpp"
#include "clip_mask_cache.hpp"
#include <algorithm>
#include <cmath>
#include "context_internal.hpp"
#include <vec.hpp>

namespace regfx {

static auto saturate(float v) -> float {
  return std::clamp(v, 0.0f, 1.0f);
}

/// EdgeCoverage of sdf_shape.hlsl: the exact share of a pixel inside a straight edge at
/// signed distance `d` (< 0 inside) that changes by `gx` over the pixel along x and `gy` along
/// y. Clip masks and the shapes they clip have to agree on it, or edges they share would not.
static auto edgeCoverage(float d, float gx, float gy) -> float {
  const float ax = std::abs(gx);
  const float ay = std::abs(gy);
  const float w = std::max(std::max(ax, ay), 1e-12f);
  const float h = std::max(std::min(ax, ay), w * 1e-3f);
  const float span = w + h;
  const float inv = 1.0f / (2.0f * w * h);
  const float t = std::clamp(0.5f * span - d, 0.0f, span);
  const float s = std::min(t, span - t);
  const float low = (s < h ? s * s : (2.0f * s - h) * h) * inv;
  return t < 0.5f * span ? low : 1.0f - low;
}

static auto selectRoundedBoxRadius(vec2 p, float rtl, float rtr, float rbl, float rbr) -> float {
  if (p.y <= 0.0f) {
    return (p.x <= 0.0f) ? rtl : rtr;
  } else {
    return (p.x <= 0.0f) ? rbl : rbr;
  }
}

static auto roundedBoxCoverageFromQ(vec2 q, float r, vec2 pixel_size) -> float {
  vec2 q_pos = {std::max(q.x, 0.0f), std::max(q.y, 0.0f)};
  float q_len = std::sqrt(q_pos.x * q_pos.x + q_pos.y * q_pos.y);
  float d = std::min(std::max(q.x, q.y), 0.0f) + q_len - r;

  vec2 n_flat = (q.x > q.y) ? vec2 {1.0f, 0.0f} : vec2 {0.0f, 1.0f};
  float inv_q_len = 1.0f / std::max(q_len, 1e-7f);
  vec2 n_corner = {q_pos.x * inv_q_len, q_pos.y * inv_q_len};

  float blend = saturate(q_len / std::max(pixel_size.x, pixel_size.y));
  vec2 n = {
      n_flat.x + (n_corner.x - n_flat.x) * blend,
      n_flat.y + (n_corner.y - n_flat.y) * blend,
  };
  float n_len = std::sqrt(n.x * n.x + n.y * n.y);
  if (n_len > 1e-7f) {
    n.x /= n_len;
    n.y /= n_len;
  }

  // Masks are made in their own texels, without rotation: a pixel step along x moves the
  // distance by n.x * pixel_size.x, along y by n.y * pixel_size.y.
  return edgeCoverage(d, n.x * pixel_size.x, n.y * pixel_size.y);
}

static auto roundedBoxCoverage(vec2 p, vec2 b, float rtl, float rtr, float rbl, float rbr, vec2 pixel_size) -> float {
  float r = selectRoundedBoxRadius(p, rtl, rtr, rbl, rbr);
  vec2 q = {std::abs(p.x) - b.x + r, std::abs(p.y) - b.y + r};
  return roundedBoxCoverageFromQ(q, r, pixel_size);
}

/// The texels of a fold mask: the coverage of a device pixel (`pixel_size`) centred on each
/// texel, `density` texels to a pixel, the box in the middle. Nearly all of them are wholly
/// inside or wholly outside, which a compare or two tells; the coverage is worked out only
/// along the edge. The same bytes as roundedBoxCoverage() of every texel.
static void fillFoldMask(uint8_t* pixels, int w, int h, int density, vec2 box_half, const Rounding& rounding, vec2 pixel_size) {
  const vec2 texel_size = {pixel_size.x / static_cast<float>(density), pixel_size.y / static_cast<float>(density)};
  // How far from the edge a pixel centre is when the edge no longer crosses the pixel (half
  // the span of edgeCoverage, at most half the diagonal), and a little more.
  const float reach = 0.505f * std::sqrt(pixel_size.x * pixel_size.x + pixel_size.y * pixel_size.y);
  for (int y = 0; y < h; ++y) {
    const float py = (static_cast<float>(y - h / 2) + 0.5f) * texel_size.y;
    uint8_t* row = pixels + static_cast<size_t>(y) * static_cast<size_t>(w);
    for (int x = 0; x < w; ++x) {
      const float px = (static_cast<float>(x - w / 2) + 0.5f) * texel_size.x;
      const float r = selectRoundedBoxRadius({px, py}, rounding.tl, rounding.tr, rounding.bl, rounding.br);
      const float qx = std::abs(px) - box_half.x + r, qy = std::abs(py) - box_half.y + r;
      if (qx <= 0.0f || qy <= 0.0f) {
        // Beside a straight edge: the distance is to the nearer of the two.
        const float d = std::max(qx, qy) - r;
        if (d <= -reach) {
          row[x] = 255;
          continue;
        }
        if (d >= reach) {
          row[x] = 0;
          continue;
        }
      } else {
        const float from_centre = qx * qx + qy * qy, in = r - reach, out = r + reach;
        if (in > 0.0f && from_centre <= in * in) {
          row[x] = 255;
          continue;
        }
        if (from_centre >= out * out) {
          row[x] = 0;
          continue;
        }
      }
      const float cov = roundedBoxCoverage({px, py}, box_half, rounding.tl, rounding.tr, rounding.bl, rounding.br, pixel_size);
      row[x] = static_cast<uint8_t>(cov * 255.0f + 0.5f);
    }
  }
}

auto ClipMaskCache::acquireTexture(ContextPrivate* context, int w, int h, bool render_target) -> Arc<Texture> {
  TexturePool::Request request;
  request.size = {static_cast<uint32_t>(w), static_cast<uint32_t>(h)};
  request.format = PixelFormat::R8Unorm;
  // Only GPU-rendered masks need an RTV; CPU-filled ones are uploaded whole, so their size
  // must match exactly (a bucketed texture would reject the upload).
  request.usage = RG_TEXTURE_USAGE_SHADER_READ | (render_target ? RG_TEXTURE_USAGE_RENDER_TARGET : 0u);
  request.exact = true;
  request.label = "ClipMaskTexture";
  return context->acquireRetainedTexture(request);
}

auto ClipMaskCache::getOrCreateCornerMask(ContextPrivate* context, float radius, float scale_x, float scale_y, uint64_t frame_index) -> Arc<Texture> {
  scale_x = std::max(scale_x, 1e-4f);
  scale_y = std::max(scale_y, 1e-4f);

  CacheKey key;
  key.type = CacheKey::Type::Corner;
  key.radius = radius;
  key.scale_x = scale_x;
  key.scale_y = scale_y;
  for (auto& entry : entries) {
    if (entry.key == key) {
      entry.last_used_frame = frame_index;
      return entry.texture;
    }
  }
  RG_TRACE_SCOPE("regfx::ClipMaskCache::createCornerMask");
  int w = static_cast<int>(std::ceil(radius * scale_x)) + 2;
  int h = static_cast<int>(std::ceil(radius * scale_y)) + 2;
  auto tex = acquireTexture(context, w, h, false);
  if (!tex) return nullptr;
  std::vector<uint8_t> pixels(w * h, 0);
  vec2 pixel_size = {1.0f / scale_x, 1.0f / scale_y};
  float cx = radius + pixel_size.x;
  float cy = radius + pixel_size.y;
  for (int y = 0; y < h; ++y) {
    float py = (static_cast<float>(y) + 0.5f) * pixel_size.y;
    uint8_t* row = &pixels[y * w];
    for (int x = 0; x < w; ++x) {
      float px = (static_cast<float>(x) + 0.5f) * pixel_size.x;
      vec2 q = {cx - px, cy - py};
      float cov = roundedBoxCoverageFromQ(q, radius, pixel_size);
      row[x] = static_cast<uint8_t>(cov * 255.0f);
    }
  }
  context->uploadTexture(tex.get(), ByteView(pixels.data(), pixels.size()));
  entries.push_back({key, tex, frame_index});
  return tex;
}

auto ClipMaskCache::getOrCreateFoldMask(ContextPrivate* context, const Rounding& rounding, float scale_x, float scale_y, uint64_t frame_index) -> const FoldMask* {
  const auto matches = [&](const FoldEntry& e) {
    return e.rounding.tl == rounding.tl && e.rounding.tr == rounding.tr &&
           e.rounding.bl == rounding.bl && e.rounding.br == rounding.br &&
           std::abs(e.scale_x - scale_x) < 0.001f && std::abs(e.scale_y - scale_y) < 0.001f;
  };
  if (last_fold < fold_entries.size() && matches(fold_entries[last_fold])) {
    fold_entries[last_fold].last_used_frame = frame_index;
    return &fold_entries[last_fold].mask;
  }
  for (size_t i = 0; i < fold_entries.size(); i++) {
    if (!matches(fold_entries[i])) continue;
    last_fold = i;
    fold_entries[i].last_used_frame = frame_index;
    return &fold_entries[i].mask;
  }

  RG_TRACE_SCOPE("regfx::ClipMaskCache::createFoldMask");
  const float radius = std::max(std::max(rounding.tl, rounding.tr), std::max(rounding.bl, rounding.br));
  if (!(radius >= 0.0f) || !(scale_x > 0.0f) || !(scale_y > 0.0f) ||
      radius * std::max(scale_x, scale_y) > MAX_FOLD_RADIUS) {
    return nullptr;
  }
  // Per axis and per side, in device pixels: the corner, one pixel that is inside whatever the
  // corner is (what the whole middle of the clip reads), and a border the coverage fades out in.
  constexpr int INNER = 1;
  constexpr int BORDER = 2;
  const int core_x = static_cast<int>(std::ceil(radius * scale_x - 1e-3f)) + INNER;
  const int core_y = static_cast<int>(std::ceil(radius * scale_y - 1e-3f)) + INNER;
  // A texel holds the coverage of a device pixel centred on it, and a pixel the clip puts off
  // the texel grid reads the coverage linearly in between, which is not linear where an edge
  // starts or stops crossing the pixel: a texel to a device pixel is off by up to a sixth of a
  // pixel's coverage along the corner. FOLD_DENSITY texels to a device pixel take that to a few
  // levels, as long as the texture stays within FOLD_MAX_TEXELS a side. An odd number: a clip on
  // whole pixels puts their centres on texels then (the fold leaves the corners of such a clip
  // half a pixel off the middle of the texture), where the coverage is the pixel's exactly --
  // between two texels it would be off by a little where an edge starts to cross the pixel.
  constexpr int FOLD_DENSITY = 7;
  constexpr int FOLD_MAX_TEXELS = 1024;
  const int span = 2 * (std::max(core_x, core_y) + BORDER);
  int density = std::clamp(FOLD_MAX_TEXELS / span, 1, FOLD_DENSITY);
  if (density % 2 == 0) --density;
  const int w = 2 * (core_x + BORDER) * density;
  const int h = 2 * (core_y + BORDER) * density;

  FoldEntry entry;
  entry.rounding = rounding;
  entry.scale_x = scale_x;
  entry.scale_y = scale_y;
  entry.last_used_frame = frame_index;
  entry.mask.box_half = {static_cast<float>(core_x) / scale_x, static_cast<float>(core_y) / scale_y};
  entry.mask.tex_half = {static_cast<float>(core_x + BORDER) / scale_x, static_cast<float>(core_y + BORDER) / scale_y};
  entry.mask.texture = acquireTexture(context, w, h, false);
  if (!entry.mask.texture) return nullptr;

  std::vector<uint8_t> pixels(static_cast<size_t>(w) * static_cast<size_t>(h));
  fillFoldMask(pixels.data(), w, h, density, entry.mask.box_half, rounding, {1.0f / scale_x, 1.0f / scale_y});
  context->uploadTexture(entry.mask.texture.get(), ByteView(pixels.data(), pixels.size()));

  last_fold = fold_entries.size();
  fold_entries.push_back(std::move(entry));
  return &fold_entries.back().mask;
}

auto ClipMaskCache::getOrCreateCustomMask(ContextPrivate* context, const CacheKey& key, uint64_t frame_index, bool& out_created) -> Arc<Texture> {
  out_created = false;
  for (auto& entry : entries) {
    if (entry.key == key) {
      entry.last_used_frame = frame_index;
      return entry.texture;
    }
  }
  RG_TRACE_SCOPE("regfx::ClipMaskCache::createCustomMask");
  out_created = true;
  // Large masks are rendered on the GPU by the canvas (see gpu_mask_renders), small ones here.
  const bool gpu_rendered = key.width * key.height > 65536;
  auto tex = acquireTexture(context, key.width, key.height, gpu_rendered);
  if (!tex) return nullptr;

  if (!gpu_rendered) {
    std::vector<uint8_t> pixels(key.width * key.height, 0);
    vec2 C = {(key.rect.min_x + key.rect.max_x) * 0.5f, (key.rect.min_y + key.rect.max_y) * 0.5f};
    vec2 b = {(key.rect.max_x - key.rect.min_x) * 0.5f, (key.rect.max_y - key.rect.min_y) * 0.5f};
    vec2 pixel_size = {key.w_local / static_cast<float>(key.width), key.h_local / static_cast<float>(key.height)};
    for (int y = 0; y < key.height; ++y) {
      float y_local = key.y_start_local + (static_cast<float>(y) + 0.5f) * (key.h_local / static_cast<float>(key.height));
      uint8_t* row = &pixels[y * key.width];
      for (int x = 0; x < key.width; ++x) {
        float x_local = key.x_start_local + (static_cast<float>(x) + 0.5f) * (key.w_local / static_cast<float>(key.width));
        Point p_local_mask = {x_local, y_local};
        vec2 p_rel = {p_local_mask.x - C.x, p_local_mask.y - C.y};
        float cov = roundedBoxCoverage(p_rel, b, key.rounding.tl, key.rounding.tr, key.rounding.bl, key.rounding.br, pixel_size);
        row[x] = static_cast<uint8_t>(cov * 255.0f);
      }
    }
    context->uploadTexture(tex.get(), ByteView(pixels.data(), pixels.size()));
  }

  entries.push_back({key, tex, frame_index});
  return tex;
}

void ClipMaskCache::purge() {
  std::vector<CacheEntry>().swap(entries);
  std::erase_if(fold_entries, [](const FoldEntry& e) { return e.mask.texture.use_count() == 1; });
  fold_entries.shrink_to_fit();
  last_fold = 0;
}

void ClipMaskCache::purgeUnused(ContextPrivate* context, uint64_t frame_index) {
  for (auto it = entries.begin(); it != entries.end();) {
    if (frame_index - it->last_used_frame >= 10) {
      context->releaseTexture(std::move(it->texture));
      it = entries.erase(it);
    } else {
      ++it;
    }
  }
  // Fold masks are a few hundred bytes each and shared by every clip of their rounding: they
  // stay much longer, and never go while a canvas still holds one.
  for (size_t i = 0; i < fold_entries.size();) {
    FoldEntry& e = fold_entries[i];
    if (frame_index - e.last_used_frame >= 600 && e.mask.texture.use_count() == 1) {
      context->releaseTexture(std::move(e.mask.texture));
      if (i + 1 != fold_entries.size()) {
        e = std::move(fold_entries.back());
      }
      fold_entries.pop_back();
    } else {
      ++i;
    }
  }
}

} // namespace regfx
