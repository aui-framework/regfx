#include "trace.hpp"
#include <regfx/ftmgr.hpp>
#include <regfx/text.hpp>

#include <ftmgr_internal.hpp>
#include <hb-ot.h>
#include <text/shaper.hpp>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <util.hpp>
#include <regfx/canvas.hpp>
#include <atlas.hpp>
#include <vector>
#include FT_MODULE_H
#include FT_GLYPH_H
#include FT_SIZES_H
#include FT_SYNTHESIS_H
#include FT_MULTIPLE_MASTERS_H
#include FT_OUTLINE_H
#include FT_SFNT_NAMES_H
#include FT_TRUETYPE_TABLES_H
#include FT_TRUETYPE_IDS_H

namespace regfx {

static constexpr float FONT_SIZE_PRECISION = 4.0f; // Snap by 0.25 (F28DOT4)
static constexpr uint8_t FONT_SUBPIXEL_STEPS = RG_FONT_SUBPIXEL_STEPS;

static constexpr float FD6_TO_FLOAT = 1.0f / 64.0f;
static constexpr float FD16_TO_FLOAT = 1.0f / 65536.0f;
static constexpr AxisTag OPSZ = CreateAxisTag("opsz");
static constexpr uint32_t NO_ATLAS_SLOT = static_cast<uint32_t>(-1); // Glyph::atlas_slot of a glyph without pixels

static auto QuadRound(float value) -> float {
  return std::round(value * FONT_SIZE_PRECISION) / FONT_SIZE_PRECISION;
}

static auto QuadRoundInt(float value) -> int32_t {
  return static_cast<int32_t>(std::round(value * FONT_SIZE_PRECISION));
}

/// What an atlas entry is added as: the sized font, the glyph and its subpixel variant.
/// Exact, no hashing (a font has no more than 2^24 glyphs).
static auto AtlasItemId(const FtFont& font, const GlyphKey& glyph_key) -> uint64_t {
  return (static_cast<uint64_t>(font.uid) << 32) | (static_cast<uint64_t>(glyph_key.glyph_id & 0xFFFFFFu) << 8) |
         glyph_key.subpixel;
}

static std::atomic<uint32_t> g_next_font_uid {1};

auto AsFtTypeface(const Typeface* typeface) -> FtTypeface* {
  // FtTypeface is the only Typeface implementation.
  return static_cast<FtTypeface*>(const_cast<Typeface*>(typeface));
}

// ---------------------------------------------------------------------------------------------
// FtTypeface
// ---------------------------------------------------------------------------------------------

FtTypeface::~FtTypeface() {
  fonts.clear(); // their FT_Sizes go before the face
  if (hb_face) {
    hb_face_destroy(hb_face);
  }
  if (ft_face) {
    FT_Done_Face(ft_face);
  }
  // `library` goes after this body: FreeType is still there for everything above.
}

auto FtTypeface::hbFace() const -> hb_face_t* {
  if (!hb_face && data) {
    // The blob shares ownership of the bytes: hb_fonts made from this face stay valid after the
    // typeface is destroyed (the shaping font cache never keeps typefaces alive).
    using Owner = std::shared_ptr<const void>;
    hb_blob_t* blob = hb_blob_create(reinterpret_cast<const char*>(data.bytes),
                                     static_cast<unsigned int>(data.size), HB_MEMORY_MODE_READONLY,
                                     new Owner(data.owner), [](void* user) { delete static_cast<Owner*>(user); });
    hb_face = hb_face_create(blob, face_index);
    hb_blob_destroy(blob);
  }
  return hb_face;
}

auto FtTypeface::getUnitsPerEm() const -> uint32_t {
  return ft_face ? ft_face->units_per_EM : 0;
}

auto FtTypeface::getGlyphIndex(char32_t codepoint) const -> uint32_t {
  return ft_face ? FT_Get_Char_Index(ft_face, codepoint) : 0;
}

auto FtTypeface::getGlyphCount() const -> uint32_t {
  return ft_face ? static_cast<uint32_t>(ft_face->num_glyphs) : 0;
}

auto FtTypeface::isFixedPitch() const -> bool {
  return ft_face && FT_IS_FIXED_WIDTH(ft_face);
}

auto FtTypeface::isScalable() const -> bool {
  return ft_face && FT_IS_SCALABLE(ft_face);
}

auto FtTypeface::getData() const -> std::span<const uint8_t> {
  return data.span();
}

static auto DecodeSfntName(const FT_SfntName& name) -> std::string {
  std::string out;
  const bool utf16 = name.platform_id == TT_PLATFORM_MICROSOFT ||
                     name.platform_id == TT_PLATFORM_APPLE_UNICODE;
  if (utf16) {
    for (FT_UInt i = 0; i + 1 < name.string_len; i += 2) {
      char32_t cp = (static_cast<char32_t>(name.string[i]) << 8) | name.string[i + 1];
      if (cp >= 0xD800 && cp <= 0xDBFF && i + 3 < name.string_len) {
        char32_t lo = (static_cast<char32_t>(name.string[i + 2]) << 8) | name.string[i + 3];
        if (lo >= 0xDC00 && lo <= 0xDFFF) {
          cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
          i += 2;
        }
      }
      AppendUtf8(out, cp);
    }
  } else if (name.platform_id == TT_PLATFORM_MACINTOSH && name.encoding_id == TT_MAC_ID_ROMAN) {
    for (FT_UInt i = 0; i < name.string_len; ++i) {
      AppendUtf8(out, static_cast<char32_t>(name.string[i])); // Latin-1 subset is close enough
    }
  }
  return out;
}

void FtTypeface::readInfo() {
  if (!ft_face) return;

  // ---- names ----
  struct Candidate {
    std::string value;
    int score = -1;
  };
  Candidate typo_family;
  Candidate legacy_family;
  Candidate typo_style;
  Candidate legacy_style;

  FT_UInt name_count = FT_Get_Sfnt_Name_Count(ft_face);
  for (FT_UInt i = 0; i < name_count; ++i) {
    FT_SfntName name;
    if (FT_Get_Sfnt_Name(ft_face, i, &name) != 0) continue;
    if (name.name_id != TT_NAME_ID_FONT_FAMILY && name.name_id != TT_NAME_ID_TYPOGRAPHIC_FAMILY &&
        name.name_id != TT_NAME_ID_FONT_SUBFAMILY && name.name_id != TT_NAME_ID_TYPOGRAPHIC_SUBFAMILY) {
      continue;
    }
    std::string value = DecodeSfntName(name);
    if (value.empty()) continue;

    int score = 0;
    if (name.platform_id == TT_PLATFORM_MICROSOFT) {
      score = name.language_id == TT_MS_LANGID_ENGLISH_UNITED_STATES ? 3 : 1;
    } else if (name.platform_id == TT_PLATFORM_MACINTOSH) {
      score = name.language_id == TT_MAC_LANGID_ENGLISH ? 2 : 0;
    } else {
      score = 2;
    }

    if (name.name_id == TT_NAME_ID_FONT_FAMILY || name.name_id == TT_NAME_ID_TYPOGRAPHIC_FAMILY) {
      if (std::ranges::find(family_aliases, value) == family_aliases.end()) {
        family_aliases.push_back(value);
      }
    }

    Candidate* target = nullptr;
    switch (name.name_id) {
      case TT_NAME_ID_TYPOGRAPHIC_FAMILY: target = &typo_family; break;
      case TT_NAME_ID_FONT_FAMILY: target = &legacy_family; break;
      case TT_NAME_ID_TYPOGRAPHIC_SUBFAMILY: target = &typo_style; break;
      default: target = &legacy_style; break;
    }
    if (score > target->score) {
      target->value = std::move(value);
      target->score = score;
    }
  }

  if (!typo_family.value.empty()) {
    family_name = typo_family.value;
  } else if (!legacy_family.value.empty()) {
    family_name = legacy_family.value;
  } else if (ft_face->family_name) {
    family_name = ft_face->family_name;
  }
  if (!typo_style.value.empty()) {
    style_name = typo_style.value;
  } else if (!legacy_style.value.empty()) {
    style_name = legacy_style.value;
  } else if (ft_face->style_name) {
    style_name = ft_face->style_name;
  }
  if (ft_face->family_name && std::ranges::find(family_aliases, ft_face->family_name) == family_aliases.end()) {
    family_aliases.emplace_back(ft_face->family_name);
  }
  if (const char* ps = FT_Get_Postscript_Name(ft_face)) {
    postscript_name = ps;
  }

  // ---- style ----
  style = {};
  if (auto* os2 = static_cast<TT_OS2*>(FT_Get_Sfnt_Table(ft_face, FT_SFNT_OS2)); os2 && os2->version != 0xFFFF) {
    if (os2->usWeightClass >= 1 && os2->usWeightClass <= 1000) {
      style.weight = os2->usWeightClass;
      // Some old fonts use 1..9 like usWidthClass.
      if (style.weight < 10) {
        style.weight = static_cast<uint16_t>(style.weight * 100);
      }
    }
    static constexpr float WIDTHS[] = {50.0f, 62.5f, 75.0f, 87.5f, 100.0f, 112.5f, 125.0f, 150.0f, 200.0f};
    if (os2->usWidthClass >= 1 && os2->usWidthClass <= 9) {
      style.width = WIDTHS[os2->usWidthClass - 1];
    }
    if (os2->fsSelection & (1u << 9)) {
      style.slant = FontSlant::Oblique;
    } else if (os2->fsSelection & 1u) {
      style.slant = FontSlant::Italic;
    }
  } else {
    if (ft_face->style_flags & FT_STYLE_FLAG_BOLD) {
      style.weight = FontWeight::Bold;
    }
    if (ft_face->style_flags & FT_STYLE_FLAG_ITALIC) {
      style.slant = FontSlant::Italic;
    }
  }

  // ---- color ----
  color = FT_HAS_COLOR(ft_face);
  if (hb_face_t* colr_face = hbFace()) {
    has_colr = hb_ot_color_has_layers(colr_face) || hb_ot_color_has_paint(colr_face);
  }
  if (!color) {
    hb_face_t* face = hbFace();
    color = face && (hb_ot_color_has_layers(face) || hb_ot_color_has_png(face) ||
                     hb_ot_color_has_svg(face) || hb_ot_color_has_paint(face));
  }

  // ---- variation axes ----
  variation_axes.clear();
  if (FT_HAS_MULTIPLE_MASTERS(ft_face)) {
    FT_MM_Var* mm_var = nullptr;
    if (FT_Get_MM_Var(ft_face, &mm_var) == 0 && mm_var) {
      for (FT_UInt i = 0; i < mm_var->num_axis; ++i) {
        const FT_Var_Axis& axis = mm_var->axis[i];
        VariationAxisInfo info;
        info.tag = static_cast<AxisTag>(axis.tag); // in character order, as AxisTag is
        info.min = static_cast<float>(axis.minimum) * FD16_TO_FLOAT;
        info.def = static_cast<float>(axis.def) * FD16_TO_FLOAT;
        info.max = static_cast<float>(axis.maximum) * FD16_TO_FLOAT;
        FT_UInt flags = 0;
        if (FT_Get_Var_Axis_Flags(mm_var, i, &flags) == 0) {
          info.hidden = (flags & FT_VAR_AXIS_FLAG_HIDDEN) != 0;
        }
        variation_axes.push_back(info);
      }
      FT_Done_MM_Var(ft_face->glyph->library, mm_var);
    }
  }
}

auto FtTypeface::autoOpticalSize(VariableAxes axes, float size) const -> float {
  if (size <= 0.0f) return 0.0f;
  const auto axis = std::ranges::find(variation_axes, OPSZ, &VariationAxisInfo::tag);
  if (axis == variation_axes.end()) return 0.0f;
  const auto sets_opsz = [](VariableAxes values) {
    return std::ranges::find(values, OPSZ, &VariableAxes::value_type::first) != values.end();
  };
  if (sets_opsz(base_axes) || sets_opsz(axes)) return 0.0f;
  return std::clamp(size, axis->min, axis->max);
}

void FtTypeface::applyVariations(VariableAxes axes, float opsz) {
  if (variation_axes.empty()) return;

  std::vector<FT_Fixed> coords(variation_axes.size());
  for (size_t i = 0; i < variation_axes.size(); ++i) {
    const VariationAxisInfo& info = variation_axes[i];
    float value = info.def;
    if (opsz > 0.0f && info.tag == OPSZ) {
      value = opsz;
    }
    for (const auto& [tag, v] : base_axes) {
      if (tag == info.tag) {
        value = v;
      }
    }
    for (const auto& [tag, v] : axes) {
      if (tag == info.tag) {
        value = v;
      }
    }
    value = std::clamp(value, info.min, info.max);
    coords[i] = static_cast<FT_Fixed>(std::lround(value * 65536.0f));
  }
  if (coords == applied_coords) return;
  FT_Set_Var_Design_Coordinates(ft_face, static_cast<FT_UInt>(coords.size()), coords.data());
  applied_coords = std::move(coords);
}

/// The strike of a face of bitmap strikes for glyphs of `size` pixels: the smallest that is at
/// least as large, else the largest. -1 if the face has none. `ppem` is its size.
static auto PickStrike(FT_Face face, float size, float& ppem) -> int {
  int best = -1;
  ppem = 0.0f;
  for (int i = 0; i < face->num_fixed_sizes; ++i) {
    float strike = static_cast<float>(face->available_sizes[i].y_ppem) * FD6_TO_FLOAT;
    if (strike <= 0.0f) {
      strike = static_cast<float>(face->available_sizes[i].height);
    }
    const bool better = best < 0 || (ppem < size ? strike > ppem : strike >= size && strike < ppem);
    if (better) {
      best = i;
      ppem = strike;
    }
  }
  return best;
}

/// A new FT_Size of the face for glyphs of `size` pixels, left as the active one. Bitmap
/// strikes (CBDT/sbix emoji) come in fixed sizes: `bitmap_scale` is what the bitmaps of the
/// one picked are drawn scaled by. Null if the face cannot be sized.
static auto NewRasterSize(FT_Face face, float size, float& bitmap_scale) -> FT_Size {
  FT_Size ft_size = nullptr;
  if (FT_New_Size(face, &ft_size) != 0) return nullptr;
  bool sized = FT_Activate_Size(ft_size) == 0;
  if (sized && FT_IS_SCALABLE(face)) {
    const auto size26_6 = static_cast<FT_F26Dot6>(std::round(size * 64.0f));
    sized = FT_Set_Char_Size(face, size26_6, size26_6, 72, 72) == 0;
  } else if (sized) {
    float ppem = 0.0f;
    const int strike = PickStrike(face, size, ppem);
    sized = strike >= 0 && FT_Select_Size(face, strike) == 0;
    if (sized && ppem > 0.0f) {
      bitmap_scale = size / ppem;
    }
  }
  if (!sized) {
    FT_Done_Size(ft_size);
    return nullptr;
  }
  return ft_size;
}

static auto LoadFlags(FT_Face face, FontMode mode, FontHinting hinting) -> FT_Int32 {
  if (mode == FontMode::Color) return FT_LOAD_COLOR | FT_LOAD_NO_HINTING | FT_LOAD_IGNORE_GLOBAL_ADVANCE_WIDTH;
  // Bitmap strikes are all a face without outlines has.
  if (!FT_IS_SCALABLE(face)) return FT_LOAD_COLOR;
  // Unhinted by default: shapes scale linearly and glyphs take subpixel positions on both
  // axes. FT_LOAD_TARGET_LIGHT fits the outline to the grid vertically only (and leaves
  // advances alone), so hinted glyphs keep horizontal subpixel positions and HarfBuzz's
  // unhinted advances stay right.
  const FT_Int32 hint_flags = hinting == FontHinting::Slight ? FT_LOAD_TARGET_LIGHT : FT_LOAD_NO_HINTING | FT_LOAD_NO_AUTOHINT;
  return hint_flags | FT_LOAD_NO_BITMAP | FT_LOAD_IGNORE_GLOBAL_ADVANCE_WIDTH;
}

auto FtTypeface::requireFont(const Font& font_opts, FontMode mode, float scale, hb_color_t foreground) -> FtFont& {
  RG_TRACE_SCOPE("regfx::FtTypeface::requireFont");
  const bool outlines = mode == FontMode::Path;
  const float size = outlines ? font_opts.size : font_opts.size * scale;
  const int32_t key_size = outlines ? std::bit_cast<int32_t>(size) : QuadRoundInt(size);
  // Outlines are never hinted, and neither are color glyphs.
  const FontHinting hinting = outlines || mode == FontMode::Color ? FontHinting::None : font_opts.hinting;
  // Follows the logical size, not the raster size: zooming must not change the design.
  const float opsz = autoOpticalSize(font_opts.axes, font_opts.size);
  // Only COLR glyphs depend on the text color.
  if (mode != FontMode::Color || !has_colr) foreground = COLR_DEFAULT_FOREGROUND;
  ++use_clock;
  // Compared field by field: a FontKey would copy the axes for every glyph of a run.
  if (last_font && last_key->size == key_size && last_key->mode == mode && last_key->hinting == hinting &&
      last_key->opsz == opsz && last_key->foreground == foreground && last_key->embolden == font_opts.embolden && last_key->skew_x == font_opts.skew_x &&
      last_key->axes == font_opts.axes) {
    last_font->last_use = use_clock;
    return *last_font;
  }
  FontKey font_key;
  font_key.size = key_size;
  font_key.mode = mode;
  font_key.hinting = hinting;
  font_key.embolden = font_opts.embolden;
  font_key.skew_x = font_opts.skew_x;
  font_key.opsz = opsz;
  font_key.foreground = foreground;
  font_key.axes = font_opts.axes;
  if (auto it = fonts.find(font_key); it != fonts.end()) {
    last_key = &it->first;
    last_font = &it->second;
    it->second.last_use = use_clock;
    return it->second;
  }
  if (fonts.size() >= MAX_FONTS) {
    fonts.erase(std::ranges::min_element(fonts, {}, [](const auto& entry) { return entry.second.last_use; }));
  }
  const auto emplaced = fonts.try_emplace(std::move(font_key)).first;
  last_key = &emplaced->first;
  last_font = &emplaced->second;
  FtFont& font = emplaced->second;
  font.uid = g_next_font_uid++;
  font.last_use = use_clock;
  font.mode = mode;
  font.hinting = hinting;
  font.size = size;
  font.embolden = font_opts.embolden;
  font.skew_x = font_opts.skew_x;
  font.opsz = opsz;
  font.foreground = foreground;
  font.axes = emplaced->first.axes;
  if (outlines) return font; // outlines are loaded unscaled: no FT_Size

  font.size = std::max(QuadRound(size), 0.25f);
  font.ft_size = NewRasterSize(ft_face, font.size, font.bitmap_scale);
  font.load_flags = LoadFlags(ft_face, mode, hinting);
  return font;
}

auto FtTypeface::paintFont(const FtFont& font) -> hb_font_t* {
  if (font.paint_font) return font.paint_font;
  hb_face_t* face = hbFace();
  if (!face) return nullptr;
  hb_font_t* paint_font = hb_font_create(face);
  const int scale = static_cast<int>(std::lround(font.size * COLR_UNITS_PER_PIXEL));
  hb_font_set_scale(paint_font, scale, scale);
  if (!variation_axes.empty()) {
    // The same coordinates applyVariations gives FreeType: base axes, then the font's own, then
    // the automatic optical size.
    std::vector<hb_variation_t> variations;
    variations.reserve(base_axes.size() + font.axes.size() + 1);
    if (font.opsz > 0.0f) {
      variations.push_back({OPSZ, font.opsz});
    }
    for (const auto& [tag, value] : base_axes) {
      variations.push_back({tag, value});
    }
    for (const auto& [tag, value] : font.axes) {
      variations.push_back({tag, value});
    }
    if (!variations.empty()) {
      hb_font_set_variations(paint_font, variations.data(), static_cast<unsigned int>(variations.size()));
    }
  }
  if (font.embolden) {
    // As the text layout (ShapingFont) and FT_GlyphSlot_Embolden: 1/24 em.
    hb_font_set_synthetic_bold(paint_font, 1.0f / 24.0f, 1.0f / 24.0f, false);
  }
  if (font.skew_x != 0.0f) {
    hb_font_set_synthetic_slant(paint_font, font.skew_x);
  }
  hb_font_make_immutable(paint_font);
  font.paint_font = paint_font;
  return paint_font;
}

auto FtTypeface::colrGlyph(const FtFont& font, uint32_t glyph_id) -> uint8_t {
  if (!has_colr) return 0;
  if (auto it = colr_glyphs.find(glyph_id); it != colr_glyphs.end()) return it->second;
  uint8_t flags = 0;
  if (HasColrGlyph(hbFace(), glyph_id)) {
    flags = COLR_GLYPH;
    // Which palette entries are used does not change with the variations: any instance tells.
    if (hb_font_t* paint_font = paintFont(font); paint_font && ColrUsesForeground(paint_font, glyph_id)) {
      flags |= COLR_FOREGROUND;
    }
  }
  colr_glyphs.emplace(glyph_id, flags);
  return flags;
}

auto ColrForeground(const Color& color) -> hb_color_t {
  const auto channel = [](float v) {
    return static_cast<uint8_t>(std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f));
  };
  return HB_COLOR(channel(color.b), channel(color.g), channel(color.r), 255);
}

namespace {

struct OutlineSink {
  Path* path;
  float scale;
  float skew;
  bool open = false;

  auto map(const FT_Vector* v) const -> Point {
    // Font units, y up -> pixels, y down. The slant shears along the baseline like the
    // FT_Set_Transform matrix of the rasterized glyphs does.
    const auto x = static_cast<float>(v->x);
    const auto y = static_cast<float>(v->y);
    return {(x + skew * y) * scale, -y * scale};
  }
};

} // namespace

auto FtTypeface::glyphPath(FtFont& font, uint32_t glyph_id) -> const Path* {
  RG_TRACE_SCOPE("regfx::FtTypeface::glyphPath");
  if (!ft_face || !FT_IS_SCALABLE(ft_face) || ft_face->units_per_EM == 0) return nullptr;
  if (auto it = font.paths.find(glyph_id); it != font.paths.end()) return &it->second;
  Path& path = font.paths[glyph_id];

  applyVariations(font.axes, font.opsz);
  if (FT_Load_Glyph(ft_face, glyph_id, FT_LOAD_NO_SCALE | FT_LOAD_NO_HINTING | FT_LOAD_NO_BITMAP | FT_LOAD_IGNORE_TRANSFORM) != 0) {
    return &path;
  }
  FT_GlyphSlot slot = ft_face->glyph;
  if (slot->format != FT_GLYPH_FORMAT_OUTLINE) return &path;
  if (font.embolden) {
    // FT_GlyphSlot_Embolden's strength (1/24 em), in font units.
    const FT_Pos strength = ft_face->units_per_EM / 24;
    FT_Outline_EmboldenXY(&slot->outline, strength, strength);
  }

  OutlineSink sink {&path, font.size / static_cast<float>(ft_face->units_per_EM), font.skew_x};
  FT_Outline_Funcs funcs = {};
  funcs.move_to = [](const FT_Vector* to, void* user) -> int {
    auto* s = static_cast<OutlineSink*>(user);
    if (s->open) {
      s->path->close();
    }
    s->path->moveTo(s->map(to));
    s->open = true;
    return 0;
  };
  funcs.line_to = [](const FT_Vector* to, void* user) -> int {
    auto* s = static_cast<OutlineSink*>(user);
    s->path->lineTo(s->map(to));
    return 0;
  };
  funcs.conic_to = [](const FT_Vector* control, const FT_Vector* to, void* user) -> int {
    auto* s = static_cast<OutlineSink*>(user);
    s->path->quadTo(s->map(control), s->map(to));
    return 0;
  };
  funcs.cubic_to = [](const FT_Vector* c1, const FT_Vector* c2, const FT_Vector* to, void* user) -> int {
    auto* s = static_cast<OutlineSink*>(user);
    s->path->cubicTo(s->map(c1), s->map(c2), s->map(to));
    return 0;
  };
  if (FT_Outline_Decompose(&slot->outline, &funcs, &sink) != 0) {
    path.reset();
    return &path;
  }
  if (sink.open) {
    path.close();
  }
  if (slot->outline.flags & FT_OUTLINE_EVEN_ODD_FILL) {
    path.setFillRule(FillRule::EvenOdd);
  }
  return &path;
}

auto GetGlyphOutline(const Font& font, uint32_t glyph_id) -> const Path* {
  auto* typeface = AsFtTypeface(font.face.get());
  if (!typeface || !typeface->ft_face || font.size <= 0.0f) return nullptr;
  return typeface->glyphPath(typeface->requireFont(font, FontMode::Path), glyph_id);
}

// ---------------------------------------------------------------------------------------------
// FtLibrary
// ---------------------------------------------------------------------------------------------

class FtLibraryPrivate {
public:
  FT_MemoryRec_ ft_memory = {};
  FT_Library ft_library = nullptr;

  static auto ftAlloc(FT_Memory memory, long size) -> void* {
    return static_cast<Allocator*>(memory->user)->allocate(size);
  }

  static auto ftRealloc(FT_Memory memory, long /*cur_size*/, long new_size, void* block) -> void* {
    return static_cast<Allocator*>(memory->user)->reallocate(block, new_size);
  }

  static void ftFree(FT_Memory memory, void* block) {
    static_cast<Allocator*>(memory->user)->free(block);
  }

  FtLibraryPrivate() {
    ft_memory.user = &heapAlloc();
    ft_memory.alloc = ftAlloc;
    ft_memory.realloc = ftRealloc;
    ft_memory.free = ftFree;

    if (FT_New_Library(&ft_memory, &ft_library) != 0) {
      ft_library = nullptr;
      return;
    }
    FT_Add_Default_Modules(ft_library);
    FT_Set_Default_Properties(ft_library);

    // https://freetype.org/freetype2/docs/reference/ft2-properties.html#no-stem-darkening
    FT_Bool no_stem_darkening = 0;
    FT_Property_Set(ft_library, "autofitter", "no-stem-darkening", &no_stem_darkening);
  }

  ~FtLibraryPrivate() {
    if (ft_library) {
      FT_Done_Library(ft_library);
    }
  }

  FtLibraryPrivate(const FtLibraryPrivate&) = delete;
  auto operator=(const FtLibraryPrivate&) -> FtLibraryPrivate& = delete;
};

FtLibrary::FtLibrary()
    : pimpl(std::make_shared<FtLibraryPrivate>()) {}
FtLibrary::~FtLibrary() = default;

// ---------------------------------------------------------------------------------------------
// FontManager
// ---------------------------------------------------------------------------------------------

class FontManagerPrivate {
public:
  Device* device;
  /// Shared: the manager works after the FtLibrary it was given is gone.
  std::shared_ptr<FtLibraryPrivate> library;
  Atlas grayscale_atlas;
  Atlas color_atlas;
  uint32_t next_font_face_id = 1;
  uint64_t current_frame = 1;
  /// Changes whenever an atlas entry touched before may have lost its room: every frame and
  /// every purge. A glyph checked at the current stamp is still where it was.
  uint64_t glyph_stamp = 1;
  /// What renderGlyph returns for a glyph that found no room in the atlas.
  Glyph unplaced_glyph;
  /// Pixels of a glyph converted to the format of its atlas, until they are added to it.
  std::vector<uint8_t> scratch;
  /// Upload buffers of FontManager::uploadDirty when no context stages for it, with the
  /// frame each was filled in: they are let go a few uploads later.
  std::vector<std::pair<uint64_t, Arc<Buffer>>> own_staging;
  /// Atlas pages that were let go, kept as long (see Atlas::takeRetired).
  std::vector<std::pair<uint64_t, Arc<Texture>>> own_retired;

  FontManagerPrivate(std::shared_ptr<FtLibraryPrivate> library, Device* device)
      : device(device)
      , library(std::move(library))
      , grayscale_atlas(device, PixelFormat::R8Unorm, "GlyphAtlas")
      , color_atlas(device, PixelFormat::R8G8B8A8Unorm, "GlyphAtlas") {}

  auto atlasOf(AtlasMode mode) -> Atlas& { return mode == AtlasMode::ColorBitmap ? color_atlas : grayscale_atlas; }

  /// The glyph in its atlas, rasterized if it is not there (any more).
  /// `subpixel`: GlyphKey::subpixel, already zeroed where the font has no variants.
  /// The reference stays valid until the next call for the same font.
  auto renderGlyph(FtTypeface* typeface, FtFont& font, uint32_t glyph_id, uint8_t subpixel) -> const Glyph&;

private:
  /// Fills `glyph`. False when its pixels found no room in the atlas: it is not to be
  /// remembered, so that the next frame tries again.
  auto rasterize(FtTypeface* typeface, const FtFont& font, GlyphKey key, uint64_t item_id, Glyph& glyph) -> bool;
  /// 1 bit per pixel as R8, in `scratch`.
  auto expandMono(const FT_Bitmap& bitmap) -> AtlasBitmap;
  /// FreeType's premultiplied BGRA as the straight RGBA the image pipeline expects, in `scratch`.
  auto straightRgba(const FT_Bitmap& bitmap) -> AtlasBitmap;
};

namespace {

/// Which axes of a sized instance have subpixel variants. Hinted outlines are fitted to whole
/// pixel rows: they only move along the baseline.
struct SubpixelAxes {
  bool x = false;
  bool y = false;

  SubpixelAxes(const FtTypeface& typeface, const FtFont& font)
      : x(font.mode != FontMode::Color && FT_IS_SCALABLE(typeface.ft_face))
      , y(x && font.hinting == FontHinting::None) {}

  /// GlyphKey::subpixel for a pen at the given steps of a pixel (0..FONT_SUBPIXEL_STEPS-1).
  auto pack(uint8_t step_x, uint8_t step_y) const -> uint8_t {
    return static_cast<uint8_t>((x ? step_x : 0) | ((y ? step_y : 0) << 2));
  }
};

/// The fraction of a pen coordinate as the nearest of FONT_SUBPIXEL_STEPS steps of a pixel.
auto SubpixelStep(float offset) -> uint8_t {
  const float fraction = offset - std::floor(offset);
  const auto step = static_cast<int32_t>(std::round(fraction * static_cast<float>(FONT_SUBPIXEL_STEPS)));
  return static_cast<uint8_t>(step % FONT_SUBPIXEL_STEPS); // the last one is the next pixel's first
}

/// Asked for a bitmap of a path font: the default rasterization.
auto RasterMode(FontMode mode) -> FontMode {
  return mode == FontMode::Path ? FontMode::Grayscale : mode;
}

auto OwnedFontData(std::shared_ptr<const std::vector<uint8_t>> bytes) -> FontData {
  FontData data;
  data.bytes = bytes->data();
  data.size = bytes->size();
  data.owner = std::move(bytes);
  return data;
}

} // namespace

GlyphRunSource::GlyphRunSource(FontManager& manager, const Font& font_opts, float scale, hb_color_t foreground)
    : font_opts(&font_opts), scale(scale), foreground(foreground) {
  auto* face = AsFtTypeface(font_opts.face.get());
  if (!face || !face->ft_face) return;
  mgr = manager.pimpl;
  typeface = face;
  font = &face->requireFont(font_opts, RasterMode(font_opts.mode), scale);
  const SubpixelAxes axes(*typeface, *font);
  subpixel_x = axes.x;
  subpixel_y = axes.y;
}

GlyphRunSource::GlyphRunSource(const Font& font_opts) {
  auto* face = AsFtTypeface(font_opts.face.get());
  if (!face || !face->ft_face || font_opts.size <= 0.0f) return;
  if (!FT_IS_SCALABLE(face->ft_face) || face->ft_face->units_per_EM == 0) return;
  typeface = face;
  font = &face->requireFont(font_opts, FontMode::Path);
}

auto GlyphRunSource::glyph(uint32_t glyph_id, uint8_t step_x, uint8_t step_y) const -> const Glyph& {
  const auto subpixel = static_cast<uint8_t>((subpixel_x ? step_x : 0) | ((subpixel_y ? step_y : 0) << 2));
  if (foreground != COLR_DEFAULT_FOREGROUND && font->mode == FontMode::Color && typeface->has_colr &&
      (typeface->colrGlyph(*font, glyph_id) & FtTypeface::COLR_FOREGROUND)) {
    if (!foreground_font) {
      // `font` stays: it was the last one used, so this requireFont cannot evict it.
      foreground_font = &typeface->requireFont(*font_opts, font->mode, scale, foreground);
    }
    return mgr->renderGlyph(typeface, *foreground_font, glyph_id, subpixel);
  }
  return mgr->renderGlyph(typeface, *font, glyph_id, subpixel);
}

FontManager::FontManager(FtLibrary* library, Device* device)
    : pimpl(New<FontManagerPrivate>(heapAlloc(), library->pimpl, device)) {}
FontManager::~FontManager() {
  Delete(heapAlloc(), pimpl);
}

auto FontManager::getFaceCount(std::span<const uint8_t> data) const -> uint32_t {
  if (data.empty()) return 0;
  // Face index -1 only reads how many faces there are.
  FT_Face face = nullptr;
  if (FT_New_Memory_Face(pimpl->library->ft_library, data.data(), static_cast<FT_Long>(data.size()), -1, &face) != 0) {
    return 0;
  }
  // The header of a collection is trusted for the count, and a few kilobytes can name the same
  // face thousands of times: no real collection comes near this many.
  constexpr FT_Long MOST_FACES = 256;
  const auto count = static_cast<uint32_t>(std::clamp<FT_Long>(face->num_faces, 0, MOST_FACES));
  FT_Done_Face(face);
  return count;
}

auto FontManager::loadTypeface(std::span<const uint8_t> data, VariableAxes axes, uint32_t face_index) -> Arc<Typeface> {
  if (data.empty()) return nullptr;
  return loadTypeface(std::make_shared<const std::vector<uint8_t>>(data.begin(), data.end()), axes, face_index);
}

auto FontManager::loadTypeface(std::shared_ptr<const std::vector<uint8_t>> data, VariableAxes axes,
                               uint32_t face_index) -> Arc<Typeface> {
  if (!data || data->empty()) return nullptr;
  return FontManagerInternal::loadTypeface(*this, OwnedFontData(std::move(data)), face_index, axes);
}

auto FontManager::loadTypeface(std::span<const uint8_t> data, std::shared_ptr<const void> owner, VariableAxes axes,
                               uint32_t face_index) -> Arc<Typeface> {
  if (data.empty()) return nullptr;
  FontData font;
  font.bytes = data.data();
  font.size = data.size();
  font.owner = std::move(owner);
  return FontManagerInternal::loadTypeface(*this, std::move(font), face_index, axes);
}

auto FontManagerInternal::loadTypeface(FontManager& manager, FontData data, uint32_t face_index, VariableAxes axes) -> Arc<Typeface> {
  if (!data) return nullptr;
  FontManagerPrivate* pimpl = manager.pimpl;
  auto typeface = NewResource<FtTypeface>();
  if (!typeface) return nullptr;
  typeface->face_index = face_index;
  typeface->data = std::move(data);
  typeface->library = pimpl->library;
  if (FT_New_Memory_Face(pimpl->library->ft_library, typeface->data.bytes, static_cast<FT_Long>(typeface->data.size),
                         static_cast<FT_Long>(face_index), &typeface->ft_face) != 0) {
    return nullptr;
  }
  // Symbol fonts only have an MS Symbol cmap.
  if (FT_Select_Charmap(typeface->ft_face, FT_ENCODING_UNICODE) != 0 &&
      FT_Select_Charmap(typeface->ft_face, FT_ENCODING_MS_SYMBOL) != 0) {
    return nullptr;
  }
  typeface->id = pimpl->next_font_face_id++;
  if (pimpl->next_font_face_id == 0) {
    pimpl->next_font_face_id = 1; // 0 is no typeface
  }
  typeface->readInfo();
  typeface->base_axes.assign(axes.begin(), axes.end());
  typeface->applyVariations({});
  return typeface;
}

auto FontManager::loadTypefaces(std::span<const uint8_t> data) -> std::vector<Arc<Typeface>> {
  std::vector<Arc<Typeface>> result;
  const uint32_t count = getFaceCount(data);
  if (count == 0) return result;
  // Every face shares one copy of the bytes.
  const FontData shared = OwnedFontData(std::make_shared<const std::vector<uint8_t>>(data.begin(), data.end()));
  result.reserve(count);
  for (uint32_t i = 0; i < count; ++i) {
    if (auto typeface = FontManagerInternal::loadTypeface(*this, shared, i)) {
      result.push_back(std::move(typeface));
    }
  }
  return result;
}

auto FontManager::getGlyph(const Font& font, char32_t codepoint, Point offset, float scale) -> Glyph {
  auto* typeface = AsFtTypeface(font.face.get());
  if (!typeface || !typeface->ft_face) return {};
  return getGlyphById(font, FT_Get_Char_Index(typeface->ft_face, codepoint), offset, scale);
}

auto FontManager::getGlyphById(const Font& font, uint32_t glyph_id, Point offset, float scale) -> Glyph {
  auto* typeface = AsFtTypeface(font.face.get());
  if (!typeface || !typeface->ft_face) return {};
  FtFont& sized = typeface->requireFont(font, RasterMode(font.mode), scale);
  // The pen position is snapped to 1/FONT_SUBPIXEL_STEPS of a pixel and rendered into the bitmap.
  const uint8_t subpixel = SubpixelAxes(*typeface, sized).pack(SubpixelStep(offset.x), SubpixelStep(offset.y));
  return pimpl->renderGlyph(typeface, sized, glyph_id, subpixel);
}

auto FontManager::getGlyphPath(const Font& font, uint32_t glyph_id) -> Path {
  const Path* path = GetGlyphOutline(font, glyph_id);
  return path ? *path : Path();
}

auto FontManager::getGlyphRunPath(const Font& font, std::span<const uint32_t> glyphs, std::span<const Point> positions) -> Path {
  Path run;
  const size_t count = std::min(glyphs.size(), positions.size());
  const GlyphRunSource source(font);
  if (!source) return run;
  for (size_t i = 0; i < count; ++i) {
    const Path* path = source.outline(glyphs[i]);
    if (!path || path->isEmpty()) continue;
    const Matrix2D at(1.0f, 0.0f, 0.0f, 1.0f, positions[i].x, positions[i].y);
    run.addPath(*path, &at);
  }
  return run;
}

auto FontManagerPrivate::renderGlyph(FtTypeface* typeface, FtFont& font, uint32_t glyph_id, uint8_t subpixel) -> const Glyph& {
  const GlyphKey key {glyph_id, subpixel};
  const uint64_t item_id = AtlasItemId(font, key);
  if (FtFont::CachedGlyph* cached = font.glyphs.find(key.packed())) {
    const Glyph& glyph = cached->glyph;
    // Checked earlier in this frame: touched then, so its room is kept until the frame ends.
    if (cached->checked_stamp == glyph_stamp) return glyph;
    if (glyph.atlas_slot == NO_ATLAS_SLOT) return glyph; // a space, or a glyph that failed to load
    Atlas& atlas = atlasOf(glyph.atlas_mode);
    if (atlas.isEntryValid(glyph.atlas_slot, glyph.atlas_generation, item_id)) {
      atlas.touchEntry(glyph.atlas_slot, current_frame);
      cached->checked_stamp = glyph_stamp;
      return glyph;
    }
    font.glyphs.erase(key.packed()); // the atlas gave its room away
  }
  RG_TRACE_SCOPE("regfx::FontManager::glyphCacheMiss");
  RG_TRACE_VALUE(glyph_id);
  Glyph glyph;
  if (!rasterize(typeface, font, key, item_id, glyph)) {
    unplaced_glyph = glyph; // not remembered: the next frame tries again
    return unplaced_glyph;
  }
  // Added in this frame, which counts as touched (or it has no room to lose).
  FtFont::CachedGlyph& cached = font.glyphs.insert(key.packed());
  cached = {glyph, glyph_stamp};
  return cached.glyph;
}

auto FontManagerPrivate::rasterize(FtTypeface* typeface, const FtFont& font, GlyphKey key, uint64_t item_id, Glyph& glyph) -> bool {
  if (!font.ft_size || FT_Activate_Size(font.ft_size) != 0) return true;
  typeface->applyVariations(font.axes, font.opsz);

  if (font.mode == FontMode::Color && typeface->has_colr && (typeface->colrGlyph(font, key.glyph_id) & FtTypeface::COLR_GLYPH)) {
    if (hb_font_t* paint_font = typeface->paintFont(font)) {
      ColrImage image;
      // Too large for the atlas: FreeType's fallback (layers or the plain outline) below.
      if (RenderColrGlyph(library->ft_library, paint_font, key.glyph_id, font.foreground, Atlas::ATLAS_WIDTH - 2, image)) {
        glyph.advance_x = static_cast<float>(hb_font_get_glyph_h_advance(paint_font, key.glyph_id)) /
                          static_cast<float>(COLR_UNITS_PER_PIXEL);
        glyph.bearing_x = static_cast<float>(image.left);
        glyph.bearing_y = static_cast<float>(image.top);
        if (image.width == 0 || image.height == 0) return true; // paints nothing
        const AtlasBitmap pixels {image.rgba.data(), image.width, image.height, image.width * 4};
        const std::optional<AtlasEntry> entry = color_atlas.addEntry(pixels, item_id, current_frame);
        if (!entry) return false;
        glyph.atlas_mode = AtlasMode::ColorBitmap;
        glyph.is_color = true;
        glyph.atlas_page = entry->page;
        glyph.atlas_slot = entry->slot;
        glyph.atlas_generation = entry->generation;
        glyph.uv = entry->uv;
        glyph.width = static_cast<float>(image.width);
        glyph.height = static_cast<float>(image.height);
        return true;
      }
    }
  }

  const FT_Face face = typeface->ft_face;
  // The subpixel offset goes into the outline, in 26.6 units; FreeType's y axis points up.
  constexpr FT_Pos STEP = 64 / FONT_SUBPIXEL_STEPS;
  FT_Vector delta = {static_cast<FT_Pos>(key.subpixel & 3) * STEP, -static_cast<FT_Pos>((key.subpixel >> 2) & 3) * STEP};
  FT_Matrix shear = {0x10000, static_cast<FT_Fixed>(std::lround(font.skew_x * 65536.0f)), 0, 0x10000};
  FT_Set_Transform(face, font.skew_x != 0.0f ? &shear : nullptr, &delta);
  FT_Error error = FT_Load_Glyph(face, key.glyph_id, font.load_flags);
  if (error != 0 && (font.load_flags & FT_LOAD_COLOR)) {
    error = FT_Load_Glyph(face, key.glyph_id, font.load_flags & ~FT_LOAD_COLOR);
  }
  const FT_GlyphSlot slot = face->glyph;
  if (error == 0) {
    if (font.embolden) {
      FT_GlyphSlot_Embolden(slot);
    }
    glyph.scale = font.bitmap_scale;
    glyph.advance_x = static_cast<float>(slot->advance.x) * FD6_TO_FLOAT * font.bitmap_scale;
    glyph.advance_y = static_cast<float>(slot->advance.y) * FD6_TO_FLOAT * font.bitmap_scale;
    if (slot->format != FT_GLYPH_FORMAT_BITMAP) {
      error = FT_Render_Glyph(slot, FT_RENDER_MODE_NORMAL);
    }
  }
  FT_Set_Transform(face, nullptr, nullptr);
  if (error != 0) return true;

  glyph.bearing_x = static_cast<float>(slot->bitmap_left) * font.bitmap_scale;
  glyph.bearing_y = static_cast<float>(slot->bitmap_top) * font.bitmap_scale;
  const FT_Bitmap& bm = slot->bitmap;
  if (bm.width == 0 || bm.rows == 0 || !bm.buffer) return true; // blank

  AtlasBitmap pixels {bm.buffer, bm.width, bm.rows, static_cast<uint32_t>(std::abs(bm.pitch))};
  bool color = false;
  switch (bm.pixel_mode) {
    case FT_PIXEL_MODE_GRAY:
      break;
    case FT_PIXEL_MODE_MONO:
      pixels = expandMono(bm);
      break;
    case FT_PIXEL_MODE_BGRA:
      pixels = straightRgba(bm);
      color = true;
      break;
    default:
      return true; // nothing regfx draws
  }
  const AtlasMode mode = color ? AtlasMode::ColorBitmap : AtlasMode::AlphaBitmap;
  const std::optional<AtlasEntry> entry = atlasOf(mode).addEntry(pixels, item_id, current_frame);
  if (!entry) return false;
  glyph.atlas_mode = mode;
  glyph.is_color = color;
  glyph.atlas_page = entry->page;
  glyph.atlas_slot = entry->slot;
  glyph.atlas_generation = entry->generation;
  glyph.uv = entry->uv;
  glyph.width = static_cast<float>(bm.width);
  glyph.height = static_cast<float>(bm.rows);
  return true;
}

auto FontManagerPrivate::expandMono(const FT_Bitmap& bm) -> AtlasBitmap {
  const size_t pitch = static_cast<size_t>(std::abs(bm.pitch));
  scratch.resize(static_cast<size_t>(bm.width) * bm.rows);
  for (uint32_t y = 0; y < bm.rows; ++y) {
    const uint8_t* src = bm.buffer + y * pitch;
    uint8_t* dst = scratch.data() + static_cast<size_t>(y) * bm.width;
    for (uint32_t x = 0; x < bm.width; ++x) {
      dst[x] = (src[x >> 3] & (0x80 >> (x & 7))) ? 255 : 0;
    }
  }
  return {scratch.data(), bm.width, bm.rows, bm.width};
}

auto FontManagerPrivate::straightRgba(const FT_Bitmap& bm) -> AtlasBitmap {
  const size_t pitch = static_cast<size_t>(std::abs(bm.pitch));
  scratch.resize(static_cast<size_t>(bm.width) * bm.rows * 4);
  const auto straight = [](uint32_t channel, uint32_t alpha) {
    if (alpha == 0 || alpha == 255) return static_cast<uint8_t>(channel);
    return static_cast<uint8_t>(std::min(255u, (channel * 255u + alpha / 2) / alpha));
  };
  for (uint32_t y = 0; y < bm.rows; ++y) {
    const uint8_t* src = bm.buffer + y * pitch;
    uint8_t* dst = scratch.data() + static_cast<size_t>(y) * bm.width * 4;
    for (uint32_t x = 0; x < bm.width; ++x, src += 4, dst += 4) {
      const uint8_t alpha = src[3];
      dst[0] = straight(src[2], alpha);
      dst[1] = straight(src[1], alpha);
      dst[2] = straight(src[0], alpha);
      dst[3] = alpha;
    }
  }
  return {scratch.data(), bm.width, bm.rows, bm.width * 4};
}

auto FontManager::measureText(const Font& font, std::string_view text) -> TextMetrics {
  const ShapedText& shaped = text::ShapeTextCached(font, text, {}, TextDirection::Auto, {});
  TextMetrics metrics;
  metrics.width = shaped.width;
  metrics.height = shaped.ascent + shaped.descent;
  return metrics;
}

auto FontManager::measureText(const Font& font, std::u32string_view text) -> TextMetrics {
  std::string utf8;
  utf8.reserve(text.size());
  for (const char32_t codepoint : text) {
    AppendUtf8(utf8, codepoint);
  }
  return measureText(font, utf8);
}

auto FontManager::getFontMetrics(const Font& font) -> FontMetrics {
  if (!font) return {};
  // The shaping font is the one source of metrics: layout, measureText and this agree.
  const text::FontExtents& e = text::GetShaper().font(text::ParamsFromFont(font))->extents();
  FontMetrics metrics;
  metrics.ascent = e.ascent;
  metrics.descent = -e.descent;
  metrics.leading = e.line_gap;
  return metrics;
}

auto FontManager::getAtlasPage(AtlasMode mode, uint8_t page) const -> Arc<Texture> {
  return pimpl->atlasOf(mode).getPage(page);
}

void FontManager::resetDevice(Device* device) {
  FontManagerPrivate* p = pimpl;
  p->grayscale_atlas.resetDevice(device);
  p->color_atlas.resetDevice(device);
  p->own_staging.clear();
  p->own_retired.clear();
  p->device = device;
  // What a font remembers of where its glyphs were is checked again.
  p->glyph_stamp++;
}

void FontManager::uploadDirty(BlitPassEncoder* blit_pass) {
  // No context stages for this call: every piece gets a buffer of its own, which is kept for
  // the next few uploads - as long as a frame can be in flight - and never written again.
  constexpr uint64_t KEPT_FRAMES = 4;
  FontManagerPrivate* p = pimpl;
  const auto expired = [p](const auto& entry) { return p->current_frame - entry.first >= KEPT_FRAMES; };
  std::erase_if(p->own_staging, expired);
  std::erase_if(p->own_retired, expired);
  const Atlas::Stage stage = [p](std::span<const uint8_t> bytes) -> BufferView {
    BufferDesc desc;
    desc.size = alignUp(bytes.size(), 512);
    desc.usage = RG_BUFFER_USAGE_TRANSFER_SRC;
    desc.mode = StorageMode::HostVisible;
    desc.label = "GlyphAtlasUpload";
    Arc<Buffer> buffer = p->device->createBuffer(std::move(desc));
    if (!buffer) return {};
    buffer->copyHostBuffer(0, bytes);
    p->own_staging.emplace_back(p->current_frame, buffer);
    return BufferView {std::move(buffer), Range {0, bytes.size()}};
  };
  const FontManagerInternal::Retire retire = [p](Arc<Texture> texture) {
    p->own_retired.emplace_back(p->current_frame, std::move(texture));
  };
  FontManagerInternal::uploadDirty(*this, blit_pass, stage, retire);
}

void FontManagerInternal::uploadDirty(FontManager& manager, BlitPassEncoder* blit_pass, const Stage& stage, const Retire& retire) {
  RG_TRACE_SCOPE("regfx::FontManager::uploadDirty");
  FontManagerPrivate* p = manager.pimpl;
  p->grayscale_atlas.uploadDirty(blit_pass, stage);
  p->color_atlas.uploadDirty(blit_pass, stage);
  p->current_frame++;
  p->glyph_stamp++;
  // Between recordings: nothing holds a page number of the atlases across this call.
  for (Atlas* atlas : {&p->grayscale_atlas, &p->color_atlas}) {
    if (!atlas->trim(p->current_frame)) continue;
    for (Arc<Texture>& page : atlas->takeRetired()) {
      retire(std::move(page));
    }
  }
}

void FontManagerInternal::purgeAtlases(FontManager& manager, const Retire& retire) {
  FontManagerPrivate* p = manager.pimpl;
  p->glyph_stamp++;
  for (Atlas* atlas : {&p->grayscale_atlas, &p->color_atlas}) {
    if (!atlas->purge()) continue;
    for (Arc<Texture>& page : atlas->takeRetired()) {
      retire(std::move(page));
    }
  }
  std::vector<uint8_t>().swap(p->scratch);
}

auto FontManagerInternal::atlasPage(const FontManager& manager, AtlasMode mode, uint8_t page) -> const Arc<Texture>& {
  return manager.pimpl->atlasOf(mode).pageRef(page);
}

auto FontManagerInternal::atlasBytes(const FontManager& manager) -> size_t {
  return manager.pimpl->grayscale_atlas.textureBytes() + manager.pimpl->color_atlas.textureBytes();
}

} // namespace regfx
