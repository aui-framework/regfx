#pragma once

// FreeType-backed Typeface shared between the glyph rasterizer (ftmgr.cpp) and the text stack
// (src/text). Not part of the public API.

#include <regfx/backend.hpp>
#include <regfx/ftmgr.hpp>
#include <regfx/path.hpp>

#include <ft2build.h>
#include FT_FREETYPE_H
#include FT_SIZES_H

#include <hb.h>

#include <colr_paint.hpp>

#include <flat_map.hpp>
#include <util.hpp>

#include <functional>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace regfx {

/// The bytes of a font file and what keeps them where they are: a vector the embedder handed
/// over, or a read-only mapping of the file (system fonts are tens of megabytes each, CJK and
/// emoji above all, and a mapping only costs the pages that are actually read).
struct FontData {
  const uint8_t* bytes = nullptr;
  size_t size = 0;
  std::shared_ptr<const void> owner;

  explicit operator bool() const { return bytes != nullptr && size != 0; }
  auto span() const -> std::span<const uint8_t> { return {bytes, size}; }
};

/// Maps the file at `utf8_path` (falls back to reading it where it cannot be mapped). Empty
/// if the file cannot be opened or is empty.
auto OpenFontFile(std::string_view utf8_path) -> FontData;

class FontKey {
public:
  /// Raster size in quarter pixels; for FontMode::Path the bits of the exact float size
  /// (outlines are not rasterized, so nothing is gained by snapping them).
  int32_t size = 0;
  FontMode mode = FontMode::Grayscale;
  FontHinting hinting = FontHinting::None;
  bool embolden = false;
  float skew_x = 0.0f;
  /// Automatic optical size (FtTypeface::autoOpticalSize), 0 when it does not apply.
  float opsz = 0.0f;
  /// Text color COLR glyphs that use it are rendered with (BGRA, see FtFont::foreground).
  hb_color_t foreground = COLR_DEFAULT_FOREGROUND;
  FontAxes axes;

  auto operator==(const FontKey&) const noexcept -> bool = default;
};

struct FontKeyHash {
  auto operator()(const FontKey& key) const noexcept -> std::size_t {
    std::size_t seed = 0;
    hashCombine(seed, std::hash<int32_t>{}(key.size));
    hashCombine(seed, std::hash<uint8_t>{}(static_cast<uint8_t>(key.mode)));
    hashCombine(seed, std::hash<uint8_t>{}(static_cast<uint8_t>(key.hinting)));
    hashCombine(seed, std::hash<bool>{}(key.embolden));
    hashCombine(seed, std::hash<float>{}(key.skew_x));
    hashCombine(seed, std::hash<float>{}(key.opsz));
    hashCombine(seed, std::hash<uint32_t>{}(key.foreground));
    for (const auto& [tag, value] : key.axes) {
      hashCombine(seed, std::hash<AxisTag>{}(tag));
      hashCombine(seed, std::hash<float>{}(value));
    }
    return seed;
  }
};

struct GlyphKey {
  uint32_t glyph_id = 0;
  /// Quarter-pixel step in x | step in y << 2.
  uint8_t subpixel = 0;

  auto operator==(const GlyphKey&) const noexcept -> bool = default;

  /// The key of FtFont::glyphs.
  auto packed() const -> uint64_t { return (static_cast<uint64_t>(glyph_id) << 8) | subpixel; }
};

/// One sized instance of a typeface: either rasterized glyphs in the atlas (ft_size) or glyph
/// outlines as paths (FontMode::Path).
struct FtFont {
  FT_Size ft_size = nullptr;
  FontMode mode = FontMode::Grayscale;
  FontHinting hinting = FontHinting::None;
  FT_Int32 load_flags = FT_LOAD_DEFAULT;
  /// Unique among every FtFont ever created: atlas entries are identified by it.
  uint32_t uid = 0;
  /// FtTypeface::use_clock at the last requireFont(), for eviction.
  uint64_t last_use = 0;
  /// Size in pixels the glyphs are made for.
  float size = 0.0f;
  /// Bitmap strike scale (requested size / strike size).
  float bitmap_scale = 1.0f;
  bool embolden = false;
  float skew_x = 0.0f;
  /// Automatic optical size, 0 when it does not apply (see FtTypeface::autoOpticalSize).
  float opsz = 0.0f;
  /// FontMode::Color: the text color COLR glyphs are painted with. Only glyphs that use it
  /// (FtTypeface::colrGlyph) are asked of an instance with another color than the default, so
  /// the rest are rendered once whatever color the text has.
  hb_color_t foreground = COLR_DEFAULT_FOREGROUND;
  /// FontMode::Color with COLR data: the HarfBuzz font the paint graph is read through, scaled
  /// to COLR_UNITS_PER_PIXEL units a pixel of `size`, with the variations, bold and slant.
  mutable hb_font_t* paint_font = nullptr;
  FontAxes axes;
  /// A glyph, and the FontManagerPrivate::glyph_stamp at which it was last found in its atlas:
  /// until the stamp changes its room is kept (see Atlas::touchEntry), so it is not checked again.
  struct CachedGlyph {
    Glyph glyph;
    uint64_t checked_stamp = 0;
  };
  FlatMap64<CachedGlyph> glyphs; // by GlyphKey::packed(), looked up for every glyph drawn
  /// FontMode::Path: outlines in pixels at `size`, y down. Empty paths are cached too.
  std::unordered_map<uint32_t, Path> paths;

  FtFont() = default;
  FtFont(const FtFont&) = delete;
  auto operator=(const FtFont&) -> FtFont& = delete;

  ~FtFont() {
    if (paint_font) {
      hb_font_destroy(paint_font);
    }
    if (ft_size) {
      FT_Done_Size(ft_size);
    }
  }
};

class FtTypeface final : public Typeface {
public:
  uint32_t id = 0;
  uint32_t face_index = 0;
  FontData data;
  /// The FreeType instance ft_face (and every FT_Size in `fonts`) belongs to, kept alive by
  /// the typeface: FT_Done_Library frees the faces still open, so a typeface that outlived
  /// the FtLibrary and FontManager it came from - held by a cache or a static, destroyed at
  /// exit - would otherwise free its face a second time.
  std::shared_ptr<FtLibraryPrivate> library;
  FT_Face ft_face = nullptr;

  std::string family_name;
  std::string style_name;
  std::string postscript_name;
  /// Every family name found in the name table (localized, legacy and typographic).
  std::vector<std::string> family_aliases;
  FontStyle style;
  bool color = false;
  /// Has a COLR table (v0 layers or a v1 paint graph): its color glyphs go through
  /// RenderColrGlyph instead of FreeType.
  bool has_colr = false;
  /// COLR glyphs seen so far: ColrGlyph flags by glyph id.
  std::unordered_map<uint32_t, uint8_t> colr_glyphs;
  std::vector<VariationAxisInfo> variation_axes;
  /// Axes requested at load time, applied under the per-Font axes.
  FontAxes base_axes;
  /// Design coordinates currently applied to ft_face.
  std::vector<FT_Fixed> applied_coords;

  /// Sized instances, least recently used ones are dropped beyond MAX_FONTS: a zoom animation
  /// asks for a new raster size every frame. Their atlas entries simply age out.
  static constexpr size_t MAX_FONTS = 48;
  std::unordered_map<FontKey, FtFont, FontKeyHash> fonts;
  uint64_t use_clock = 0;
  // requireFont() runs once per glyph; text runs reuse one size/mode, so remember the last hit.
  // Node-based map: pointers stay valid until the entry is evicted (which resets them).
  const FontKey* last_key = nullptr;
  FtFont* last_font = nullptr;

  mutable hb_face_t* hb_face = nullptr;

  FtTypeface() = default;
  ~FtTypeface() override;

  /// Sized instance for font_opts at font_opts.size * scale (see FontManager::getGlyphById).
  /// `mode` replaces font_opts.mode; FontMode::Path instances hold outlines and ignore `scale`.
  /// The reference stays valid until the next requireFont() on this typeface.
  /// `foreground` is the text color COLR glyphs are rendered with (FontMode::Color only).
  auto requireFont(const Font& font_opts, FontMode mode, float scale = 1.0f,
                   hb_color_t foreground = COLR_DEFAULT_FOREGROUND) -> FtFont&;

  enum ColrGlyph : uint8_t {
    COLR_GLYPH = 1,      ///< has COLR data
    COLR_FOREGROUND = 2, ///< paints with the text color
  };
  /// ColrGlyph flags of a glyph (0 for a face without COLR), read through `font`'s paint font.
  auto colrGlyph(const FtFont& font, uint32_t glyph_id) -> uint8_t;
  /// FtFont::paint_font, made on first use.
  auto paintFont(const FtFont& font) -> hb_font_t*;
  /// Outline of a glyph for a FontMode::Path instance (cached in it); nullptr if the face has
  /// no outlines.
  auto glyphPath(FtFont& font, uint32_t glyph_id) -> const Path*;
  /// Applies base_axes + `axes` to the FT_Face if they differ from what is applied. `opsz` is
  /// the automatic optical size (0: none).
  void applyVariations(VariableAxes axes, float opsz = 0.0f);
  /// CSS `font-optical-sizing: auto`: the value of the `opsz` axis for text of `size` pixels,
  /// i.e. the size itself clamped to the axis. 0 when the face has no such axis or the axis is
  /// set explicitly (in `axes` or when the typeface was loaded). Fonts with optical sizes are
  /// designed to be used this way: SF Pro left at its default (display) cut is visibly too
  /// tight at text sizes, and its tracking table assumes the matching cut.
  auto autoOpticalSize(VariableAxes axes, float size) const -> float;
  void readInfo();

  auto hbFace() const -> hb_face_t*;

  auto getFamilyName() const -> std::string_view override { return family_name; }
  auto getStyleName() const -> std::string_view override { return style_name; }
  auto getPostScriptName() const -> std::string_view override { return postscript_name; }
  auto getStyle() const -> FontStyle override { return style; }
  auto getUnitsPerEm() const -> uint32_t override;
  auto getGlyphIndex(char32_t codepoint) const -> uint32_t override;
  auto getGlyphCount() const -> uint32_t override;
  auto isColor() const -> bool override { return color; }
  auto isFixedPitch() const -> bool override;
  auto isScalable() const -> bool override;
  auto getVariationAxes() const -> std::span<const VariationAxisInfo> override { return variation_axes; }
  auto getData() const -> std::span<const uint8_t> override;
  auto getFaceIndex() const -> uint32_t override { return face_index; }
  auto getUniqueId() const -> uint32_t override { return id; }
};

auto AsFtTypeface(const Typeface* typeface) -> FtTypeface*;

/// The text color of a paint as COLR glyphs take it: sRGB, opaque (the alpha of the paint is
/// applied to the whole glyph when it is drawn).
auto ColrForeground(const Color& color) -> hb_color_t;

/// What the rest of regfx needs of a FontManager beyond its public interface.
class FontManagerInternal {
public:
  /// Returns host-visible TRANSFER_SRC memory holding a copy of the bytes (Atlas::Stage).
  using Stage = std::function<BufferView(std::span<const uint8_t>)>;

  /// Takes a texture the manager is done with (a page of an atlas that started over) and
  /// keeps it until the GPU is done with the frames recorded so far.
  using Retire = std::function<void(Arc<Texture>)>;

  /// FontManager::uploadDirty through memory the caller stages: a context has transient
  /// upload memory whose lifetime follows its frames, which the manager alone has not.
  static void uploadDirty(FontManager& manager, BlitPassEncoder* blit_pass, const Stage& stage, const Retire& retire);

  /// FontManager::loadTypeface for bytes that are kept by something else than a vector.
  static auto loadTypeface(FontManager& manager, FontData data, uint32_t face_index, VariableAxes axes = {}) -> Arc<Typeface>;

  /// Starts both glyph atlases over (Atlas::purge): every glyph is rasterized again when it
  /// is next drawn. Between recordings only.
  static void purgeAtlases(FontManager& manager, const Retire& retire);

  /// Bytes of the glyph atlas textures (diagnostics).
  static auto atlasBytes(const FontManager& manager) -> size_t;

  /// FontManager::getAtlasPage without the copy (Atlas::pageRef): good for the recording.
  static auto atlasPage(const FontManager& manager, AtlasMode mode, uint8_t page) -> const Arc<Texture>&;
};

/// Cached outline behind FontManager::getGlyphPath, without copying the Path: nullptr when the
/// font has no outlines (bitmap strikes), an empty path for blank glyphs. Valid until the next
/// call for the same typeface.
auto GetGlyphOutline(const Font& font, uint32_t glyph_id) -> const Path*;

/// Glyphs of one Font for a whole run: the sized instance is looked up once instead of once
/// per glyph (what FontManager::getGlyphById / GetGlyphOutline do). Valid until the next
/// requireFont() on the typeface, i.e. do not call those two for the same typeface while
/// using it.
class GlyphRunSource {
  FontManagerPrivate* mgr = nullptr;
  FtTypeface* typeface = nullptr;
  FtFont* font = nullptr;
  bool subpixel_x = false;
  bool subpixel_y = false;
  /// COLR glyphs that use the text color come from an instance for `foreground`, made when the
  /// first of them is asked for (font_opts must outlive the source).
  const Font* font_opts = nullptr;
  float scale = 1.0f;
  hb_color_t foreground = COLR_DEFAULT_FOREGROUND;
  mutable FtFont* foreground_font = nullptr;

public:
  /// Atlas glyphs at font.size * scale (as FontManager::getGlyphById). `foreground` is the text
  /// color COLR glyphs paint with where they ask for it (BGRA, see ColrForeground).
  GlyphRunSource(FontManager& manager, const Font& font_opts, float scale,
                 hb_color_t foreground = COLR_DEFAULT_FOREGROUND);
  /// Outlines (as GetGlyphOutline).
  explicit GlyphRunSource(const Font& font_opts);

  explicit operator bool() const { return font != nullptr; }

  /// `step_x`/`step_y`: the pen's fractional position in 1/RG_FONT_SUBPIXEL_STEPS of a pixel
  /// (0..STEPS-1), y down. Ignored where the font has no such variants.
  /// The reference stays valid until the next glyph of the same font is asked for.
  auto glyph(uint32_t glyph_id, uint8_t step_x, uint8_t step_y) const -> const Glyph&;
  auto outline(uint32_t glyph_id) const -> const Path* { return typeface->glyphPath(*font, glyph_id); }
};

} // namespace regfx
