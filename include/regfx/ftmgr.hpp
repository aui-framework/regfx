#pragma once

#include <regfx/core.hpp>
#include <span>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace regfx {

class Device;
class BlitPassEncoder;

enum class AtlasMode : uint8_t {
  AlphaBitmap, // R8Unorm
  ColorBitmap, // R8G8B8A8Unorm
};

enum class FontMode : uint8_t {
  /// Anti-aliased (grayscale) glyphs positioned on quarter pixels. Default mode
  Grayscale = 0,
  /// Subpixel *positioning*: grayscale glyph bitmaps shifted in quarter-pixel steps. This is
  /// what Grayscale does as well, so the two render identically (no LCD / per-channel output).
  Subpixel = 1,
  /// Used for rendering color fonts, such as emoji or glyphs with embedded images. COLR glyphs
  /// (v0 layers and the v1 paint graph: gradients, transforms, clips, composite modes,
  /// variations) are rendered by regfx itself, bitmaps (CBDT, sbix) by FreeType.
  Color = 2,
  /// Experimental: glyph outlines go through the path renderer (Canvas::drawPath) instead of the
  /// glyph atlas. Resolution independent: any transform, no atlas memory.
  Path = 3,
};

enum class FontHinting : uint8_t {
  /// Outlines exactly as designed: glyph shapes scale linearly with the size and glyphs take
  /// quarter-pixel positions on both axes, so text moves and zooms smoothly. Default.
  None = 0,
  /// Vertical-only grid fitting (FreeType "light"): x-height, baseline and horizontal stems
  /// land on whole pixels, which makes small static text crisper. Horizontal proportions and
  /// advances are untouched, so layout is the same with and without it. The baseline is
  /// snapped to whole pixels and shapes change with the size in steps: text that is panned,
  /// zoomed or otherwise animated visibly jitters, keep None for it. Only applies to atlas
  /// glyphs (upright text): rotated, stroked and FontMode::Path text is never hinted.
  Slight = 1,
};

// Subpixel positioning variants per axis per pixel.
// 4 => quarter-pixel steps. Prefer values that divide 64 (FT 26.6 units).
inline constexpr uint8_t RG_FONT_SUBPIXEL_STEPS = 4;

using AxisTag = uint32_t;

template <size_t N>
constexpr auto CreateAxisTag(const char (&str)[N]) -> AxisTag {
  static_assert(N == 5, "Axis tag must be exactly 4 characters");
  return (static_cast<AxisTag>(str[0]) << 24) |
         (static_cast<AxisTag>(str[1]) << 16) |
         (static_cast<AxisTag>(str[2]) << 8)  |
         (static_cast<AxisTag>(str[3]));
}

using VariableAxes = std::span<const std::pair<AxisTag, float>>;
/// Owned axis values (a Font keeps its own copy).
using FontAxes = std::vector<std::pair<AxisTag, float>>;

class Path;

struct REGFX_API FontMetrics {
  float ascent = 0.0f;
  float descent = 0.0f;
  float leading = 0.0f;
};

struct REGFX_API TextMetrics {
  float width = 0.0f;
  float height = 0.0f;
};

enum class FontSlant : uint8_t {
  Upright,
  Italic,
  Oblique,
};

namespace FontWeight {
inline constexpr uint16_t Thin = 100;
inline constexpr uint16_t ExtraLight = 200;
inline constexpr uint16_t Light = 300;
inline constexpr uint16_t Regular = 400;
inline constexpr uint16_t Medium = 500;
inline constexpr uint16_t SemiBold = 600;
inline constexpr uint16_t Bold = 700;
inline constexpr uint16_t ExtraBold = 800;
inline constexpr uint16_t Black = 900;
} // namespace FontWeight

namespace FontWidth {
inline constexpr float UltraCondensed = 50.0f;
inline constexpr float ExtraCondensed = 62.5f;
inline constexpr float Condensed = 75.0f;
inline constexpr float SemiCondensed = 87.5f;
inline constexpr float Normal = 100.0f;
inline constexpr float SemiExpanded = 112.5f;
inline constexpr float Expanded = 125.0f;
inline constexpr float ExtraExpanded = 150.0f;
inline constexpr float UltraExpanded = 200.0f;
} // namespace FontWidth

/// CSS-like font style used for family matching.
struct REGFX_API FontStyle {
  uint16_t weight = FontWeight::Regular; // 1..1000
  float width = FontWidth::Normal;       // percent of normal width (CSS font-stretch)
  FontSlant slant = FontSlant::Upright;

  auto operator==(const FontStyle&) const -> bool = default;
};

struct REGFX_API VariationAxisInfo {
  AxisTag tag = 0;
  float min = 0.0f;
  float def = 0.0f;
  float max = 0.0f;
  bool hidden = false;
};

class REGFX_API Typeface : public Resource {
public:
  /// Typographic family name (name ID 16), falling back to the legacy family (name ID 1).
  virtual auto getFamilyName() const -> std::string_view = 0;
  virtual auto getStyleName() const -> std::string_view = 0;
  virtual auto getPostScriptName() const -> std::string_view = 0;
  virtual auto getStyle() const -> FontStyle = 0;
  virtual auto getUnitsPerEm() const -> uint32_t = 0;
  /// 0 when the face has no glyph for the codepoint.
  virtual auto getGlyphIndex(char32_t codepoint) const -> uint32_t = 0;
  virtual auto getGlyphCount() const -> uint32_t = 0;
  /// Has color glyphs (COLR/CPAL, CBDT, sbix or SVG).
  virtual auto isColor() const -> bool = 0;
  virtual auto isFixedPitch() const -> bool = 0;
  /// Bitmap-only font (fixed strikes, e.g. CBDT emoji).
  virtual auto isScalable() const -> bool = 0;
  virtual auto getVariationAxes() const -> std::span<const VariationAxisInfo> = 0;
  /// Raw font file bytes and face index inside a collection.
  virtual auto getData() const -> std::span<const uint8_t> = 0;
  virtual auto getFaceIndex() const -> uint32_t = 0;
  /// Unique per loaded typeface, never 0.
  virtual auto getUniqueId() const -> uint32_t = 0;

  auto hasGlyph(char32_t codepoint) const -> bool {
    return getGlyphIndex(codepoint) != 0;
  }
};

struct REGFX_API Font {
  Arc<Typeface> face;
  float size = 0.0f;
  /// Synthetic bold (outline dilation, advances grow by size/24 like FreeType/HarfBuzz do).
  bool embolden = false;
  FontMode mode = FontMode::Grayscale;
  FontHinting hinting = FontHinting::None;
  /// Synthetic oblique: horizontal shear factor, ~0.2 for a CSS-like faux italic.
  float skew_x = 0.0f;
  /// Variation axis values applied over the ones the typeface was loaded with. The optical
  /// size axis (`opsz`) follows `size` automatically unless it is set here or at load time.
  FontAxes axes;

  Font() = default;
  Font(const Arc<Typeface>& face_in, float size_in)
      : face(face_in), size(size_in) {}

  explicit operator bool() const {
    return face && size > 0;
  }
};

struct REGFX_API Glyph {
  AtlasMode atlas_mode = AtlasMode::AlphaBitmap;
  uint8_t atlas_page = 0;
  /// RGBA glyph with its own colors (straight alpha), drawn as an image instead of a mask.
  bool is_color = false;
  /// -1: the glyph has no pixels (a space).
  uint32_t atlas_slot = static_cast<uint32_t>(-1);
  uint32_t atlas_generation = 0;
  float advance_x = 0.0f;
  float advance_y = 0.0f;
  float bearing_x = 0.0f;
  float bearing_y = 0.0f;
  float width = 0.0f;
  float height = 0.0f;
  /// Bitmap strikes (emoji) are rendered at the nearest available size: draw them scaled by this.
  /// advance/bearing are already multiplied by it, width/height are in bitmap pixels.
  float scale = 1.0f;
  UV uv;
};

// Every cached glyph variant is one of these (16 subpixel positions per glyph and size).
static_assert(sizeof(Glyph) == 56);

class FtLibraryPrivate;

/// The FreeType instance typefaces are loaded with. A FontManager and every Typeface made
/// through it keep a share of it, so this object may be destroyed before them (and in any
/// order with them): FreeType itself goes with the last of the three.
class REGFX_API FtLibrary {
private:
  friend class FontManager;
  std::shared_ptr<FtLibraryPrivate> pimpl;

public:
  FtLibrary();
  ~FtLibrary();

  FtLibrary(const FtLibrary&) = delete;
  auto operator=(const FtLibrary&) -> FtLibrary& = delete;
};

class FontManagerPrivate;

class GlyphRunSource;

class FontManagerInternal;

class REGFX_API FontManager {
private:
  friend class GlyphRunSource;
  friend class FontManagerInternal;
  FontManagerPrivate* pimpl;

public:
  FontManager(FtLibrary* library, Device* device);
  ~FontManager();

  FontManager(const FontManager&) = delete;
  auto operator=(const FontManager&) -> FontManager& = delete;

  /// Loads one face of a font file (.ttf/.otf) or collection (.ttc/.otc). The bytes are
  /// copied: `data` need not outlive the call. Null if they are not a font.
  auto loadTypeface(std::span<const uint8_t> data, VariableAxes axes = {}, uint32_t face_index = 0) -> Arc<Typeface>;

  /// Same without a copy: the typeface keeps `data` alive, and faces loaded from the same
  /// vector share it.
  auto loadTypeface(std::shared_ptr<const std::vector<uint8_t>> data, VariableAxes axes = {},
                    uint32_t face_index = 0) -> Arc<Typeface>;

  /// Same without a copy, for bytes something else keeps: `owner` holds them where they are (a
  /// file mapping, a buffer shared with the embedder) and the typeface keeps a share of it for
  /// as long as it reads them. A null owner is a promise that the bytes outlive the typeface.
  auto loadTypeface(std::span<const uint8_t> data, std::shared_ptr<const void> owner, VariableAxes axes = {},
                    uint32_t face_index = 0) -> Arc<Typeface>;

  /// Every face of a font file or collection, sharing one copy of the bytes.
  auto loadTypefaces(std::span<const uint8_t> data) -> std::vector<Arc<Typeface>>;

  /// Number of faces in a font file (1 for .ttf/.otf, N for collections, 0 if invalid).
  auto getFaceCount(std::span<const uint8_t> data) const -> uint32_t;

  /// Rasterizes into the glyph atlas. `offset` is the fractional pen position in pixels, y down
  /// (the glyph is rendered at the nearest of RG_FONT_SUBPIXEL_STEPS positions per axis; hinted
  /// fonts only take the x offset), `scale` the device scale: the bitmap is made for
  /// font.size * scale while variations, synthetic bold and metrics stay those of font.size.
  /// Glyphs are always filled: Canvas strokes text through getGlyphPath. COLR glyphs that paint
  /// with the text color get black here; Canvas renders them with the color of the paint.
  auto getGlyph(const Font& font, char32_t codepoint, Point offset = {}, float scale = 1.0f) -> Glyph;

  /// Same for a glyph index of the font (shaping output).
  auto getGlyphById(const Font& font, uint32_t glyph_id, Point offset = {}, float scale = 1.0f) -> Glyph;

  /// Outline of a glyph in pixels at font.size: origin at the pen position on the baseline,
  /// y down, with the font's variations, synthetic bold and slant applied. Unhinted, so it
  /// scales linearly. Empty for blank glyphs and for bitmap-only fonts. The result is cached
  /// and shares its geometry (and its tessellation cache in Canvas::drawPath) between calls.
  auto getGlyphPath(const Font& font, uint32_t glyph_id) -> Path;

  /// One path for positioned glyphs (as Canvas::drawGlyphs takes them), e.g. to clip to text
  /// or to fill a whole run with one gradient.
  auto getGlyphRunPath(const Font& font, std::span<const uint32_t> glyphs, std::span<const Point> positions) -> Path;

  /// Size of one shaped line of text (UTF-8, or code points).
  auto measureText(const Font& font, std::string_view text) -> TextMetrics;
  auto measureText(const Font& font, std::u32string_view text) -> TextMetrics;

  /// Scaled to font.size: ascent > 0, descent < 0, leading = line gap. Same source as the
  /// text layout (hhea / OS/2 typographic metrics as HarfBuzz picks them).
  auto getFontMetrics(const Font& font) -> FontMetrics;

  auto getAtlasPage(AtlasMode mode, uint8_t page) const -> Arc<Texture>;

  /// Moves the manager to `device`, the one it was on having been lost (Device::isLost): the
  /// glyph atlases start over there, and every glyph is rasterized again when it is next drawn.
  /// Typefaces, collections and paragraphs made through the manager stay as they are. Call it
  /// while the old device still exists, between recordings; then give the manager to the
  /// Context made on `device` (Context::setFontManager).
  void resetDevice(Device* device);

  /// Records the upload of the glyphs rasterized since the last call, and ends the manager's
  /// frame: a Glyph (its atlas page above all) is to be asked for again after it, not kept.
  /// A Context does this for the manager it was given; call it yourself only without one.
  void uploadDirty(BlitPassEncoder* blit_pass);
};

} // namespace regfx
