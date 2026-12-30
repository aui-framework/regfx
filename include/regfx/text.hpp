#pragma once

// regfx text: Unicode-correct typography on top of FontManager.
//
//   * Shaping:       HarfBuzz (OpenType GSUB/GPOS, AAT, kerning, ligatures, marks)
//   * Bidi:          SheenBidi, UAX #9 (mixed LTR/RTL, isolates, mirroring via HarfBuzz)
//   * Itemization:   UAX #24 scripts, style spans, per-grapheme font fallback
//   * Segmentation:  libunibreak, UAX #14 lines and UAX #29 graphemes/words
//
// No ICU is needed: every Unicode table ships with the libraries above.
//
// All text offsets in this API are UTF-8 byte offsets into Paragraph::getText().

#include <regfx/canvas.hpp>
#include <regfx/ftmgr.hpp>

#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace regfx {

/// OpenType tag such as "liga", "kern", "wght" or "latn".
using OpenTypeTag = uint32_t;

template <size_t N>
constexpr auto MakeTag(const char (&str)[N]) -> OpenTypeTag {
  static_assert(N == 5, "OpenType tag must be exactly 4 characters");
  return CreateAxisTag(str);
}

/// OpenType feature setting, e.g. {MakeTag("tnum"), 1} or {MakeTag("liga"), 0}.
/// `start`/`end` are relative to the text the style applies to, the default covers all of it.
struct REGFX_API FontFeature {
  OpenTypeTag tag = 0;
  uint32_t value = 1;
  uint32_t start = 0;
  uint32_t end = static_cast<uint32_t>(-1);
};

/// Variable font axis setting, e.g. {MakeTag("opsz"), 12.0f}.
struct REGFX_API FontVariation {
  OpenTypeTag tag = 0;
  float value = 0.0f;

  auto operator==(const FontVariation&) const -> bool = default;
};

// ---------------------------------------------------------------------------------------------
// Font collection: family matching (CSS Fonts 4) and per-character fallback
// ---------------------------------------------------------------------------------------------

class FontCollectionPrivate;
class FontCollectionAccess;

/// A set of typefaces grouped into families. Resolves `TextStyle::font_families` + `FontStyle`
/// to a typeface following the CSS Fonts Level 4 matching algorithm, synthesizes bold/oblique
/// when a family lacks them, drives variable `wght`/`wdth`/`slnt`/`ital` axes automatically and
/// falls back per grapheme cluster to any family that covers the text (emoji prefer color fonts).
///
/// The FontManager must outlive the collection. Not thread-safe.
class REGFX_API FontCollection {
private:
  friend class FontCollectionAccess;
  FontCollectionPrivate* pimpl;

  explicit FontCollection(FontManager* manager);

public:
  // NOLINTNEXTLINE(readability-identifier-naming)
  static auto Create(FontManager* manager) -> Arc<FontCollection>;

  ~FontCollection();

  FontCollection(const FontCollection&) = delete;
  auto operator=(const FontCollection&) -> FontCollection& = delete;

  auto getFontManager() const -> FontManager*;

  /// Registers a typeface under its own family name (typographic family, name ID 16, when
  /// present) and, optionally, under `alias` too.
  void addTypeface(const Arc<Typeface>& typeface, std::string_view alias = {});

  /// Loads every face of a font file or collection (.ttf/.otf/.ttc/.otc) and registers them.
  /// The bytes are copied: `data` need not outlive the call. Returns the number of faces added.
  auto addFontData(std::span<const uint8_t> data, std::string_view alias = {}) -> size_t;
  /// Same for a file, which is mapped rather than read. `path` is UTF-8.
  auto addFontFile(std::string_view path, std::string_view alias = {}) -> size_t;

  /// Makes the fonts installed on the system available. No font file is opened by this: they
  /// are indexed the first time a family or a character is asked for that the application's own
  /// fonts do not have (or by getFamilyNames), and a face is loaded when it is matched. A family
  /// the application registered hides the system's family of the same name.
  /// Returns whether the system has any font directory.
  auto addSystemFonts() -> bool;

  /// Indexes every font file under `directory` (a UTF-8 path, searched recursively): the
  /// files are opened for their names, and a face is loaded when it is matched. Returns the
  /// number of faces indexed.
  auto addFontDirectory(std::string_view directory) -> size_t;

  /// Families tried, in order, for characters the requested families do not cover (after
  /// them, the platform defaults and finally every indexed face are tried).
  void setFallbackFamilies(std::vector<std::string> families);

  /// Family used when none of the requested families exist. Defaults to the platform UI font.
  void setDefaultFamily(std::string family);

  auto hasFamily(std::string_view family) const -> bool;
  auto getFamilyNames() const -> std::vector<std::string>;

  /// Best match for the families and the style. What the family lacks (a bold, an oblique) is
  /// not synthesized here: text laid out through a Paragraph gets that.
  auto matchTypeface(std::span<const std::string> families, FontStyle style) -> Arc<Typeface>;

  /// Typeface able to render `codepoint`, preferring `families`, then the fallback chain.
  auto matchCharacter(char32_t codepoint, std::span<const std::string> families, FontStyle style,
                      std::string_view locale = {}) -> Arc<Typeface>;

  /// Drops the match/fallback caches (they are rebuilt on demand).
  void clearCaches();
};

// ---------------------------------------------------------------------------------------------
// Styles
// ---------------------------------------------------------------------------------------------

enum class TextDecoration : uint8_t {
  None = 0,
  Underline = 1 << 0,
  Overline = 1 << 1,
  LineThrough = 1 << 2,
};

constexpr auto operator|(TextDecoration a, TextDecoration b) -> TextDecoration {
  return static_cast<TextDecoration>(static_cast<uint8_t>(a) | static_cast<uint8_t>(b));
}

constexpr auto operator&(TextDecoration a, TextDecoration b) -> bool {
  return (static_cast<uint8_t>(a) & static_cast<uint8_t>(b)) != 0;
}

enum class DecorationStyle : uint8_t {
  Solid,
  Double,
  Dotted,
  Dashed,
  Wavy,
};

struct REGFX_API TextShadow {
  Color color = ColorF(0, 0, 0, 0.5f);
  Point offset = {1, 1};
};

struct REGFX_API TextStyle {
  /// Text fill. `foreground.color` is the text color, gradients are supported.
  Paint foreground = {.color = RG_BLACK};
  /// Optional background rectangle painted behind the glyphs of this style.
  std::optional<Color> background;

  /// Families in order of preference, e.g. {"Inter", "Noto Sans Arabic"}.
  std::vector<std::string> font_families;
  float font_size = 14.0f;
  FontStyle font_style;
  FontMode font_mode = FontMode::Grayscale;
  FontHinting font_hinting = FontHinting::None;

  /// BCP 47 language tag ("en", "sr", "ja", "ar"...): selects localized glyph forms (locl),
  /// line-breaking tailoring and fallback preferences. Empty: inherited from the paragraph.
  std::string locale;

  std::vector<FontFeature> features;
  std::vector<FontVariation> variations;

  /// Extra space after each grapheme, in pixels. Disables optional ligatures like CSS does.
  /// Not applied to cursive scripts (Arabic, Syriac, N'Ko, Mongolian...) to keep them joined.
  float letter_spacing = 0.0f;
  /// Extra space added to every word separator, in pixels.
  float word_spacing = 0.0f;
  /// Line height as a multiple of the font size. 0 = the font's own ascent+descent+line gap.
  float height = 0.0f;
  /// Positive values raise the text (superscript-like), in pixels.
  float baseline_shift = 0.0f;

  TextDecoration decoration = TextDecoration::None;
  DecorationStyle decoration_style = DecorationStyle::Solid;
  /// Defaults to the foreground color.
  std::optional<Color> decoration_color;
  /// Multiplier for the font's own underline/strikeout thickness.
  float decoration_thickness = 1.0f;

  std::vector<TextShadow> shadows;
};

enum class TextAlign : uint8_t {
  Start,  // left in LTR paragraphs, right in RTL
  End,
  Left,
  Right,
  Center,
  Justify,
};

enum class TextDirection : uint8_t {
  /// Detected from the first strong character of each paragraph (UAX #9 P2/P3).
  Auto,
  LTR,
  RTL,
};

enum class LineBreakStrategy : uint8_t {
  /// First-fit, like most UI toolkits. O(n).
  Greedy,
  /// Minimum raggedness over the whole paragraph (Knuth-Plass style dynamic programming):
  /// avoids short lines and widows, like `text-wrap: pretty`.
  HighQuality,
  /// Same number of lines as greedy but with widths as even as possible (`text-wrap: balance`).
  /// Good for headings and captions.
  Balanced,
};

/// Optional hyphenation dictionary. Receives a word and fills UTF-8 offsets (relative to the
/// word) where a hyphen may be inserted. Soft hyphens (U+00AD) always work without it.
using Hyphenator = std::function<void(std::string_view word, std::string_view locale,
                                      std::vector<size_t>& break_offsets)>;

struct REGFX_API StrutStyle {
  bool enabled = false;
  /// Forces every line to at least this font's metrics.
  std::vector<std::string> font_families;
  float font_size = 14.0f;
  float height = 0.0f;
  /// When true, lines never grow beyond the strut.
  bool force_height = false;
};

struct REGFX_API ParagraphStyle {
  TextStyle text_style;
  TextAlign align = TextAlign::Start;
  TextDirection direction = TextDirection::Auto;
  LineBreakStrategy line_break = LineBreakStrategy::Greedy;

  /// 0 = unlimited.
  size_t max_lines = 0;
  /// Appended to the last visible line when text is cut by max_lines or a single line overflows.
  /// Shaped with the style of the truncated text. Empty = clip.
  std::string ellipsis;

  /// Distribute the extra line height evenly above and below the glyphs (CSS behaviour).
  /// When false, it all goes below. The font's own line gap follows the same rule, so with
  /// false the first baseline is exactly the font's ascent below the top.
  bool half_leading = true;
  /// Do not add the first line's leading on top / last line's leading at the bottom.
  bool trim_leading_top = false;
  bool trim_leading_bottom = false;

  /// Distance between tab stops in pixels. 0 = 8 spaces of the default font.
  float tab_width = 0.0f;
  /// Extra space between paragraphs separated by '\n'.
  float paragraph_spacing = 0.0f;

  /// Allow breaking inside a word when it does not fit on a line on its own (overflow-wrap).
  bool break_words = true;
  Hyphenator hyphenator;
  /// Glyph inserted at hyphenation points (U+2010 when the font has it, else '-').
  std::string hyphen = "‐";

  StrutStyle strut;
};

enum class PlaceholderAlignment : uint8_t {
  Baseline,
  AboveBaseline,
  BelowBaseline,
  Top,
  Bottom,
  Middle,
};

/// Inline box reserved in the text flow (icons, widgets, images...). Encoded as U+FFFC.
struct REGFX_API PlaceholderStyle {
  float width = 0.0f;
  float height = 0.0f;
  PlaceholderAlignment alignment = PlaceholderAlignment::Baseline;
  /// Distance from the top of the box to the baseline when alignment == Baseline.
  float baseline_offset = 0.0f;
};

// ---------------------------------------------------------------------------------------------
// Query results
// ---------------------------------------------------------------------------------------------

struct REGFX_API TextRange {
  size_t start = 0;
  size_t end = 0;

  constexpr auto empty() const -> bool { return start >= end; }
  constexpr auto size() const -> size_t { return end > start ? end - start : 0; }
  auto operator==(const TextRange&) const -> bool = default;
};

enum class TextAffinity : uint8_t {
  /// The position belongs to the character before it (end of a line).
  Upstream,
  /// The position belongs to the character after it.
  Downstream,
};

struct REGFX_API TextPosition {
  size_t offset = 0;
  TextAffinity affinity = TextAffinity::Downstream;
};

struct REGFX_API TextBox {
  Rect rect;
  TextDirection direction = TextDirection::LTR;
};

enum class RectHeightStyle : uint8_t {
  /// Tight bounds of the fonts used in the range.
  Tight,
  /// Full line height (selection highlight without gaps).
  Max,
  /// Like Max but the leading is split between lines above and below.
  IncludeLineSpacingMiddle,
};

enum class RectWidthStyle : uint8_t {
  Tight,
  /// Extends the selection to the line edges when it spans line breaks.
  Max,
};

struct REGFX_API LineMetrics {
  TextRange range;               // characters of the line, including trailing whitespace
  TextRange range_no_whitespace; // without trailing whitespace / line separator
  bool hard_break = false;       // ends with a mandatory break (newline)
  float ascent = 0.0f;           // positive, baseline to top
  float descent = 0.0f;          // positive, baseline to bottom
  float height = 0.0f;           // line box height (with leading)
  float width = 0.0f;            // advance width without trailing whitespace
  float left = 0.0f;             // x of the first glyph after alignment
  float top = 0.0f;              // y of the line box
  float baseline = 0.0f;         // y of the baseline
  size_t line_number = 0;
};

struct REGFX_API CaretInfo {
  Rect rect;                     // 1px wide caret rectangle (full line height)
  TextDirection direction = TextDirection::LTR;
  size_t line = 0;
};

/// A positioned run of glyphs sharing one font, used for custom rendering.
struct REGFX_API GlyphRunInfo {
  Font font;
  std::span<const uint32_t> glyphs;
  std::span<const Point> positions;  // baseline origin of each glyph, paragraph coordinates
  std::span<const uint32_t> clusters; // UTF-8 offset of the character each glyph comes from
  TextRange range;
  bool rtl = false;
  size_t style_index = 0;
};

// ---------------------------------------------------------------------------------------------
// Paragraph
// ---------------------------------------------------------------------------------------------

class ParagraphPrivate;
class ParagraphBuilderPrivate;

/// Shaped, itemized rich text. Call layout() with a width, then paint or query it.
/// Shaping happens once at build time; layout() only breaks lines and positions them.
class REGFX_API Paragraph {
private:
  friend class ParagraphBuilder;
  friend class ParagraphBuilderPrivate;
  ParagraphPrivate* pimpl;

  explicit Paragraph(ParagraphPrivate* pimpl);

public:
  ~Paragraph();

  Paragraph(const Paragraph&) = delete;
  auto operator=(const Paragraph&) -> Paragraph& = delete;

  /// Lays the text out into lines of at most `width` pixels (infinity = no wrapping).
  void layout(float width);

  /// Another paragraph of the same text, laid out at `width`: it shares this one's shaping, so
  /// nothing is itemized or shaped again and the cost is that of layout() alone. Each keeps its
  /// own layout and styles (updateForeground on one leaves the other as it was). The shaping
  /// they share is also a cache of what layouts need (hyphens, ellipses), so a paragraph and
  /// its clones are not to be laid out from two threads at once.
  auto clone(float width) const -> std::unique_ptr<Paragraph>;

  void paint(Canvas& canvas, Point offset) const;

  auto getText() const -> std::string_view;

  auto getMaxWidth() const -> float;          // width passed to layout()
  auto getHeight() const -> float;
  auto getLongestLine() const -> float;
  auto getMinIntrinsicWidth() const -> float; // widest unbreakable segment
  auto getMaxIntrinsicWidth() const -> float; // width needed to avoid wrapping
  auto getAlphabeticBaseline() const -> float;
  auto getIdeographicBaseline() const -> float;
  auto didExceedMaxLines() const -> bool;
  auto getLineCount() const -> size_t;
  auto getLineMetrics() const -> std::span<const LineMetrics>;
  /// Line index at a vertical position (clamped).
  auto getLineAt(float y) const -> size_t;
  /// Line index containing the offset.
  auto getLineForOffset(size_t offset, TextAffinity affinity = TextAffinity::Downstream) const -> size_t;

  /// Selection highlight rectangles in visual order.
  auto getRectsForRange(size_t start, size_t end,
                        RectHeightStyle height_style = RectHeightStyle::Max,
                        RectWidthStyle width_style = RectWidthStyle::Tight) const -> std::vector<TextBox>;
  auto getRectsForPlaceholders() const -> std::vector<TextBox>;

  /// Closest caret position to a point (bidi-aware, splits ligatures per grapheme).
  auto getPositionForPoint(Point point) const -> TextPosition;
  auto getCaret(size_t offset, TextAffinity affinity = TextAffinity::Downstream) const -> CaretInfo;

  /// Word (UAX #29) around the offset, for double-click selection.
  auto getWordBoundary(size_t offset) const -> TextRange;
  /// Grapheme cluster (UAX #29) navigation for caret movement and deletion.
  auto nextGraphemeOffset(size_t offset) const -> size_t;
  auto prevGraphemeOffset(size_t offset) const -> size_t;
  /// Logical caret movement in visual direction (left/right arrow keys in bidi text).
  auto moveVisually(size_t offset, bool to_right) const -> size_t;

  /// Positioned glyph runs of the current layout, in paint order.
  void visitGlyphRuns(const std::function<void(const GlyphRunInfo&)>& visitor) const;

  /// Restyles a range without reshaping: only paint attributes (foreground, background,
  /// decoration, shadows) of the given style index are replaced.
  void updateForeground(size_t style_index, const Paint& paint);
};

class ParagraphBuilderPrivate;

class REGFX_API ParagraphBuilder {
private:
  ParagraphBuilderPrivate* pimpl;

public:
  ParagraphBuilder(Arc<FontCollection> collection, ParagraphStyle style);
  ~ParagraphBuilder();

  ParagraphBuilder(const ParagraphBuilder&) = delete;
  auto operator=(const ParagraphBuilder&) -> ParagraphBuilder& = delete;

  /// Pushes a style used by the following text. Returns its style index.
  auto pushStyle(const TextStyle& style) -> size_t;
  void pop();
  auto peekStyle() const -> const TextStyle&;

  /// UTF-8, invalid sequences become U+FFFD.
  void addText(std::string_view text);
  void addText(std::u32string_view text);
  void addPlaceholder(const PlaceholderStyle& placeholder);

  /// Builds the paragraph (itemizes and shapes the text) and lays it out at `width`
  /// (infinity = no wrapping). The builder is reset afterwards and keeps its style for the next
  /// paragraph.
  auto build(float width = std::numeric_limits<float>::infinity()) & -> std::unique_ptr<Paragraph>;
  /// The same, for a builder that is done with: its style moves into the paragraph rather than
  /// being copied, which is most of what building a short label costs besides the shaping.
  /// The builder is not to be used again.
  auto build(float width = std::numeric_limits<float>::infinity()) && -> std::unique_ptr<Paragraph>;
};

// ---------------------------------------------------------------------------------------------
// Single-line shaping helper (what Canvas::drawText uses), cached across calls
// ---------------------------------------------------------------------------------------------

struct REGFX_API ShapedText {
  std::vector<uint32_t> glyphs;
  std::vector<Point> positions; // baseline origins
  std::vector<uint32_t> clusters;
  float width = 0.0f;
  float ascent = 0.0f;
  float descent = 0.0f;
};

/// Shapes one line with a single font: bidi-reordered, kerned, ligated, with OpenType features.
REGFX_API auto ShapeText(FontManager* manager, const Font& font, std::string_view utf8,
                         std::span<const FontFeature> features = {},
                         TextDirection direction = TextDirection::Auto,
                         std::string_view locale = {}) -> ShapedText;

} // namespace regfx
