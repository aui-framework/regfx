#pragma once

#include <regfx/text.hpp>

#include "shaper.hpp"

#include <functional>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

// FT_Library, without FreeType's headers.
using FT_Library = struct FT_LibraryRec_*;

namespace regfx::text {

/// Result of family matching: a typeface plus what has to be synthesized / set on its axes.
struct MatchedFace {
  Arc<Typeface> typeface;
  bool embolden = false;
  float skew_x = 0.0f;
  FontAxes axes;

  explicit operator bool() const { return typeface != nullptr; }
};

/// FontParams for a matched face at a size, with style variations and automatic optical size.
auto MakeFontParams(const MatchedFace& face, float size, FontMode mode,
                    std::span<const FontVariation> variations) -> FontParams;

} // namespace regfx::text

namespace regfx {

class FontCollectionPrivate {
public:
  struct Face {
    Arc<Typeface> typeface;      // null until loaded
    std::string path;            // lazy faces: the file, UTF-8
    uint32_t index = 0;          // of the face in its file
    std::string family;
    std::vector<std::string> aliases;
    FontStyle style;
    bool color = false;
    std::vector<VariationAxisInfo> axes;
    bool system = false;         // indexed by indexSystemFonts
    bool load_failed = false;
    bool coverage_ready = false;
    std::vector<std::pair<char32_t, char32_t>> coverage; // lazy faces, for the last-resort scan
  };

  struct Family {
    std::string name;
    std::vector<size_t> faces;
    bool system = false; // of system faces only; the application's take its place (see addFace)
  };

  explicit FontCollectionPrivate(FontManager* manager);
  ~FontCollectionPrivate();

  FontCollectionPrivate(const FontCollectionPrivate&) = delete;
  auto operator=(const FontCollectionPrivate&) -> FontCollectionPrivate& = delete;

  FontManager* manager;
  std::vector<Face> faces;
  std::unordered_map<std::string, Family> families; // key: lowercase name
  std::vector<std::string> fallback_families;
  std::string default_family;
  /// For indexing files and reading the coverage of faces that are not loaded; made on
  /// first use. The faces that are loaded belong to the manager's library.
  FT_Library scan_library = nullptr;
  bool system_fonts_added = false;
  /// The system fonts were added, and nothing has needed one of them yet.
  bool system_fonts_pending = false;

  /// Takes a string_view for a key, so that a lookup copies nothing (see findCached).
  struct KeyHash {
    using is_transparent = void;
    auto operator()(std::string_view key) const noexcept -> size_t { return std::hash<std::string_view> {}(key); }
  };
  using MatchCache = std::unordered_map<std::string, std::optional<text::MatchedFace>, KeyHash, std::equal_to<>>;
  MatchCache match_cache;
  MatchCache char_cache;
  /// Where the key of a match is put together; it keeps its capacity from one to the next.
  std::string key_scratch;

  /// The entry of `key_scratch` in `cache`, null when there is none.
  auto findCached(const MatchCache& cache) const -> const std::optional<text::MatchedFace>* {
    const auto it = cache.find(std::string_view(key_scratch));
    return it == cache.end() ? nullptr : &it->second;
  }

  auto addFace(Face face, std::string_view alias) -> size_t;
  auto registerTypeface(const Arc<Typeface>& typeface, std::string_view alias) -> size_t;
  /// Adds the faces of a font file (a UTF-8 path) without loading them. Returns how many.
  auto indexFile(std::string_view path, bool system) -> size_t;
  /// Indexes the system fonts if they were added and are not indexed yet.
  void indexSystemFonts();
  auto ensureLoaded(size_t face_index) -> bool;
  void ensureCoverage(size_t face_index);
  auto faceCovers(size_t face_index, char32_t cp) -> bool;

  /// Looks among the application's families first; one that is not there is what the system
  /// fonts are indexed for.
  auto findFamily(std::string_view name) -> const Family*;
  /// CSS Fonts 4 §5.2 font style matching inside one family.
  auto matchInFamily(const Family& family, FontStyle style) -> std::optional<text::MatchedFace>;
  auto match(std::span<const std::string> families, FontStyle style) -> text::MatchedFace;
  /// Faces able to render `cp`, preferred families first.
  auto matchChar(char32_t cp, std::span<const std::string> families, FontStyle style,
                 std::string_view locale, bool prefer_color) -> text::MatchedFace;

  auto expandGeneric(std::string_view family) const -> std::vector<std::string>;
  auto platformFallbacks(std::string_view locale) const -> std::vector<std::string>;
  auto makeMatched(size_t face_index, FontStyle style) -> text::MatchedFace;
};

/// Internal access to a collection's implementation for the text pipeline.
class FontCollectionAccess {
public:
  static auto get(const FontCollection& collection) -> FontCollectionPrivate* { return collection.pimpl; }
};

} // namespace regfx
