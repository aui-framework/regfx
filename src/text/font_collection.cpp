#include "font_collection.hpp"

#include "unicode.hpp"

#include <ftmgr_internal.hpp>
#include <utf8_path.hpp>

#include <ft2build.h>
#include FT_FREETYPE_H

#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>

namespace regfx::text {

static auto HasAxis(const Typeface& typeface, AxisTag tag, VariationAxisInfo* out = nullptr) -> bool {
  for (const auto& axis : typeface.getVariationAxes()) {
    if (axis.tag == tag) {
      if (out) {
        *out = axis;
      }
      return true;
    }
  }
  return false;
}

auto MakeFontParams(const MatchedFace& face, float size, FontMode mode,
                    std::span<const FontVariation> variations) -> FontParams {
  FontParams p;
  p.typeface = face.typeface;
  p.size = size;
  p.mode = mode;
  p.embolden = face.embolden;
  p.skew_x = face.skew_x;
  p.axes = face.axes;
  for (const FontVariation& v : variations) {
    const auto it = std::ranges::find(p.axes, v.tag, &FontAxes::value_type::first);
    if (it != p.axes.end()) {
      it->second = v.value;
    } else {
      p.axes.emplace_back(v.tag, v.value);
    }
  }
  // CSS font-optical-sizing: auto.
  if (const FtTypeface* ft = AsFtTypeface(face.typeface.get())) {
    if (const float opsz = ft->autoOpticalSize(p.axes, size); opsz > 0.0f) {
      p.axes.emplace_back(CreateAxisTag("opsz"), opsz);
    }
  }
  // Only keep axes the face has, sorted, so equal params compare equal.
  if (face.typeface) {
    std::erase_if(p.axes, [&](const auto& a) { return !HasAxis(*face.typeface, a.first); });
  } else {
    p.axes.clear();
  }
  std::sort(p.axes.begin(), p.axes.end());
  return p;
}

static auto AsciiLower(char c) -> char {
  return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
}

static auto AsciiLower(std::string_view s) -> std::string {
  std::string out(s);
  for (char& c : out) {
    c = AsciiLower(c);
  }
  return out;
}

/// The lower-case FamilyKey of `name` appended to `out`: a family name without the spaces and
/// quotes of a CSS font-family list around it.
static void AppendFamilyKey(std::string& out, std::string_view name) {
  const auto is_padding = [](char c) { return c == ' ' || c == '"' || c == '\''; };
  while (!name.empty() && is_padding(name.back())) {
    name.remove_suffix(1);
  }
  while (!name.empty() && is_padding(name.front())) {
    name.remove_prefix(1);
  }
  for (const char c : name) {
    out += AsciiLower(c);
  }
}

/// What a family is looked up by (see AppendFamilyKey).
static auto FamilyKey(std::string_view name) -> std::string {
  std::string key;
  AppendFamilyKey(key, name);
  return key;
}

static auto IsTraditionalChinese(std::string_view locale) -> bool {
  const std::string l = AsciiLower(locale);
  for (const char* part : {"hant", "-tw", "-hk", "-mo", "_tw", "_hk"}) {
    if (l.find(part) != std::string::npos) return true;
  }
  return false;
}

/// `value` and a separator appended to a match key.
static void AppendKeyField(std::string& key, uint32_t value) {
  char digits[10];
  const auto result = std::to_chars(digits, digits + sizeof(digits), value);
  key.append(digits, result.ptr);
  key += '/';
}

/// The style and the families asked for appended to a match key. It is put together for every
/// style run of every paragraph, so it makes no strings of its own.
static void AppendMatchKey(std::string& key, FontStyle style, std::span<const std::string> families) {
  AppendKeyField(key, style.weight);
  AppendKeyField(key, std::bit_cast<uint32_t>(style.width)); // (exactly: 87 and 87.5 match different axis values)
  AppendKeyField(key, static_cast<uint32_t>(style.slant));
  for (const std::string& family : families) {
    key += '\x1f';
    AppendFamilyKey(key, family);
  }
}

} // namespace regfx::text

namespace regfx {

using namespace regfx::text;

// ---------------------------------------------------------------------------------------------
// FontCollectionPrivate
// ---------------------------------------------------------------------------------------------

FontCollectionPrivate::FontCollectionPrivate(FontManager* manager_in)
    : manager(manager_in) {
#if defined(_WIN32)
  default_family = "Segoe UI";
#elif defined(__APPLE__)
  default_family = "Helvetica Neue";
#else
  default_family = "Noto Sans";
#endif
}

FontCollectionPrivate::~FontCollectionPrivate() {
  if (scan_library) {
    FT_Done_FreeType(scan_library);
  }
}

auto FontCollectionPrivate::addFace(Face face, std::string_view alias) -> size_t {
  const size_t index = faces.size();
  const bool system = face.system;
  faces.push_back(std::move(face));
  const auto add_to_family = [&](std::string_view name) {
    if (name.empty()) return;
    Family& family = families[FamilyKey(name)];
    if (family.name.empty()) {
      family.name = name;
      family.system = system;
    } else if (family.system != system) {
      // A family of the application's own hides the system's of that name, as @font-face does:
      // what it matches must not depend on whether the system fonts have been indexed yet.
      if (system) return;
      family = {.name = std::string(name), .faces = {}, .system = false};
    }
    if (std::ranges::find(family.faces, index) == family.faces.end()) {
      family.faces.push_back(index);
    }
  };
  add_to_family(faces[index].family);
  for (const std::string& name : faces[index].aliases) {
    add_to_family(name);
  }
  add_to_family(alias);
  match_cache.clear();
  char_cache.clear();
  return index;
}

auto FontCollectionPrivate::registerTypeface(const Arc<Typeface>& typeface, std::string_view alias) -> size_t {
  auto* ft = AsFtTypeface(typeface.get());
  Face face;
  face.typeface = typeface;
  face.family = std::string(typeface->getFamilyName());
  if (ft) {
    face.aliases = ft->family_aliases;
  }
  face.style = typeface->getStyle();
  face.color = typeface->isColor();
  auto axes = typeface->getVariationAxes();
  face.axes.assign(axes.begin(), axes.end());
  return addFace(std::move(face), alias);
}

auto FontCollectionPrivate::indexFile(std::string_view path, bool system) -> size_t {
  if (!scan_library && FT_Init_FreeType(&scan_library) != 0) {
    scan_library = nullptr;
    return 0;
  }
  // Mapped, as it is when a face of it is loaded: FreeType opens files by their narrow name,
  // which on Windows is not UTF-8 and cannot name every file.
  const FontData file = OpenFontFile(path);
  if (!file) return 0;
  // The first face tells how many the file has: no separate probing open.
  size_t added = 0;
  uint32_t count = 1;
  for (uint32_t i = 0; i < count; ++i) {
    FtTypeface info; // only to read the names and the style; closes the face
    if (FT_New_Memory_Face(scan_library, file.bytes, static_cast<FT_Long>(file.size), static_cast<FT_Long>(i),
                           &info.ft_face) != 0) {
      if (i == 0) return 0;
      continue;
    }
    if (i == 0) {
      count = static_cast<uint32_t>(std::max<FT_Long>(info.ft_face->num_faces, 1));
    }
    if (FT_Select_Charmap(info.ft_face, FT_ENCODING_UNICODE) != 0) continue; // symbol fonts are no use as fallbacks
    info.readInfo();
    if (info.family_name.empty()) continue;
    Face face;
    face.path = path;
    face.system = system;
    face.index = i;
    face.family = info.family_name;
    face.aliases = info.family_aliases;
    face.style = info.style;
    face.color = info.color;
    face.axes = info.variation_axes;
    addFace(std::move(face), {});
    ++added;
  }
  return added;
}

auto FontCollectionPrivate::ensureLoaded(size_t face_index) -> bool {
  Face& face = faces[face_index];
  if (face.typeface) return true;
  if (face.load_failed || face.path.empty()) return false;
  // Faces of the same collection file share the bytes.
  for (const Face& other : faces) {
    if (other.typeface && other.path == face.path) {
      if (const FontData& shared = AsFtTypeface(other.typeface.get())->data) {
        face.typeface = FontManagerInternal::loadTypeface(*manager, shared, face.index);
        break;
      }
    }
  }
  if (!face.typeface) {
    // Mapped, not read: a fallback font is tens of megabytes of which a paragraph needs a
    // few tables and a handful of glyphs.
    face.typeface = FontManagerInternal::loadTypeface(*manager, OpenFontFile(face.path), face.index);
  }
  if (!face.typeface) {
    face.load_failed = true;
    return false;
  }
  return true;
}

void FontCollectionPrivate::ensureCoverage(size_t face_index) {
  Face& face = faces[face_index];
  if (face.coverage_ready) return;
  face.coverage_ready = true;
  // The cmap of a face that is not loaded is read through a face of the scan library, which
  // is closed again: the file is mapped for as long as that takes.
  FontData file;
  FT_Face scanned = nullptr;
  FT_Face ft = nullptr;
  if (face.typeface) {
    ft = AsFtTypeface(face.typeface.get())->ft_face;
  } else if (!face.path.empty() && scan_library) {
    file = OpenFontFile(face.path);
    if (!file || FT_New_Memory_Face(scan_library, file.bytes, static_cast<FT_Long>(file.size),
                                    static_cast<FT_Long>(face.index), &scanned) != 0) {
      return;
    }
    if (FT_Select_Charmap(scanned, FT_ENCODING_UNICODE) == 0) {
      ft = scanned;
    }
  }
  if (ft) {
    FT_UInt gindex = 0;
    for (FT_ULong cp = FT_Get_First_Char(ft, &gindex); gindex != 0; cp = FT_Get_Next_Char(ft, cp, &gindex)) {
      const auto c = static_cast<char32_t>(cp);
      if (!face.coverage.empty() && face.coverage.back().second + 1 == c) {
        face.coverage.back().second = c;
      } else {
        face.coverage.emplace_back(c, c);
      }
    }
  }
  if (scanned) {
    FT_Done_Face(scanned);
  }
}

auto FontCollectionPrivate::faceCovers(size_t face_index, char32_t cp) -> bool {
  Face& face = faces[face_index];
  if (face.typeface) return face.typeface->hasGlyph(cp);
  ensureCoverage(face_index);
  auto it = std::upper_bound(face.coverage.begin(), face.coverage.end(), cp,
                             [](char32_t v, const auto& r) { return v < r.first; });
  if (it == face.coverage.begin()) return false;
  --it;
  return cp <= it->second;
}

auto FontCollectionPrivate::findFamily(std::string_view name) -> const Family* {
  const std::string key = FamilyKey(name);
  auto it = families.find(key);
  if (it == families.end() && system_fonts_pending) {
    indexSystemFonts();
    it = families.find(key);
  }
  return it == families.end() ? nullptr : &it->second;
}

auto FontCollectionPrivate::expandGeneric(std::string_view family) const -> std::vector<std::string> {
  const std::string f = FamilyKey(family);
#if defined(_WIN32)
  if (f == "sans-serif" || f == "system-ui" || f == "ui-sans-serif") {
    return {"Segoe UI", "Arial"};
  }
  if (f == "serif" || f == "ui-serif") return {"Times New Roman", "Georgia", "Cambria"};
  if (f == "monospace" || f == "ui-monospace") return {"Cascadia Mono", "Consolas", "Courier New"};
  if (f == "cursive") return {"Segoe Script", "Comic Sans MS"};
  if (f == "fantasy") return {"Impact"};
  if (f == "emoji") return {"Segoe UI Emoji"};
  if (f == "math") return {"Cambria Math"};
#elif defined(__APPLE__)
  if (f == "sans-serif" || f == "system-ui" || f == "ui-sans-serif") {
    return {"SF Pro", "System Font", "Helvetica Neue", "Helvetica"};
  }
  if (f == "serif" || f == "ui-serif") return {"New York", "Times New Roman", "Times"};
  if (f == "monospace" || f == "ui-monospace") return {"SF Mono", "Menlo", "Monaco"};
  if (f == "cursive") return {"Snell Roundhand", "Apple Chancery"};
  if (f == "fantasy") return {"Papyrus"};
  if (f == "emoji") return {"Apple Color Emoji"};
  if (f == "math") return {"STIX Two Math"};
#else
  if (f == "sans-serif" || f == "system-ui" || f == "ui-sans-serif") {
    return {"Noto Sans", "DejaVu Sans", "Liberation Sans", "Cantarell", "Adwaita Sans"};
  }
  if (f == "serif" || f == "ui-serif") return {"Noto Serif", "DejaVu Serif", "Liberation Serif"};
  if (f == "monospace" || f == "ui-monospace") return {"Noto Sans Mono", "DejaVu Sans Mono", "Liberation Mono", "Adwaita Mono"};
  if (f == "cursive") return {"Comic Neue"};
  if (f == "fantasy") return {};
  if (f == "emoji") return {"Noto Color Emoji", "Twemoji", "JoyPixels"};
  if (f == "math") return {"Noto Sans Math", "STIX Two Math"};
#endif
  return {std::string(family)};
}

auto FontCollectionPrivate::platformFallbacks(std::string_view locale) const -> std::vector<std::string> {
  const std::string lang = LocaleLanguage(locale);
  std::vector<std::string> cjk;
#if defined(_WIN32)
  if (lang == "ja") {
    cjk = {"Yu Gothic UI", "Meiryo UI", "Yu Gothic", "Meiryo", "MS Gothic"};
  } else if (lang == "ko") {
    cjk = {"Malgun Gothic", "Gulim"};
  } else if (lang == "zh" && IsTraditionalChinese(locale)) {
    cjk = {"Microsoft JhengHei UI", "Microsoft JhengHei", "PMingLiU"};
  }
  cjk.insert(cjk.end(), {"Microsoft YaHei UI", "Microsoft YaHei", "SimSun", "Yu Gothic UI", "Malgun Gothic", "Microsoft JhengHei UI"});
  std::vector<std::string> list = {"Segoe UI", "Segoe UI Emoji", "Segoe UI Symbol", "Segoe UI Historic",
                                   "Nirmala UI", "Leelawadee UI", "Ebrima", "Gadugi", "Javanese Text",
                                   "Myanmar Text", "Mongolian Baiti", "Microsoft Himalaya", "Microsoft Yi Baiti",
                                   "Microsoft New Tai Lue", "Microsoft Tai Le", "Microsoft PhagsPa", "Sylfaen",
                                   "Cambria Math", "Segoe UI Variable", "Arial", "Tahoma", "Arial Unicode MS"};
#elif defined(__APPLE__)
  if (lang == "ja") {
    cjk = {"Hiragino Sans", "Hiragino Kaku Gothic ProN"};
  } else if (lang == "ko") {
    cjk = {"Apple SD Gothic Neo"};
  } else if (lang == "zh" && IsTraditionalChinese(locale)) {
    cjk = {"PingFang TC", "PingFang HK"};
  }
  cjk.insert(cjk.end(), {"PingFang SC", "Hiragino Sans", "Apple SD Gothic Neo", "PingFang TC"});
  std::vector<std::string> list = {"Helvetica Neue", "Apple Color Emoji", "Geeza Pro", "Kohinoor Devanagari",
                                   "Kohinoor Bangla", "Thonburi", "Lao Sangam MN", "Khmer Sangam MN",
                                   "Myanmar Sangam MN", "Noto Sans Myanmar", "Kailasa", "Euphemia UCAS",
                                   "Apple Symbols", "STIX Two Math", "Arial Unicode MS", "Menlo", "Lucida Grande"};
#else
  if (lang == "ja") {
    cjk = {"Noto Sans CJK JP", "Noto Sans JP", "IPAGothic"};
  } else if (lang == "ko") {
    cjk = {"Noto Sans CJK KR", "Noto Sans KR", "NanumGothic"};
  } else if (lang == "zh" && IsTraditionalChinese(locale)) {
    cjk = {"Noto Sans CJK TC", "Noto Sans TC"};
  }
  cjk.insert(cjk.end(), {"Noto Sans CJK SC", "Noto Sans SC", "WenQuanYi Micro Hei", "Noto Sans CJK JP", "Noto Sans CJK KR"});
  std::vector<std::string> list = {"Noto Sans", "DejaVu Sans", "Noto Color Emoji", "Noto Sans Arabic",
                                   "Noto Naskh Arabic", "Noto Sans Hebrew", "Noto Sans Devanagari",
                                   "Noto Sans Bengali", "Noto Sans Tamil", "Noto Sans Thai", "Noto Sans Georgian",
                                   "Noto Sans Armenian", "Noto Sans Ethiopic", "Noto Sans Symbols",
                                   "Noto Sans Symbols 2", "Noto Sans Math", "Liberation Sans", "FreeSans",
                                   "Unifont"};
#endif
  // Put CJK right after the UI font: it covers punctuation used by the locale.
  list.insert(list.begin() + 1, cjk.begin(), cjk.end());
  return list;
}

auto FontCollectionPrivate::makeMatched(size_t face_index, FontStyle style) -> MatchedFace {
  MatchedFace m;
  if (!ensureLoaded(face_index)) return m;
  const Face& face = faces[face_index];
  m.typeface = face.typeface;

  auto find_axis = [&](AxisTag tag) -> const VariationAxisInfo* {
    for (const auto& a : face.axes) {
      if (a.tag == tag) return &a;
    }
    return nullptr;
  };

  float effective_weight = face.style.weight;
  if (const auto* wght = find_axis(CreateAxisTag("wght"))) {
    float w = std::clamp(static_cast<float>(style.weight), wght->min, wght->max);
    m.axes.emplace_back(wght->tag, w);
    effective_weight = w;
  }
  if (const auto* wdth = find_axis(CreateAxisTag("wdth"))) {
    m.axes.emplace_back(wdth->tag, std::clamp(style.width, wdth->min, wdth->max));
  }
  bool slanted = face.style.slant != FontSlant::Upright;
  if (style.slant != FontSlant::Upright && !slanted) {
    const auto* ital = find_axis(CreateAxisTag("ital"));
    const auto* slnt = find_axis(CreateAxisTag("slnt"));
    if (ital && style.slant == FontSlant::Italic && ital->max >= 1.0f) {
      m.axes.emplace_back(ital->tag, 1.0f);
      slanted = true;
    } else if (slnt && slnt->min < 0.0f) {
      // OpenType slnt is counter-clockwise: negative leans right. CSS oblique default is 14deg.
      m.axes.emplace_back(slnt->tag, std::max(slnt->min, -14.0f));
      slanted = true;
    } else if (ital && ital->max >= 1.0f) {
      m.axes.emplace_back(ital->tag, 1.0f);
      slanted = true;
    }
  }
  if (style.slant != FontSlant::Upright && !slanted) {
    m.skew_x = 0.2f; // ~11.3deg like browsers' synthetic oblique
  }
  if (style.weight >= 600 && effective_weight <= 500 && style.weight - effective_weight >= 200) {
    m.embolden = true;
  }
  std::sort(m.axes.begin(), m.axes.end());
  return m;
}

auto FontCollectionPrivate::matchInFamily(const Family& family, FontStyle style) -> std::optional<MatchedFace> {
  if (family.faces.empty()) return std::nullopt;

  struct Candidate {
    size_t index;
    float wlo, whi; // weight range
    float dlo, dhi; // width range
    bool upright, italic, oblique;
  };
  std::vector<Candidate> cands;
  for (size_t idx : family.faces) {
    const Face& f = faces[idx];
    if (f.load_failed) continue;
    const auto weight = static_cast<float>(f.style.weight);
    Candidate c {idx, weight, weight, f.style.width, f.style.width,
                 f.style.slant == FontSlant::Upright, f.style.slant == FontSlant::Italic,
                 f.style.slant == FontSlant::Oblique};
    for (const auto& a : f.axes) {
      if (a.tag == CreateAxisTag("wght")) {
        c.wlo = a.min;
        c.whi = a.max;
      } else if (a.tag == CreateAxisTag("wdth")) {
        c.dlo = a.min;
        c.dhi = a.max;
      } else if (a.tag == CreateAxisTag("ital") && a.max >= 1.0f) {
        c.italic = true;
        if (a.min <= 0.0f) {
          c.upright = c.upright || f.style.slant == FontSlant::Upright;
        }
      } else if (a.tag == CreateAxisTag("slnt") && a.min < 0.0f) {
        c.oblique = true;
      }
    }
    cands.push_back(c);
  }
  if (cands.empty()) return std::nullopt;

  // 1. font-stretch
  const float d = style.width;
  auto width_score = [&](const Candidate& c) -> float {
    if (d >= c.dlo && d <= c.dhi) return 0.0f;
    if (d <= 100.0f) {
      return c.dhi < d ? 1.0f + (d - c.dhi) : 1000.0f + (c.dlo - d);
    }
    return c.dlo > d ? 1.0f + (c.dlo - d) : 1000.0f + (d - c.dhi);
  };
  float best = std::numeric_limits<float>::max();
  for (const auto& c : cands) {
    best = std::min(best, width_score(c));
  }
  std::erase_if(cands, [&](const Candidate& c) { return width_score(c) != best; });

  // 2. font-style
  auto slant_score = [&](const Candidate& c) -> int {
    switch (style.slant) {
      case FontSlant::Italic: return c.italic ? 0 : (c.oblique ? 1 : 2);
      case FontSlant::Oblique: return c.oblique ? 0 : (c.italic ? 1 : 2);
      default: return c.upright ? 0 : (c.oblique ? 1 : 2);
    }
  };
  int best_slant = 3;
  for (const auto& c : cands) {
    best_slant = std::min(best_slant, slant_score(c));
  }
  std::erase_if(cands, [&](const Candidate& c) { return slant_score(c) != best_slant; });

  // 3. font-weight
  const float w = style.weight;
  auto weight_score = [&](const Candidate& c) -> float {
    if (w >= c.wlo && w <= c.whi) return 0.0f;
    if (w >= 400.0f && w <= 500.0f) {
      if (c.wlo > w && c.wlo <= 500.0f) return 1.0f + (c.wlo - w);
      if (c.whi < w) return 1000.0f + (w - c.whi);
      return 2000.0f + (c.wlo - w);
    }
    if (w < 400.0f) {
      return c.whi < w ? 1.0f + (w - c.whi) : 1000.0f + (c.wlo - w);
    }
    return c.wlo > w ? 1.0f + (c.wlo - w) : 1000.0f + (w - c.whi);
  };
  const Candidate* chosen = nullptr;
  float best_weight = std::numeric_limits<float>::max();
  for (const auto& c : cands) {
    float s = weight_score(c);
    if (s < best_weight) {
      best_weight = s;
      chosen = &c;
    }
  }
  if (!chosen) return std::nullopt;
  MatchedFace m = makeMatched(chosen->index, style);
  if (!m) return std::nullopt;
  return m;
}

auto FontCollectionPrivate::match(std::span<const std::string> requested, FontStyle style) -> MatchedFace {
  key_scratch.clear();
  AppendMatchKey(key_scratch, style, requested);
  if (const auto* hit = findCached(match_cache)) return hit->value_or(MatchedFace {});
  const std::string key = key_scratch; // what follows may put other keys together in the scratch

  std::optional<MatchedFace> result;
  auto try_family = [&](std::string_view name) {
    for (const auto& expanded : expandGeneric(name)) {
      if (const Family* fam = findFamily(expanded)) {
        result = matchInFamily(*fam, style);
        if (result) return true;
      }
    }
    return false;
  };
  bool found = false;
  for (const auto& f : requested) {
    if (try_family(f)) {
      found = true;
      break;
    }
  }
  if (!found && !default_family.empty()) {
    found = try_family(default_family);
  }
  if (!found) {
    found = try_family("sans-serif");
  }
  if (!found) {
    for (const auto& fb : fallback_families) {
      if (try_family(fb)) {
        found = true;
        break;
      }
    }
  }
  if (!found) {
    // Anything at all: prefer a non-color face with Latin coverage.
    indexSystemFonts();
    for (size_t i = 0; i < faces.size() && !found; ++i) {
      if (faces[i].color || faces[i].load_failed) continue;
      if (!faceCovers(i, 'a')) continue;
      if (const Family* fam = findFamily(faces[i].family)) {
        found = try_family(fam->name);
      }
    }
    for (size_t i = 0; i < faces.size() && !found; ++i) {
      if (const Family* fam = findFamily(faces[i].family)) {
        found = try_family(fam->name);
      }
    }
  }
  match_cache[key] = result;
  return result ? *result : MatchedFace {};
}

auto FontCollectionPrivate::matchChar(char32_t cp, std::span<const std::string> requested, FontStyle style,
                                      std::string_view locale, bool prefer_color) -> MatchedFace {
  key_scratch.clear();
  AppendKeyField(key_scratch, static_cast<uint32_t>(cp));
  key_scratch += LocaleLanguage(locale);
  if (IsTraditionalChinese(locale)) {
    key_scratch += 'T';
  }
  if (prefer_color) {
    key_scratch += 'C';
  }
  key_scratch += '/';
  AppendMatchKey(key_scratch, style, requested);
  if (const auto* hit = findCached(char_cache)) return hit->value_or(MatchedFace {});
  const std::string key = key_scratch; // what follows may put other keys together in the scratch

  std::vector<std::string> order;
  for (const auto& f : requested) {
    for (auto& e : expandGeneric(f)) {
      order.push_back(std::move(e));
    }
  }
  for (const auto& f : fallback_families) {
    order.push_back(f);
  }
  if (!default_family.empty()) {
    order.push_back(default_family);
  }
  for (auto& f : platformFallbacks(locale)) {
    order.push_back(std::move(f));
  }

  std::optional<MatchedFace> result;
  std::optional<MatchedFace> non_color;
  auto consider = [&](const MatchedFace& m) -> bool {
    if (!m.typeface->hasGlyph(cp)) return false;
    if (prefer_color && !m.typeface->isColor()) {
      if (!non_color) {
        non_color = m;
      }
      return false;
    }
    result = m;
    return true;
  };

  std::vector<const Family*> visited;
  for (const auto& name : order) {
    const Family* fam = findFamily(name);
    if (!fam || std::ranges::find(visited, fam) != visited.end()) continue;
    visited.push_back(fam);
    // Check coverage before loading the face: lazy faces only open their cmap.
    const bool covered = std::ranges::any_of(fam->faces, [&](size_t idx) {
      return !faces[idx].load_failed && faceCovers(idx, cp);
    });
    if (!covered) continue;
    if (auto m = matchInFamily(*fam, style); m && consider(*m)) break;
  }

  if (!result) {
    // Last resort: every face there is.
    indexSystemFonts();
    for (size_t i = 0; i < faces.size() && !result; ++i) {
      const Face& f = faces[i];
      if (f.load_failed) continue;
      if (prefer_color && !f.color && non_color) continue;
      if (!faceCovers(i, cp)) continue;
      const Family* fam = findFamily(f.family);
      if (!fam || std::ranges::find(visited, fam) != visited.end()) continue;
      visited.push_back(fam);
      if (auto m = matchInFamily(*fam, style); m && consider(*m)) break;
    }
  }
  if (!result && non_color) {
    result = std::move(non_color);
  }
  char_cache[key] = result;
  return result ? *result : MatchedFace {};
}

// ---------------------------------------------------------------------------------------------
// FontCollection
// ---------------------------------------------------------------------------------------------

FontCollection::FontCollection(FontManager* manager)
    : pimpl(new FontCollectionPrivate(manager)) {}

FontCollection::~FontCollection() {
  delete pimpl;
}

auto FontCollection::Create(FontManager* manager) -> Arc<FontCollection> {
  return Arc<FontCollection>(new FontCollection(manager));
}

auto FontCollection::getFontManager() const -> FontManager* {
  return pimpl->manager;
}

void FontCollection::addTypeface(const Arc<Typeface>& typeface, std::string_view alias) {
  if (!typeface) return;
  pimpl->registerTypeface(typeface, alias);
}

auto FontCollection::addFontData(std::span<const uint8_t> data, std::string_view alias) -> size_t {
  const auto typefaces = pimpl->manager->loadTypefaces(data);
  for (const auto& typeface : typefaces) {
    pimpl->registerTypeface(typeface, alias);
  }
  return typefaces.size();
}

auto FontCollection::addFontFile(std::string_view path, std::string_view alias) -> size_t {
  // Every face of the file shares one mapping of it.
  const FontData data = OpenFontFile(path);
  if (!data) return 0;
  const uint32_t count = pimpl->manager->getFaceCount(data.span());
  size_t added = 0;
  for (uint32_t i = 0; i < count; ++i) {
    if (auto typeface = FontManagerInternal::loadTypeface(*pimpl->manager, data, i)) {
      pimpl->registerTypeface(typeface, alias);
      ++added;
    }
  }
  return added;
}

namespace {

namespace fs = std::filesystem;

auto IsFontFile(const fs::path& path) -> bool {
  const std::string ext = AsciiLower(PathUtf8(path.extension()));
  return ext == ".ttf" || ext == ".otf" || ext == ".ttc" || ext == ".otc";
}

/// Indexes every font file under `root`, in the order of their paths (which face of a family
/// is found first must not depend on the order a directory happens to be listed in).
auto IndexDirectory(FontCollectionPrivate& collection, const fs::path& root, bool system) -> size_t {
  std::error_code ec;
  if (!fs::is_directory(root, ec)) return 0;
  std::vector<std::string> paths;
  for (auto it = fs::recursive_directory_iterator(root, fs::directory_options::skip_permission_denied, ec);
       !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
    if (it->is_regular_file(ec) && IsFontFile(it->path())) {
      paths.push_back(PathUtf8(it->path()));
    }
  }
  std::ranges::sort(paths);
  size_t added = 0;
  for (const std::string& path : paths) {
    added += collection.indexFile(path, system);
  }
  return added;
}

/// An environment variable that holds a path; empty if it is not set.
auto EnvPath(const char* name) -> fs::path {
#if defined(_WIN32)
  // The wide environment: a profile directory need not fit the ANSI code page.
  const std::wstring wide_name(name, name + std::strlen(name));
  const wchar_t* value = _wgetenv(wide_name.c_str());
#else
  const char* value = std::getenv(name);
#endif
  return value ? fs::path(value) : fs::path();
}

/// Where the system keeps its fonts, and the user theirs.
auto SystemFontDirs() -> std::vector<fs::path> {
  std::vector<fs::path> dirs;
#if defined(_WIN32)
  const fs::path windir = EnvPath("WINDIR");
  dirs.push_back((windir.empty() ? fs::path("C:\\Windows") : windir) / "Fonts");
  if (const fs::path local = EnvPath("LOCALAPPDATA"); !local.empty()) {
    dirs.push_back(local / "Microsoft" / "Windows" / "Fonts");
  }
#elif defined(__APPLE__)
  dirs = {"/System/Library/Fonts", "/Library/Fonts"};
  if (const fs::path home = EnvPath("HOME"); !home.empty()) {
    dirs.push_back(home / "Library" / "Fonts");
  }
#else
  dirs = {"/usr/share/fonts", "/usr/local/share/fonts"};
  const fs::path home = EnvPath("HOME");
  if (const fs::path xdg = EnvPath("XDG_DATA_HOME"); !xdg.empty()) {
    dirs.push_back(xdg / "fonts");
  } else if (!home.empty()) {
    dirs.push_back(home / ".local" / "share" / "fonts");
  }
  if (!home.empty()) {
    dirs.push_back(home / ".fonts");
  }
#endif
  return dirs;
}

} // namespace

void FontCollectionPrivate::indexSystemFonts() {
  if (!system_fonts_pending) return;
  system_fonts_pending = false;
  for (const fs::path& dir : SystemFontDirs()) {
    IndexDirectory(*this, dir, true);
  }
}

auto FontCollection::addFontDirectory(std::string_view directory) -> size_t {
  return IndexDirectory(*pimpl, Utf8Path(directory), false);
}

auto FontCollection::addSystemFonts() -> bool {
  std::error_code ec;
  const bool any = std::ranges::any_of(SystemFontDirs(), [&](const fs::path& dir) { return fs::is_directory(dir, ec); });
  if (any && !pimpl->system_fonts_added) {
    pimpl->system_fonts_added = true;
    pimpl->system_fonts_pending = true;
    clearCaches(); // what nothing was found for may be there now
  }
  return any;
}

void FontCollection::setFallbackFamilies(std::vector<std::string> families) {
  pimpl->fallback_families = std::move(families);
  clearCaches();
}

void FontCollection::setDefaultFamily(std::string family) {
  pimpl->default_family = std::move(family);
  clearCaches();
}

auto FontCollection::hasFamily(std::string_view family) const -> bool {
  return pimpl->findFamily(family) != nullptr;
}

auto FontCollection::getFamilyNames() const -> std::vector<std::string> {
  pimpl->indexSystemFonts();
  std::vector<std::string> names;
  names.reserve(pimpl->families.size());
  for (const auto& [key, fam] : pimpl->families) {
    names.push_back(fam.name);
  }
  std::sort(names.begin(), names.end());
  names.erase(std::unique(names.begin(), names.end()), names.end());
  return names;
}

auto FontCollection::matchTypeface(std::span<const std::string> families, FontStyle style) -> Arc<Typeface> {
  return pimpl->match(families, style).typeface;
}

auto FontCollection::matchCharacter(char32_t codepoint, std::span<const std::string> families, FontStyle style,
                                    std::string_view locale) -> Arc<Typeface> {
  bool color = IsEmojiPresentation(codepoint);
  return pimpl->matchChar(codepoint, families, style, locale, color).typeface;
}

void FontCollection::clearCaches() {
  pimpl->match_cache.clear();
  pimpl->char_cache.clear();
}

} // namespace regfx
