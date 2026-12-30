// Typography tests: shaping, bidi, itemization, fallback, line breaking and hit testing.
// They need real fonts, so they use the fonts installed on the system and are skipped (exit 0)
// when none of the expected families exist.

#include <regfx/ftmgr.hpp>
#include <regfx/path.hpp>
#include <regfx/text.hpp>

#include "support/check.hpp"

#include <algorithm>
#include <chrono>
#include <limits>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <vector>

using namespace regfx;

static auto Build(const Arc<FontCollection>& fc, std::string_view text, ParagraphStyle ps = {},
                  float width = 1e9f) -> std::unique_ptr<Paragraph> {
  ParagraphBuilder b(fc, std::move(ps));
  b.addText(text);
  auto p = b.build();
  p->layout(width);
  return p;
}

static auto BaseStyle(std::vector<std::string> families, float size = 16.0f) -> ParagraphStyle {
  ParagraphStyle ps;
  ps.text_style.font_families = std::move(families);
  ps.text_style.font_size = size;
  return ps;
}

static auto CountTypefaces(const Paragraph& p) -> std::set<std::string> {
  std::set<std::string> names;
  p.visitGlyphRuns([&](const GlyphRunInfo& run) { names.insert(std::string(run.font.face->getFamilyName())); });
  return names;
}

// regfx_text_test --font <file>: how a font file is set at several sizes - the width of a sample
// with and without the font's own tracking (AAT `trak`), through ShapeText and through Paragraph.
static auto FontReport(const char* path) -> int {
  FILE* f = std::fopen(path, "rb");
  if (!f) {
    std::printf("cannot open %s\n", path);
    return 1;
  }
  std::vector<uint8_t> bytes;
  uint8_t chunk[65536];
  for (size_t n; (n = std::fread(chunk, 1, sizeof(chunk), f)) > 0;) {
    bytes.insert(bytes.end(), chunk, chunk + n);
  }
  std::fclose(f);

  FtLibrary library;
  FontManager manager(&library, nullptr);
  auto face = manager.loadTypeface(bytes);
  if (!face) {
    std::printf("cannot load %s\n", path);
    return 1;
  }
  std::printf("%s / %s, %u units per em\n", std::string(face->getFamilyName()).c_str(),
              std::string(face->getStyleName()).c_str(), face->getUnitsPerEm());
  for (const auto& axis : face->getVariationAxes()) {
    std::printf("  axis %c%c%c%c: %.1f .. %.1f, default %.1f\n", char(axis.tag >> 24), char(axis.tag >> 16),
                char(axis.tag >> 8), char(axis.tag), axis.min, axis.max, axis.def);
  }
  auto fc = FontCollection::Create(&manager);
  fc->addTypeface(face);
  const std::string family(face->getFamilyName());
  const char* sample = "Hamburgevons minimum";
  const FontFeature no_trak[] = {{CreateAxisTag("trak"), 0}};
  // `opsz` is what Paragraph sets by itself (CSS font-optical-sizing: auto); a bare Font keeps
  // the axis default unless Font::axes says otherwise.
  bool has_opsz = false;
  VariationAxisInfo opsz;
  for (const auto& axis : face->getVariationAxes()) {
    if (axis.tag == CreateAxisTag("opsz")) {
      has_opsz = true;
      opsz = axis;
    }
  }
  std::printf("  width of \"%s\":\n", sample);
  std::printf("  size   Font as is   Font + opsz   same, no trak   Paragraph   Paragraph, no trak\n");
  for (float size : {9.0f, 11.0f, 13.0f, 17.0f, 20.0f, 28.0f, 40.0f, 72.0f}) {
    Font font(face, size);
    Font sized = font;
    if (has_opsz) {
      sized.axes = {{opsz.tag, std::clamp(size, opsz.min, opsz.max)}};
    }
    ParagraphStyle plain = BaseStyle({family}, size);
    ParagraphStyle untracked = plain;
    untracked.text_style.features.push_back({CreateAxisTag("trak"), 0});
    std::printf("  %4.0f   %10.2f   %11.2f   %13.2f   %9.2f   %18.2f\n", size, ShapeText(&manager, font, sample).width,
                ShapeText(&manager, sized, sample).width, ShapeText(&manager, sized, sample, no_trak).width,
                Build(fc, sample, plain)->getMaxIntrinsicWidth(), Build(fc, sample, untracked)->getMaxIntrinsicWidth());
  }
  // A one-line label laid out at the width its own paragraph reports must not be cut: how
  // often it is, at the exact width and at that width snapped to a 1/64 px layout grid.
  int cut_exact = 0, cut_grid = 0, total = 0;
  float worst = 0.0f;
  for (const char* label : {"Hamburgevons minimum", "Now Playing", "Recently Added", "Settings", "A", "Wi-Fi  ",
                            "AV To. Ty, fi ffl", "Open Withâ¦", "12:34 / 1:02:03", "File name (copy 2).mov"}) {
    for (float size = 9.0f; size <= 40.0f; size += 0.5f) {
      ParagraphStyle style = BaseStyle({family}, size);
      style.max_lines = 1;
      style.ellipsis = "â¦";
      ParagraphBuilder builder(fc, style);
      builder.addText(label);
      auto p = builder.build();
      p->layout(std::numeric_limits<float>::infinity());
      const float intrinsic = p->getMaxIntrinsicWidth();
      const float longest = p->getLongestLine();
      worst = std::max(worst, std::abs(intrinsic - longest));
      ++total;
      p->layout(intrinsic);
      if (p->didExceedMaxLines() || p->getLongestLine() < longest - 0.01f) {
        ++cut_exact;
      }
      p->layout(std::round(intrinsic * 64.0f) / 64.0f);
      if (p->didExceedMaxLines() || p->getLongestLine() < longest - 0.01f) {
        ++cut_grid;
      }
    }
  }
  std::printf("  one-line labels at their own width: %d of %d cut (exact), %d cut (1/64 grid); intrinsic vs longest line differ by up to %.4f px\n",
              cut_exact, total, cut_grid, worst);
  return 0;
}

int main(int argc, char** argv) {
  if (argc > 2 && std::string(argv[1]) == "--font") return FontReport(argv[2]);
  FtLibrary library;
  FontManager manager(&library, nullptr);
  auto fc = FontCollection::Create(&manager);

  auto t0 = std::chrono::steady_clock::now();
  fc->addSystemFonts();
  const size_t system_families = fc->getFamilyNames().size(); // what makes it index them
  auto t1 = std::chrono::steady_clock::now();
  std::printf("indexed %zu system families in %.1f ms\n", system_families,
              std::chrono::duration<double, std::milli>(t1 - t0).count());

#if defined(_WIN32)
  const std::string latin = "Arial";
#elif defined(__APPLE__)
  const std::string latin = "Helvetica";
#else
  // Whichever of the usual ones the distribution has: with only one name the whole test was
  // skipped, without a word, wherever that font is not installed.
  std::string latin = "DejaVu Sans";
  for (const char* candidate : {"DejaVu Sans", "Liberation Sans", "Noto Sans", "Roboto", "Cantarell"}) {
    if (fc->hasFamily(candidate)) {
      latin = candidate;
      break;
    }
  }
#endif
  if (!fc->hasFamily(latin)) {
    std::printf("SKIP: family '%s' not installed\n", latin.c_str());
    return 0;
  }
  std::printf("latin family: %s\n", latin.c_str());

  // ---- lifetime ----
  // A typeface held past the library and manager it was loaded with (a registry destroyed at
  // exit, say) keeps FreeType alive: reading it and letting go of it must still work.
  std::printf("[lifetime]\n");
  {
    Arc<Typeface> orphan;
    {
      const auto source = fc->matchTypeface(std::vector<std::string> {latin}, {});
      CHECK(source);
      const auto data = source->getData();
      auto own_library = std::make_unique<FtLibrary>();
      auto own_manager = std::make_unique<FontManager>(own_library.get(), nullptr);
      orphan = own_manager->loadTypeface(data);
      CHECK(orphan);
      (void)own_manager->getGlyphPath(Font(orphan, 16.0f), orphan->getGlyphIndex(U'A'));
      // The library first: the manager has a share of it as well.
      own_library.reset();
      CHECK(own_manager->getFaceCount(data) >= 1);
      own_manager.reset();
    }
    CHECK(orphan->getGlyphIndex(U'A') != 0);
    CHECK(orphan->getUnitsPerEm() != 0);
    orphan.reset();
  }

  // ---- hostile text ----
  // A clone outlives the paragraph it was cloned from (it used to read that one's text), and
  // text made to be slow is laid out in linear time: each of these took seconds to minutes.
  std::printf("[hostile text]\n");
  {
    auto original = Build(fc, "Hello brave new world, \xd7\xa9\xd7\x9c\xd7\x95\xd7\x9d", BaseStyle({latin}), 200.0f);
    auto clone = original->clone(60.0f);
    original.reset();
    clone->layout(40.0f);
    const auto word = clone->getWordBoundary(8);
    CHECK(word.start <= 8 && word.end >= 8);
    CHECK(clone->getLineCount() > 1);
  }
  {
    const auto start = std::chrono::steady_clock::now();
    ParagraphStyle narrow = BaseStyle({latin});
    narrow.max_lines = 1;
    narrow.ellipsis = "\xe2\x80\xa6";
    std::string marks = "a";
    std::string hyphens;
    for (int i = 0; i < 60000; ++i) {
      marks += "\xcc\x81";     // U+0301
      hyphens += "a\xc2\xad";  // soft hyphen
    }
    CHECK(Build(fc, std::string(200000, '\n'), BaseStyle({latin}), 100.0f)->getLineCount() > 1000);
    CHECK(Build(fc, marks, narrow, 2.0f)->getLineCount() == 1);
    CHECK(Build(fc, hyphens, BaseStyle({latin}), 50.0f)->getLineCount() > 100);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    CHECK_MSG(seconds < 30.0, "adversarial text took %.1f s to lay out", seconds);
  }

  // ---- family matching ----
  std::printf("[matching]\n");
  {
    std::vector<std::string> fam = {latin};
    auto regular = fc->matchTypeface(fam, {});
    auto bold = fc->matchTypeface(fam, {.weight = FontWeight::Bold});
    auto italic = fc->matchTypeface(fam, {.slant = FontSlant::Italic});
    CHECK(regular && bold && italic);
    CHECK(regular->getStyle().weight == 400);
    CHECK(bold->getStyle().weight == 700);
    CHECK(italic->getStyle().slant == FontSlant::Italic);
    CHECK(fc->matchTypeface(std::vector<std::string> {"No Such Family", latin}, {})->getFamilyName() == latin);
    std::printf("  %s / %s / %s\n", std::string(regular->getStyleName()).c_str(),
                std::string(bold->getStyleName()).c_str(), std::string(italic->getStyleName()).c_str());
  }

  // ---- shaping: kerning ----
  std::printf("[kerning]\n");
  {
    auto ps = BaseStyle({latin}, 40.0f);
    auto av = Build(fc, "AV", ps);
    auto a = Build(fc, "A", ps);
    auto v = Build(fc, "V", ps);
    std::printf("  AV=%.2f A+V=%.2f\n", av->getMaxIntrinsicWidth(), a->getMaxIntrinsicWidth() + v->getMaxIntrinsicWidth());
    CHECK(av->getMaxIntrinsicWidth() < a->getMaxIntrinsicWidth() + v->getMaxIntrinsicWidth() - 0.5f);

    auto ps_nokern = ps;
    ps_nokern.text_style.features.push_back({MakeTag("kern"), 0});
    auto av_nokern = Build(fc, "AV", ps_nokern);
    CHECK(std::abs(av_nokern->getMaxIntrinsicWidth() - (a->getMaxIntrinsicWidth() + v->getMaxIntrinsicWidth())) < 0.05f);

    auto ps_spacing = ps;
    ps_spacing.text_style.letter_spacing = 10.0f;
    auto av_spaced = Build(fc, "AV", ps_spacing);
    CHECK(std::abs(av_spaced->getMaxIntrinsicWidth() - av->getMaxIntrinsicWidth() - 20.0f) < 0.05f);
  }

  // ---- graphemes ----
  std::printf("[graphemes]\n");
  {
    auto ps = BaseStyle({latin});
    // e + combining acute, family emoji (ZWJ sequence), flag (regional indicators)
    std::string text = "e\xCC\x81" "\xF0\x9F\x91\xA8\xE2\x80\x8D\xF0\x9F\x91\xA9\xE2\x80\x8D\xF0\x9F\x91\xA7" "\xF0\x9F\x87\xBA\xF0\x9F\x87\xA6" "x";
    auto p = Build(fc, text, ps);
    std::vector<size_t> stops;
    for (size_t o = 0; o < text.size(); o = p->nextGraphemeOffset(o)) {
      stops.push_back(o);
    }
    std::printf("  grapheme starts:");
    for (size_t s : stops) {
      std::printf(" %zu", s);
    }
    std::printf("\n");
    CHECK(stops.size() == 4);
    CHECK(p->prevGraphemeOffset(text.size()) == text.size() - 1);
    CHECK(p->prevGraphemeOffset(3) == 0);
  }

  // ---- fallback ----
  std::printf("[fallback]\n");
  {
    auto ps = BaseStyle({latin});
    auto p = Build(fc, "Hello \xE4\xBD\xA0\xE5\xA5\xBD \xF0\x9F\x98\x80 \xD0\x9F\xD1\x80\xD0\xB8\xD0\xB2\xD0\xB5\xD1\x82", ps);
    auto names = CountTypefaces(*p);
    std::printf("  families:");
    for (const auto& n : names) {
      std::printf(" [%s]", n.c_str());
    }
    std::printf("\n");
    CHECK(names.count(latin) == 1);
    CHECK(names.size() >= 3);
    bool emoji_color = false;
    p->visitGlyphRuns([&](const GlyphRunInfo& run) {
      if (run.range.start <= 14 && run.range.end > 14) {
        emoji_color = run.font.face->isColor();
      }
    });
    CHECK(emoji_color);
  }

  // ---- bidi ----
  std::printf("[bidi]\n");
  {
    auto ps = BaseStyle({latin});
    // "abc " + Hebrew "שלום" + " def"
    std::string text = "abc \xD7\xA9\xD7\x9C\xD7\x95\xD7\x9D def";
    auto p = Build(fc, text, ps);
    std::vector<GlyphRunInfo> runs;
    std::vector<float> run_x;
    p->visitGlyphRuns([&](const GlyphRunInfo& r) {
      runs.push_back(r);
      run_x.push_back(r.positions.empty() ? 0.0f : r.positions[0].x);
    });
    // Visual order: LTR "abc ", RTL Hebrew, then LTR " def" (the space after the Hebrew word is a
    // run of its own: it has the paragraph's level, not the Hebrew one).
    CHECK(runs.size() >= 3);
    if (runs.size() >= 3) {
      CHECK(!runs.front().rtl && !runs.back().rtl);
      size_t rtl_runs = 0;
      for (const auto& r : runs) {
        rtl_runs += r.rtl ? 1 : 0;
      }
      CHECK(rtl_runs == 1);
      for (size_t i = 0; i + 1 < run_x.size(); ++i) {
        CHECK(run_x[i] < run_x[i + 1]);
      }
    }
    // First Hebrew letter (logical) is the rightmost of the Hebrew word.
    auto r0 = p->getRectsForRange(4, 6);
    auto r3 = p->getRectsForRange(10, 12);
    CHECK(r0.size() == 1 && r3.size() == 1);
    if (r0.size() == 1 && r3.size() == 1) {
      CHECK(r0[0].direction == TextDirection::RTL);
      CHECK(r0[0].rect.min_x > r3[0].rect.min_x);
    }

    // RTL paragraph: right aligned by default (Start), Arabic shaped with joining forms.
    ParagraphStyle rtl = BaseStyle({latin});
    rtl.direction = TextDirection::Auto;
    std::string arabic = "\xD9\x85\xD8\xB1\xD8\xAD\xD8\xA8\xD8\xA7"; // مرحبا
    auto pa = Build(fc, arabic, rtl, 300.0f);
    CHECK(pa->getLineMetrics().size() == 1);
    if (!pa->getLineMetrics().empty()) {
      const auto& lm = pa->getLineMetrics()[0];
      std::printf("  arabic left=%.1f width=%.1f\n", lm.left, lm.width);
      CHECK(std::abs(lm.left + lm.width - 300.0f) < 0.5f);
    }
    // Joining: the medial/final forms differ from the isolated glyphs.
    std::vector<uint32_t> joined;
    pa->visitGlyphRuns([&](const GlyphRunInfo& r) { joined.assign(r.glyphs.begin(), r.glyphs.end()); });
    std::vector<uint32_t> isolated;
    for (size_t i = 0; i < arabic.size(); i += 2) {
      auto pi = Build(fc, arabic.substr(i, 2), rtl);
      pi->visitGlyphRuns([&](const GlyphRunInfo& r) { isolated.push_back(r.glyphs.empty() ? 0 : r.glyphs[0]); });
    }
    std::set<uint32_t> joined_set(joined.begin(), joined.end());
    size_t same = 0;
    for (uint32_t g : isolated) {
      same += joined_set.count(g);
    }
    std::printf("  arabic glyphs joined=%zu isolated-shared=%zu/%zu\n", joined.size(), same, isolated.size());
    CHECK(same < isolated.size());
  }

  // ---- line breaking ----
  std::printf("[line breaking]\n");
  const std::string lorem =
      "Typography is the art and technique of arranging type to make written language legible, readable "
      "and appealing when displayed. The arrangement of type involves selecting typefaces, point sizes, "
      "line lengths, line-spacing, and letter-spacing, and adjusting the space between pairs of letters.";
  {
    for (auto strategy : {LineBreakStrategy::Greedy, LineBreakStrategy::HighQuality, LineBreakStrategy::Balanced}) {
      auto ps = BaseStyle({latin});
      ps.line_break = strategy;
      auto p = Build(fc, lorem, ps, 240.0f);
      float worst = 0.0f;
      float shortest = 1e9f;
      auto lines = p->getLineMetrics();
      for (size_t i = 0; i < lines.size(); ++i) {
        worst = std::max(worst, lines[i].width);
        if (i + 1 < lines.size()) {
          shortest = std::min(shortest, lines[i].width);
        }
      }
      std::printf("  strategy %d: %zu lines, widest %.1f, shortest non-last %.1f, height %.1f\n",
                  static_cast<int>(strategy), lines.size(), worst, shortest, p->getHeight());
      CHECK(lines.size() > 3);
      CHECK(worst <= 240.0f + 0.01f);
      // Lines tile the text.
      for (size_t i = 0; i + 1 < lines.size(); ++i) {
        CHECK(lines[i].range.end == lines[i + 1].range.start);
      }
      CHECK(lines.back().range.end == lorem.size());
    }

    auto ps = BaseStyle({latin});
    ps.align = TextAlign::Justify;
    auto pj = Build(fc, lorem, ps, 240.0f);
    auto lines = pj->getLineMetrics();
    bool justified = true;
    for (size_t i = 0; i + 1 < lines.size(); ++i) {
      justified &= std::abs(lines[i].width - 240.0f) < 0.05f;
    }
    CHECK(justified);

    // Hard breaks and the trailing empty line.
    auto pn = Build(fc, "one\ntwo\n", BaseStyle({latin}), 500.0f);
    CHECK(pn->getLineCount() == 3);
    CHECK(pn->getLineMetrics()[0].hard_break);

    // Overflow-wrap inside a long word.
    auto pw = Build(fc, "Supercalifragilisticexpialidocious", BaseStyle({latin}), 80.0f);
    CHECK(pw->getLineCount() > 1);
    for (const auto& lm : pw->getLineMetrics()) {
      CHECK(lm.width <= 80.0f + 0.01f);
    }

    // With no width to align in, lines align with each other: in the longest of them.
    {
      auto pc_style = BaseStyle({latin});
      pc_style.align = TextAlign::Center;
      auto pc = Build(fc, "short\na much longer line\nmid one", pc_style, std::numeric_limits<float>::infinity());
      auto cl = pc->getLineMetrics();
      CHECK(cl.size() == 3);
      if (cl.size() == 3) {
        const float box = pc->getLongestLine();
        CHECK(std::abs(cl[1].left) < 0.01f);
        for (const auto& lm : cl) {
          CHECK(std::abs(lm.left + lm.width * 0.5f - box * 0.5f) < 0.01f);
        }
        // Glyphs are where the metrics say the line is.
        float first_x = 1e9f;
        pc->visitGlyphRuns([&](const GlyphRunInfo& run) {
          if (run.range.start == 0 && !run.positions.empty()) {
            first_x = run.positions.front().x;
          }
        });
        CHECK(std::abs(first_x - cl[0].left) < 2.0f);
      }
      pc_style.align = TextAlign::End;
      auto pe = Build(fc, "short\na much longer line", pc_style, std::numeric_limits<float>::infinity());
      auto el = pe->getLineMetrics();
      if (el.size() == 2) {
        CHECK(std::abs(el[0].left + el[0].width - pe->getLongestLine()) < 0.01f);
      }
    }

    // Soft hyphen: breaks there and shows a hyphen.
    auto psh = Build(fc, "hyphen\xC2\xAD" "ation", BaseStyle({latin}), 60.0f);
    std::printf("  soft hyphen lines: %zu\n", psh->getLineCount());
    CHECK(psh->getLineCount() == 2);
    if (psh->getLineCount() == 2) {
      CHECK(psh->getLineMetrics()[0].range.end == 8);
    }
  }

  // ---- max lines + ellipsis ----
  std::printf("[ellipsis]\n");
  {
    auto ps = BaseStyle({latin});
    ps.max_lines = 2;
    ps.ellipsis = "\xE2\x80\xA6";
    auto p = Build(fc, lorem, ps, 240.0f);
    CHECK(p->didExceedMaxLines());
    CHECK(p->getLineCount() == 2);
    float last_x = 0.0f;
    size_t last_cluster = 0;
    p->visitGlyphRuns([&](const GlyphRunInfo& r) {
      for (size_t i = 0; i < r.positions.size(); ++i) {
        if (r.positions[i].y > 20.0f && r.positions[i].x >= last_x) {
          last_x = r.positions[i].x;
          last_cluster = r.clusters[i];
        }
      }
    });
    std::printf("  line 2 width %.1f, last glyph x %.1f cluster %zu\n", p->getLineMetrics()[1].width, last_x, last_cluster);
    CHECK(p->getLineMetrics()[1].width <= 240.0f + 0.01f);
  }

  // ---- hit testing round trip ----
  std::printf("[hit testing]\n");
  {
    std::string text = "Hello \xD7\xA9\xD7\x9C\xD7\x95\xD7\x9D world, wrapped text here";
    auto p = Build(fc, text, BaseStyle({latin}), 120.0f);
    size_t ok = 0;
    size_t total = 0;
    for (size_t o = 0; o < text.size(); o = p->nextGraphemeOffset(o)) {
      CaretInfo caret = p->getCaret(o);
      Point center {caret.rect.min_x + (caret.direction == TextDirection::RTL ? -0.3f : 0.3f),
                    (caret.rect.min_y + caret.rect.max_y) * 0.5f};
      TextPosition pos = p->getPositionForPoint(center);
      ++total;
      if (pos.offset == o) {
        ++ok;
      } else {
        std::printf("  offset %zu -> caret x %.1f line %zu -> %zu\n", o, caret.rect.min_x, caret.line, pos.offset);
      }
    }
    std::printf("  round trips %zu/%zu\n", ok, total);
    CHECK(ok + 2 >= total); // bidi boundaries have two visual positions for one offset

    auto word = p->getWordBoundary(1);
    CHECK(word.start == 0 && word.end == 5);
  }

  // ---- placeholders and rich text ----
  std::printf("[rich text]\n");
  {
    ParagraphBuilder b(fc, BaseStyle({latin}));
    b.addText("Icon ");
    b.addPlaceholder({24.0f, 24.0f, PlaceholderAlignment::Middle});
    TextStyle bold;
    bold.font_families = {latin};
    bold.font_size = 16.0f;
    bold.font_style.weight = FontWeight::Bold;
    bold.decoration = TextDecoration::Underline;
    b.pushStyle(bold);
    b.addText(" bold");
    b.pop();
    b.addText(" end");
    auto p = b.build();
    p->layout(1000.0f);
    auto boxes = p->getRectsForPlaceholders();
    CHECK(boxes.size() == 1);
    if (!boxes.empty()) {
      std::printf("  placeholder at x=%.1f y=%.1f..%.1f, line height %.1f\n", boxes[0].rect.min_x,
                  boxes[0].rect.min_y, boxes[0].rect.max_y, p->getHeight());
      CHECK(boxes[0].rect.width() == 24.0f);
      CHECK(boxes[0].rect.min_y >= -0.01f && boxes[0].rect.max_y <= p->getHeight() + 0.01f);
    }
    std::set<uint16_t> weights;
    p->visitGlyphRuns([&](const GlyphRunInfo& r) { weights.insert(r.font.face->getStyle().weight); });
    CHECK(weights.count(400) && weights.count(700));
  }

  // ---- ShapeText / measureText ----
  std::printf("[shape text]\n");
  {
    auto face = fc->matchTypeface(std::vector<std::string> {latin}, {});
    Font font(face, 20.0f);
    TextMetrics m1 = manager.measureText(font, "Hello");
    TextMetrics m2 = manager.measureText(font, U"Hello");
    CHECK(m1.width > 0 && m1.width == m2.width);
    ShapedText st = ShapeText(&manager, font, "office");
    std::printf("  'office' glyphs=%zu width=%.2f\n", st.glyphs.size(), st.width);
    CHECK(!st.glyphs.empty());

    // One source of metrics: getFontMetrics, measureText and shaping agree.
    FontMetrics fm = manager.getFontMetrics(font);
    CHECK(fm.ascent > 0 && fm.descent < 0);
    CHECK(std::abs((fm.ascent - fm.descent) - (st.ascent + st.descent)) < 1e-3f);
    CHECK(std::abs(m1.height - (fm.ascent - fm.descent)) < 1e-3f);
  }

  // ---- Glyph outlines as paths ----
  std::printf("[glyph paths]\n");
  {
    auto face = fc->matchTypeface(std::vector<std::string> {latin}, {});
    Font font(face, 20.0f);
    ShapedText st = ShapeText(&manager, font, "Ho ");
    CHECK(st.glyphs.size() == 3);
    if (st.glyphs.size() == 3) {
      const uint32_t glyph_h = st.glyphs[0];
      Path h = manager.getGlyphPath(font, glyph_h);
      CHECK(!h.isEmpty());
      const Rect b = h.getTightBounds();
      FontMetrics fm = manager.getFontMetrics(font);
      std::printf("  'H' at 20px: x %.2f..%.2f y %.2f..%.2f (advance %.2f, ascent %.2f)\n", b.min_x, b.max_x, b.min_y,
                  b.max_y, st.positions[1].x, fm.ascent);
      // 'H' stands on the baseline (y down), inside its advance, below the ascent.
      CHECK(std::abs(b.max_y) < 0.5f);
      CHECK(b.min_y < -20.0f * 0.5f && b.min_y > -fm.ascent - 0.5f);
      CHECK(b.min_x > -0.5f && b.max_x < st.positions[1].x + 0.5f);
      // Cached: the same geometry comes back (so Canvas::drawPath reuses its tessellation).
      CHECK(manager.getGlyphPath(font, glyph_h).getGenerationId() == h.getGenerationId());
      // Blank glyph.
      CHECK(manager.getGlyphPath(font, st.glyphs[2]).isEmpty());
      // Outlines are unhinted: they scale linearly.
      const Rect b2 = manager.getGlyphPath(Font(face, 40.0f), glyph_h).getTightBounds();
      CHECK(std::abs(b2.min_y - 2.0f * b.min_y) < 0.05f && std::abs(b2.max_x - 2.0f * b.max_x) < 0.05f);
      // Synthetic bold widens, synthetic slant leans the top to the right.
      Font bold = font;
      bold.embolden = true;
      CHECK(manager.getGlyphPath(bold, glyph_h).getTightBounds().width() > b.width() + 0.5f);
      Font slanted = font;
      slanted.skew_x = 0.2f;
      const Rect bs = manager.getGlyphPath(slanted, glyph_h).getTightBounds();
      CHECK(bs.max_x > b.max_x + 1.0f && std::abs(bs.min_x - b.min_x) < 0.5f);
      // Run path: every glyph at its position.
      const Rect run = manager.getGlyphRunPath(font, st.glyphs, st.positions).getTightBounds();
      CHECK(run.min_x == b.min_x && run.max_x > st.positions[1].x && run.max_x < st.positions[2].x + 0.5f);
      // More sized instances than a typeface keeps: old ones are evicted and rebuilt on demand.
      bool all = true;
      for (int i = 0; i < 200; ++i) {
        all = all && !manager.getGlyphPath(Font(face, 10.0f + static_cast<float>(i) * 0.37f), glyph_h).isEmpty();
      }
      CHECK(all);
      const Rect again = manager.getGlyphPath(font, glyph_h).getTightBounds();
      CHECK(again.min_x == b.min_x && again.min_y == b.min_y && again.max_x == b.max_x && again.max_y == b.max_y);
    }
  }

  // ---- Automatic optical size ----
  // A font with an `opsz` axis is set at the optical size of its text size unless the axis is
  // given: the same result from a bare Font, from an explicit axis and from Paragraph, for
  // shaping and for outlines alike.
  std::printf("[optical size]\n");
  {
    Arc<Typeface> face;
    VariationAxisInfo opsz;
    for (const char* family : {"Segoe UI Variable", "Segoe UI Variable Text", "Sitka", "SF Pro", "Roboto Flex"}) {
      auto candidate = fc->matchTypeface(std::vector<std::string> {family}, {});
      if (!candidate || !fc->hasFamily(family)) continue;
      for (const auto& axis : candidate->getVariationAxes()) {
        if (axis.tag == CreateAxisTag("opsz") && axis.max > axis.min) {
          face = candidate;
          opsz = axis;
        }
      }
      if (face) break;
    }
    if (!face) {
      std::printf("  skipped: no installed font with an opsz axis\n");
    } else {
      const char* sample = "Hamburgevons minimum";
      // A size inside the axis range, away from its default, so the automatic value matters.
      const float size = std::abs(opsz.def - opsz.min) > std::abs(opsz.def - opsz.max) ? opsz.min : opsz.max;
      Font bare(face, size);
      Font same = bare;
      same.axes = {{opsz.tag, size}};
      Font other = bare;
      other.axes = {{opsz.tag, opsz.def}};
      const float w_bare = ShapeText(&manager, bare, sample).width;
      const float w_same = ShapeText(&manager, same, sample).width;
      const float w_other = ShapeText(&manager, other, sample).width;
      std::printf("  %s opsz %.0f..%.0f (default %.0f) at %.0f px: bare %.2f, opsz=size %.2f, opsz=default %.2f\n",
                  std::string(face->getFamilyName()).c_str(), opsz.min, opsz.max, opsz.def, size, w_bare, w_same, w_other);
      CHECK(w_bare == w_same);
      CHECK(w_bare != w_other);
      ShapedText st = ShapeText(&manager, bare, "m");
      if (!st.glyphs.empty()) {
        const Rect a = manager.getGlyphPath(bare, st.glyphs[0]).getTightBounds();
        const Rect b = manager.getGlyphPath(same, st.glyphs[0]).getTightBounds();
        CHECK(a.min_x == b.min_x && a.max_x == b.max_x && a.min_y == b.min_y);
      }
      auto p = Build(fc, sample, BaseStyle({std::string(face->getFamilyName())}, size));
      CHECK(std::abs(p->getMaxIntrinsicWidth() - w_bare) < 0.01f);
    }
  }

  // ---- Ellipsis keeps everything that fits ----
  // The cut is where the room ends, not at the last word that fits whole: a line that lost
  // "Soundtrack (Spotify)" to a word wrap still shows as much of it as there is room for.
  std::printf("[ellipsis fill]\n");
  {
    const char* label = "NFS Most Wanted 2012 Soundtrack  (Spotify)";
    const float size = 15.0f;
    for (size_t max_lines : {size_t(1), size_t(2)}) {
      ParagraphStyle style = BaseStyle({latin}, size);
      style.max_lines = max_lines;
      style.ellipsis = "\xE2\x80\xA6";
      ParagraphBuilder builder(fc, style);
      builder.addText(label);
      auto p = builder.build();
      const float intrinsic = p->getMaxIntrinsicWidth();
      float worst_gap = 0.0f;
      bool fits = true, cut = true;
      // From a third of the text up to just short of all of it (of half of it, on two lines).
      const float full = intrinsic / static_cast<float>(max_lines);
      for (float width = full * 0.35f; width < full * 0.9f; width += 1.7f) {
        p->layout(width);
        cut = cut && p->didExceedMaxLines() && p->getLineCount() == max_lines;
        const float last = p->getLineMetrics().empty() ? 0.0f : p->getLineMetrics().back().width;
        fits = fits && last <= width + 0.02f;
        worst_gap = std::max(worst_gap, width - last);
      }
      std::printf("  %zu line(s): largest unused room on the ellipsized line %.2f px (font size %.0f)\n", max_lines,
                  worst_gap, size);
      CHECK(cut);
      CHECK(fits);
      // Less than one wide glyph (plus the collapsed double space) is left over.
      CHECK(worst_gap < size * 1.2f);
    }
  }

  // ---- font files: bytes, and paths that the narrow encoding of the platform cannot spell ----
  std::printf("[font files]\n");
  {
    namespace fs = std::filesystem;
    const auto utf8 = [](const fs::path& path) {
      const std::u8string s = path.u8string();
      return std::string(s.begin(), s.end());
    };
    const Arc<Typeface> source = fc->matchTypeface(std::vector<std::string> {latin}, {});
    const std::span<const uint8_t> bytes = source->getData();
    CHECK(!bytes.empty());

    const uint32_t face_count = manager.getFaceCount(bytes);
    CHECK(face_count >= 1);
    CHECK(manager.getFaceCount({}) == 0);
    CHECK(manager.loadTypefaces(bytes).size() == face_count);
    CHECK(manager.loadTypeface(bytes.first(64)) == nullptr);
    const Arc<Typeface> copy = manager.loadTypeface(bytes);
    CHECK(copy && copy->getFamilyName() == source->getFamilyName() && copy->getData().data() != bytes.data());

    const fs::path dir = fs::temp_directory_path() / fs::path(u8"regfx_text_test_\u0448\u0440\u0438\u0444\u0442\u044b_\u5b57\u4f53");
    std::error_code ec;
    fs::create_directories(dir, ec);
    const fs::path file = dir / fs::path(u8"\u043b\u0430\u0442\u0438\u043d\u0438\u0446\u0430.ttf");
    {
      std::ofstream out(file, std::ios::binary);
      out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }
    {
      // Indexed lazily: the file is opened again when the family is matched.
      auto lazy = FontCollection::Create(&manager);
      CHECK(lazy->addFontDirectory(utf8(dir)) == face_count);
      CHECK(lazy->hasFamily(latin));
      const Arc<Typeface> matched = lazy->matchTypeface(std::vector<std::string> {latin}, {});
      CHECK(matched && matched->getFamilyName() == source->getFamilyName());
      CHECK(lazy->matchCharacter(U'a', std::vector<std::string> {latin}, {}) != nullptr);

      auto eager = FontCollection::Create(&manager);
      CHECK(eager->addFontFile(utf8(file), "Alias Of File") == face_count);
      CHECK(eager->hasFamily("alias of file"));
      CHECK(eager->addFontFile(utf8(dir / "missing.ttf")) == 0);

      // The system fonts wait until the application's own do not do: its family of a name the
      // system has too stays its own, before they are indexed and after, whichever came first.
      const std::vector<std::string> own = {latin};
      const Arc<Typeface> own_face = manager.loadTypeface(bytes);
      for (const bool system_first : {true, false}) {
        auto mixed = FontCollection::Create(&manager);
        if (system_first) {
          mixed->addSystemFonts();
          CHECK(mixed->getFamilyNames().size() == system_families);
        }
        mixed->addTypeface(own_face, "Only Here");
        if (!system_first) mixed->addSystemFonts();
        const FontStyle bold {.weight = 700};
        CHECK(mixed->matchTypeface(own, {}) == own_face);
        CHECK(mixed->matchTypeface(own, bold) == own_face);
        CHECK(mixed->matchCharacter(U'a', own, {}) == own_face);
        CHECK(mixed->getFamilyNames().size() >= system_families);
        mixed->clearCaches();
        CHECK(mixed->matchTypeface(own, bold) == own_face);
        // What it does not cover still comes from the system.
        const Arc<Typeface> theirs = fc->matchCharacter(U'\u4e2d', own, {});
        const Arc<Typeface> here = mixed->matchCharacter(U'\u4e2d', own, {});
        CHECK((theirs == nullptr) == (here == nullptr));
        if (theirs && here) CHECK(theirs->getFamilyName() == here->getFamilyName());
      }

      auto memory = FontCollection::Create(&manager);
      CHECK(memory->addFontData(bytes, "Alias Of Data") == face_count);
      CHECK(memory->hasFamily(" 'Alias of Data' "));
      CHECK(memory->addFontData(bytes.first(64)) == 0);
    }
    fs::remove_all(dir, ec); // the mappings are gone with the collections
  }

  return regfx_test::finish();
}
