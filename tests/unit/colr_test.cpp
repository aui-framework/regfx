// COLR color glyphs (src/colr_paint.cpp) on the COLRv1 test font of googlefonts/color-fonts
// (tests/assets/test_glyphs-glyf_colr_1.ttf, Apache 2.0; its variable twin too): every paint,
// extend mode, composite mode, transform, clip and the text color.
//
// The expected pixels are those of support/colr_reference.hpp.

#include <regfx/backend.hpp>
#include <regfx/ftmgr.hpp>

#include <colr_paint.hpp>
#include <ftmgr_internal.hpp>

#include "support/check.hpp"
#include "support/colr_reference.hpp"

#include <hb-ot.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

using namespace regfx;

namespace {


using colr_reference::Sample;
using colr_reference::SAMPLES;
constexpr float SIZE = colr_reference::SIZE;
constexpr hb_color_t FOREGROUND = HB_COLOR(0x20, 0x80, 0xE0, 255); // BGRA: colr_reference::FOREGROUND

auto ReadFile(const std::string& path) -> std::vector<uint8_t> {
  std::ifstream in(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

struct TestFont {
  hb_face_t* face = nullptr;
  hb_font_t* font = nullptr;

  TestFont(const std::vector<uint8_t>& bytes, float size) {
    hb_blob_t* blob = hb_blob_create(reinterpret_cast<const char*>(bytes.data()), static_cast<unsigned>(bytes.size()),
                                     HB_MEMORY_MODE_READONLY, nullptr, nullptr);
    face = hb_face_create(blob, 0);
    hb_blob_destroy(blob);
    font = hb_font_create(face);
    const int scale = static_cast<int>(size * COLR_UNITS_PER_PIXEL);
    hb_font_set_scale(font, scale, scale);
  }
  ~TestFont() {
    hb_font_destroy(font);
    hb_face_destroy(face);
  }

  auto glyph(const char* name) const -> hb_codepoint_t {
    hb_codepoint_t g = 0;
    hb_font_get_glyph_from_name(font, name, -1, &g);
    return g;
  }
};

/// Premultiplied pixel of a rendered glyph at font units (x, y up) from the pen; 0 outside.
auto PixelAt(const ColrImage& image, int ux, int uy, uint8_t out[4]) {
  const int col = ux / 10 - image.left;
  const int row = image.top - uy / 10 - 1;
  std::fill(out, out + 4, 0);
  if (col < 0 || row < 0 || col >= static_cast<int>(image.width) || row >= static_cast<int>(image.height)) return;
  const uint8_t* p = &image.rgba[(static_cast<size_t>(row) * image.width + col) * 4];
  for (int c = 0; c < 3; ++c) out[c] = static_cast<uint8_t>((p[c] * p[3] + 127) / 255);
  out[3] = p[3];
}

void TestAgainstReference(FT_Library library, const std::vector<uint8_t>& bytes) {
  TestFont font(bytes, SIZE);
  std::string last;
  ColrImage image;
  for (const Sample& s : SAMPLES) {
    if (last != s.glyph) {
      last = s.glyph;
      const hb_codepoint_t g = font.glyph(s.glyph);
      CHECK_MSG(g != 0, "no glyph %s", s.glyph);
      CHECK_MSG(RenderColrGlyph(library, font.font, g, FOREGROUND, 4094, image), "%s did not render", s.glyph);
    }
    uint8_t got[4];
    PixelAt(image, s.x, s.y, got);
    int worst = 0;
    for (int c = 0; c < 4; ++c) worst = std::max(worst, std::abs(got[c] - s.rgba[c]));
    // 4: hb-cairo draws sweeps as mesh patches, which only approximate the arcs.
    CHECK_MSG(worst <= 4, "%s at (%d, %d): got %d,%d,%d,%d want %d,%d,%d,%d", s.glyph, s.x, s.y, got[0], got[1],
              got[2], got[3], s.rgba[0], s.rgba[1], s.rgba[2], s.rgba[3]);
  }
}

void TestEveryGlyph(FT_Library library, const std::vector<uint8_t>& bytes, const char* what) {
  TestFont font(bytes, 24.0f);
  int colr = 0;
  int painted = 0;
  for (unsigned g = 0; g < hb_face_get_glyph_count(font.face); ++g) {
    if (!HasColrGlyph(font.face, g)) continue;
    ++colr;
    ColrImage image;
    CHECK_MSG(RenderColrGlyph(library, font.font, g, FOREGROUND, 4094, image), "%s: glyph %u did not render", what, g);
    CHECK(image.rgba.size() == static_cast<size_t>(image.width) * image.height * 4);
    painted += image.width > 0 ? 1 : 0;
  }
  std::printf("%s: %d COLR glyphs, %d paint something\n", what, colr, painted);
  CHECK(colr > 150);
  CHECK(painted >= colr - 2); // composite_CLEAR / composite_DEST of nothing may be blank
}

void TestForeground(const std::vector<uint8_t>& bytes) {
  TestFont font(bytes, SIZE);
  CHECK(ColrUsesForeground(font.font, font.glyph("foreground_color_solid_alpha_1")));
  CHECK(ColrUsesForeground(font.font, font.glyph("foreground_color_sweep_alpha_0.3")));
  CHECK(!ColrUsesForeground(font.font, font.glyph("composite_SRC_OVER")));
  CHECK(!ColrUsesForeground(font.font, font.glyph("colored_circles_v0")));
  CHECK(HasColrGlyph(font.face, font.glyph("colored_circles_v0"))); // v0 layers
  CHECK(!HasColrGlyph(font.face, font.glyph("circle_r50")));        // a plain outline
}

/// A device whose textures are only descriptions: enough for the glyph atlas to place entries.
struct NullTexture final : Texture {
  TextureDesc desc;
  explicit NullTexture(TextureDesc d) : desc(std::move(d)) {}
  auto getDesc() const -> const TextureDesc& override { return desc; }
};

struct NullDevice final : Device {
  auto getBackendType() -> BackendType override { return BackendType::Vulkan; }
  auto getDeviceName() -> std::string override { return "null"; }
  auto getMemoryInfo() -> MemoryInfo override { return {256, 1}; }
  auto getGraphicsQueue() -> Queue* override { return nullptr; }
  auto createRenderProgram(RenderProgramDesc, ErrorCallback) -> Arc<Program> override { return nullptr; }
  auto createComputeProgram(ComputeProgramDesc, ErrorCallback) -> Arc<Program> override { return nullptr; }
  auto createRenderPipeline(RenderPipelineDesc) -> Arc<Pipeline> override { return nullptr; }
  auto createComputePipeline(ComputePipelineDesc) -> Arc<Pipeline> override { return nullptr; }
  auto createTexture(TextureDesc desc) -> Arc<Texture> override { return std::make_shared<NullTexture>(std::move(desc)); }
  auto createSampler(SamplerDesc) -> Arc<Sampler> override { return nullptr; }
  auto createBuffer(BufferDesc) -> Arc<Buffer> override { return nullptr; }
  auto createFence() -> Arc<Fence> override { return nullptr; }
  auto createCommandBuffer() -> Arc<CommandBuffer> override { return nullptr; }
  void waitForAllFences(std::span<Fence*>, uint64_t) override {}
};

/// What the font manager makes of them: color atlas glyphs, and a text color that only
/// changes the glyphs that use it.
void TestFontManager(const std::vector<uint8_t>& bytes) {
  FtLibrary library;
  NullDevice device;
  FontManager manager(&library, &device);
  const Arc<Typeface> face = manager.loadTypeface(bytes);
  CHECK(face != nullptr);
  if (!face) return;
  CHECK(face->isColor());
  TestFont names(bytes, SIZE);
  const uint32_t fg_glyph = names.glyph("foreground_color_solid_alpha_1");
  const uint32_t plain_glyph = names.glyph("composite_SRC_OVER");

  Font font(face, 32.0f);
  font.mode = FontMode::Color;
  const Glyph color = manager.getGlyphById(font, plain_glyph);
  CHECK(color.is_color);
  CHECK(color.atlas_mode == AtlasMode::ColorBitmap);
  CHECK(color.width > 0 && color.height > 0);

  font.mode = FontMode::Grayscale;
  const Glyph mono = manager.getGlyphById(font, plain_glyph);
  CHECK(!mono.is_color);

  font.mode = FontMode::Color;
  const hb_color_t red = ColrForeground(Color {1.0f, 0.0f, 0.0f, 1.0f});
  CHECK(red == HB_COLOR(0, 0, 255, 255));
  GlyphRunSource black_run(manager, font, 1.0f);
  const Glyph black_fg = black_run.glyph(fg_glyph, 0, 0);
  const Glyph black_plain = black_run.glyph(plain_glyph, 0, 0);
  GlyphRunSource red_run(manager, font, 1.0f, red);
  const Glyph red_fg = red_run.glyph(fg_glyph, 0, 0);
  const Glyph red_plain = red_run.glyph(plain_glyph, 0, 0);
  CHECK(red_fg.is_color && black_fg.is_color);
  CHECK(red_fg.atlas_slot != black_fg.atlas_slot || red_fg.atlas_page != black_fg.atlas_page);
  CHECK(red_plain.atlas_slot == black_plain.atlas_slot && red_plain.atlas_page == black_plain.atlas_page);
}

/// The variable font follows its axes: a rotation axis turns the glyph.
void TestVariations(FT_Library library, const std::vector<uint8_t>& bytes) {
  if (bytes.empty()) return;
  TestFont font(bytes, 48.0f);
  const hb_codepoint_t g = font.glyph("rotate_10_center_0_0");
  CHECK(g != 0);
  ColrImage plain;
  CHECK(RenderColrGlyph(library, font.font, g, FOREGROUND, 4094, plain));
  const hb_variation_t rota {HB_TAG('R', 'O', 'T', 'A'), 120.0f};
  hb_font_set_variations(font.font, &rota, 1);
  ColrImage turned;
  CHECK(RenderColrGlyph(library, font.font, g, FOREGROUND, 4094, turned));
  CHECK(turned.width > 0 && plain.width > 0);
  CHECK(turned.left != plain.left || turned.top != plain.top || turned.width != plain.width || turned.rgba != plain.rgba);
}

} // namespace

int main(int argc, char** argv) {
  const std::string dir = argc > 1 ? argv[1] : "tests/assets";
  const std::vector<uint8_t> bytes = ReadFile(dir + "/test_glyphs-glyf_colr_1.ttf");
  const std::vector<uint8_t> variable = ReadFile(dir + "/test_glyphs-glyf_colr_1_variable.ttf");
  if (bytes.empty()) {
    std::printf("cannot read %s/test_glyphs-glyf_colr_1.ttf\n", dir.c_str());
    return 1;
  }
  FT_Library library = nullptr;
  FT_Init_FreeType(&library);
  TestAgainstReference(library, bytes);
  TestEveryGlyph(library, bytes, "static");
  TestEveryGlyph(library, variable, "variable");
  TestForeground(bytes);
  TestVariations(library, variable);
  FT_Done_FreeType(library);
  TestFontManager(bytes);
  return regfx_test::finish();
}
