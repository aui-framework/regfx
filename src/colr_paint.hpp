#pragma once

// COLR color glyphs (v0 layers and the v1 paint graph) rendered on the CPU through the
// HarfBuzz paint API: FreeType 2.13 only draws COLRv0. Not part of the public API.

#include <ft2build.h>
#include FT_FREETYPE_H

#include <hb.h>

#include <cstdint>
#include <vector>

namespace regfx {

/// hb_font scale the renderer expects: COLR_UNITS_PER_PIXEL units per pixel of the glyph size.
inline constexpr int COLR_UNITS_PER_PIXEL = 64;

/// The text color the glyphs of a COLR font are rendered with when nothing else is asked for:
/// opaque black (hb_color_t is BGRA).
inline constexpr hb_color_t COLR_DEFAULT_FOREGROUND = HB_COLOR(0, 0, 0, 255);

/// Whether the face has a COLR color glyph for `glyph_id` (v1 paint graph or v0 layers).
auto HasColrGlyph(hb_face_t* face, uint32_t glyph_id) -> bool;

/// Whether the COLR glyph paints with the text color (palette entry 0xFFFF) anywhere, in a
/// solid fill or a gradient stop. Its pixels then depend on the foreground it is rendered with.
auto ColrUsesForeground(hb_font_t* font, uint32_t glyph_id) -> bool;

struct ColrImage {
  /// Pixels from the pen position to the first column, and from the baseline up to the first
  /// row (as FT_GlyphSlot::bitmap_left / bitmap_top).
  int32_t left = 0;
  int32_t top = 0;
  uint32_t width = 0;
  uint32_t height = 0;
  /// Straight (not premultiplied) RGBA8, sRGB, `width * 4` bytes a row.
  std::vector<uint8_t> rgba;
};

/// Renders a COLR glyph. `font` is scaled to COLR_UNITS_PER_PIXEL units a pixel and carries the
/// variations, synthetic bold and slant of the text. `foreground` is the text color (BGRA).
/// `max_extent` bounds the bitmap on either axis. False if the glyph has no COLR data or does
/// not fit; true with an empty image for a glyph that paints nothing.
auto RenderColrGlyph(FT_Library library, hb_font_t* font, uint32_t glyph_id, hb_color_t foreground,
                     uint32_t max_extent, ColrImage& out) -> bool;

} // namespace regfx
