# regfx

regfx (rewidget graphics) is a GPU 2D vector renderer for user interfaces, written in C++20.

It has two layers:

- a small, safe **RHI** over Vulkan, Direct3D 12, Metal, OpenGL / OpenGL ES / WebGL 2 and WebGPU:
  command buffers, render / blit / compute passes and precompiled shaders. It looks like WebGPU
  without runtime shader compilation and covers what this project needs, nothing more;
- **`Context`** and **`Canvas`**: a Skia-like drawing API (shapes, paths, clips, layers and
  effects, images, text) with the caches and fonts behind it.

On top of these come rich text layout without ICU (`regfx/text.hpp`), a GPU video renderer
(`regfx/video.hpp`) and an optional Dear ImGui backend.

Every primitive is one instanced quad whose geometry is evaluated analytically in the fragment
shader: no tessellation, no stencil-and-cover, no MSAA. [PAPER.md](PAPER.md) describes the
techniques, [ROADMAP.md](ROADMAP.md) what is planned.

> **Status:** version 0.0.1. The API and the shader bundle format are not stable yet, and the
> repository has no license file.

## Contents

- [Features](#features)
- [Backends](#backends)
- [Quick start](#quick-start)
- [Using regfx in a project](#using-regfx-in-a-project)
- [Threading, lifetime and untrusted input](#threading-lifetime-and-untrusted-input)
- [Typography](#typography)
- [Video](#video)
- [Building](#building)
- [Shaders](#shaders)
- [Testing](#testing)

## Features

| Area | What |
|------|------|
| Shapes | Rects, rounded rects, circles, strokes and borders as signed-distance shapes with anisotropic anti-aliasing; CSS box shadows in closed form, one pass |
| Paths | Fills, strokes and dashes with sparse-tile analytic coverage, path clips |
| Paint | Solid colours, linear / radial gradients, Porter-Duff blend modes, colour filters, colour spaces; HDR output (scRGB, PQ, HLG) with SDR white at a reference level and HDR pictures tone mapped into the output's headroom (`SurfaceProps::hdr_headroom`, `Canvas::limitHeadroom`) |
| Layers | `saveLayer` with alpha, blend mode, blur, morphology and runtime effects |
| Images | Raster images, rects, rounded rects, nine-patch, tiling, sampling options |
| SVG | Documents drawn as GPU paths (`SvgRendering::Paths`, the default) or rasterized by lunasvg |
| Text | HarfBuzz shaping, bidi, font fallback, paragraphs, hit testing; a glyph atlas with Skia's text gamma, outlines for transformed and large text |
| Video | Decode, scale, tone / gamut mapping, dithering for SDR and HDR sources |
| ImGui | `imgui/imgui_impl_regfx.h` (`-DREGFX_IMGUI=ON`) |

## Backends

| Backend | Minimum | CMake option | Default |
|---------|---------|--------------|---------|
| Vulkan | 1.0 | `REGFX_GPU_VULKAN` | Linux |
| Direct3D | 12 (SM6) | `REGFX_GPU_D3D12` | Windows |
| Metal | 1.0 | `REGFX_GPU_METAL` | Apple |
| OpenGL / OpenGL ES / WebGL | 3.3 / 3.0 / 2.0 | `REGFX_GPU_OPENGL` | on |
| WebGPU | `webgpu.h`: Dawn, wgpu-native, Emscripten's `emdawnwebgpu` | `REGFX_GPU_WEBGPU` | off |

The OpenGL backend records commands on our side before the driver does, to behave like the
command buffers of the other backends; that is its overhead.

`prebuilt/` has no Metal shaders at the moment: build them on a Mac (see [Shaders](#shaders))
before using the Metal backend.

### WebGPU

With `-DREGFX_GPU_WEBGPU=ON` CMake looks for an implementation in this order: Emscripten
(`--use-port=emdawnwebgpu`), a target named by `REGFX_WEBGPU_TARGET`, a wgpu-native release
unpacked at `REGFX_WGPU_NATIVE_DIR` (with `include/webgpu/webgpu.h` and `lib/`), then
`find_package(Dawn)`.

The application creates the instance, adapter and device itself
(`WebGPUDevice::RecommendedFeatures` lists the optional features regfx uses) and passes them in
`WebGPUInitInfo`. With wgpu-native set `poll` to `wgpuDevicePoll`: its callbacks only run when
the device is polled.

## Quick start

Build the library, the SDL3 example and the tests (see [Building](#building) for the
prerequisites):

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
```

```bash
cmake --build build
```

`regfx_sdl3_example [--vulkan|--d3d12|--metal|--gles]` shows the effects, typography and SVG
demos; `--video` shows the video renderer, `--svg FILE` opens the SVG path viewer
([example/README.md](example/README.md)).

A frame, with a device made by one of the `regfx/backend_*.hpp` headers
(`VKDevice::Create`, `WebGPUDevice::Create`, ...):

```cpp
#include <regfx/canvas.hpp>
#include <regfx/context.hpp>

// Once. `load` returns the bytes of "<backend>/NAME.rgsh" (see "Shaders of an application").
std::unique_ptr<regfx::Context> context(regfx::Context::Create(device));
context->createObjects({nullptr, load}, {nullptr, on_error});
context->setFontManager(&font_manager);        // for text

auto cmd = device->createCommandBuffer();
auto fence = device->createFence();
regfx::Canvas canvas;
canvas.setContext(context.get());

// Every frame.
canvas.setSurface(target);                     // an Arc<Texture>: a swapchain image or your own
canvas.clearColor({0.1f, 0.1f, 0.12f, 1.0f});

regfx::Paint paint;
paint.color = {0.9f, 0.3f, 0.25f, 1.0f};
canvas.drawRect(paint, regfx::Rect::MakeXYWH(20, 20, 200, 120));

regfx::Path path;
path.moveTo(260, 20);
path.lineTo(460, 40);
path.quadTo(500, 200, 300, 180);
path.close();
canvas.drawPath(paint, path);
canvas.drawText(paint, font, {20, 180}, "Hello");

cmd->reset();
cmd->begin();
canvas.encodeCommands(cmd.get());
cmd->end();
device->getGraphicsQueue()->submit(cmd.get(), fence.get());
fence->wait();                                 // or keep two frames in flight
fence->reset();

canvas.reset();
context->resetTransientsBuffers();
context->processEvents();
```

[tests/support/compare_scenes.hpp](tests/support/compare_scenes.hpp) is a complete offscreen
version of this, [example/](example) one with a window and a swapchain per backend.

## Using regfx in a project

As a subdirectory or as an installed package; either way the target is `regfx::regfx`:

```cmake
find_package(regfx CONFIG REQUIRED)        # or add_subdirectory(regfx)
target_link_libraries(app PRIVATE regfx::regfx)
```

`BUILD_SHARED_LIBS=ON` builds a shared library with hidden visibility: only `REGFX_API`
symbols are exported. A static regfx needs its dependencies (lunasvg, SheenBidi,
FreeType, HarfBuzz) findable by the consumer.

| Option | Default | |
|--------|---------|-|
| `REGFX_VIDEO` | on | `regfx::video` |
| `REGFX_IMGUI` | off | the Dear ImGui backend |
| `REGFX_COMPILER` | off | `rgshader`, the shader compiler (needs DXC) |
| `REGFX_EXAMPLES`, `REGFX_TESTS`, `REGFX_INSTALL` | on when top-level | example, tests, install rules |
| `REGFX_PNG` | on | FreeType with libpng and zlib, for the color bitmaps of sbix and CBDT emoji fonts (Apple Color Emoji, Noto Color Emoji) |
| `REGFX_ENABLE_TRACY` | off | Tracy CPU zones |
| `REGFX_GPU_TRACE` | off | per-pass GPU times (Direct3D 12, Vulkan), switched on at run time by the `REGFX_GPU_TRACE` environment variable |

### Shaders of an application

`Resources` is asked for `<backend>/NAME.rgsh`, then for `NAME.rgsh`. An installed regfx has the
shaders of the backends it is built with in `regfx_SHADER_DIR/<backend>/`, and lists those
backends in `regfx_SHADER_BACKENDS`: an application bundles them and nothing else.

## Threading, lifetime and untrusted input

regfx has no locks of its own around its caches; these are the rules the code relies on.

- A `Context` and every `Canvas` that draws with it belong to one thread at a time. Use one
  recording `Canvas` per `Context` per frame, and encode a recording once, in the frame it was
  recorded in (before `Context::resetTransientsBuffers()`).
- Text and fonts (`FontManager`, `FontCollection`, `Typeface`, `ParagraphBuilder`, `Paragraph`,
  `ShapeText`, `measureText`) share process-wide shaping caches: call them from one thread at a
  time, whatever objects they are called on.
- A `Path` may be copied to and drawn from other threads; do not change one while another thread
  uses it.
- Destroy `video::Renderer`, drawables, images and the `Context` before the device.
  `Context::~Context` waits for the GPU; the device does not wait for objects that outlive it.
  A `Canvas` may outlive its `Context`: it drops its recording and draws nothing until it is
  given another one. An SVG drawable does not draw into a canvas of another context.
- On Vulkan a command buffer or a fence may be released right after `submit`: their GPU objects
  are destroyed once the queue is done with them.
- Backend binding numbers are below 32, and the ranges given to the RHI
  (`Buffer::copyHostBuffer`, the copies of a blit pass, uniform ranges) must be inside their
  resources. On Vulkan a call that breaks this is dropped; on the other backends a bind or a
  `copyHostBuffer` is dropped and the rest is only checked in debug builds.
- Shader bundles (`.rgsh`) are verified before use; fonts and SVG are parsed by FreeType,
  HarfBuzz and lunasvg. For untrusted fonts and documents keep those dependencies up to date,
  and bound the size of what you accept (text length, path complexity, image dimensions).

## Typography

`#include <regfx/text.hpp>`: Unicode-correct rich text **without ICU**.

| Stage | Implementation |
|-------|----------------|
| Shaping | HarfBuzz (built-in UCD tables): GSUB/GPOS, kerning, ligatures, marks, Indic/Arabic/Thai/... shapers, OpenType features, variable fonts, synthetic bold/slant |
| Bidi | SheenBidi, UAX #9 with per-line reordering (L1/L2), mirroring by HarfBuzz |
| Itemization | UAX #24 script runs, style spans, bidi levels, per-grapheme font fallback (emoji presentation prefers color fonts, VS15/VS16 honored) |
| Segmentation | libunibreak: UAX #14 line breaks (CJK tailoring by locale), UAX #29 graphemes and words |
| Fonts | `FontCollection`: CSS Fonts 4 matching (stretch, style, weight), automatic `wght`/`wdth`/`slnt`/`ital`/`opsz` axes, synthetic bold/oblique, lazy system font index, localized family names, .ttc collections |
| Layout | Greedy, minimum-raggedness (Knuth-Plass style) and balanced line breaking, soft hyphens + pluggable hyphenator, overflow-wrap, start/end/left/right/center/justify (inter-word, inter-character for CJK/Thai), tabs, hanging trailing whitespace, line height/half-leading, strut, max lines + ellipsis, inline placeholders |
| Paint | Glyphs by id through the glyph atlas (subpixel positioning, color emoji incl. scaled CBDT strikes), backgrounds, shadows, solid/double/dotted/dashed/wavy decorations |
| Queries | Hit testing, carets, selection rects (bidi-aware, ligatures split per grapheme), word boundaries, grapheme and visual caret movement, line metrics |

```cpp
auto fonts = regfx::FontCollection::Create(font_manager);
fonts->addSystemFonts();                        // no file is opened until your own fonts lack something

regfx::ParagraphStyle ps;
ps.text_style.font_families = {"Inter", "sans-serif"};
ps.text_style.font_size = 16;
ps.align = regfx::TextAlign::Justify;
ps.line_break = regfx::LineBreakStrategy::HighQuality;

regfx::ParagraphBuilder builder(fonts, ps);
builder.addText("Hello, ");
regfx::TextStyle bold = ps.text_style;
bold.font_style.weight = regfx::FontWeight::Bold;
builder.pushStyle(bold);
builder.addText("مرحبا 😀");
builder.pop();
auto paragraph = builder.build();               // itemizes + shapes once

paragraph->layout(400);                         // cheap, call on every resize
canvas.drawParagraph(*paragraph, {20, 20});
```

`Canvas::drawText` shapes with HarfBuzz too (single font, cached), and `Canvas::drawGlyphs`
draws glyph ids from any external shaper. `regfx_text_test` covers matching, kerning,
graphemes, fallback, bidi, Arabic joining, all line-breaking strategies, justification, ellipsis
and hit testing using the system fonts. The SDL3 example shows a typography panel (`--no-text-demo` hides it).

### Glyph rendering

Upright text is drawn from the glyph atlas: unhinted grayscale FreeType bitmaps at the device
size, positioned on quarter pixels on both axes, so text scales linearly and moves smoothly.
`Font::hinting` (`TextStyle::font_hinting`) can be set to `FontHinting::Slight`, vertical-only grid
fitting that makes small static text crisper without changing advances; it snaps baselines to
whole pixels, so do not use it for text that is panned, zoomed or animated.

Glyph coverage gets Skia's text gamma / contrast correction (its "preblend", evaluated
exactly per pixel in `font_alpha.frag.hlsl`), so text has the weight it has in Skia and Chrome on
both light and dark backgrounds. With `REGFX_SKIA_DIR` set, `regfx_skia_text_ref` draws the same
sheet as `regfx_effects_gm --scene text_contrast` and `tests/reference/text_contrast_compare.py` reports the
difference (black-on-white and white-on-black match within 0.5/255 on average).

Rotated, skewed, anisotropically scaled, stroked (`PaintStyle::Stroke`) and very large text is
drawn from glyph outlines by the path renderer instead, as is everything with
`FontMode::Path` (experimental). The outlines are available directly:

```cpp
Path glyph = font_manager->getGlyphPath(font, glyph_id); // pixels at font.size, y down, baseline origin
Path run = font_manager->getGlyphRunPath(font, glyphs, positions); // e.g. ShapeText() output
canvas.drawPath(paint, run);
```

`regfx_effects_gm --scene text` renders a text quality sheet (`text.png`).

### Text pipeline

Each stage owns its output and only reads the previous ones (`src/text/paragraph_impl.hpp`):

| Stage | File | Runs | Produces |
|-------|------|------|----------|
| content | `paragraph_builder.cpp` | `addText` | text, styles, style spans, placeholders |
| shaping | `paragraph_shaping.cpp` | once per `build()` | per-byte Unicode flags, bidi levels, font runs, glyphs, advance prefix sums, break opportunities |
| line breaking | `line_breaker.cpp` | per `layout()` | line ranges; pure function of the opportunities, every width query is O(1) |
| layout | `paragraph_layout.cpp` | per new width | fragments, positioned glyphs, caret boxes, background and decoration ops |
| paint, queries | `paragraph_paint.cpp`, `paragraph.cpp` | per frame / event | draw calls, hit tests, carets, selection rectangles |

Glyphs live in flat structure-of-arrays buffers (`GlyphBuffer`); runs, fragments and lines are
index ranges into them, so a relayout reuses its buffers and paint passes spans straight to
`Canvas::drawGlyphs`. Lines copy their glyphs from the shaped runs by binary search and reshape
only edges HarfBuzz marks unsafe to break. Sized HarfBuzz fonts (`ShapingFont`) are shared
through an O(1) LRU cache, and `layout()` with an unchanged width returns immediately.

`regfx_text_bench` (built with `REGFX_TESTS`) measures it. Release, clang, 132 KB rich Latin text:

| | time |
|-|-|
| build (itemize + shape) | 15.8 ms |
| layout, greedy / high quality / balanced | 2.3 / 2.8 / 2.6 ms |
| 1000 × getPositionForPoint / getCaret | 0.10 / 0.06 ms |
| 1000 × getRectsForRange | 0.24 ms |

## Video

`#include <regfx/video.hpp>`: GPU video renderer, a libplacebo replacement built on the regfx RHI
(`REGFX_VIDEO=ON`, default). Shaders are precompiled uber-shaders driven by uniforms and
CPU-generated lookup textures, so it runs on every backend including OpenGL 3.3 / GLES 3.0.

| Pass | Features |
|------|----------|
| decode | 1-4 planes (NV12, P010, P016, I420, I422, I444, RGBA), 8-16 bit MSB/LSB containers, chroma siting, chroma upscaling, BT.601/709/240M/2020-NCL/2020-CL, YCgCo, ICtCp, limited/full range, alpha |
| peak detect | HDR only: 8x8 block reductions, temporal smoothing, scene change detection |
| scale | Separable polyphase (Lanczos, Spline16/36/64, Mitchell, Catmull-Rom, Robidoux) or polar EWA (Lanczos, LanczosSharp, Lanczos4Sharpest, Robidoux, RobidouxSharp, Hann), anti-ringing, linear/sigmoid/nonlinear light |
| output | Primaries conversion with Bradford adaptation, tone mapping in ICtCp (Spline, BT.2390, BT.2446a, Reinhard, Mobius, Hable, Linear, Clip, inverse), gamut mapping (Perceptual, Relative, Desaturate, Clip, Highlight), target transfer, ordered dithering |

Transfers: BT.1886, sRGB, linear, gamma 1.8-2.8, ProPhoto, ST 428, PQ, HLG, V-Log, S-Log1/2.
Linear light is normalized to SDR reference white (1.0 == 203 nits).

```cpp
auto* video = regfx::video::Renderer::Create(context, resources);

regfx::video::Frame frame;
regfx::video::layout::semiPlanar420(frame, luma_tex, chroma_tex);
frame.color = regfx::video::ColorSpace::HDR10();
frame.color.hdr.max_cll = 1000.0f;

regfx::video::Target target;
target.texture = swapchain_texture;
target.rect = {x0, y0, x1, y1};

video->render(cmd, frame, target, regfx::video::RenderParams::highQuality());
```

Use one `Renderer` per stream and call `resetState()` on seeks. To show video in a `Canvas`,
render into an offscreen texture and draw it with `Context::createPicture`. The `video_*.rgsh`
bundles from `prebuilt/` must be available through `Resources`.

`regfx_sdl3_example --video [--d3d12|--vulkan|--gles]` shows an SDR NV12 and an HDR10 P010 test
frame. CPU math is covered by `regfx_video_math_test`.

## Building

Dependencies are managed by [aui.boot](https://github.com/aui-framework/aui) (vendored as
`cmake/aui.boot.cmake`, imports in `cmake/dependencies.cmake`): have `git` and `cmake` (3.25+) on
`PATH`. CMake configure fetches and builds everything else into `~/.aui`. A C++20 compiler is required.

The library itself needs nothing more. The shader compiler (`-DREGFX_COMPILER=ON`) needs
DirectXShaderCompiler:

| Host | DXC |
|------|-----|
| Linux | the distribution's package, e.g. `sudo pacman -S directx-shader-compiler` on Arch |
| macOS | the [Vulkan SDK](https://vulkan.lunarg.com/sdk/home), with `-DCMAKE_PREFIX_PATH="/Users/Example/VulkanSDK/1.4.328.1/macOS"` |
| Windows | the [Vulkan SDK](https://vulkan.lunarg.com/sdk/home), with `-DCMAKE_PREFIX_PATH="C:/VulkanSDK/1.4.328.1"` |

## Shaders

Shaders are written in HLSL (`shaders/`) and compiled ahead of time by `rgshader` into `.rgsh`
files; the compiled ones are checked in under `prebuilt/`, so a normal build needs no shader
compiler.

### Recompile core shaders

A prebuilt shader is one rgsh file per backend, `prebuilt/<backend>/NAME.rgsh` (and
`imgui/prebuilt/<backend>/`), backend one of `gl`, `gles`, `vulkan`, `d3d12`, `metal`, `webgpu`:

```
rgshader --target vulkan -I shaders -o prebuilt/vulkan/NAME.frag.rgsh shaders/NAME.frag.hlsl
rgshader --target vulkan -I shaders --instance-loc 1 -o prebuilt/vulkan/NAME.vert.rgsh shaders/NAME.vert.hlsl
```

A build with `REGFX_COMPILER` does this for every shader and every backend of
`REGFX_SHADER_TARGETS`. Its default is what the host can build: `gl;gles;vulkan`, plus `d3d12` on
Windows, `metal` on macOS (xcrun) and `webgpu` where naga is found. The files of the other
backends are left as they are, so each host regenerates its part and commits it: Metal from a Mac,
D3D12 from Windows, the rest from anywhere. Set `REGFX_SHADER_TARGETS=metal` on a Mac to touch
nothing but `prebuilt/metal/`.

`sdf_color_ds.frag.hlsl`, `sdf_border.frag.hlsl`, `sdf_border.vert.hlsl` and `path_ds.frag.hlsl`
include the main file and are recompiled along with it.

The instance structs in `src/shaders.hpp` and `VSInput` in `shaders/*.vert.hlsl` must match in
order and size, and are edited together. A mismatch raises no error: shapes are drawn as
garbage. An application that embeds the bundle has to re-bundle after an instance format
changes; an old bundle is incompatible with the new library.

The WebGPU stage is WGSL, translated from SPIR-V by [naga](https://github.com/gfx-rs/wgpu/tree/trunk/naga)
(`cargo install naga-cli`; found on `PATH`, in `~/.cargo/bin`, through `$REGFX_NAGA` or `--naga`).
CMake passes extra rgshader flags from `REGFX_SHADER_COMPILE_FLAGS` (e.g. `--naga;/path/to/naga`).

`rgshader --extract --target <backend> -o OUT.rgsh IN.rgsh` keeps the stages of the backend alone,
which turns a bundle of every backend into the file of one.

### Rebundle core shaders to example

`./bundle_resources.py --dir prebuilt imgui/prebuilt --out example --name shaders` (add
`--backends vulkan,d3d12` to keep only some)

## Testing

Tests, benchmarks and reference tools live in [tests/](tests/README.md) and are built with
`REGFX_TESTS=ON` (the default for a top-level build):

```bash
ctest --test-dir build --output-on-failure
```

| Label | Needs | Contents |
|-------|-------|----------|
| `unit` | CPU only | text, path rasterizer, atlas, video math, Vulkan bindings and synchronization |
| `package` | CPU only | the installed CMake package |
| `gpu` | a GPU (D3D12; Vulkan and OpenGL for the comparison; WebGPU against Vulkan with `REGFX_GPU_WEBGPU`) | GM scenes, backend comparison, `regfx_webgpu_compare` (which also checks object lifetime at shutdown), `regfx_gl_formats` (pixel formats on OpenGL ES and OpenGL through EGL), `regfx_hdr_output` (scRGB gain, PQ encode and the headroom tone map, through EGL) |

Select one with `ctest -L <label>`. To run Vulkan on SwiftShader, set
`VK_LAYER_PATH=vk_swiftshader_icd.json`.
