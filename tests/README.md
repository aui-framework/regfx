# regfx tests

Built with `REGFX_TESTS=ON` (the default when regfx is the top-level project). All targets are
declared in [CMakeLists.txt](CMakeLists.txt).

| Directory    | What                                                                           | How it runs            |
|--------------|--------------------------------------------------------------------------------|------------------------|
| `unit/`      | CPU-only tests: text, path rasterizer, video math, Vulkan descriptor bindings  | `ctest -L unit`        |
| `gpu/`       | Offscreen rendering on a real device, pixels read back and checked             | `ctest -L gpu`         |
| `package/`   | The installed CMake package (`regfxConfig.cmake`) in three dependency setups   | `ctest -L package`     |
| `bench/`     | Benchmarks, including the Skia comparison                                      | by hand, Release build |
| `reference/` | Renderers of reference pictures (Skia, CoreText) and the script comparing them | by hand                |
| `support/`   | Headers shared by the above (and by the example's SVG viewer)                  |                        |
| `assets/`    | Input files                                                                    |                        |

```bash
cmake --build <build dir>
```

```bash
ctest --test-dir <build dir> --output-on-failure
```

`ctest -L unit` and `ctest -L package` need no GPU and are the ones to run in CI.

## unit

| Target                       | Covers                                                                                                                                                                                                                                       |
|------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `regfx_text_test`            | Font matching, shaping, bidi, fallback, line breaking, justification, ellipsis, hit testing. Uses the system fonts; skipped (exit 0, with a `SKIP:` line) when none of the families it knows (DejaVu Sans, Liberation Sans, Noto Sans, Roboto, Cantarell on Linux) is installed. `--font <file>` prints a spacing report for one font. |
| `regfx_atlas_test`           | The glyph / drawable atlas on a device that keeps its textures in memory: rect uploads (row pitch, placement), eviction, entries in the room of larger ones, page growth, starting over when stale.                                           |
| `regfx_colr_test <assets dir>` | COLR color glyphs (`src/colr_paint.cpp`) on the COLRv1 test fonts of googlefonts/color-fonts (`assets/test_glyphs-glyf_colr_1*.ttf`): pixels against those of HarfBuzz's cairo renderer (`support/colr_reference.hpp`), every glyph of both fonts, the text color, variations, the font manager's color atlas glyphs. |
| `regfx_path_test`            | Tiled analytic coverage against an independent double-precision sweep over the untiled geometry. `--aa-audit` (CTest `regfx_path_aa_test`) checks known geometric counterexamples, `--bench-only` only times the tiler.                      |
| `regfx_color_space_test`     | Transfer function round trips (sRGB, BT.709, PQ, HLG), SDR reference white on PQ and HLG, the headroom tone map (`ToneMapHeadroom`, `ColorSpaceXform::limitHeadroom`).                                                                                                                   |
| `regfx_video_math_test`      | Color matrices, transfer functions, chroma siting, filter kernels, lookup tables (`REGFX_VIDEO`).                                                                                                                                            |
| `regfx_vulkan_bindings_test` | The Vulkan command encoder on a recording dispatch table: descriptor set reuse and pool growth, without a GPU (`REGFX_GPU_VULKAN`, static build).                                                                                            |

The checks are the macros of [support/check.hpp](support/check.hpp): `CHECK`, `CHECK_MSG`,
`CHECK_NEAR`; `main()` returns `regfx_test::finish()`.

## gpu

| Target                            | Covers                                                                                                                                                                                                                                                                                                                 |
|-----------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `regfx_effects_gm [out dir]`      | GM scenes for layers, effects, images, color, paths and text on D3D12 with the debug layer on. Writes `<scene>.png`, fails on a debug layer message or a numeric probe. `--scene <name>` renders one scene, `--aa-test` reads back coverage of fractional rectangles, `--svg-bench <assets dir>` times the SVG scenes. |
| `regfx_backend_compare [out dir]` | The same canvas scenes on D3D12, Vulkan and OpenGL, compared pixel by pixel (Windows).                                                                                                                                                                                                                                 |
| `regfx_gl_formats`                | Pixel formats of the OpenGL backend: textures, uploads, and what `wrapFramebuffer` finds a framebuffer to have (EGL, no window).                                                                                                                                                                                       |
| `regfx_wrapped_surface`           | Blend modes that replace the destination, and layers, drawn into a wrapped OpenGL framebuffer (EGL, no window).                                                                                                                                                                                                        |

The first two draw the scenes of the example (`example/effects_demo.cpp`) and load shaders from
`prebuilt/`.

After any shader change, compare the PNGs with a run from before the change. A difference of
1/255 is acceptable; 2/255 in a single pixel has already been the symptom of a real bug
(precision loss in the vertex shader).

Not covered:

- A large clip under scale: a rounded or rotated clip of 65536 pixels or more at CTM scale 1.33
  or 2 (PAPER.md, INV-1). Needs a GM scene with an edge-width probe.
- Metal: none of these targets runs on it.

## bench

| Target                          | Measures                                                                                                                                                           |
|---------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `regfx_text_bench`              | Paragraph build, layout for every line breaking strategy, hit testing, the `ShapeText` cache.                                                                      |
| `regfx_gpu_bench`               | GPU time of UI-like frames ([bench/gpu_bench_scene.hpp](bench/gpu_bench_scene.hpp)) on D3D12; runs `regfx_skia_gpu_bench` when it sits next to it and prints both. |
| `regfx_mem_bench`               | What regfx holds after each of a series of workloads and again after 700 empty frames: GPU buffers and textures by label, the C++ heap by call site, process and video memory (D3D12, static build). |
| `regfx_skia_gpu_bench`          | The Skia (Graphite on Dawn) half of `regfx_gpu_bench`.                                                                                                             |
| `regfx_skia_bench <assets dir>` | Skia on the scenes of `regfx_effects_gm --svg-bench`.                                                                                                              |

The Skia programs are built only with `-DREGFX_SKIA_DIR=<Skia checkout with out/Release-x64>`
on Windows; they do not link regfx, because that Skia build uses the static C runtime.
`assets/paris-30k.svg` (10 MB, from google/forma) is not in the repository; the SVG benchmarks
skip it when it is missing.

### regfx_gpu_bench

```
regfx_gpu_bench [--size WxH] [--fps N] [--seconds S] [--scene NAME] [--out DIR] [--no-skia]
```

Six scenes are rendered offscreen by both renderers at the same pace. `--out DIR` writes an
image of every scene from each renderer, to check they draw the same thing. `--fps 0` removes
pacing; the CPU column then shows the flat-out cost of a frame.

GPU time is read from the system counter `GPU Engine \ Running Time`, per process: the counter
Task Manager derives "utilisation" from. It needs no hooks in the renderer, so it is the same
for regfx, Skia and any API below them, and it accounts for everything a frame makes the GPU do.

- Windows only (PDH). The counter lags the work by up to a second; the harness waits for it to
  settle.
- The counter reads 0.03-0.045 ms per frame higher than the sum of timestamps: work outside
  passes (state transitions, uploads) and accounting granularity.
- Run-to-run noise is about ±0.015 ms. A smaller difference is not a result.
- regfx runs on Direct3D 12 here. Vulkan, GL and Metal are not measured.

### Per-pass GPU trace

Build with `-DREGFX_GPU_TRACE=ON`, then set the environment variable `REGFX_GPU_TRACE=<N>`
(Direct3D 12 only). Every N command buffers a table is printed to stderr: milliseconds, draw
count and instance count per "target | program" pair, from timestamp queries around every
pipeline change and every pass (`DX12GpuTrace` in `src/backend_d3d12.cpp`). Without the CMake
option the library contains no tracing at all.

## reference

| File                                        | Purpose                                                                                                         |
|---------------------------------------------|-----------------------------------------------------------------------------------------------------------------|
| `skia_text_ref.cpp` (`regfx_skia_text_ref`) | Skia rendering of the text contrast sheet ([support/text_contrast_sheet.hpp](support/text_contrast_sheet.hpp)). |
| `text_contrast_compare.py`                  | Compares it with `regfx_effects_gm --scene text_contrast` (needs numpy and Pillow).                             |
| `coretext_text_ref.swift`                   | CoreText's spacing for a font file, to compare with `regfx_text_test --font` (macOS).                           |
