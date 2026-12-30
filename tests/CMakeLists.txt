# regfx tests, benchmarks and reference tools (REGFX_TESTS). See tests/README.md.
#
#   unit/       CPU-only tests                              ctest -L unit
#   gpu/        offscreen rendering on a real device        ctest -L gpu
#   package/    the installed CMake package                 ctest -L package
#   bench/      benchmarks, run by hand
#   reference/  renderers of reference pictures (Skia, CoreText), run by hand
#   support/    headers shared by the above

set(REGFX_TESTS_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
set(REGFX_PREBUILT_DIR "${PROJECT_SOURCE_DIR}/prebuilt")

# Every test program sees tests/ ("support/check.hpp") and the private headers of the library.
function(regfx_add_test_executable name)
    add_executable(${name} ${ARGN})
    target_include_directories(${name} PRIVATE
            "${REGFX_TESTS_DIR}"
            "${PROJECT_SOURCE_DIR}/include"
            "${PROJECT_SOURCE_DIR}/src"
            "${PROJECT_SOURCE_DIR}/internal"
            "${PROJECT_SOURCE_DIR}/third_party/headeronly")
endfunction()

# regfx_add_test(<name> <label> COMMAND <command> [args...])
function(regfx_add_test name label)
    add_test(NAME ${name} ${ARGN})
    set_tests_properties(${name} PROPERTIES LABELS "${label}")
endfunction()

# FreeType and HarfBuzz as regfx links them, for tests that use them directly.
function(regfx_link_font_libraries name)
    target_link_libraries(${name} PRIVATE freetype harfbuzz::harfbuzz)
endfunction()

# --- unit: CPU only -------------------------------------------------------------------------

regfx_add_test_executable(regfx_text_test unit/text_test.cpp)
target_link_libraries(regfx_text_test PRIVATE regfx)
regfx_add_test(regfx_text_test unit COMMAND regfx_text_test)

# COLR color glyphs (v0 and v1) against pixels of HarfBuzz's cairo renderer.
if (NOT BUILD_SHARED_LIBS) # a shared regfx does not export the internals it calls
    regfx_add_test_executable(regfx_colr_test unit/colr_test.cpp)
    target_link_libraries(regfx_colr_test PRIVATE regfx)
    regfx_link_font_libraries(regfx_colr_test)
    regfx_add_test(regfx_colr_test unit COMMAND regfx_colr_test "${REGFX_TESTS_DIR}/assets")
endif ()

# The glyph / drawable atlas on a device that keeps its textures in memory.
regfx_add_test_executable(regfx_atlas_test unit/atlas_test.cpp)
target_link_libraries(regfx_atlas_test PRIVATE regfx)
if (BUILD_SHARED_LIBS)
    # The atlas is a header over stb_rect_pack, which a shared regfx does not export.
    target_sources(regfx_atlas_test PRIVATE "${PROJECT_SOURCE_DIR}/src/headeronly.cpp")
endif ()
regfx_add_test(regfx_atlas_test unit COMMAND regfx_atlas_test)

# The path rasterizer against an untiled reference. Compiles the sources it tests.
regfx_add_test_executable(regfx_path_test unit/path_test.cpp
        "${PROJECT_SOURCE_DIR}/src/path.cpp"
        "${PROJECT_SOURCE_DIR}/src/path_raster.cpp")
regfx_add_test(regfx_path_test unit COMMAND regfx_path_test)
regfx_add_test(regfx_path_aa_test unit COMMAND regfx_path_test --aa-audit)

# The rgsh format, and every file of prebuilt/ in it.
# Transfer functions and the headroom tone map of regfx/color_space.hpp.
regfx_add_test_executable(regfx_color_space_test unit/color_space_test.cpp)
target_link_libraries(regfx_color_space_test PRIVATE regfx)
regfx_add_test(regfx_color_space_test unit COMMAND regfx_color_space_test)

regfx_add_test_executable(regfx_shader_bundle_test unit/shader_bundle_test.cpp)
regfx_add_test(regfx_shader_bundle_test unit COMMAND regfx_shader_bundle_test "${REGFX_PREBUILT_DIR}")

if (REGFX_VIDEO)
    regfx_add_test_executable(regfx_video_math_test unit/video_math_test.cpp
            "${PROJECT_SOURCE_DIR}/src/color_math.cpp"
            "${PROJECT_SOURCE_DIR}/src/video/color_math.cpp"
            "${PROJECT_SOURCE_DIR}/src/video/filter_kernels.cpp")
    regfx_add_test(regfx_video_math_test unit COMMAND regfx_video_math_test)
endif ()

if (REGFX_GPU_VULKAN AND NOT BUILD_SHARED_LIBS)
    # The Vulkan encoder on a recording dispatch table, without a GPU.
    regfx_add_test_executable(regfx_vulkan_bindings_test unit/vulkan_bindings_test.cpp)
    target_link_libraries(regfx_vulkan_bindings_test PRIVATE regfx Vulkan::Headers)
    regfx_add_test(regfx_vulkan_bindings_test unit COMMAND regfx_vulkan_bindings_test)

    # The barriers it records and when it destroys what was let go, the same way.
    regfx_add_test_executable(regfx_vulkan_sync_test unit/vulkan_sync_test.cpp)
    target_link_libraries(regfx_vulkan_sync_test PRIVATE regfx Vulkan::Headers)
    regfx_add_test(regfx_vulkan_sync_test unit COMMAND regfx_vulkan_sync_test)
endif ()

# --- package: the installed config, without building regfx ------------------------------------

foreach (_case IN ITEMS alias existing installed)
    regfx_add_test(regfx_vulkan_package_${_case} package
            COMMAND "${CMAKE_COMMAND}"
            -S "${REGFX_TESTS_DIR}/package/vulkan"
            -B "${CMAKE_CURRENT_BINARY_DIR}/package/vulkan/${_case}"
            -DTEST_EXISTING_TARGET=$<STREQUAL:${_case},existing>
            -DTEST_INSTALLED_CONFIG=$<STREQUAL:${_case},installed>)
endforeach ()

# --- gpu: offscreen scenes, need a device -------------------------------------------------------

# The scenes of the example are the scenes of the GPU tests.
set(_regfx_demo_sources "${PROJECT_SOURCE_DIR}/example/effects_demo.cpp")

if (REGFX_GPU_D3D12)
    # GM scenes for layers / effects / images / color: renders offscreen, checks numeric probes
    # and the D3D12 debug layer, writes PNGs.
    regfx_add_test_executable(regfx_effects_gm gpu/effects_gm.cpp ${_regfx_demo_sources})
    target_include_directories(regfx_effects_gm PRIVATE "${PROJECT_SOURCE_DIR}/example")
    target_link_libraries(regfx_effects_gm PRIVATE regfx d3d12 dxgi)
    target_compile_definitions(regfx_effects_gm PRIVATE REGFX_PREBUILT_DIR="${REGFX_PREBUILT_DIR}")
    regfx_add_test(regfx_effects_gm gpu COMMAND regfx_effects_gm "${CMAKE_BINARY_DIR}/effects_gm")
    # SVG drawn as paths (SvgRendering::Paths) against the lunasvg raster of the same documents.
    regfx_add_test(regfx_svg_paths gpu COMMAND regfx_effects_gm --scene svg_paths "${CMAKE_BINARY_DIR}/svg_paths")

    # Fence::wait and Queue::waitIdle: several threads on one fence, waits after one that timed out.
    regfx_add_test_executable(regfx_d3d12_fence gpu/d3d12_fence.cpp)
    target_link_libraries(regfx_d3d12_fence PRIVATE regfx d3d12 dxgi)
    regfx_add_test(regfx_d3d12_fence gpu COMMAND regfx_d3d12_fence)
endif ()

if (REGFX_GPU_VULKAN AND REGFX_GPU_D3D12 AND WIN32)
    # The same canvas scenes on D3D12, Vulkan and OpenGL, compared pixel by pixel.
    regfx_add_test_executable(regfx_backend_compare gpu/backend_compare.cpp ${_regfx_demo_sources})
    target_include_directories(regfx_backend_compare PRIVATE "${PROJECT_SOURCE_DIR}/example")
    target_link_libraries(regfx_backend_compare PRIVATE regfx Vulkan::Headers d3d12 dxgi opengl32 gdi32 user32)
    target_compile_definitions(regfx_backend_compare PRIVATE REGFX_PREBUILT_DIR="${REGFX_PREBUILT_DIR}" VK_NO_PROTOTYPES)
    # Optional: with the directory of vk_mem_alloc.h, REGFX_VK_VMA=1 runs the Vulkan backend on
    # the Vulkan Memory Allocator (VKAllocator) instead of its own allocator.
    set(REGFX_TEST_VMA_INCLUDE_DIR "" CACHE PATH "Directory of vk_mem_alloc.h, for the VKAllocator test")
    if (REGFX_TEST_VMA_INCLUDE_DIR)
        target_include_directories(regfx_backend_compare SYSTEM PRIVATE "${REGFX_TEST_VMA_INCLUDE_DIR}")
        target_compile_definitions(regfx_backend_compare PRIVATE REGFX_TEST_VMA)
    endif ()
    regfx_add_test(regfx_backend_compare gpu COMMAND regfx_backend_compare "${CMAKE_BINARY_DIR}/backend_compare")
endif ()

if (REGFX_GPU_OPENGL AND UNIX AND NOT APPLE AND NOT EMSCRIPTEN AND NOT ANDROID)
    # The pixel formats of the OpenGL backend on OpenGL ES 3.0 and OpenGL 3.3 contexts made
    # with EGL, no window. Where EGL is not installed the test is not built.
    find_path(REGFX_TEST_EGL_INCLUDE_DIR EGL/egl.h)
    find_library(REGFX_TEST_EGL_LIBRARY NAMES EGL)
    if (REGFX_TEST_EGL_INCLUDE_DIR AND REGFX_TEST_EGL_LIBRARY)
        regfx_add_test_executable(regfx_gl_formats gpu/gl_formats.cpp)
        target_include_directories(regfx_gl_formats PRIVATE "${REGFX_TEST_EGL_INCLUDE_DIR}")
        target_link_libraries(regfx_gl_formats PRIVATE regfx "${REGFX_TEST_EGL_LIBRARY}")
        regfx_add_test(regfx_gl_formats gpu COMMAND regfx_gl_formats)

        # A game inventory (per slot: picture, frame, picture) that should be three draws.
        regfx_add_test_executable(regfx_inventory_batching gpu/inventory_batching.cpp)
        target_include_directories(regfx_inventory_batching PRIVATE "${REGFX_TEST_EGL_INCLUDE_DIR}")
        target_link_libraries(regfx_inventory_batching PRIVATE regfx "${REGFX_TEST_EGL_LIBRARY}")
        target_compile_definitions(regfx_inventory_batching PRIVATE REGFX_PREBUILT_DIR="${REGFX_PREBUILT_DIR}")
        regfx_add_test(regfx_inventory_batching gpu COMMAND regfx_inventory_batching)

        # The skill slots of a game HUD, call for call as recorded, that should be a handful of draws.
        regfx_add_test_executable(regfx_hud_slots_batching gpu/hud_slots_batching.cpp)
        target_include_directories(regfx_hud_slots_batching PRIVATE "${REGFX_TEST_EGL_INCLUDE_DIR}")
        target_link_libraries(regfx_hud_slots_batching PRIVATE regfx "${REGFX_TEST_EGL_LIBRARY}")
        target_compile_definitions(regfx_hud_slots_batching PRIVATE REGFX_PREBUILT_DIR="${REGFX_PREBUILT_DIR}")
        regfx_add_test(regfx_hud_slots_batching gpu COMMAND regfx_hud_slots_batching)

        # COLR color glyphs through Canvas::drawGlyphs and the color glyph atlas.
        regfx_add_test_executable(regfx_colr_text gpu/colr_text.cpp)
        target_include_directories(regfx_colr_text PRIVATE "${REGFX_TEST_EGL_INCLUDE_DIR}")
        target_link_libraries(regfx_colr_text PRIVATE regfx "${REGFX_TEST_EGL_LIBRARY}")
        regfx_link_font_libraries(regfx_colr_text)
        target_compile_definitions(regfx_colr_text PRIVATE REGFX_PREBUILT_DIR="${REGFX_PREBUILT_DIR}")
        regfx_add_test(regfx_colr_text gpu COMMAND regfx_colr_text "${REGFX_TESTS_DIR}/assets")

        # HDR output: the scRGB gain, the PQ encode and pictures fitted into a headroom.
        regfx_add_test_executable(regfx_hdr_output gpu/hdr_output.cpp)
        target_include_directories(regfx_hdr_output PRIVATE "${REGFX_TEST_EGL_INCLUDE_DIR}")
        target_link_libraries(regfx_hdr_output PRIVATE regfx "${REGFX_TEST_EGL_LIBRARY}")
        target_compile_definitions(regfx_hdr_output PRIVATE REGFX_PREBUILT_DIR="${REGFX_PREBUILT_DIR}")
        regfx_add_test(regfx_hdr_output gpu COMMAND regfx_hdr_output)

        # Blend modes that replace the destination, and layers, over a wrapped framebuffer.
        regfx_add_test_executable(regfx_wrapped_surface gpu/wrapped_surface.cpp)
        target_include_directories(regfx_wrapped_surface PRIVATE "${REGFX_TEST_EGL_INCLUDE_DIR}")
        target_link_libraries(regfx_wrapped_surface PRIVATE regfx "${REGFX_TEST_EGL_LIBRARY}")
        target_compile_definitions(regfx_wrapped_surface PRIVATE REGFX_PREBUILT_DIR="${REGFX_PREBUILT_DIR}")
        regfx_add_test(regfx_wrapped_surface gpu COMMAND regfx_wrapped_surface)

        # The gamut mapping of the video renderer: BT.2020 patches to an sRGB target.
        if (REGFX_VIDEO)
            regfx_add_test_executable(regfx_video_gamut gpu/video_gamut.cpp)
            target_include_directories(regfx_video_gamut PRIVATE "${REGFX_TEST_EGL_INCLUDE_DIR}")
            target_link_libraries(regfx_video_gamut PRIVATE regfx "${REGFX_TEST_EGL_LIBRARY}")
            target_compile_definitions(regfx_video_gamut PRIVATE REGFX_PREBUILT_DIR="${REGFX_PREBUILT_DIR}")
            regfx_add_test(regfx_video_gamut gpu COMMAND regfx_video_gamut)
        endif ()

        # ImageFilter::Runtime with fragment stages of the test, compiled here with rgshader.
        if (REGFX_COMPILER AND NOT CMAKE_CROSSCOMPILING AND "gl" IN_LIST REGFX_SHADER_TARGETS AND "gles" IN_LIST REGFX_SHADER_TARGETS)
            set(_regfx_runtime_filter_shaders)
            foreach (_shader IN ITEMS runtime_tint runtime_shift runtime_fill runtime_mask runtime_data runtime_bad)
                regfx_compile_prebuilt_shader(_regfx_runtime_filter_shaders "${CMAKE_BINARY_DIR}/test_shaders"
                        "${CMAKE_CURRENT_SOURCE_DIR}/gpu/shaders/${_shader}.frag.hlsl" COMPILE_FLAGS -I "${PROJECT_SOURCE_DIR}/include")
            endforeach ()
            add_custom_target(regfx_runtime_filter_shaders DEPENDS ${_regfx_runtime_filter_shaders})
            regfx_add_test_executable(regfx_runtime_filter gpu/runtime_filter.cpp)
            add_dependencies(regfx_runtime_filter regfx_runtime_filter_shaders)
            target_include_directories(regfx_runtime_filter PRIVATE "${REGFX_TEST_EGL_INCLUDE_DIR}")
            target_link_libraries(regfx_runtime_filter PRIVATE regfx "${REGFX_TEST_EGL_LIBRARY}")
            target_compile_definitions(regfx_runtime_filter PRIVATE REGFX_PREBUILT_DIR="${REGFX_PREBUILT_DIR}"
                    REGFX_TEST_SHADER_DIR="${CMAKE_BINARY_DIR}/test_shaders")
            regfx_add_test(regfx_runtime_filter gpu COMMAND regfx_runtime_filter)
        endif ()
    endif ()
endif ()

if (REGFX_GPU_WEBGPU AND NOT EMSCRIPTEN)
    # The scenes of regfx_backend_compare on WebGPU, compared with Vulkan where it is built.
    regfx_add_test_executable(regfx_webgpu_compare gpu/webgpu_compare.cpp ${_regfx_demo_sources})
    target_include_directories(regfx_webgpu_compare PRIVATE "${PROJECT_SOURCE_DIR}/example")
    target_link_libraries(regfx_webgpu_compare PRIVATE regfx ${CMAKE_DL_LIBS})
    if (REGFX_GPU_VULKAN)
        target_link_libraries(regfx_webgpu_compare PRIVATE Vulkan::Headers)
        target_compile_definitions(regfx_webgpu_compare PRIVATE VK_NO_PROTOTYPES)
    endif ()
    target_compile_definitions(regfx_webgpu_compare PRIVATE REGFX_PREBUILT_DIR="${REGFX_PREBUILT_DIR}")
    regfx_add_test(regfx_webgpu_compare gpu COMMAND regfx_webgpu_compare "${CMAKE_BINARY_DIR}/webgpu_compare")
endif ()

# --- bench: not run by ctest ------------------------------------------------------------------

regfx_add_test_executable(regfx_text_bench bench/text_bench.cpp)
target_link_libraries(regfx_text_bench PRIVATE regfx)

if (REGFX_GPU_D3D12)
    # GPU time of UI-like scenes (bench/gpu_bench_scene.hpp), regfx against Skia. The Skia half
    # is regfx_skia_gpu_bench below.
    regfx_add_test_executable(regfx_gpu_bench bench/gpu_bench.cpp)
    target_link_libraries(regfx_gpu_bench PRIVATE regfx d3d12 dxgi pdh)
    target_compile_definitions(regfx_gpu_bench PRIVATE REGFX_PREBUILT_DIR="${REGFX_PREBUILT_DIR}" NOMINMAX)

    # CPU cost of text: drawing it (recording, encoding) and building and laying it out.
    regfx_add_test_executable(regfx_text_draw_bench bench/text_draw_bench.cpp)
    target_link_libraries(regfx_text_draw_bench PRIVATE regfx d3d12)
    target_compile_definitions(regfx_text_draw_bench PRIVATE REGFX_PREBUILT_DIR="${REGFX_PREBUILT_DIR}" NOMINMAX)

    # What regfx holds after each of a series of workloads: GPU objects by label, the heap by
    # call site. Replaces operator new, so it needs the static library.
    if (NOT BUILD_SHARED_LIBS)
        regfx_add_test_executable(regfx_mem_bench bench/mem_bench.cpp)
        target_link_libraries(regfx_mem_bench PRIVATE regfx d3d12 dxgi pdh psapi dbghelp)
        target_compile_definitions(regfx_mem_bench PRIVATE REGFX_PREBUILT_DIR="${REGFX_PREBUILT_DIR}"
                REGFX_TESTS_ASSETS_DIR="${REGFX_TESTS_DIR}/assets" NOMINMAX)
    endif ()
endif ()

# --- Skia comparison (bench + reference): only with a Skia build ---------------------------

set(REGFX_SKIA_DIR "" CACHE PATH "Skia build (Graphite + Dawn) for the comparison benchmarks and references")
if (WIN32 AND REGFX_SKIA_DIR)
    set(_skia_out "${REGFX_SKIA_DIR}/out/Release-x64")
    set(_skia_system_libs user32 gdi32 ole32 oleaut32 uuid advapi32 shell32 usp10 opengl32 fontsub)
    set(_skia_dawn_libs d3d12 d3d11 dxgi dxguid d3dcompiler onecore winmm)

    # These programs do not link regfx: the Skia build uses the static C runtime.
    function(regfx_add_skia_executable name)
        add_executable(${name} ${ARGN})
        target_include_directories(${name} PRIVATE "${REGFX_TESTS_DIR}" "${REGFX_SKIA_DIR}")
        target_compile_definitions(${name} PRIVATE SK_RELEASE NDEBUG NOMINMAX)
        set_target_properties(${name} PROPERTIES MSVC_RUNTIME_LIBRARY "MultiThreaded")
        target_link_libraries(${name} PRIVATE "${_skia_out}/skia.lib" ${_skia_system_libs})
    endfunction()

    function(regfx_add_skia_graphite_executable name)
        regfx_add_skia_executable(${name} ${ARGN})
        target_include_directories(${name} PRIVATE
                "${_skia_out}/gen/include"
                "${REGFX_SKIA_DIR}/third_party/externals/dawn/include")
        target_compile_definitions(${name} PRIVATE SK_GRAPHITE SK_DAWN)
        target_link_libraries(${name} PRIVATE "${_skia_out}/dawn_combined.lib" ${_skia_dawn_libs})
    endfunction()

    # Skia on the scenes of `regfx_effects_gm --svg-bench`.
    regfx_add_skia_graphite_executable(regfx_skia_bench bench/skia_bench.cpp)

    # The Skia half of regfx_gpu_bench.
    regfx_add_skia_graphite_executable(regfx_skia_gpu_bench bench/skia_gpu_bench.cpp)
    target_link_libraries(regfx_skia_gpu_bench PRIVATE
            "${_skia_out}/freetype2.lib" "${_skia_out}/libpng.lib" "${_skia_out}/zlib.lib" "${_skia_out}/skcms.lib" pdh)

    # Skia rendering of the text contrast sheet, to compare with
    # `regfx_effects_gm --scene text_contrast` (reference/text_contrast_compare.py).
    regfx_add_skia_executable(regfx_skia_text_ref reference/skia_text_ref.cpp)
    target_link_libraries(regfx_skia_text_ref PRIVATE
            "${_skia_out}/freetype2.lib" "${_skia_out}/libpng.lib" "${_skia_out}/zlib.lib" "${_skia_out}/skcms.lib")
endif ()
