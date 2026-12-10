# 3.21: PROJECT_IS_TOP_LEVEL; 3.25: the LINUX variable (default of REGFX_GPU_VULKAN).
cmake_minimum_required(VERSION 3.25)

project(regfx VERSION 0.0.1)

# Before any target: their INSTALL_INTERFACE include directories use CMAKE_INSTALL_INCLUDEDIR.
include(GNUInstallDirs)

option(REGFX_INSTALL "Generate regfx installation and package rules" ${PROJECT_IS_TOP_LEVEL})

option(REGFX_GPU_OPENGL "Use OpenGL backend" ON)
option(REGFX_GPU_D3D12 "Use D3D12 backend" ${WIN32})
option(REGFX_GPU_METAL "Use Metal backend" ${APPLE})
option(REGFX_GPU_VULKAN "Use Vulkan backend" ${LINUX})
option(REGFX_GPU_WEBGPU "Use WebGPU backend (webgpu.h: Dawn, wgpu-native, or Emscripten's emdawnwebgpu port)" OFF)
# Where the WebGPU implementation comes from, when REGFX_GPU_WEBGPU is on (see cmake/webgpu.cmake):
# an existing target, else a wgpu-native release directory, else the Dawn CMake package.
set(REGFX_WEBGPU_TARGET "" CACHE STRING "Existing target that provides webgpu/webgpu.h and its implementation (e.g. webgpu_dawn)")
set(REGFX_WGPU_NATIVE_DIR "" CACHE PATH "Directory of a wgpu-native release (include/webgpu/webgpu.h, lib/)")

option(REGFX_COMPILER "Build shader compiler" OFF)
option(REGFX_IMGUI "Build ImGui backend" OFF)
option(REGFX_EXAMPLES "Build SDL3 example" ${PROJECT_IS_TOP_LEVEL})
option(REGFX_VIDEO "Build regfx::video (video rendering, libplacebo replacement)" ON)
option(REGFX_TESTS "Build tests and benchmarks (tests/)" ${PROJECT_IS_TOP_LEVEL})
option(REGFX_ENABLE_TRACY "Emit Tracy CPU zones (src/trace.hpp); needs the Tracy::TracyClient target or package" OFF)
option(REGFX_GPU_TRACE "Compile in the GPU trace (Direct3D 12, Vulkan): per-pass GPU times to stderr (logcat on Android) when the REGFX_GPU_TRACE environment variable (Android: the debug.regfx.gpu_trace property) is set" OFF)

option(REGFX_EXTERNAL_FREETYPE "Use external::freetype instead of bundled" OFF)
option(REGFX_EXTERNAL_HARFBUZZ "Use external::harfbuzz instead of bundled" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if (PROJECT_IS_TOP_LEVEL)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
endif ()

# Dependencies are imported by aui.boot (cmake/dependencies.cmake).
include(cmake/dependencies.cmake)

add_library(regfx)
add_library(regfx::regfx ALIAS regfx)
target_compile_features(regfx PUBLIC cxx_std_20)

target_sources(regfx PRIVATE
        include/regfx/backend.hpp
        include/regfx/backend_d3d12.hpp
        include/regfx/backend_gl.hpp
        include/regfx/backend_metal.hpp
        include/regfx/backend_vulkan.hpp
        include/regfx/backend_webgpu.hpp
        include/regfx/canvas.hpp
        include/regfx/color_space.hpp
        include/regfx/context.hpp
        include/regfx/effects.hpp
        include/regfx/image.hpp
        include/regfx/path.hpp
        include/regfx/core.hpp
        include/regfx/ftmgr.hpp
        include/regfx/text.hpp
)

if (REGFX_VIDEO)
    target_sources(regfx PRIVATE include/regfx/video.hpp)
    target_sources(regfx PRIVATE
            src/video/color_math.cpp
            src/video/color_math.hpp
            src/video/filter_kernels.cpp
            src/video/filter_kernels.hpp
            src/video/renderer.cpp
            src/video/video_shaders.hpp
    )
    target_compile_definitions(regfx PUBLIC REGFX_VIDEO)
endif ()

target_sources(regfx PRIVATE
        src/atlas.hpp
        src/backend_d3d12.cpp
        src/backend_gl.cpp
        src/backend_metal.cpp
        src/backend_webgpu.cpp
        src/canvas.cpp
        src/canvas_effects.cpp
        src/canvas_internal.hpp
        src/clip_mask_cache.cpp
        src/color_math.cpp
        src/color_math.hpp
        src/color_space.cpp
        src/effects.cpp
        src/effects_internal.hpp
        src/image.cpp
        src/image_internal.hpp
        src/path.cpp
        src/path_internal.hpp
        src/path_raster.cpp
        src/path_raster.hpp
        src/path_store.cpp
        src/path_store.hpp
        src/clip_mask_cache.hpp
        src/context.cpp
        src/svg_paths.cpp
        src/svg_paths.hpp
        src/core.cpp
        src/font_data.cpp
        src/colr_paint.cpp
        src/ftmgr.cpp
        src/ftmgr_internal.hpp
        src/headeronly.cpp
        src/text/font_collection.cpp
        src/text/font_collection.hpp
        src/text/line_breaker.cpp
        src/text/line_breaker.hpp
        src/text/paragraph.cpp
        src/text/paragraph_builder.cpp
        src/text/paragraph_impl.hpp
        src/text/paragraph_layout.cpp
        src/text/paragraph_paint.cpp
        src/text/paragraph_shaping.cpp
        src/text/shape_text.cpp
        src/text/shaper.cpp
        src/text/shaper.hpp
        src/text/unicode.cpp
        src/text/unicode.hpp
        src/shaders.hpp
        src/util.cpp
        src/util.hpp
        src/vec.hpp
        src/vk/api.hpp
        src/vk/caches.hpp
        src/vk/command_buffer.cpp
        src/vk/command_buffer.hpp
        src/vk/convert.hpp
        src/vk/device.cpp
        src/vk/handle.hpp
        src/vk/resources.hpp
)

target_include_directories(regfx PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")

target_include_directories(regfx PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_include_directories(regfx PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/internal")

if (REGFX_GPU_OPENGL)
    target_compile_definitions(regfx PUBLIC REGFX_GPU_OPENGL)
endif ()
if (REGFX_GPU_D3D12)
    target_compile_definitions(regfx PUBLIC REGFX_GPU_D3D12)
endif ()
if (REGFX_GPU_METAL)
    target_compile_definitions(regfx PUBLIC REGFX_GPU_METAL)
endif ()
if (REGFX_GPU_VULKAN)
    target_compile_definitions(regfx PUBLIC REGFX_GPU_VULKAN)
endif ()
if (REGFX_GPU_WEBGPU)
    target_compile_definitions(regfx PUBLIC REGFX_GPU_WEBGPU)
endif ()

if (WIN32)
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS) # this directory and below: the tests and tools too
endif ()

if (REGFX_GPU_OPENGL)
    target_include_directories(regfx PUBLIC
            "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/third_party/glad>")
endif ()
if (REGFX_GPU_D3D12)
    target_link_libraries(regfx PRIVATE d3d12 dxgi)
endif ()
if (REGFX_GPU_METAL)
    target_include_directories(regfx PUBLIC
            "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/third_party/metal-cpp>"
            "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/regfx/metal-cpp>")
endif ()
if (REGFX_GPU_METAL OR (APPLE AND REGFX_GPU_VULKAN))
    # metal-cpp calls into Foundation and the Objective-C runtime directly
    target_link_libraries(regfx PRIVATE "-framework Metal" "-framework Foundation" objc)
endif ()
if (REGFX_GPU_VULKAN)
    if (APPLE) # Using MoltenVK from LunarG Vulkan SDK
        find_package(Vulkan REQUIRED)
        target_link_libraries(regfx PUBLIC Vulkan::Vulkan)
    else ()
        target_link_libraries(regfx PUBLIC Vulkan::Headers)
    endif ()
endif ()

if (REGFX_GPU_WEBGPU)
    include(cmake/webgpu.cmake)
    regfx_find_webgpu(_regfx_webgpu_target)
    target_link_libraries(regfx PUBLIC ${_regfx_webgpu_target})
endif ()

target_include_directories(regfx PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/headeronly")

# Unicode algorithms without ICU (see cmake/dependencies.cmake): SheenBidi (UAX #9, UAX #24) and
# libunibreak (UAX #14, UAX #29, compiled here as a small static C library).
add_library(regfx_unibreak STATIC
        "${libunibreak_ROOT}/src/unibreakbase.c"
        "${libunibreak_ROOT}/src/unibreakdef.c"
        "${libunibreak_ROOT}/src/linebreak.c"
        "${libunibreak_ROOT}/src/linebreakdata.c"
        "${libunibreak_ROOT}/src/linebreakdef.c"
        "${libunibreak_ROOT}/src/eastasianwidthdef.c"
        "${libunibreak_ROOT}/src/emojidef.c"
        "${libunibreak_ROOT}/src/graphemebreak.c"
        "${libunibreak_ROOT}/src/wordbreak.c"
)
target_include_directories(regfx_unibreak PUBLIC "$<BUILD_INTERFACE:${libunibreak_ROOT}/src>")
set_target_properties(regfx_unibreak PROPERTIES C_STANDARD 99 POSITION_INDEPENDENT_CODE ON)
if (MSVC OR CMAKE_C_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    target_compile_options(regfx_unibreak PRIVATE /w)
else ()
    target_compile_options(regfx_unibreak PRIVATE -w)
endif ()

target_link_libraries(regfx PRIVATE SheenBidi::SheenBidi regfx_unibreak)

target_link_libraries(regfx PRIVATE lunasvg::lunasvg)

if (REGFX_EXTERNAL_FREETYPE)
    target_link_libraries(regfx PRIVATE external::freetype)
else ()
    target_link_libraries(regfx PRIVATE freetype)
endif ()

if (REGFX_EXTERNAL_HARFBUZZ)
    target_link_libraries(regfx PRIVATE external::harfbuzz)
else ()
    target_link_libraries(regfx PRIVATE harfbuzz::harfbuzz)
endif ()

if (REGFX_GPU_TRACE)
    target_compile_definitions(regfx PRIVATE REGFX_ENABLE_GPU_TRACE)
    if (ANDROID)
        # The Vulkan trace reports to logcat.
        target_link_libraries(regfx PRIVATE log)
    endif ()
endif ()

if (REGFX_ENABLE_TRACY)
    # The zones go to the client of the embedding application: one Tracy per process.
    if (NOT TARGET Tracy::TracyClient)
        find_package(Tracy CONFIG REQUIRED)
    endif ()
    target_compile_definitions(regfx PRIVATE REGFX_ENABLE_TRACY)
    target_link_libraries(regfx PRIVATE Tracy::TracyClient)
endif ()

if (REGFX_COMPILER)
    add_subdirectory(compiler)
endif ()

# Prebuilt shaders are one rgsh file per backend: prebuilt/<backend>/NAME.rgsh, backend one of
# gl, gles, vulkan, d3d12, metal, webgpu (rgshader's --target names). A host regenerates only the
# backends it can build and leaves the files of the others alone, so prebuilt/metal/ comes from a
# Mac and the rest from anywhere, each committed as is. The default is what rgshader builds here:
# Metal needs macOS (xcrun); D3D12 is left to Windows, where the prebuilt DXIL is made; WebGPU
# needs naga.
set(_regfx_shader_targets_default gl gles vulkan)
if (WIN32)
    list(APPEND _regfx_shader_targets_default d3d12)
endif ()
if (APPLE)
    list(APPEND _regfx_shader_targets_default metal)
endif ()
find_program(REGFX_NAGA_EXECUTABLE naga HINTS "$ENV{REGFX_NAGA}" "$ENV{HOME}/.cargo/bin")
if (DEFINED ENV{REGFX_NAGA} OR REGFX_NAGA_EXECUTABLE)
    list(APPEND _regfx_shader_targets_default webgpu)
endif ()
set(REGFX_SHADER_TARGETS "${_regfx_shader_targets_default}" CACHE STRING
        "The backends whose prebuilt shaders this build regenerates (gl;gles;vulkan;d3d12;metal;webgpu)")

# Extra rgshader arguments for every prebuilt shader, e.g. "--naga;/path/to/naga".
set(REGFX_SHADER_COMPILE_FLAGS "" CACHE STRING "Extra arguments of rgshader for the prebuilt shaders")
foreach (_regfx_flag IN ITEMS --merge --target --exclude-target --no-target)
    if (_regfx_flag IN_LIST REGFX_SHADER_COMPILE_FLAGS)
        message(FATAL_ERROR "REGFX_SHADER_COMPILE_FLAGS has ${_regfx_flag}: each backend has its own file in "
                "prebuilt/<backend>/ now, chosen by REGFX_SHADER_TARGETS (e.g. -DREGFX_SHADER_TARGETS=webgpu). "
                "Take it out of REGFX_SHADER_COMPILE_FLAGS.")
    endif ()
endforeach ()

# Adds a command per backend of REGFX_SHADER_TARGETS that compiles `shader_source` into
# `output_dir`/<backend>/NAME.rgsh, and appends the outputs to `outputs_var`.
function(regfx_compile_prebuilt_shader outputs_var output_dir shader_source)
    cmake_parse_arguments(PARSE_ARGV 3 ARG "" "" "COMPILE_FLAGS")

    get_filename_component(shader_source_abs ${shader_source} ABSOLUTE)
    get_filename_component(shader_name ${shader_source} NAME_WLE)
    get_filename_component(shader_dir ${shader_source_abs} DIRECTORY)

    # rgshader reports no includes, and a shader includes the others of its directory or of
    # shaders/ (sdf_shape.hlsl, transfer.hlsl, ...): every one of them is a dependency.
    file(GLOB shader_includes CONFIGURE_DEPENDS "${shader_dir}/*.hlsl" "${shader_dir}/*.hlsli"
            "${PROJECT_SOURCE_DIR}/shaders/*.hlsl" "${PROJECT_SOURCE_DIR}/shaders/*.hlsli"
            "${PROJECT_SOURCE_DIR}/include/regfx/shaders/*.hlsl")

    set(outputs ${${outputs_var}})
    foreach (backend IN LISTS REGFX_SHADER_TARGETS)
        set(output_file_abs "${output_dir}/${backend}/${shader_name}.rgsh")
        add_custom_command(
                OUTPUT ${output_file_abs}
                COMMAND $<TARGET_FILE:rgshader> --target ${backend} ${ARG_COMPILE_FLAGS} ${REGFX_SHADER_COMPILE_FLAGS} -I "${shader_dir}" -o "${output_file_abs}" "${shader_source_abs}"
                WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                DEPENDS ${shader_source_abs} ${shader_includes} rgshader
                COMMENT "Compiling shader ${shader_name} (${backend})"
                VERBATIM
        )
        list(APPEND outputs ${output_file_abs})
    endforeach ()
    set(${outputs_var} ${outputs} PARENT_SCOPE)
endfunction()

if (REGFX_COMPILER AND NOT CMAKE_CROSSCOMPILING)
    function(compile_regfx_core_shader shader_source)
        regfx_compile_prebuilt_shader(REGFX_CORE_OUTPUTS "${CMAKE_CURRENT_SOURCE_DIR}/prebuilt" ${ARGV})
        set(REGFX_CORE_OUTPUTS ${REGFX_CORE_OUTPUTS} PARENT_SCOPE)
    endfunction()

    compile_regfx_core_shader("shaders/font_alpha.frag.hlsl")
    compile_regfx_core_shader("shaders/font_alpha.vert.hlsl" COMPILE_FLAGS --instance-loc 1)
    compile_regfx_core_shader("shaders/sdf_color.frag.hlsl")
    compile_regfx_core_shader("shaders/sdf_color_ds.frag.hlsl")
    compile_regfx_core_shader("shaders/sdf_color.vert.hlsl" COMPILE_FLAGS --instance-loc 1)
    compile_regfx_core_shader("shaders/sdf_border.frag.hlsl")
    compile_regfx_core_shader("shaders/sdf_border.vert.hlsl" COMPILE_FLAGS --instance-loc 1)
    compile_regfx_core_shader("shaders/sdf_texture.frag.hlsl")
    compile_regfx_core_shader("shaders/sdf_texture.vert.hlsl" COMPILE_FLAGS --instance-loc 1)
    compile_regfx_core_shader("shaders/image.vert.hlsl" COMPILE_FLAGS --instance-loc 1)
    compile_regfx_core_shader("shaders/image.frag.hlsl")
    compile_regfx_core_shader("shaders/shadow.vert.hlsl" COMPILE_FLAGS --instance-loc 1)
    compile_regfx_core_shader("shaders/shadow.frag.hlsl")
    compile_regfx_core_shader("shaders/fx.vert.hlsl")
    compile_regfx_core_shader("shaders/fx_blur.frag.hlsl")
    compile_regfx_core_shader("shaders/fx_morph.frag.hlsl")
    compile_regfx_core_shader("shaders/fx_effect.frag.hlsl")
    compile_regfx_core_shader("shaders/fx_runtime.vert.hlsl")
    compile_regfx_core_shader("shaders/path.vert.hlsl" COMPILE_FLAGS --instance-loc 1)
    compile_regfx_core_shader("shaders/path.frag.hlsl")
    compile_regfx_core_shader("shaders/path_ds.frag.hlsl")

    if (REGFX_VIDEO)
        compile_regfx_core_shader("shaders/video/video_quad.vert.hlsl")
        compile_regfx_core_shader("shaders/video/video_decode.frag.hlsl")
        compile_regfx_core_shader("shaders/video/video_scale_ortho.frag.hlsl")
        compile_regfx_core_shader("shaders/video/video_scale_polar.frag.hlsl")
        compile_regfx_core_shader("shaders/video/video_peak.frag.hlsl")
        compile_regfx_core_shader("shaders/video/video_output.frag.hlsl")
    endif ()

    add_custom_target(compile_regfx_core ALL
            DEPENDS ${REGFX_CORE_OUTPUTS}
            COMMENT "Compiled all core regfx shaders"
    )
endif ()

get_target_property(REGFX_LIB_TYPE regfx TYPE)
if (REGFX_LIB_TYPE STREQUAL "SHARED_LIBRARY")
    target_compile_definitions(regfx PRIVATE REGFX_DYNAMIC)
    target_compile_definitions(regfx PUBLIC REGFX_DYNAMIC_IMPORT)
    # Export only REGFX_API, as on Windows: neither the internals nor the statically linked
    # FreeType / HarfBuzz / lunasvg may clash with the copies of the application.
    set_target_properties(regfx PROPERTIES
            CXX_VISIBILITY_PRESET hidden
            VISIBILITY_INLINES_HIDDEN ON
            VERSION ${PROJECT_VERSION}
            SOVERSION ${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR})
    if (UNIX AND NOT APPLE AND NOT EMSCRIPTEN)
        target_link_options(regfx PRIVATE "LINKER:--exclude-libs,ALL")
    endif ()
endif ()

if (EMSCRIPTEN AND REGFX_GPU_OPENGL)
    target_link_options(regfx PUBLIC "-sUSE_WEBGL2=1")
endif ()

if (REGFX_IMGUI)
    if (REGFX_COMPILER AND NOT CMAKE_CROSSCOMPILING)
        function(compile_regfx_imgui_shader shader_source)
            regfx_compile_prebuilt_shader(REGFX_IMGUI_OUTPUTS "${CMAKE_CURRENT_SOURCE_DIR}/imgui/prebuilt" ${ARGV})
            set(REGFX_IMGUI_OUTPUTS ${REGFX_IMGUI_OUTPUTS} PARENT_SCOPE)
        endfunction()

        compile_regfx_imgui_shader("imgui/imgui.frag.hlsl")
        compile_regfx_imgui_shader("imgui/imgui.vert.hlsl")

        add_custom_target(compile_regfx_imgui ALL
                DEPENDS ${REGFX_IMGUI_OUTPUTS}
                COMMENT "Compiled all imgui regfx shaders"
        )
    endif ()

    add_library(regfx_imgui STATIC imgui/imgui_impl_regfx.cpp imgui/imgui_impl_regfx.h)
    add_library(regfx::regfx_imgui ALIAS regfx_imgui)
    target_link_libraries(regfx_imgui PUBLIC regfx
            "$<BUILD_INTERFACE:dearimgui::dearimgui>"
            "$<INSTALL_INTERFACE:imgui::imgui>")
    target_include_directories(regfx_imgui PUBLIC
            "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/imgui>"
            "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
endif ()

# The backends regfx is built with, by the names of their shader directories: prebuilt/<backend>/
# and, installed, share/regfx/shaders/<backend>/. Properties of the target, so that a project
# that embeds the shaders finds them through regfx::regfx whether regfx is a subdirectory of it or
# an installed package (regfxConfig.cmake sets them there).
set(REGFX_SHADER_BACKENDS)
if (REGFX_GPU_OPENGL)
    list(APPEND REGFX_SHADER_BACKENDS gl gles)
endif ()
if (REGFX_GPU_D3D12)
    list(APPEND REGFX_SHADER_BACKENDS d3d12)
endif ()
if (REGFX_GPU_METAL)
    list(APPEND REGFX_SHADER_BACKENDS metal)
endif ()
if (REGFX_GPU_VULKAN)
    list(APPEND REGFX_SHADER_BACKENDS vulkan)
endif ()
if (REGFX_GPU_WEBGPU)
    list(APPEND REGFX_SHADER_BACKENDS webgpu)
endif ()
set_target_properties(regfx PROPERTIES
        REGFX_SHADER_DIR "${CMAKE_CURRENT_SOURCE_DIR}/prebuilt"
        REGFX_SHADER_BACKENDS "${REGFX_SHADER_BACKENDS}")

if (REGFX_INSTALL)
    include(cmake/install.cmake)
endif ()

if (REGFX_EXAMPLES)
    if (REGFX_IMGUI AND NOT TARGET imgui)
        add_library(imgui STATIC
                "${dearimgui_ROOT}/backends/imgui_impl_sdl3.cpp"
                "${dearimgui_ROOT}/imgui.cpp"
                "${dearimgui_ROOT}/imgui_demo.cpp"
                "${dearimgui_ROOT}/imgui_draw.cpp"
                "${dearimgui_ROOT}/imgui_tables.cpp"
                "${dearimgui_ROOT}/imgui_widgets.cpp"
        )
        target_include_directories(imgui PUBLIC
                "${dearimgui_ROOT}/backends"
                "${dearimgui_ROOT}"
        )
        target_link_libraries(imgui PRIVATE SDL3::SDL3)
    endif ()

    add_subdirectory(example)
endif ()

if (REGFX_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif ()
