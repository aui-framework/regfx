# Dependencies of regfx, imported by aui.boot (cmake/aui.boot.cmake, vendored from
# https://github.com/aui-framework/aui). Each package is fetched, built and installed into the
# aui.boot cache (~/.aui) once; the targets come from its own CMake package.

include("${CMAKE_CURRENT_LIST_DIR}/aui.boot.cmake")

# Old projects (FreeType, ...) ask for CMake < 3.5, which CMake 4 refuses. Those older than 3.15 (HarfBuzz) also ignore
# CMAKE_MSVC_RUNTIME_LIBRARY without CMP0091: a static CRT of the application would not match their dynamic one.
set(_regfx_policy_arg -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_POLICY_DEFAULT_CMP0091=NEW)
set(_regfx_third_party "${CMAKE_CURRENT_LIST_DIR}/../third_party")

# A shared regfx links its dependencies statically and exports none of their symbols (see REGFX_LIB_TYPE in
# CMakeLists.txt): the application may have other copies of them. A parent that passes one via OVERRIDE wins anyway.
unset(_regfx_private)
if (BUILD_SHARED_LIBS)
    set(_regfx_private PRIVATE)
endif ()

# FreeType and HarfBuzz are installed packages: HarfBuzz links the bundled FreeType, and is built
# without it when FreeType is external.
if (NOT REGFX_EXTERNAL_FREETYPE)
    # libpng: the color emoji of bitmap fonts (CBDT, sbix) are PNG. The same versions as AUI's, so a static regfx and
    # AUI share one copy of each.
    unset(_regfx_zlib_args)
    if (EMSCRIPTEN)
        # the functable stubs of runtime CPU detection produce a wasm that wasm-opt fails to parse
        set(_regfx_zlib_args -DWITH_RUNTIME_CPU_DETECTION=OFF)
    endif ()
    auib_import(ZLIB https://github.com/aui-framework/zlib-ng
            VERSION b583a325937227d7834ae541cf88c1f273da113e
            LINK STATIC ${_regfx_private}
            CMAKE_ARGS ${_regfx_zlib_args} ${_regfx_policy_arg})
    auib_import(PNG https://github.com/pnggroup/libpng
            VERSION v1.6.59
            LINK STATIC ${_regfx_private}
            CMAKE_ARGS -DPNG_SHARED=OFF -DPNG_STATIC=ON -DPNG_FRAMEWORK=OFF -DPNG_TESTS=OFF -DPNG_TOOLS=OFF
                       ${_regfx_policy_arg})
    # FT_DISABLE_ZLIB: FreeType's own zlib for gzip-compressed fonts, libpng links the one above
    auib_import(freetype https://gitlab.freedesktop.org/freetype/freetype.git
            VERSION VER-2-13-3
            LINK STATIC ${_regfx_private}
            PATCHES "${_regfx_third_party}/freetype.patch"
            CMAKE_ARGS -DFT_DISABLE_HARFBUZZ=ON -DFT_DISABLE_ZLIB=ON -DFT_DISABLE_BZIP2=ON -DFT_REQUIRE_PNG=ON
                       -DFT_DISABLE_BROTLI=ON ${_regfx_policy_arg})
endif ()

if (NOT REGFX_EXTERNAL_HARFBUZZ)
    if (REGFX_EXTERNAL_FREETYPE)
        set(_regfx_hb_freetype OFF)
    else ()
        set(_regfx_hb_freetype ON)
    endif ()
    auib_import(harfbuzz https://github.com/harfbuzz/harfbuzz
            VERSION 10.2.0
            LINK STATIC ${_regfx_private}
            PATCHES "${_regfx_third_party}/harfbuzz.patch"
            CMAKE_ARGS -DHB_BUILD_SUBSET=OFF -DHB_HAVE_FREETYPE=${_regfx_hb_freetype} -DHB_HAVE_CORETEXT=OFF
                       ${_regfx_policy_arg})
endif ()

auib_import(SheenBidi https://github.com/Tehreer/SheenBidi
        VERSION v3.0.0
        LINK STATIC ${_regfx_private}
        CMAKE_ARGS -DSB_CONFIG_UNITY=ON -DBUILD_TESTING=OFF -DBUILD_GENERATOR=OFF ${_regfx_policy_arg})

# No CMake project: the patch adds a CMakeLists.txt that only sets libunibreak_ROOT (the sources
# are compiled by regfx_unibreak).
auib_import(libunibreak https://github.com/adah1972/libunibreak
        VERSION libunibreak_8_0
        ADD_SUBDIRECTORY
        PATCHES "${_regfx_third_party}/libunibreak.patch")

auib_import(lunasvg https://github.com/sammycage/lunasvg
        VERSION efcc2a130dc079fe57ce21edcb557c88830f8228
        LINK STATIC ${_regfx_private}
        PATCHES "${_regfx_third_party}/lunasvg.patch"
        # svg2png would need a signing team on iOS
        CMAKE_ARGS -DLUNASVG_DISABLE_LOAD_SYSTEM_FONTS=ON -DLUNASVG_BUILD_EXAMPLES=OFF ${_regfx_policy_arg})

if (REGFX_GPU_VULKAN AND NOT APPLE)
    auib_import(VulkanHeaders https://github.com/KhronosGroup/Vulkan-Headers
            VERSION v1.4.315 ${_regfx_private}
            CMAKE_ARGS -DVULKAN_HEADERS_ENABLE_TESTS=OFF -DVULKAN_HEADERS_ENABLE_MODULE=OFF ${_regfx_policy_arg})
endif ()

if (REGFX_EXAMPLES)
    auib_import(SDL3 https://github.com/libsdl-org/SDL
            VERSION fed80a0d4133579174c2087e24d2ba3c095fb27a
            CMAKE_ARGS -DSDL_TEST_LIBRARY=OFF -DSDL_TESTS=OFF -DSDL_EXAMPLES=OFF ${_regfx_policy_arg})
endif ()

if (REGFX_IMGUI)
    # No CMake project: the patch adds a CMakeLists.txt that only sets dearimgui_ROOT.
    auib_import(dearimgui https://github.com/ocornut/imgui
            VERSION v1.92.4
            ADD_SUBDIRECTORY
            PATCHES "${_regfx_third_party}/dearimgui.patch")
    add_library(dearimgui INTERFACE)
    add_library(dearimgui::dearimgui ALIAS dearimgui)
    target_include_directories(dearimgui INTERFACE "${dearimgui_ROOT}")
endif ()

# Shader compiler (rgshader)
if (REGFX_COMPILER)
    auib_import(SPIRV-Headers https://github.com/KhronosGroup/SPIRV-Headers
            VERSION 1de2e410ae8b5f7276afcfd9f3401a1c4e2cb2d7
            CMAKE_ARGS -DSPIRV_HEADERS_ENABLE_TESTS=OFF ${_regfx_policy_arg})
    auib_import(SPIRV-Tools-opt https://github.com/KhronosGroup/SPIRV-Tools
            VERSION 925b0bd1eeb3ea1ceb18e2bb5929575b0cfb3f67
            LINK STATIC ${_regfx_private}
            CMAKE_ARGS -DSPIRV-Headers_SOURCE_DIR=${SPIRV-Headers_ROOT} -DSPIRV_SKIP_TESTS=ON
                       -DSPIRV_SKIP_EXECUTABLES=ON -DSPIRV_WERROR=OFF -DSPIRV_TOOLS_BUILD_STATIC=ON
                       ${_regfx_policy_arg})
    auib_import(spirv_cross_core https://github.com/KhronosGroup/SPIRV-Cross
            VERSION b26ac3fa8bcfe76c361b56e3284b5276b23453ce
            LINK STATIC ${_regfx_private}
            CMAKE_ARGS -DSPIRV_CROSS_CLI=OFF -DSPIRV_CROSS_ENABLE_TESTS=OFF -DSPIRV_CROSS_SHARED=OFF
                       -DSPIRV_CROSS_ENABLE_C_API=OFF -DSPIRV_CROSS_ENABLE_UTIL=OFF
                       -DSPIRV_CROSS_ENABLE_REFLECT=OFF -DSPIRV_CROSS_ENABLE_CPP=OFF ${_regfx_policy_arg})
    # One installation holds all the spirv_cross_* packages the compiler finds.
    list(APPEND CMAKE_PREFIX_PATH "${spirv_cross_core_ROOT}")
endif ()
