
add_library(rgshaderlib STATIC
        include/rgshader.hpp
        src/exec.cpp
        src/exec.hpp
        src/rgshader.cpp
        src/tmp.hpp
)
add_library(regfx::rgshaderlib ALIAS rgshaderlib)
target_compile_features(rgshaderlib PUBLIC cxx_std_20)
target_include_directories(rgshaderlib PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
target_include_directories(rgshaderlib PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_include_directories(rgshaderlib PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../internal")
# Installed by aui.boot (cmake/dependencies.cmake); one CMake package per library.
find_package(SPIRV-Tools-opt CONFIG REQUIRED)
find_package(spirv_cross_glsl CONFIG REQUIRED)
find_package(spirv_cross_hlsl CONFIG REQUIRED)
find_package(spirv_cross_msl CONFIG REQUIRED)

target_link_libraries(rgshaderlib PRIVATE
        SPIRV-Tools-opt
        spirv-cross-glsl
        spirv-cross-hlsl
        spirv-cross-msl
)

if (NOT VULKAN_SDK AND DEFINED ENV{VULKAN_SDK})
    set(VULKAN_SDK "$ENV{VULKAN_SDK}")
endif ()

if(VULKAN_SDK)
    find_path(DXC_INCLUDE_DIR NAMES dxc/dxcapi.h
            PATHS "${VULKAN_SDK}"
            PATH_SUFFIXES "include"
            NO_DEFAULT_PATH
    )
endif()
if(NOT DXC_INCLUDE_DIR)
    find_path(DXC_INCLUDE_DIR NAMES dxc/dxcapi.h)
endif()

if(VULKAN_SDK)
    find_library(DXC_LIBRARY NAMES dxcompiler
            PATHS "${VULKAN_SDK}"
            PATH_SUFFIXES "lib" "x86_64/lib"
            NO_DEFAULT_PATH
    )
endif()
if(NOT DXC_LIBRARY)
    find_library(DXC_LIBRARY NAMES dxcompiler)
endif()

if(WIN32)
    if(VULKAN_SDK)
        find_file(DXC_DLL NAMES dxcompiler.dll
                PATHS "${VULKAN_SDK}"
                PATH_SUFFIXES "bin" "Bin32" "Bin"
                NO_DEFAULT_PATH
        )
    endif()
    if(NOT DXC_DLL)
        find_file(DXC_DLL NAMES dxcompiler.dll
                PATHS "C:/Windows/System32" "C:/Windows/SysWOW64"
        )
    endif()
endif()

if (NOT DXC_INCLUDE_DIR OR NOT DXC_LIBRARY OR (WIN32 AND NOT DXC_DLL))
    message(FATAL_ERROR "DirectXShaderCompiler was not found. Install VulkanSDK or install dxc into a system path.")
endif ()

message(STATUS "Found DirectXShaderCompiler:")
message(STATUS "  Includes:  ${DXC_INCLUDE_DIR}")
message(STATUS "  Library:   ${DXC_LIBRARY}")

target_include_directories(rgshaderlib PRIVATE "${DXC_INCLUDE_DIR}")
target_link_libraries(rgshaderlib PRIVATE
        "$<BUILD_INTERFACE:${DXC_LIBRARY}>"
        "$<INSTALL_INTERFACE:regfx::DXC>")

add_executable(rgshader main.cpp)
target_include_directories(rgshader PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../internal")
target_link_libraries(rgshader PRIVATE rgshaderlib)
if (WIN32)
    add_custom_command(TARGET rgshader POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${DXC_DLL}" $<TARGET_FILE_DIR:rgshader>
    )
endif ()
