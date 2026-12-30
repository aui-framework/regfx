cmake_minimum_required(VERSION 3.20)
project(regfx_vulkan_package_test NONE)

# Exercise the installed config without building regfx or downloading dependencies.
include(CMakePackageConfigHelpers)
set(REGFX_LIB_TYPE SHARED_LIBRARY)
set(REGFX_GPU_VULKAN ON)
set(REGFX_GPU_WEBGPU OFF)
set(REGFX_ENABLE_TRACY OFF)
set(REGFX_IMGUI OFF)
set(REGFX_COMPILER OFF)
set(CMAKE_INSTALL_DATADIR share)
set(APPLE FALSE)
configure_package_config_file(
        "${CMAKE_CURRENT_LIST_DIR}/../../../cmake/regfxConfig.cmake.in"
        "${CMAKE_CURRENT_BINARY_DIR}/lib/cmake/regfx/regfxConfig.cmake"
        INSTALL_DESTINATION lib/cmake/regfx
        PATH_VARS CMAKE_INSTALL_DATADIR)
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/share/regfx/shaders")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/lib/cmake/regfx/regfxTargets.cmake" "
add_library(regfx::regfx INTERFACE IMPORTED)
set_target_properties(regfx::regfx PROPERTIES INTERFACE_LINK_LIBRARIES Vulkan::Headers)
")

if(TEST_INSTALLED_CONFIG)
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/VulkanHeadersConfig.cmake"
            "add_library(Vulkan::Headers INTERFACE IMPORTED)\n")
    set(VulkanHeaders_DIR "${CMAKE_CURRENT_BINARY_DIR}")
elseif(TEST_EXISTING_TARGET)
    add_library(Vulkan::Headers INTERFACE IMPORTED)
else()
    add_library(vulkanheaders::vulkanheaders INTERFACE IMPORTED)
endif()
# The target-only scenarios must not search for VulkanHeadersConfig.cmake.
if(NOT TEST_INSTALLED_CONFIG)
    set(CMAKE_DISABLE_FIND_PACKAGE_VulkanHeaders TRUE)
endif()
find_package(regfx CONFIG REQUIRED PATHS "${CMAKE_CURRENT_BINARY_DIR}" NO_DEFAULT_PATH)
if(NOT TARGET Vulkan::Headers OR NOT TARGET regfx::regfx)
    message(FATAL_ERROR "The installed package did not provide its Vulkan targets")
endif()
if(NOT TEST_EXISTING_TARGET AND NOT TEST_INSTALLED_CONFIG)
    get_target_property(_headers Vulkan::Headers INTERFACE_LINK_LIBRARIES)
    if(NOT _headers STREQUAL "vulkanheaders::vulkanheaders")
        message(FATAL_ERROR "The Vulkan header dependency was not preserved")
    endif()
endif()
