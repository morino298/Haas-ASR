cmake_minimum_required(VERSION 3.18)
project(haas-gguf LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# ggml, the official release v1.2.0 (commit 4b326040f9303c302abf1ab9703261be2286b167),
# pinned by the archive's SHA-256. From CMake 3.24 on, extracted files get the extraction
# time (policy CMP0135), so a changed archive rebuilds; older CMake keeps the archive's.
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()
include(FetchContent)
FetchContent_Declare(
    ggml
    URL https://github.com/ggml-org/ggml/archive/refs/tags/v1.2.0.tar.gz
    URL_HASH SHA256=ed0e3f032e719572b14b420f4c01b16ac3cc38e8164c2ed4e0f7ea126102db42
)
option(HAAS_GGUF_BLAS "Enable BLAS backend (OpenBLAS/MKL)" OFF)
option(HAAS_GGUF_VULKAN "Enable Vulkan GPU backend" OFF)
option(HAAS_GGUF_CUDA "Enable CUDA GPU backend" OFF)

# One static binary: the CPU backend, plus Metal on Apple with its shaders embedded
# (no Xcode needed, only the Command Line Tools), and optional BLAS/Vulkan/CUDA.
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
if(APPLE)
    set(GGML_METAL ON CACHE BOOL "" FORCE)
    set(GGML_METAL_EMBED_LIBRARY ON CACHE BOOL "" FORCE)
endif()
if(HAAS_GGUF_BLAS)
    set(GGML_BLAS ON CACHE BOOL "" FORCE)
endif()
if(HAAS_GGUF_VULKAN)
    set(GGML_VULKAN ON CACHE BOOL "" FORCE)
endif()
if(HAAS_GGUF_CUDA)
    set(GGML_CUDA ON CACHE BOOL "" FORCE)
endif()
FetchContent_MakeAvailable(ggml)

# Warnings and strict C++17 (no compiler extensions) for this project's own targets.
function(haas_target_options target)
    set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W3 /utf-8)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra)
    endif()
endfunction()

add_executable(haas-gguf
    src/main.cpp
    src/model.cpp
    src/mel.cpp
    src/encoder.cpp
    src/decoder.cpp
    src/boosting.cpp
    src/live.cpp
    src/tokenizer.cpp
    src/wav.cpp
    src/npy.cpp
)
target_link_libraries(haas-gguf PRIVATE ggml)
if(APPLE)
    # Accelerate for cblas_sgemv (decoder) and vDSP FFT (mel frontend).
    target_link_libraries(haas-gguf PRIVATE "-framework Accelerate")
    target_compile_definitions(haas-gguf PRIVATE HAAS_USE_ACCELERATE ACCELERATE_NEW_LAPACK)
elseif(HAAS_GGUF_BLAS)
    find_package(BLAS)
    include(CheckIncludeFile)
    check_include_file(cblas.h HAAS_HAVE_CBLAS_H)
    if(BLAS_FOUND AND HAAS_HAVE_CBLAS_H)
        target_link_libraries(haas-gguf PRIVATE ${BLAS_LIBRARIES})
        target_compile_definitions(haas-gguf PRIVATE HAAS_USE_CBLAS)
    endif()
endif()
haas_target_options(haas-gguf)

enable_testing()
add_executable(test_gguf_boosting
    tests/test_boosting.cpp
    src/boosting.cpp
)
target_include_directories(test_gguf_boosting PRIVATE src)
target_link_libraries(test_gguf_boosting PRIVATE ggml)
haas_target_options(test_gguf_boosting)
add_test(NAME boosting COMMAND test_gguf_boosting)

add_executable(test_gguf_files
    tests/test_files.cpp
    src/wav.cpp
)
target_include_directories(test_gguf_files PRIVATE src)
haas_target_options(test_gguf_files)
add_test(NAME files COMMAND test_gguf_files)

add_executable(test_gguf_live
    tests/test_live.cpp
    src/live.cpp
)
target_include_directories(test_gguf_live PRIVATE src)
haas_target_options(test_gguf_live)
add_test(NAME live COMMAND test_gguf_live)
