# Desktop CPU modules. These are target properties, never build-host probes.
if(NOT TRANSCRIBE_CPU_DISPATCH)
    return()
endif()
if(NOT TRANSCRIBE_GGML_BACKEND_DL OR NOT TRANSCRIBE_BUILD_SHARED)
    message(FATAL_ERROR "TRANSCRIBE_CPU_DISPATCH requires shared libraries and TRANSCRIBE_GGML_BACKEND_DL")
endif()
if(NOT CMAKE_SYSTEM_NAME MATCHES "^(Linux|Windows)$")
    message(FATAL_ERROR "TRANSCRIBE_CPU_DISPATCH supports Linux and Windows targets")
endif()
if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR "TRANSCRIBE_CPU_DISPATCH requires a 64-bit target")
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../ggml/cmake/common.cmake")
string(TOLOWER "${CMAKE_GENERATOR_PLATFORM}" CMAKE_GENERATOR_PLATFORM_LWR)
ggml_get_system_arch()
include(CheckCXXSourceCompiles)
set(_dispatch_saved_flags "${CMAKE_REQUIRED_FLAGS}")

if(GGML_SYSTEM_ARCH STREQUAL "x86")
    set(_dispatch_variants haswell)
    if(MSVC)
        set(CMAKE_REQUIRED_FLAGS "${CMAKE_REQUIRED_FLAGS} /arch:AVX2")
        if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
            string(APPEND CMAKE_REQUIRED_FLAGS " /clang:-mavxvnni")
        endif()
    else()
        string(APPEND CMAKE_REQUIRED_FLAGS " -mavx2 -mavxvnni")
    endif()
    check_cxx_source_compiles("
        #include <immintrin.h>
        int main() {
            __m256i v = _mm256_set1_epi8(1);
            v = _mm256_dpbusd_avx_epi32(v, v, v);
            return _mm256_extract_epi32(v, 0);
        }" TRANSCRIBE_COMPILER_AVX_VNNI)
    if(TRANSCRIBE_COMPILER_AVX_VNNI)
        list(APPEND _dispatch_variants alderlake)
    else()
        message(STATUS "AVX-VNNI intrinsics unavailable; retaining the x86-64-v3 CPU module")
    endif()
elseif(GGML_SYSTEM_ARCH STREQUAL "ARM")
    if(GGML_CPU_ARM_ARCH)
        message(FATAL_ERROR "TRANSCRIBE_CPU_DISPATCH selects ARM tiers; unset GGML_CPU_ARM_ARCH")
    endif()
    if(MSVC AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        message(FATAL_ERROR "Desktop ARM CPU dispatch requires clang-cl on Windows (not native MSVC)")
    endif()
    set(_dispatch_variants armv8.0_1)
    if(MSVC)
        string(APPEND CMAKE_REQUIRED_FLAGS " /clang:-march=armv8.2-a+dotprod+fp16")
    else()
        string(APPEND CMAKE_REQUIRED_FLAGS " -march=armv8.2-a+dotprod+fp16")
    endif()
    check_cxx_source_compiles("
        #include <arm_neon.h>
        int main() {
            int32x4_t v = vdotq_s32(vdupq_n_s32(0), vdupq_n_s8(1), vdupq_n_s8(1));
            float16x8_t h = vaddq_f16(vdupq_n_f16(1), vdupq_n_f16(1));
            return vgetq_lane_s32(v, 0) + (int) vgetq_lane_f16(h, 0);
        }" TRANSCRIBE_COMPILER_DOTPROD_FP16)
    if(TRANSCRIBE_COMPILER_DOTPROD_FP16)
        list(APPEND _dispatch_variants armv8.2_2)
    else()
        message(STATUS "DOTPROD/FP16 intrinsics unavailable; retaining the armv8-a CPU module")
    endif()
else()
    message(FATAL_ERROR "Desktop CPU dispatch does not support ${GGML_SYSTEM_ARCH}")
endif()
set(CMAKE_REQUIRED_FLAGS "${_dispatch_saved_flags}")
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_CPU_ALL_VARIANTS ON CACHE BOOL "" FORCE)
set(GGML_CPU_VARIANTS "${_dispatch_variants}" CACHE STRING "" FORCE)
set(GGML_LLAMAFILE ON CACHE BOOL "" FORCE)
