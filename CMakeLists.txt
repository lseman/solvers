cmake_minimum_required(VERSION 3.20)

project(solvers LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Default to an optimized build when using a single-configuration generator.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Keep the validated upstream CPU baseline while making architecture and
# floating-point settings target-scoped and configurable.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    set(solvers_default_arch haswell)
else()
    set(solvers_default_arch "")
endif()
set(SOLVERS_CPU_ARCH "${solvers_default_arch}" CACHE STRING "CPU architecture; empty for portable code")
option(SOLVERS_NATIVE_ARCH "Tune generated code for the build machine" OFF)
option(SOLVERS_FAST_MATH "Allow unsafe floating-point transformations" OFF)
option(SOLVERS_ENABLE_LTO "Enable interprocedural optimization" OFF)
option(BUILD_PYTHON "Build and install Python extension modules" ON)

# ── Highway SIMD (optional, runtime ISA dispatch) ──────────────────────────
option(WITH_HIGHWAY "Enable Google Highway for runtime SIMD dispatch (AVX512/AVX2/SSE2/NEON)" OFF)
if(WITH_HIGHWAY)
    message(STATUS "Highway SIMD enabled — runtime ISA dispatch")
    set(LDTLT_WITH_HIGHWAY ON)
    set(KLU_WITH_HIGHWAY ON)
endif()

# Module build options
option(BUILD_OSPQ "Build OSQP solver extension" ON)
option(BUILD_PIQP "Build PIQP solver extension" ON)
option(BUILD_QP "Build unified QP solver extension" ON)
option(BUILD_QDLDL "Build QDLDL extension" ON)
option(BUILD_LDLT "Build custom LDLT extension" ON)
option(BUILD_KLU "Build custom KLU-style LU solver extension" ON)
option(BUILD_IPM "Build IPM solver extension" ON)
option(BUILD_PDLP "Build PDLP first-order LP solver extension" ON)
option(BUILD_SUPERSONAL "Build supernodal LDLT extension" ON)
option(BUILD_SOLVER_BENCHMARKS "Build standalone solver benchmarks" OFF)
option(BUILD_PROXQP "Build ProxQP solver extension" ON)
option(WITH_CUDA "Enable CUDA backend for PDLP" OFF)
option(WITH_METIS "Enable METIS graph partitioning library" OFF)
option(WITH_BLAS "Enable BLAS-3 kernels for dense supernodal updates" ON)
option(BUILD_SOLVER_TESTS "Build solver C++ tests" OFF)
option(BUILD_SOLVER_SIMD_TESTS "Run ISA-specific regression variants (requires AVX-512 host)" OFF)
if(BUILD_SOLVER_SIMD_TESTS AND NOT BUILD_SOLVER_TESTS)
    message(FATAL_ERROR "BUILD_SOLVER_SIMD_TESTS requires BUILD_SOLVER_TESTS=ON")
endif()


include(FetchContent)

macro(solvers_fetch_cpm)
    if(NOT COMMAND CPMAddPackage)
        FetchContent_Declare(CPM
            GIT_REPOSITORY https://github.com/cpm-cmake/CPM.cmake.git
            GIT_TAG v0.42.1)
        FetchContent_MakeAvailable(CPM)
        include(${cpm_SOURCE_DIR}/cmake/CPM.cmake)
    endif()
endmacro()

if(BUILD_PYTHON OR BUILD_SOLVER_TESTS OR BUILD_SOLVER_BENCHMARKS)
    find_package(Eigen3 3.4 QUIET NO_MODULE)
    if(NOT Eigen3_FOUND)
        solvers_fetch_cpm()
        CPMAddPackage(
            NAME Eigen3
            GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
            GIT_TAG 3.4.0
            OPTIONS "EIGEN_BUILD_DOC OFF" "BUILD_TESTING OFF"
        )
    endif()
endif()

if(BUILD_IPM AND (BUILD_PYTHON OR BUILD_SOLVER_TESTS))
    solvers_fetch_cpm()
    CPMAddPackage(
        NAME stdexec
        GITHUB_REPOSITORY NVIDIA/stdexec
        GIT_TAG 4f04fb83891fa75966c178706759ee97440e0d7d
        OPTIONS "STDEXEC_BUILD_TESTS OFF" "STDEXEC_BUILD_EXAMPLES OFF"
                "STDEXEC_BUILD_BENCHMARKS OFF" "STDEXEC_BUILD_DOCS OFF" "BUILD_TESTING OFF"
    )
endif()

if(BUILD_PYTHON)
    find_package(Python 3.8 REQUIRED COMPONENTS Interpreter Development.Module)
    solvers_fetch_cpm()
    CPMAddPackage(NAME nanobind GITHUB_REPOSITORY wjakob/nanobind GIT_TAG v2.9.2)
endif()

# Highway: portable SIMD with runtime ISA dispatch
if(WITH_HIGHWAY)
    solvers_fetch_cpm()
    CPMAddPackage(
        NAME highway
        GIT_REPOSITORY https://github.com/google/highway.git
        GIT_TAG v1.2.0
        OPTIONS
            "HWY_ENABLE_TESTS OFF"
            "HWY_ENABLE_EXAMPLES OFF"
            "HWY_ENABLE_CONTRIB OFF"
            "HWY_ENABLE_INSTALL OFF"
    )
    if(highway_ADDED)
        message(STATUS "Highway fetched via CPM")
    endif()
endif()

# METIS: graph partitioning and sparse matrix reordering
if(WITH_METIS)
    solvers_fetch_cpm()
    CPMAddPackage(
        NAME METIS
        GIT_REPOSITORY https://github.com/KarypisLab/METIS.git
        GIT_TAG v5.1.1
        OPTIONS
            "BUILD_SHARED_LIBS OFF"
            "METIS_ENABLE_DEBUG ON"
    )
    if(METIS_ADDED)
        message(STATUS "METIS fetched via CPM")
    endif()
endif()

add_library(solvers_headers INTERFACE)
target_include_directories(
    solvers_headers
    INTERFACE
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}>
)
target_compile_features(solvers_headers INTERFACE cxx_std_20)
find_package(Threads REQUIRED)
target_link_libraries(solvers_headers INTERFACE Threads::Threads)

if(TARGET Eigen3::Eigen)
    add_library(solvers_eigen INTERFACE)
    target_link_libraries(solvers_eigen INTERFACE solvers_headers Eigen3::Eigen)
endif()
set(solvers_cpu_arch "${SOLVERS_CPU_ARCH}")
if(SOLVERS_NATIVE_ARCH)
    set(solvers_cpu_arch native)
endif()
if(solvers_cpu_arch)
    if(MSVC)
        target_compile_options(solvers_headers INTERFACE /arch:AVX2)
    else()
        target_compile_options(solvers_headers INTERFACE $<$<COMPILE_LANGUAGE:CXX>:-march=${solvers_cpu_arch}>)
    endif()
endif()
if(SOLVERS_FAST_MATH)
    if(MSVC)
        target_compile_options(solvers_headers INTERFACE /fp:fast)
    else()
        target_compile_options(solvers_headers INTERFACE $<$<COMPILE_LANGUAGE:CXX>:-ffast-math>)
    endif()
endif()
if(SOLVERS_ENABLE_LTO)
    include(CheckIPOSupported)
    check_ipo_supported(RESULT SOLVERS_IPO_SUPPORTED OUTPUT SOLVERS_IPO_ERROR)
    if(NOT SOLVERS_IPO_SUPPORTED)
        message(FATAL_ERROR "LTO unavailable: ${SOLVERS_IPO_ERROR}")
    endif()
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ON)
endif()

if(WITH_BLAS)
    find_package(BLAS)
    if(BLAS_FOUND)
        include(CheckCXXSourceCompiles)
        find_path(SOLVERS_CBLAS_INCLUDE_DIR cblas.h)
        find_library(SOLVERS_CBLAS_LIBRARY NAMES cblas)
        set(solvers_blas_libraries BLAS::BLAS)
        if(SOLVERS_CBLAS_LIBRARY)
            list(PREPEND solvers_blas_libraries ${SOLVERS_CBLAS_LIBRARY})
        endif()
        set(CMAKE_REQUIRED_LIBRARIES ${solvers_blas_libraries})
        if(SOLVERS_CBLAS_INCLUDE_DIR)
            set(CMAKE_REQUIRED_INCLUDES ${SOLVERS_CBLAS_INCLUDE_DIR})
        endif()
        unset(SOLVERS_HAS_CBLAS CACHE)
        check_cxx_source_compiles("#include <cblas.h>
            int main() { double x = 1; cblas_dscal(1, 2, &x, 1); }" SOLVERS_HAS_CBLAS)
        unset(CMAKE_REQUIRED_LIBRARIES)
        unset(CMAKE_REQUIRED_INCLUDES)
        if(SOLVERS_HAS_CBLAS)
            target_link_libraries(solvers_headers INTERFACE ${solvers_blas_libraries})
            if(SOLVERS_CBLAS_INCLUDE_DIR)
                target_include_directories(solvers_headers INTERFACE ${SOLVERS_CBLAS_INCLUDE_DIR})
            endif()
            target_compile_definitions(solvers_headers INTERFACE LINSYS_HAS_BLAS=1)
        else()
            message(WARNING "CBLAS interface unavailable; using scalar supernodal kernels")
        endif()
    else()
        message(WARNING "BLAS not found; using scalar supernodal kernels")
    endif()
endif()

if(BUILD_KLU)
    add_library(solvers_klu STATIC linear_system/klu/klu_impl.cpp)
    target_link_libraries(solvers_klu PUBLIC solvers_headers)
    set_target_properties(solvers_klu PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

if(BUILD_PYTHON)
    if(BUILD_OSPQ)
        nanobind_add_module(osqp_ext NOMINSIZE python/bindings/optimization/osqp_ext.cpp)
        target_link_libraries(osqp_ext PRIVATE solvers_eigen)
        set_target_properties(
            osqp_ext
            PROPERTIES
            OUTPUT_NAME osqp
            LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
        )
        list(APPEND SOLVER_TARGETS osqp_ext)
    endif()

    if(BUILD_PIQP)
        nanobind_add_module(piqp_ext python/bindings/optimization/piqp_ext.cpp)
        target_link_libraries(piqp_ext PRIVATE solvers_eigen)
        set_target_properties(
            piqp_ext
            PROPERTIES
            OUTPUT_NAME piqp
            LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
        )
        list(APPEND SOLVER_TARGETS piqp_ext)
    endif()

    if(BUILD_QP)
        nanobind_add_module(qp_ext python/bindings/optimization/qp_ext.cpp)
        target_link_libraries(qp_ext PRIVATE solvers_eigen)
        set_target_properties(
            qp_ext
            PROPERTIES
            OUTPUT_NAME qp
            LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
        )
        list(APPEND SOLVER_TARGETS qp_ext)
    endif()

    if(BUILD_QDLDL)
        nanobind_add_module(qdldl_ext python/bindings/linear_system/qdldl_ext.cpp)
        target_link_libraries(qdldl_ext PRIVATE solvers_eigen)
        if(WITH_HIGHWAY)
            target_compile_definitions(qdldl_ext PRIVATE LDLT_WITH_HIGHWAY)
            target_include_directories(qdldl_ext PRIVATE ${highway_SOURCE_DIR}/src)
            target_link_libraries(qdldl_ext PRIVATE highway::highway)
        endif()
        set_target_properties(
            qdldl_ext
            PROPERTIES
            OUTPUT_NAME qdldl
            LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
        )
        list(APPEND SOLVER_TARGETS qdldl_ext)
    endif()

    if(BUILD_LDLT)
        nanobind_add_module(ldlt_ext python/bindings/linear_system/ldlt_ext.cpp)
        target_link_libraries(ldlt_ext PRIVATE solvers_eigen)
        if(WITH_HIGHWAY)
            target_compile_definitions(ldlt_ext PRIVATE LDLT_WITH_HIGHWAY)
            target_include_directories(ldlt_ext PRIVATE ${highway_SOURCE_DIR}/src)
            target_link_libraries(ldlt_ext PRIVATE highway::highway)
        endif()
        set_target_properties(
            ldlt_ext
            PROPERTIES
            OUTPUT_NAME ldlt
            LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
        )
        list(APPEND SOLVER_TARGETS ldlt_ext)

        nanobind_add_module(ldlt_bk_ext python/bindings/linear_system/ldlt_bk_ext.cpp)
        target_link_libraries(ldlt_bk_ext PRIVATE solvers_eigen)
        if(WITH_HIGHWAY)
            target_compile_definitions(ldlt_bk_ext PRIVATE LDLT_WITH_HIGHWAY)
            target_include_directories(ldlt_bk_ext PRIVATE ${highway_SOURCE_DIR}/src)
            target_link_libraries(ldlt_bk_ext PRIVATE highway::highway)
        endif()
        set_target_properties(
            ldlt_bk_ext
            PROPERTIES
            OUTPUT_NAME ldlt_bk
            LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
        )
        list(APPEND SOLVER_TARGETS ldlt_bk_ext)
    endif()

    if(BUILD_KLU)
        nanobind_add_module(
            klu_ext
            python/bindings/linear_system/klu_ext.cpp
        )
        target_link_libraries(klu_ext PRIVATE solvers_eigen solvers_klu)
        set_target_properties(
            klu_ext
            PROPERTIES
            OUTPUT_NAME klu
            LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
        )
        list(APPEND SOLVER_TARGETS klu_ext)
    endif()

    if(BUILD_IPM)
        nanobind_add_module(
            ipm_ext
            python/bindings/optimization/ipm_module.cpp
            src/ipm/ip_solver.cpp
            # src/ipm/ipm_linear_solver.cpp
        )
        target_link_libraries(ipm_ext PRIVATE solvers_eigen stdexec)
        set_target_properties(
            ipm_ext
            PROPERTIES
            OUTPUT_NAME ipm_solver
            LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
        )
        list(APPEND SOLVER_TARGETS ipm_ext)
        nanobind_add_module(ipm_qd python/bindings/optimization/ipm_qd_ext.cpp)
        target_link_libraries(ipm_qd PRIVATE solvers_eigen)
        set_target_properties(ipm_qd PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
        list(APPEND SOLVER_TARGETS ipm_qd)


    endif()

    if(BUILD_PDLP)
        nanobind_add_module(pdlp_ext python/bindings/optimization/pdlp_ext.cpp)
        target_link_libraries(pdlp_ext PRIVATE solvers_eigen)
        if(WITH_CUDA)
            enable_language(CUDA)
            if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
                set(CMAKE_CUDA_ARCHITECTURES native)
            endif()
            find_package(CUDAToolkit REQUIRED)
            target_sources(pdlp_ext PRIVATE src/pdlp/pdlp_cuda.cu)
            target_compile_definitions(pdlp_ext PRIVATE PDLP_WITH_CUDA)
            # host code in .cu must use the same arch as the C++ TUs — Eigen's
            # allocator alignment is decided per-TU and mixing is an ODR violation
            if(solvers_cpu_arch AND NOT MSVC)
                target_compile_options(pdlp_ext PRIVATE
                    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-march=${solvers_cpu_arch}>)
            endif()
            target_link_libraries(pdlp_ext PRIVATE CUDA::cudart CUDA::cusparse CUDA::cublas)
            # nvcc device link steps don't mix with host LTO
            set_target_properties(pdlp_ext PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF)
        endif()
        set_target_properties(
            pdlp_ext
            PROPERTIES
            OUTPUT_NAME pdlp
            LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
        )
        list(APPEND SOLVER_TARGETS pdlp_ext)
    endif()

    if(BUILD_PROXQP)
        nanobind_add_module(proxqp_ext python/bindings/optimization/proxqp_ext.cpp)
        target_link_libraries(proxqp_ext PRIVATE solvers_eigen)
        set_target_properties(
            proxqp_ext
            PROPERTIES
            OUTPUT_NAME proxqp
            LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
        )
        list(APPEND SOLVER_TARGETS proxqp_ext)
    endif()

    if(BUILD_SUPERSONAL)
        nanobind_add_module(
            supernodal_ext
            python/bindings/linear_system/supernodal_ext.cpp
        )
        target_link_libraries(supernodal_ext PRIVATE solvers_eigen)
        set_target_properties(
            supernodal_ext
            PROPERTIES
            OUTPUT_NAME supernodal
            LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
        )
        list(APPEND SOLVER_TARGETS supernodal_ext)

        nanobind_add_module(
            supernodes_ext
            python/bindings/linear_system/supernodes_ext.cpp
        )
        target_link_libraries(supernodes_ext PRIVATE solvers_eigen)
        set_target_properties(
            supernodes_ext
            PROPERTIES
            OUTPUT_NAME supernodes
            LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
        )
        list(APPEND SOLVER_TARGETS supernodes_ext)
    endif()

    if(SOLVER_TARGETS)
        install(TARGETS ${SOLVER_TARGETS} LIBRARY DESTINATION .)
    endif()
    install(
        DIRECTORY python/obp
        DESTINATION .
        FILES_MATCHING
        PATTERN "*.py"
        PATTERN "py.typed"
    )

endif() # BUILD_PYTHON

if(BUILD_SOLVER_TESTS)
    enable_testing()
    add_executable(test_linear_core tests/test_linear_core.cpp)
    target_link_libraries(test_linear_core PRIVATE solvers_eigen)
    add_test(NAME linear_core COMMAND test_linear_core)
    add_executable(test_normal_eq tests/test_normal_eq.cpp)
    target_link_libraries(test_normal_eq PRIVATE solvers_eigen)
    add_test(NAME normal_eq COMMAND test_normal_eq)
    add_executable(test_simd tests/test_simd.cpp)
    target_link_libraries(test_simd PRIVATE solvers_headers)
    add_test(NAME simd COMMAND test_simd)

    add_executable(test_simd_scalar tests/test_simd.cpp)
    target_link_libraries(test_simd_scalar PRIVATE solvers_headers)
    target_compile_definitions(test_simd_scalar PRIVATE LINSYS_DISABLE_SIMD=1)
    add_test(NAME simd_scalar COMMAND test_simd_scalar)
    # Compile ISA-specific branches everywhere the compiler supports them.
    # Running them is a separate host-dependent check.
    if(NOT MSVC)
        include(CheckCXXCompilerFlag)
        foreach(isa IN ITEMS avx2 avx512)
            if(isa STREQUAL "avx2")
                set(isa_flags "-mavx2;-mfma")
            else()
                set(isa_flags "-mavx512f;-mavx512vl")
            endif()
            string(REPLACE ";" " " isa_check_flags "${isa_flags}")
            check_cxx_compiler_flag("${isa_check_flags}" SOLVERS_HAS_${isa})
            if(SOLVERS_HAS_${isa})
                add_library(test_simd_${isa}_compile OBJECT tests/test_simd.cpp)
                target_link_libraries(test_simd_${isa}_compile PRIVATE solvers_headers)
                target_compile_options(test_simd_${isa}_compile PRIVATE ${isa_flags})
            endif()
        endforeach()
    endif()

    foreach(suite IN ITEMS ipm_presolve ipm_linear_system ordering_contract)
        add_executable(test_${suite} tests/test_${suite}.cpp)
        target_link_libraries(test_${suite} PRIVATE solvers_eigen)
        add_test(NAME ${suite} COMMAND test_${suite})
    endforeach()

    add_executable(test_supernodes tests/test_supernodes.cpp)
    target_link_libraries(test_supernodes PRIVATE solvers_eigen)
    add_test(NAME supernodes COMMAND test_supernodes)

    if(BUILD_IPM)
        add_executable(test_hipo_ldlt tests/test_hipo_ldlt.cpp)
        target_link_libraries(test_hipo_ldlt PRIVATE solvers_eigen)
        add_test(NAME hipo_ldlt COMMAND test_hipo_ldlt)

        add_executable(test_ip_solver tests/test_ip_solver.cpp src/ipm/ip_solver.cpp)
        target_link_libraries(test_ip_solver PRIVATE solvers_eigen stdexec)
        add_test(NAME ip_solver COMMAND test_ip_solver)
    endif()
endif()

if(BUILD_SOLVER_TESTS)
    add_executable(test_simd_kernels tests/test_simd_kernels.cpp)
    target_link_libraries(test_simd_kernels PRIVATE solvers_eigen)
    add_test(NAME simd_kernels COMMAND test_simd_kernels)

    add_executable(test_ldlt_state tests/test_ldlt_state.cpp)
    target_link_libraries(test_ldlt_state PRIVATE solvers_eigen)
    add_test(NAME ldlt_state COMMAND test_ldlt_state)

    add_executable(test_ldlt_pattern_reuse tests/test_ldlt_pattern_reuse.cpp)
    target_link_libraries(test_ldlt_pattern_reuse PRIVATE solvers_eigen)
    add_test(NAME ldlt_pattern_reuse COMMAND test_ldlt_pattern_reuse)

    add_executable(test_supernodal_numerics tests/test_supernodal_numerics.cpp)
    target_link_libraries(test_supernodal_numerics PRIVATE solvers_eigen)
    add_test(NAME supernodal_numerics COMMAND test_supernodal_numerics)

    if(BUILD_SOLVER_SIMD_TESTS)
        if(NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" OR
           NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
            message(FATAL_ERROR "SIMD regression variants require GCC/Clang on x86-64")
        endif()
        foreach(isa IN ITEMS sse2 avx2 avx512)
            if(isa STREQUAL "sse2")
                set(test_arch x86-64)
            elseif(isa STREQUAL "avx2")
                set(test_arch haswell)
            else()
                set(test_arch skylake-avx512)
            endif()
            foreach(suite IN ITEMS simd_kernels ldlt_pattern_reuse supernodal_numerics)
                set(variant test_${suite}_${isa})
                add_executable(${variant} tests/test_${suite}.cpp)
                target_link_libraries(${variant} PRIVATE solvers_eigen)
                target_compile_options(${variant} PRIVATE -march=${test_arch})
                add_test(NAME ${suite}_${isa} COMMAND ${variant})
                set_tests_properties(${suite}_${isa} PROPERTIES LABELS "simd;${isa}")
            endforeach()
        endforeach()
    endif()

    add_executable(test_pdlp_numerics tests/test_pdlp_numerics.cpp)
    target_link_libraries(test_pdlp_numerics PRIVATE solvers_eigen)
    add_test(NAME pdlp_numerics COMMAND test_pdlp_numerics)

    if(NOT TARGET solvers_klu)
        add_library(solvers_klu STATIC linear_system/klu/klu_impl.cpp)
        target_link_libraries(solvers_klu PUBLIC solvers_headers)
    endif()
    add_executable(test_klu_numerics tests/test_klu_numerics.cpp)
    target_link_libraries(test_klu_numerics PRIVATE solvers_eigen solvers_klu)
    add_test(NAME klu_numerics COMMAND test_klu_numerics)

    add_executable(test_osqp_numerics tests/test_osqp_numerics.cpp)
    target_link_libraries(test_osqp_numerics PRIVATE solvers_eigen)
    add_test(NAME osqp_numerics COMMAND test_osqp_numerics)

    add_executable(test_piqp_updates tests/test_piqp_updates.cpp)
    target_link_libraries(test_piqp_updates PRIVATE solvers_eigen)
    add_test(NAME piqp_updates COMMAND test_piqp_updates)

    add_executable(test_qdldl_refinement tests/test_qdldl_refinement.cpp)
    target_link_libraries(test_qdldl_refinement PRIVATE solvers_eigen)
    add_test(NAME qdldl_refinement COMMAND test_qdldl_refinement)

    if(BUILD_PDLP AND WITH_CUDA)
        add_executable(test_pdlp_numerics_cuda
            tests/test_pdlp_numerics.cpp src/pdlp/pdlp_cuda.cu)
        target_compile_definitions(test_pdlp_numerics_cuda PRIVATE TEST_PDLP_CUDA)
        target_link_libraries(test_pdlp_numerics_cuda PRIVATE
            solvers_eigen CUDA::cudart CUDA::cusparse CUDA::cublas)
        if(solvers_cpu_arch AND NOT MSVC)
            target_compile_options(test_pdlp_numerics_cuda PRIVATE
                $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-march=${solvers_cpu_arch}>)
        endif()
        set_target_properties(test_pdlp_numerics_cuda PROPERTIES
            INTERPROCEDURAL_OPTIMIZATION OFF)
        add_test(NAME pdlp_numerics_cuda COMMAND test_pdlp_numerics_cuda)
        set_tests_properties(pdlp_numerics_cuda PROPERTIES SKIP_RETURN_CODE 77)
    endif()
endif()

if(BUILD_SOLVER_BENCHMARKS)
    add_executable(bench_supernodal benchmarks/bench_supernodal.cpp)
    target_link_libraries(bench_supernodal PRIVATE solvers_eigen)
endif()
