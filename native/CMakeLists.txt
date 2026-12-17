cmake_minimum_required(VERSION 3.24)

project(mars_titan_native VERSION 15.0.0 LANGUAGES C CXX)

set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(MARS_TITAN_ENABLE_CUDA "Configurar las herramientas de CUDA" OFF)
option(MARS_TITAN_WARNINGS_AS_ERRORS "Tratar avisos propios como errores" OFF)
option(MARS_TITAN_BUILD_SIMULATION "Compilar la biblioteca de simulación base" ON)
option(MARS_TITAN_BUILD_V15_ENGINES "Compilar los motores C++20 canónicos V15" ON)
option(MARS_TITAN_BUILD_NANOBIND "Habilitar compilacion opcional de enlace acompanante C++20 nanobind (Tier 2, OFF por defecto)" OFF)
set(MARS_TITAN_SANITIZER "none" CACHE STRING "Sanitizador nativo: none, address-undefined, address, thread, memory")
set_property(CACHE MARS_TITAN_SANITIZER PROPERTY STRINGS none address-undefined address thread memory)
option(MARS_TITAN_ENABLE_COVERAGE "Instrumentar cobertura de líneas y ramas" OFF)
option(MARS_TITAN_PROFILE "Conservar punteros de pila para perfilado" OFF)
option(MARS_TITAN_ENABLE_IPO "Activar LTO/IPO cuando sea compatible" OFF)
option(MARS_TITAN_NATIVE_ARCH "Enable bare-metal -march=native -mtune=native (AMD EPYC G4 x86-64 & ARM64 Grace) while preserving strict IEEE -fno-fast-math -ffp-contract=off" OFF)
set(MARS_TITAN_ARCH_PROFILE "NONE" CACHE STRING "Optional explicit ISA profile preserving strict IEEE -fno-fast-math -ffp-contract=off: NONE, PORTABLE_X86_64_V4, ZNVER4, ZNVER5, ARM64_GRACE")
set_property(CACHE MARS_TITAN_ARCH_PROFILE PROPERTY STRINGS NONE PORTABLE_X86_64_V4 ZNVER4 ZNVER5 ARM64_GRACE)

add_library(mars_titan_native_options INTERFACE)
add_library(mars_titan::native_options ALIAS mars_titan_native_options)
target_compile_features(mars_titan_native_options INTERFACE cxx_std_20)
target_compile_options(mars_titan_native_options INTERFACE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU,Clang,AppleClang>>:-Wall -Wextra -fno-fast-math -ffp-contract=off>
    $<$<AND:$<COMPILE_LANGUAGE:C>,$<C_COMPILER_ID:GNU,Clang,AppleClang>>:-Wall -Wextra -fno-fast-math -ffp-contract=off>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU,Clang,AppleClang>,$<BOOL:${MARS_TITAN_NATIVE_ARCH}>>:-O3 -march=native -mtune=native -fno-fast-math -ffp-contract=off>
    $<$<AND:$<COMPILE_LANGUAGE:C>,$<C_COMPILER_ID:GNU,Clang,AppleClang>,$<BOOL:${MARS_TITAN_NATIVE_ARCH}>>:-O3 -march=native -mtune=native -fno-fast-math -ffp-contract=off>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/W4 /fp:strict>
    $<$<AND:$<COMPILE_LANGUAGE:C>,$<C_COMPILER_ID:MSVC>>:/W4 /fp:strict>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU,Clang,AppleClang>,$<BOOL:${MARS_TITAN_WARNINGS_AS_ERRORS}>>:-Werror>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>,$<BOOL:${MARS_TITAN_WARNINGS_AS_ERRORS}>>:/WX>
)

if(NOT MARS_TITAN_NATIVE_ARCH AND NOT MARS_TITAN_ARCH_PROFILE STREQUAL "NONE")
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
        if(MARS_TITAN_ARCH_PROFILE STREQUAL "PORTABLE_X86_64_V4")
            target_compile_options(mars_titan_native_options INTERFACE
                $<$<COMPILE_LANGUAGE:C,CXX>:-march=x86-64-v4 -mfma -fno-fast-math -ffp-contract=off>
            )
        elseif(MARS_TITAN_ARCH_PROFILE STREQUAL "ZNVER4")
            target_compile_options(mars_titan_native_options INTERFACE
                $<$<COMPILE_LANGUAGE:C,CXX>:-march=znver4 -fno-fast-math -ffp-contract=off>
            )
        elseif(MARS_TITAN_ARCH_PROFILE STREQUAL "ZNVER5")
            target_compile_options(mars_titan_native_options INTERFACE
                $<$<COMPILE_LANGUAGE:C,CXX>:-march=znver5 -fno-fast-math -ffp-contract=off>
            )
        elseif(MARS_TITAN_ARCH_PROFILE STREQUAL "ARM64_GRACE")
            target_compile_options(mars_titan_native_options INTERFACE
                $<$<COMPILE_LANGUAGE:C,CXX>:-mcpu=neoverse-v2 -fno-fast-math -ffp-contract=off>
            )
        else()
            message(FATAL_ERROR "Valor no reconocido para MARS_TITAN_ARCH_PROFILE: ${MARS_TITAN_ARCH_PROFILE}")
        endif()
    endif()
endif()

if(MARS_TITAN_SANITIZER STREQUAL "address-undefined")
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
        target_compile_options(mars_titan_native_options INTERFACE -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer)
        target_link_options(mars_titan_native_options INTERFACE -fsanitize=address,undefined -fno-sanitize-recover=all)
    else()
        message(FATAL_ERROR "MARS_TITAN_SANITIZER=address-undefined requiere GCC o Clang")
    endif()
elseif(MARS_TITAN_SANITIZER STREQUAL "address")
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
        target_compile_options(mars_titan_native_options INTERFACE -fsanitize=address -fno-omit-frame-pointer)
        target_link_options(mars_titan_native_options INTERFACE -fsanitize=address)
    elseif(MSVC)
        target_compile_options(mars_titan_native_options INTERFACE /fsanitize=address)
    endif()
elseif(MARS_TITAN_SANITIZER STREQUAL "thread")
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
        target_compile_options(mars_titan_native_options INTERFACE -fsanitize=thread -fno-omit-frame-pointer)
        target_link_options(mars_titan_native_options INTERFACE -fsanitize=thread)
    else()
        message(FATAL_ERROR "MARS_TITAN_SANITIZER=thread requiere GCC o Clang")
    endif()
elseif(MARS_TITAN_SANITIZER STREQUAL "memory")
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        target_compile_options(mars_titan_native_options INTERFACE -fsanitize=memory -fsanitize-memory-track-origins=2 -fno-omit-frame-pointer)
        target_link_options(mars_titan_native_options INTERFACE -fsanitize=memory)
    else()
        message(FATAL_ERROR "MARS_TITAN_SANITIZER=memory requiere Clang")
    endif()
elseif(NOT MARS_TITAN_SANITIZER STREQUAL "none")
    message(FATAL_ERROR "Valor no reconocido para MARS_TITAN_SANITIZER: ${MARS_TITAN_SANITIZER}")
endif()

if(MARS_TITAN_ENABLE_COVERAGE)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        target_compile_options(mars_titan_native_options INTERFACE -fprofile-instr-generate -fcoverage-mapping)
        target_link_options(mars_titan_native_options INTERFACE -fprofile-instr-generate -fcoverage-mapping)
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        target_compile_options(mars_titan_native_options INTERFACE --coverage)
        target_link_options(mars_titan_native_options INTERFACE --coverage)
    endif()
endif()

if(MARS_TITAN_PROFILE AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(mars_titan_native_options INTERFACE -fno-omit-frame-pointer)
endif()

if(MARS_TITAN_ENABLE_IPO)
    include(CheckIPOSupported)
    check_ipo_supported(RESULT _mt_ipo_supported OUTPUT _mt_ipo_msg)
    if(_mt_ipo_supported)
        set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ON)
    else()
        message(WARNING "IPO solicitado pero no disponible: ${_mt_ipo_msg}")
    endif()
endif()

function(mars_titan_configure_target target)
    if(NOT TARGET ${target})
        message(FATAL_ERROR "No existe el objetivo nativo solicitado: ${target}")
    endif()
    target_link_libraries(${target} PRIVATE mars_titan::native_options)
    set_target_properties(${target} PROPERTIES
        C_STANDARD 17 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF
        CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF
        POSITION_INDEPENDENT_CODE ON
        EXPORT_COMPILE_COMMANDS ON
    )
endfunction()

if(MARS_TITAN_ENABLE_CUDA)
    # Arquitecturas Blackwell declaradas explícitamente: sm_100 (B200 A4 contingencia),
    # sm_120 (RTX 5050 / RTX PRO 6000 Blackwell) y sm_121 (DGX Spark GB10). Solo SASS, sin PTX.
    # Hopper (sm_90) y Ada (sm_89) excluidos de forma estricta (fail-closed Blackwell-only).
    set(CMAKE_CUDA_ARCHITECTURES "100-real;120-real;121-real" CACHE STRING "Arquitecturas CUDA Blackwell declaradas")
    if(CMAKE_CUDA_ARCHITECTURES MATCHES "^(native|all|all-major)$")
        message(FATAL_ERROR "Las arquitecturas CUDA se declaran una a una para no depender de la máquina")
    endif()
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_EXTENSIONS OFF)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    target_compile_features(mars_titan_native_options INTERFACE cuda_std_20)
    # Strict IEEE-754 FP32 on Blackwell CUDA: --ftz=false --prec-div=true --prec-sqrt=true.
    # IEEE fma.rn.f32 remains allowed on GPU neural/Kahan kernels (no blanket --fmad=false);
    # CPU C/C++ keeps -ffp-contract=off for cross-ISA exact parity.
    target_compile_options(mars_titan_native_options INTERFACE
        $<$<COMPILE_LANGUAGE:CUDA>:--ftz=false;--prec-div=true;--prec-sqrt=true>
    )
    message(STATUS "CUDA configurada con las herramientas ${CUDAToolkit_VERSION}")
endif()

include(CTest)

if(MARS_TITAN_BUILD_SIMULATION)
    add_library(mars_titan_simulation SHARED src/simulation.cpp)
    target_include_directories(mars_titan_simulation
        PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
        PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src"
    )
    mars_titan_configure_target(mars_titan_simulation)
endif()

if(MARS_TITAN_BUILD_V15_ENGINES)
    find_package(OpenMP COMPONENTS CXX)

    add_library(v15_world_sim_core SHARED src/v15_world_sim_core.cpp)
    target_include_directories(v15_world_sim_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
    mars_titan_configure_target(v15_world_sim_core)

    add_library(v15_multiagent_sim SHARED src/v15_multiagent_sim.cpp)
    target_include_directories(v15_multiagent_sim PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
    if(OpenMP_CXX_FOUND)
        target_link_libraries(v15_multiagent_sim PUBLIC OpenMP::OpenMP_CXX)
    endif()
    mars_titan_configure_target(v15_multiagent_sim)

    add_library(v15_rollout_soa SHARED src/v15_rollout_soa.cpp)
    target_include_directories(v15_rollout_soa PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_link_libraries(v15_rollout_soa PRIVATE v15_world_sim_core)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(v15_rollout_soa PUBLIC OpenMP::OpenMP_CXX)
    endif()
    mars_titan_configure_target(v15_rollout_soa)

    add_library(v15_wave4_sim_upgrade SHARED src/wave4_v15_sim_upgrade.cpp)
    target_include_directories(v15_wave4_sim_upgrade PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_link_libraries(v15_wave4_sim_upgrade PRIVATE v15_world_sim_core)
    mars_titan_configure_target(v15_wave4_sim_upgrade)

    add_library(v15_wave4c_accel SHARED src/wave4c_native_cpp20_accel.cpp)
    mars_titan_configure_target(v15_wave4c_accel)

    if(BUILD_TESTING)
        add_executable(test_v15_world_sim_core tests/test_v15_world_sim_core.cpp)
        target_link_libraries(test_v15_world_sim_core PRIVATE v15_world_sim_core mars_titan_simulation)
        mars_titan_configure_target(test_v15_world_sim_core)
        add_test(NAME v15_world_sim_core COMMAND test_v15_world_sim_core)
        set_tests_properties(v15_world_sim_core PROPERTIES TIMEOUT 120 LABELS "unit;v15")

        add_executable(test_v15_multiagent_sim tests/test_v15_multiagent_sim.cpp)
        target_link_libraries(test_v15_multiagent_sim PRIVATE v15_multiagent_sim)
        mars_titan_configure_target(test_v15_multiagent_sim)
        add_test(NAME v15_multiagent_sim COMMAND test_v15_multiagent_sim)
        set_tests_properties(v15_multiagent_sim PROPERTIES TIMEOUT 120 LABELS "unit;v15")

        add_executable(test_v15_rollout_soa tests/test_v15_rollout_soa.cpp)
        target_link_libraries(test_v15_rollout_soa PRIVATE v15_rollout_soa v15_world_sim_core)
        mars_titan_configure_target(test_v15_rollout_soa)
        add_test(NAME v15_rollout_soa COMMAND test_v15_rollout_soa)
        set_tests_properties(v15_rollout_soa PROPERTIES TIMEOUT 120 LABELS "unit;v15")

        add_executable(test_v15_baremetal_w3b tests/test_v15_baremetal_w3b.cpp)
        target_include_directories(test_v15_baremetal_w3b PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
        target_link_libraries(test_v15_baremetal_w3b PRIVATE v15_rollout_soa v15_world_sim_core)
        if(OpenMP_CXX_FOUND)
            target_link_libraries(test_v15_baremetal_w3b PRIVATE OpenMP::OpenMP_CXX)
        endif()
        mars_titan_configure_target(test_v15_baremetal_w3b)
        add_test(NAME v15_baremetal_w3b COMMAND test_v15_baremetal_w3b)
        set_tests_properties(v15_baremetal_w3b PROPERTIES TIMEOUT 120 LABELS "unit;v15")

        add_executable(test_wave4_cpp20_sim_upgrade tests/test_wave4_cpp20_sim_upgrade.cpp)
        target_link_libraries(test_wave4_cpp20_sim_upgrade PRIVATE v15_wave4_sim_upgrade v15_world_sim_core)
        mars_titan_configure_target(test_wave4_cpp20_sim_upgrade)
        add_test(NAME v15_wave4_cpp20_sim_upgrade COMMAND test_wave4_cpp20_sim_upgrade)
        set_tests_properties(v15_wave4_cpp20_sim_upgrade PROPERTIES TIMEOUT 180 LABELS "unit;v15;wave4")

        add_executable(test_wave4c_cpp20_accel tests/test_wave4c_cpp20_accel.cpp)
        target_link_libraries(test_wave4c_cpp20_accel PRIVATE v15_wave4c_accel)
        mars_titan_configure_target(test_wave4c_cpp20_accel)
        add_test(NAME v15_wave4c_cpp20_accel COMMAND test_wave4c_cpp20_accel)
        set_tests_properties(v15_wave4c_cpp20_accel PROPERTIES TIMEOUT 180 LABELS "unit;v15;wave4")
    endif()
endif()
