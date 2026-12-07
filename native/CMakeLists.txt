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

add_library(mars_titan_native_options INTERFACE)
add_library(mars_titan::native_options ALIAS mars_titan_native_options)
target_compile_features(mars_titan_native_options INTERFACE cxx_std_20)
target_compile_options(mars_titan_native_options INTERFACE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -fno-fast-math>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<BOOL:${MARS_TITAN_WARNINGS_AS_ERRORS}>>:-Werror>
)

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
    # Arquitecturas declaradas explícitamente: sm_89 (Ada), sm_90 (H100 Hopper), sm_120
    # (RTX PRO 6000 Blackwell) y sm_121 (DGX Spark GB10). Solo SASS, sin PTX.
    set(CMAKE_CUDA_ARCHITECTURES "89-real;90-real;120-real;121-real" CACHE STRING "Arquitecturas CUDA declaradas")
    if(CMAKE_CUDA_ARCHITECTURES MATCHES "^(native|all|all-major)$")
        message(FATAL_ERROR "Las arquitecturas CUDA se declaran una a una para no depender de la máquina")
    endif()
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_EXTENSIONS OFF)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    target_compile_features(mars_titan_native_options INTERFACE cuda_std_20)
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
    mars_titan_configure_target(v15_multiagent_sim)

    add_library(v15_rollout_soa SHARED src/v15_rollout_soa.cpp)
    target_include_directories(v15_rollout_soa PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
    if(OpenMP_CXX_FOUND)
        target_link_libraries(v15_rollout_soa PUBLIC OpenMP::OpenMP_CXX)
    endif()
    mars_titan_configure_target(v15_rollout_soa)

    if(BUILD_TESTING)
        add_executable(test_v15_world_sim_core tests/test_v15_world_sim_core.cpp)
        target_link_libraries(test_v15_world_sim_core PRIVATE v15_world_sim_core)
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
    endif()
endif()
