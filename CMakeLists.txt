cmake_minimum_required(VERSION 3.20)
set(CMAKE_OSX_DEPLOYMENT_TARGET "26.0" CACHE STRING "Minimum macOS version")
project(glimmer15 LANGUAGES CXX OBJCXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_OBJCXX_EXTENSIONS OFF)

add_executable(bench_frac_q4 tests/bench_frac_q4.mm src/metal_ctx.mm src/safetensors.cpp)
target_include_directories(bench_frac_q4 PRIVATE src)
target_compile_options(bench_frac_q4 PRIVATE -Wall -Wextra $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
# Compile the MSL 4 source at runtime, specialize and cache its pipelines per variant.
target_compile_definitions(bench_frac_q4 PRIVATE GLIMMER_SHADER="${CMAKE_CURRENT_SOURCE_DIR}/shaders/frac_q4.metal")
target_link_libraries(bench_frac_q4 PRIVATE "-framework Foundation" "-framework Metal")

add_library(glimmer_engine STATIC src/engine.mm src/model.cpp src/kv_cache.mm
                                src/metal_ctx.mm src/safetensors.cpp src/dflash2.mm src/prefix_cache.cpp)
add_executable(glimmer15_cli src/main.mm)
add_executable(glimmer15_server src/server.mm)
foreach(app IN ITEMS glimmer15_cli glimmer15_server)
    target_compile_options(${app} PRIVATE -Wall -Wextra -fobjc-arc)
    target_link_libraries(${app} PRIVATE glimmer_engine)
endforeach()
set(GLIMMER_MODEL_SHADERS
    GLIMMER_FQ4="${CMAKE_CURRENT_SOURCE_DIR}/shaders/frac_q4.metal"
    GLIMMER_NORM="${CMAKE_CURRENT_SOURCE_DIR}/shaders/norm_elementwise.metal"
    GLIMMER_KVQ4="${CMAKE_CURRENT_SOURCE_DIR}/shaders/kv_q4.metal"
    GLIMMER_ATTN="${CMAKE_CURRENT_SOURCE_DIR}/shaders/attention.metal"
    GLIMMER_DFLASH="${CMAKE_CURRENT_SOURCE_DIR}/shaders/dflash2.metal"
    GLIMMER_SELECT="${CMAKE_CURRENT_SOURCE_DIR}/shaders/select.metal")
target_compile_definitions(glimmer_engine PRIVATE ${GLIMMER_MODEL_SHADERS})
target_compile_options(glimmer_engine PRIVATE -Wall -Wextra $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
target_compile_definitions(glimmer15_server PRIVATE GLIMMER_CHAT_HELPER="${CMAKE_CURRENT_SOURCE_DIR}/tools/glimmer_chat_helper.py")
target_link_libraries(glimmer_engine PUBLIC "-framework Foundation" "-framework Metal")

include(CTest)
if(BUILD_TESTING)
    add_executable(test_m2_kernels tests/test_m2_kernels.mm src/metal_ctx.mm)
    target_include_directories(test_m2_kernels PRIVATE src)
    target_compile_definitions(test_m2_kernels PRIVATE ${GLIMMER_MODEL_SHADERS})
    target_compile_options(test_m2_kernels PRIVATE -Wall -Wextra -fobjc-arc)
    target_link_libraries(test_m2_kernels PRIVATE "-framework Foundation" "-framework Metal")
    add_test(NAME m2_kernels COMMAND test_m2_kernels)
endif()
