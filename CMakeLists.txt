cmake_minimum_required(VERSION 3.20)
project(llm-inference LANGUAGES CXX C)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OSX_DEPLOYMENT_TARGET "14.0")

find_library(ACCELERATE_FW Accelerate)
find_library(FOUNDATION_FW Foundation)
find_library(METAL_FW Metal)
find_library(METAL_PERFORMANCE_SHADERS_FW MetalPerformanceShaders)

add_library(llm_core
  src/core/tensor.cpp
  src/core/config.cpp
  src/kv_cache/kv_cache.cpp
  src/kv_cache/policy.cpp
  src/backend/backend.cpp
  src/backend/cpu_backend.cpp
  src/benchmark/benchmark.cpp
)
target_include_directories(llm_core PUBLIC include)
target_link_libraries(llm_core PRIVATE ${ACCELERATE_FW})
target_compile_options(llm_core PRIVATE -O3 -march=armv8.5-a+fp16+rcpc+dotprod -ffast-math)

add_library(llm_metal src/backend/metal_backend.mm)
target_include_directories(llm_metal PUBLIC include metal)
target_link_libraries(llm_metal PRIVATE ${FOUNDATION_FW} ${METAL_FW} ${METAL_PERFORMANCE_SHADERS_FW})
target_compile_options(llm_metal PRIVATE -O3 -march=armv8.5-a+fp16+rcpc+dotprod -ffast-math)
target_compile_features(llm_metal PRIVATE cxx_std_20)

add_executable(llm_infer src/main.cpp)
target_link_libraries(llm_infer PRIVATE llm_core llm_metal)
target_compile_options(llm_infer PRIVATE -O3 -march=armv8.5-a+fp16+rcpc+dotprod -ffast-math)

add_executable(run_tests tests/test_kv_cache.cpp)
target_link_libraries(run_tests PRIVATE llm_core)
target_compile_options(run_tests PRIVATE -O3 -march=armv8.5-a+fp16+rcpc+dotprod)
