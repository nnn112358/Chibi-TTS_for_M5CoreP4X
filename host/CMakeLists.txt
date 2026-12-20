cmake_minimum_required(VERSION 3.16)
project(chibi_corep4x_host LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ZLIB REQUIRED)
find_package(Threads REQUIRED)

set(CHIBI_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../components/chibi")
set(CHIBI_SRCS
    "${CHIBI_DIR}/src/text.cpp"
    "${CHIBI_DIR}/src/model_loader.cpp"
    "${CHIBI_DIR}/src/runtime.cpp"
    "${CHIBI_DIR}/src/kernels_ref.cpp"
    "${CHIBI_DIR}/src/matmul_q8.cpp"
    "${CHIBI_DIR}/src/matmul_q4.cpp"
    "${CHIBI_DIR}/src/nn_ops.cpp"
    "${CHIBI_DIR}/src/attention.cpp"
    "${CHIBI_DIR}/src/engine.cpp"
    "${CHIBI_DIR}/src/vocoder.cpp"
)

add_library(chibi_core STATIC ${CHIBI_SRCS})
target_include_directories(chibi_core PUBLIC "${CHIBI_DIR}/include")
target_compile_options(chibi_core PRIVATE -O3 -ffp-contract=off -fPIC)
target_link_libraries(chibi_core PUBLIC ZLIB::ZLIB Threads::Threads)

add_library(chibi_corep4x SHARED capi.cpp)
target_compile_options(chibi_corep4x PRIVATE -O3)
target_link_libraries(chibi_corep4x PRIVATE chibi_core)

add_executable(chibi_host main.cpp)
target_compile_options(chibi_host PRIVATE -O3)
target_link_libraries(chibi_host PRIVATE chibi_core)
