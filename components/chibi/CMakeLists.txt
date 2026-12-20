set(CHIBI_SRCS
    "src/text.cpp"
    "src/model_loader.cpp"
    "src/runtime.cpp"
    "src/kernels_ref.cpp"
    "src/matmul_q8.cpp"
    "src/matmul_q4.cpp"
    "src/nn_ops.cpp"
    "src/attention.cpp"
    "src/engine.cpp"
    "src/vocoder.cpp"
)

if(CONFIG_IDF_TARGET_ESP32P4)
    list(APPEND CHIBI_SRCS "src/kernels_pie.S")
endif()

idf_component_register(
    SRCS ${CHIBI_SRCS}
    INCLUDE_DIRS "include"
    REQUIRES esp_partition esp_timer esp_rom
)

target_compile_options(${COMPONENT_LIB} PRIVATE -O3 -ffp-contract=off)
