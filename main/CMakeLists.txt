idf_component_register(
    SRCS
        "main.cpp"
        "ui.cpp"
        "bench.cpp"
        "serial_proto.cpp"
    INCLUDE_DIRS "."
    REQUIRES chibi m5unified esp_timer esp_psram driver
)

target_compile_options(${COMPONENT_LIB} PRIVATE -O3)
