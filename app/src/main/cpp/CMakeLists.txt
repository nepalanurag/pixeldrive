cmake_minimum_required(VERSION 3.22.1)
project(pixeldrive_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(pixeldrive_core SHARED
    vision_prep.cpp
    ui_ranker.cpp
    screen_diff.cpp
    text_matcher.cpp
    bpe_tokenizer.cpp
)

target_compile_options(pixeldrive_core PRIVATE
    -O3
    -fvisibility=hidden
    -Wall
    -Wextra
    -Wno-unused-parameter
)

target_link_options(pixeldrive_core PRIVATE -Wl,-z,max-page-size=16384)

target_link_libraries(pixeldrive_core
    android
    jnigraphics
    log
)
