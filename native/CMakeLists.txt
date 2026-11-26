cmake_minimum_required(VERSION 3.18)
project(yolobase_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Enforce MSVC on Windows to guarantee identical CRT/ABI with Python 3.12 + PyTorch + OpenCV
if(WIN32 AND NOT MSVC)
    message(FATAL_ERROR "On Windows, yolobase_native MUST be built with MSVC (not MinGW) to match Python/PyTorch CRT.")
endif()

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)

execute_process(
    COMMAND "${Python_EXECUTABLE}" -c "import pybind11; print(pybind11.get_cmake_dir())"
    OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE PYBIND11_RES
)
if(NOT PYBIND11_RES EQUAL 0)
    message(FATAL_ERROR "Failed to locate pybind11 cmake directory via ${Python_EXECUTABLE}")
endif()
list(APPEND CMAKE_PREFIX_PATH "${PYBIND11_CMAKE_DIR}")
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(yolobase_native MODULE
    src/frame_hub.cpp
    src/bytetrack.cpp
    src/kinematics.cpp
    src/module.cpp
)

target_include_directories(yolobase_native PRIVATE src)

if(MSVC)
    target_compile_options(yolobase_native PRIVATE /O2 /Oi /GL /EHsc /utf-8 /W3 /wd4244 /wd4267)
    target_link_options(yolobase_native PRIVATE /LTCG)
else()
    target_compile_options(yolobase_native PRIVATE -O3 -fPIC -Wall)
endif()

# Place compiled extension directly into yolobase/native/
set_target_properties(yolobase_native PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/../yolobase/native"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/../yolobase/native"
)
foreach(CFG DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
    set_target_properties(yolobase_native PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY_${CFG} "${CMAKE_SOURCE_DIR}/../yolobase/native"
        RUNTIME_OUTPUT_DIRECTORY_${CFG} "${CMAKE_SOURCE_DIR}/../yolobase/native"
    )
endforeach()
