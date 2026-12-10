cmake_minimum_required(VERSION 3.22)
project(vocom_audio_jni C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

add_library(vocom_audio_jni SHARED vocom_audio_jni.c)
target_include_directories(vocom_audio_jni PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

find_library(ANDROID_LOG_LIBRARY log)
target_link_libraries(vocom_audio_jni ${ANDROID_LOG_LIBRARY})
