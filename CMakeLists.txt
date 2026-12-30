cmake_minimum_required(VERSION 3.24)
project(catlak LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

# onnx runtime'i derlemiyorum, resmi hazir paketi surumu ve ozeti sabit olarak indiriyorum
include(FetchContent)
set(ORT_SURUM 1.32.0)
if(WIN32)
  set(ORT_PAKET onnxruntime-win-x64-${ORT_SURUM}.zip)
  set(ORT_OZET aaa1d04fcf86bd31e84b90bc0cbde80e632bd0720dcc5d8ba05c4fe45c09d127)
else()
  set(ORT_PAKET onnxruntime-linux-x64-${ORT_SURUM}.tgz)
  set(ORT_OZET bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503)
endif()
FetchContent_Declare(ort
  URL https://github.com/microsoft/onnxruntime/releases/download/v${ORT_SURUM}/${ORT_PAKET}
  URL_HASH SHA256=${ORT_OZET})
FetchContent_MakeAvailable(ort)
# linux paketinin kendi cmake dosyasi olmayan klasorleri gosteriyor (lib64), o yuzden kendim tanitiyorum
add_library(onnxruntime SHARED IMPORTED)
target_include_directories(onnxruntime INTERFACE ${ort_SOURCE_DIR}/include)
if(WIN32)
  set_target_properties(onnxruntime PROPERTIES
    IMPORTED_LOCATION ${ort_SOURCE_DIR}/lib/onnxruntime.dll
    IMPORTED_IMPLIB ${ort_SOURCE_DIR}/lib/onnxruntime.lib)
else()
  set_target_properties(onnxruntime PROPERTIES IMPORTED_LOCATION ${ort_SOURCE_DIR}/lib/libonnxruntime.so)
endif()

find_package(OpenCV 5 REQUIRED COMPONENTS core imgproc imgcodecs)

if(MSVC)
  add_compile_options(/W4 /utf-8)
else()
  add_compile_options(-Wall -Wextra)
endif()

add_library(catlak_ortak STATIC src/catlak.cpp)
target_include_directories(catlak_ortak PUBLIC src)
target_link_libraries(catlak_ortak PUBLIC onnxruntime ${OpenCV_LIBS})

add_executable(catlak src/ana.cpp)
add_executable(testler test/testler.cpp)
add_executable(hiz_olc olcum/hiz_olc.cpp)

foreach(hedef catlak testler hiz_olc)
  target_link_libraries(${hedef} PRIVATE catlak_ortak)
  if(WIN32)
    # dll'ler exe'nin yaninda olmazsa program acilmiyor
    add_custom_command(TARGET ${hedef} POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_RUNTIME_DLLS:${hedef}> $<TARGET_FILE_DIR:${hedef}>
      COMMAND_EXPAND_LISTS)
  endif()
endforeach()

enable_testing()
add_test(NAME birim COMMAND testler)
