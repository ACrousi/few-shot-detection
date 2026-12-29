cmake_minimum_required(VERSION 3.24)
# Jetson Thor. Allow cross-compilation without querying a live GPU.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 110)
endif()
project(nvdcf_bridge LANGUAGES CXX CUDA)
set(DEEPSTREAM_DIR "/opt/nvidia/deepstream/deepstream-9.1" CACHE PATH "DeepStream 9.1 SDK root")
find_package(CUDAToolkit REQUIRED)
find_path(DEEPSTREAM_INCLUDE_DIR nvdstracker.h
  PATHS "${DEEPSTREAM_DIR}/sources/includes" NO_DEFAULT_PATH REQUIRED)
# JetPack may mount the libraries under nvidia while DeepStream links to tegra.
set(NVBUF_LIBRARY_DIRS
  "${DEEPSTREAM_DIR}/lib"
  "/usr/lib/${CMAKE_LIBRARY_ARCHITECTURE}/nvidia"
  "/usr/lib/${CMAKE_LIBRARY_ARCHITECTURE}/tegra")
find_library(NVBUF_SURFACE nvbufsurface PATHS ${NVBUF_LIBRARY_DIRS} NO_DEFAULT_PATH REQUIRED)
find_library(NVBUF_TRANSFORM nvbufsurftransform PATHS ${NVBUF_LIBRARY_DIRS} NO_DEFAULT_PATH REQUIRED)

add_executable(nvdcf_bridge nvdcf_bridge.cpp resize.cu)
target_compile_features(nvdcf_bridge PRIVATE cxx_std_17 cuda_std_17)
target_include_directories(nvdcf_bridge PRIVATE "${DEEPSTREAM_INCLUDE_DIR}")
target_link_libraries(nvdcf_bridge PRIVATE CUDA::cudart ${CMAKE_DL_LIBS} "${NVBUF_SURFACE}" "${NVBUF_TRANSFORM}")
set_target_properties(nvdcf_bridge PROPERTIES
  CUDA_RUNTIME_LIBRARY Shared
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../artifacts/nvdcf")
