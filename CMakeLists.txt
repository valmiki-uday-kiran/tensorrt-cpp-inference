cmake_minimum_required(VERSION 3.10)
project(TensorRT_Inference)

set(CMAKE_CXX_STANDARD 14)

find_package(CUDA REQUIRED)
find_package(OpenCV REQUIRED)

include_directories(
    /usr/include/x86_64-linux-gnu
    ${CUDA_INCLUDE_DIRS}
    ${OpenCV_INCLUDE_DIRS}
)

link_directories(
    /usr/lib/x86_64-linux-gnu
    ${CUDA_TOOLKIT_ROOT_DIR}/lib64
)

add_executable(tensorrt_infer main.cpp)

target_link_libraries(tensorrt_infer
    nvinfer
    nvinfer_plugin
    cudart
    ${OpenCV_LIBS}
)
