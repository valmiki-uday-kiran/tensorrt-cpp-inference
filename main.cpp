#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <opencv2/opencv.hpp>
#include <fstream>
#include <iostream>
#include <vector>
#include <chrono>
#include <algorithm>

using namespace nvinfer1;

// Logger for TensorRT
class Logger : public ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kINFO)
            std::cout << msg << std::endl;
    }
} logger;

// Load engine file
std::vector<char> loadEngine(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        std::cerr << "Error: Unable to open engine file!" << std::endl;
        return {};
    }
    return std::vector<char>((std::istreambuf_iterator<char>(file)),
                              std::istreambuf_iterator<char>());
}

int main() {

    std::string enginePath = "resnet50.engine";

    // ---------------------------
    // Load TensorRT engine
    // ---------------------------
    auto engineData = loadEngine(enginePath);
    if (engineData.empty()) return -1;

    std::cout << "Loaded engine size: "
              << engineData.size() / (1024 * 1024)
              << " MiB" << std::endl;

    IRuntime* runtime = createInferRuntime(logger);
    ICudaEngine* engine = runtime->deserializeCudaEngine(engineData.data(), engineData.size());
    IExecutionContext* context = engine->createExecutionContext();

    const char* inputName = engine->getIOTensorName(0);
    const char* outputName = engine->getIOTensorName(1);

    // ---------------------------
    // Allocate GPU memory
    // ---------------------------
    float* inputBuffer;
    float* outputBuffer;

    cudaMalloc((void**)&inputBuffer, 1 * 3 * 224 * 224 * sizeof(float));
    cudaMalloc((void**)&outputBuffer, 1 * 1000 * sizeof(float));

    context->setTensorAddress(inputName, inputBuffer);
    context->setTensorAddress(outputName, outputBuffer);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // ---------------------------
    // Load image
    // ---------------------------
    cv::Mat image = cv::imread("test.jpg");
    if (image.empty()) {
        std::cerr << "Error loading image!" << std::endl;
        return -1;
    }

    cv::resize(image, image, cv::Size(224, 224));
    image.convertTo(image, CV_32F, 1.0 / 255);

    // HWC → CHW conversion
    std::vector<float> inputTensor(1 * 3 * 224 * 224);
    int channelSize = 224 * 224;

    for (int c = 0; c < 3; ++c) {
        for (int i = 0; i < 224; ++i) {
            for (int j = 0; j < 224; ++j) {
                inputTensor[c * channelSize + i * 224 + j] =
                    image.at<cv::Vec3f>(i, j)[c];
            }
        }
    }

    // Copy input tensor to GPU
    cudaMemcpy(inputBuffer,
               inputTensor.data(),
               inputTensor.size() * sizeof(float),
               cudaMemcpyHostToDevice);

    // ---------------------------
    // Warmup runs (GPU stabilization)
    // ---------------------------
    for (int i = 0; i < 5; i++) {
        context->enqueueV3(stream);
        cudaStreamSynchronize(stream);
    }

    // ---------------------------
    // Timed inference
    // ---------------------------
    auto start = std::chrono::high_resolution_clock::now();

    context->enqueueV3(stream);
    cudaStreamSynchronize(stream);

    auto end = std::chrono::high_resolution_clock::now();

    double latency =
        std::chrono::duration<double, std::milli>(end - start).count();

    std::cout << "Inference latency: " << latency << " ms" << std::endl;

    // ---------------------------
    // Copy output back to CPU
    // ---------------------------
    std::vector<float> output(1000);
    cudaMemcpy(output.data(),
               outputBuffer,
               1000 * sizeof(float),
               cudaMemcpyDeviceToHost);

    // Find predicted class index
    int predictedClass =
        std::max_element(output.begin(), output.end()) - output.begin();

    std::cout << "Predicted class index: " << predictedClass << std::endl;

    // ---------------------------
    // Cleanup
    // ---------------------------
    cudaFree(inputBuffer);
    cudaFree(outputBuffer);
    cudaStreamDestroy(stream);

    delete context;
    delete engine;
    delete runtime;

    return 0;
}
