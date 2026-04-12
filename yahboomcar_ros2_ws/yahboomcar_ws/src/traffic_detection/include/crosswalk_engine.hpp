// ============================================================
// crosswalk_engine.hpp — Tiny crosswalk bbox detector (TensorRT)
//
// Input:  128x128 grayscale bird-eye (cv::Mat CV_8UC1)
// Output: CrosswalkResult { confidence, cx, cy, w, h } (0-1)
//
// Model: 4x(Conv+BN+ReLU+MaxPool) → GAP → FC→5 (all sigmoid)
// ~200k params, <0.5ms FP16 on Jetson Orin Nano
// ============================================================

#pragma once

#include <string>
#include <memory>
#include <iostream>
#include <vector>

#include <NvInfer.h>
#include <cuda_runtime.h>
#include <opencv2/core.hpp>

struct CrosswalkResult {
    float confidence;
    float cx, cy, w, h;  // normalized 0-1 in 128x128 space
};

class CrosswalkTrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING)
            std::cerr << "[CROSS-TRT] " << msg << std::endl;
    }
};

class CrosswalkEngine {
public:
    CrosswalkEngine() = default;
    ~CrosswalkEngine();

    bool load(const std::string& engine_path);
    CrosswalkResult infer(const cv::Mat& gray_128);
    bool is_loaded() const { return loaded_; }

private:
    CrosswalkTrtLogger logger_;
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;

    void* buffers_[2] = {nullptr, nullptr};
    cudaStream_t stream_ = nullptr;
    std::vector<float> input_host_;
    std::vector<float> output_host_;

    int input_size_ = 0;
    int output_size_ = 0;
    int input_idx_ = -1, output_idx_ = -1;
    bool loaded_ = false;
};
