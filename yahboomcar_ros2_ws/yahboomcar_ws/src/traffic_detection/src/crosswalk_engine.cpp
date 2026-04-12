// ============================================================
// crosswalk_engine.cpp — TensorRT inference for tiny crosswalk CNN
//
// Preprocess:  gray 128x128 → normalize [0,1] → GPU
// Inference:   TensorRT FP16
// Postprocess: read 5 floats [conf, cx, cy, w, h] (all sigmoid)
// ============================================================

#include "crosswalk_engine.hpp"
#include <fstream>
#include <cstring>

CrosswalkEngine::~CrosswalkEngine() {
    if (buffers_[0]) cudaFree(buffers_[0]);
    if (buffers_[1]) cudaFree(buffers_[1]);
    if (stream_) cudaStreamDestroy(stream_);
}

bool CrosswalkEngine::load(const std::string& engine_path) {
    std::ifstream file(engine_path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        std::cerr << "[CROSS] Cannot open: " << engine_path << std::endl;
        return false;
    }

    size_t fsize = file.tellg();
    file.seekg(0);
    std::vector<char> data(fsize);
    file.read(data.data(), fsize);
    file.close();

    runtime_.reset(nvinfer1::createInferRuntime(logger_));
    if (!runtime_) return false;

    engine_.reset(runtime_->deserializeCudaEngine(data.data(), fsize));
    if (!engine_) return false;

    context_.reset(engine_->createExecutionContext());
    if (!context_) return false;

    // Discover IO tensors
    int nb = engine_->getNbIOTensors();
    for (int i = 0; i < nb; i++) {
        const char* name = engine_->getIOTensorName(i);
        auto mode = engine_->getTensorIOMode(name);
        auto dims = engine_->getTensorShape(name);

        int size = 1;
        for (int d = 0; d < dims.nbDims; d++) size *= dims.d[d];

        if (mode == nvinfer1::TensorIOMode::kINPUT) {
            input_idx_ = i;
            input_size_ = size;
            std::cout << "[CROSS] Input: ";
            for (int d = 0; d < dims.nbDims; d++)
                std::cout << (d ? "x" : "") << dims.d[d];
            std::cout << " (" << size << " floats)" << std::endl;
        } else {
            output_idx_ = i;
            output_size_ = size;
            std::cout << "[CROSS] Output: ";
            for (int d = 0; d < dims.nbDims; d++)
                std::cout << (d ? "x" : "") << dims.d[d];
            std::cout << " (" << size << " floats)" << std::endl;
        }
    }

    if (output_size_ < 5) {
        std::cerr << "[CROSS] Unexpected output size: " << output_size_ << std::endl;
        return false;
    }

    // Allocate GPU buffers
    cudaMalloc(&buffers_[0], input_size_ * sizeof(float));
    cudaMalloc(&buffers_[1], output_size_ * sizeof(float));
    input_host_.resize(input_size_);
    output_host_.resize(output_size_);
    cudaStreamCreate(&stream_);

    // Set tensor addresses
    const char* in_name = engine_->getIOTensorName(input_idx_);
    const char* out_name = engine_->getIOTensorName(output_idx_);
    context_->setTensorAddress(in_name, buffers_[0]);
    context_->setTensorAddress(out_name, buffers_[1]);

    loaded_ = true;
    std::cout << "[CROSS] Engine loaded: " << engine_path << std::endl;
    return true;
}

CrosswalkResult CrosswalkEngine::infer(const cv::Mat& gray_128) {
    // Normalize [0,1] — input is CV_8UC1 128x128
    const int hw = 128 * 128;
    for (int i = 0; i < hw; i++) {
        input_host_[i] = gray_128.data[i] / 255.0f;
    }

    cudaMemcpyAsync(buffers_[0], input_host_.data(),
                    input_size_ * sizeof(float),
                    cudaMemcpyHostToDevice, stream_);

    context_->enqueueV3(stream_);

    cudaMemcpyAsync(output_host_.data(), buffers_[1],
                    output_size_ * sizeof(float),
                    cudaMemcpyDeviceToHost, stream_);
    cudaStreamSynchronize(stream_);

    return {
        output_host_[0],  // confidence
        output_host_[1],  // cx
        output_host_[2],  // cy
        output_host_[3],  // w
        output_host_[4],  // h
    };
}
