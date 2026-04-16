#pragma once
// ============================================================
// unet_engine.hpp — U-Net TensorRT inference for lane segmentation
//
// Input:  grayscale 128x128 (bird-eye, CLAHE normalized)
// Output: segmentation mask 128x128 (0=bg, 1=left, 2=right)
//         + polynomial coefficients for each lane
//
// Dense segmentation approach — simpler and faster than row classification.
// ============================================================

#include <string>
#include <vector>
#include <memory>

#include <NvInfer.h>
#include <cuda_runtime.h>
#include <opencv2/opencv.hpp>

static const int UNET_SIZE = 128;

// Polynomial: col = coef[0] + coef[1]*row + coef[2]*row^2
struct LanePolyResult {
    float left[3]  = {0, 0, 0};
    float right[3] = {0, 0, 0};
    bool left_ok   = false;
    bool right_ok  = false;
    int left_points  = 0;
    int right_points = 0;
    // Dispersion recovery: when ghost/overlapping curve contaminates the
    // mask, outliers to the polynomial trend indicate the direction of
    // the ghost. Value in {-1, 0, +1}:
    //   -1 = ghost on LEFT side of polynomial (steer RIGHT to recover)
    //    0 = no dispersion (normal control)
    //   +1 = ghost on RIGHT side of polynomial (steer LEFT to recover)
    int left_recovery_side  = 0;
    int right_recovery_side = 0;
};

class UNetTrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING)
            std::cerr << "[UNet-TRT] " << msg << std::endl;
    }
};

class UNetEngine {
public:
    UNetEngine() = default;
    ~UNetEngine();

    // Load TensorRT engine from file
    bool load(const std::string& engine_path);

    // Run inference: grayscale 128x128 → segmentation mask + polynomials
    // Input: bird-eye L_clahe resized to 128x128
    // proc_w/proc_h: target polynomial coordinate space (320x240)
    LanePolyResult detect(const cv::Mat& birdeye_gray_128, int proc_w, int proc_h);

    // Get the raw segmentation mask (for debug visualization)
    const cv::Mat& last_mask() const { return last_mask_; }

    bool is_loaded() const { return loaded_; }

private:
    void preprocess(const cv::Mat& gray_128);
    LanePolyResult postprocess(int proc_w, int proc_h);

    // TensorRT
    UNetTrtLogger logger_;
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;

    void* buffers_[2] = {nullptr, nullptr};
    cudaStream_t stream_ = nullptr;
    std::vector<float> output_host_;
    std::vector<float> input_host_;

    int input_size_ = 0;
    int output_size_ = 0;
    int num_classes_ = 3;
    int input_idx_ = -1;
    int output_idx_ = -1;
    bool loaded_ = false;

    cv::Mat last_mask_;  // 128x128 segmentation mask (for debug)
};
