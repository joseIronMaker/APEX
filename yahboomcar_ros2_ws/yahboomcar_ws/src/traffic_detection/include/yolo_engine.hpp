// ============================================================
// yolo_engine.hpp — YOLOv8-nano TensorRT inference
//
// Pre-trained on COCO (80 classes). For APEX we only use:
//   class 11 = stop sign
//
// Input:  BGR frame (any size) → resized to NxN internally
// Output: vector of detections (bbox, confidence, class_id)
//
// Same TensorRT pattern as unet_engine.hpp for consistency.
// ============================================================

#pragma once

#include <string>
#include <vector>
#include <memory>
#include <iostream>

#include <NvInfer.h>
#include <cuda_runtime.h>
#include <opencv2/opencv.hpp>

struct YoloDetection {
    float x1, y1, x2, y2;  // bbox in original image coordinates
    float confidence;
    int class_id;
};

// COCO class IDs we care about
constexpr int COCO_STOP_SIGN = 11;

class YoloTrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING)
            std::cerr << "[YOLO-TRT] " << msg << std::endl;
    }
};

class YoloEngine {
public:
    YoloEngine() = default;
    ~YoloEngine();

    // Load TensorRT engine from file
    bool load(const std::string& engine_path);

    // Run detection on a BGR frame
    // target_class: filter for specific COCO class (-1 = all classes)
    std::vector<YoloDetection> detect(
        const cv::Mat& bgr_frame,
        float conf_thresh = 0.5f,
        float nms_thresh = 0.45f,
        int target_class = -1
    );

    bool is_loaded() const { return loaded_; }
    int input_w() const { return input_w_; }
    int input_h() const { return input_h_; }

private:
    void preprocess(const cv::Mat& bgr_frame);
    std::vector<YoloDetection> postprocess(
        int orig_w, int orig_h,
        float conf_thresh, float nms_thresh, int target_class);

    YoloTrtLogger logger_;
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;

    void* buffers_[2] = {nullptr, nullptr};
    cudaStream_t stream_ = nullptr;
    std::vector<float> input_host_;
    std::vector<float> output_host_;

    int input_size_ = 0;
    int output_size_ = 0;
    int input_w_ = 0, input_h_ = 0;
    int num_classes_ = 80;
    int num_detections_ = 0;
    int input_idx_ = -1, output_idx_ = -1;
    bool loaded_ = false;
};
