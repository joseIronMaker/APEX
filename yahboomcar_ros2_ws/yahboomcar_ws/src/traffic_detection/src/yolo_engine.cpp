// ============================================================
// yolo_engine.cpp — YOLOv8-nano TensorRT inference
//
// Preprocess:  BGR → resize to NxN → RGB → normalize [0,1] → CHW → GPU
// Inference:   TensorRT FP16
// Postprocess: parse [1, 84, N] → filter conf → NMS → detections
//
// YOLOv8 ONNX output format (ultralytics export):
//   Shape: [1, 4 + num_classes, num_detections]
//   Rows 0-3: cx, cy, w, h  (in input pixel coords)
//   Rows 4-83: class confidence scores
// ============================================================

#include "yolo_engine.hpp"
#include <fstream>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <numeric>

YoloEngine::~YoloEngine() {
    if (buffers_[0]) cudaFree(buffers_[0]);
    if (buffers_[1]) cudaFree(buffers_[1]);
    if (stream_) cudaStreamDestroy(stream_);
}

bool YoloEngine::load(const std::string& engine_path) {
    std::ifstream file(engine_path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        std::cerr << "[YOLO] Cannot open: " << engine_path << std::endl;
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

    // Inspect IO tensors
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
            // Input shape: [1, 3, H, W]
            if (dims.nbDims == 4) {
                input_h_ = dims.d[2];
                input_w_ = dims.d[3];
            }
            std::cout << "[YOLO] Input: " << dims.d[0];
            for (int d = 1; d < dims.nbDims; d++) std::cout << "x" << dims.d[d];
            std::cout << " (" << size << " floats)" << std::endl;
        } else {
            output_idx_ = i;
            output_size_ = size;
            // Output shape: [1, 84, N] where 84 = 4 + 80 classes
            if (dims.nbDims == 3) {
                num_classes_ = dims.d[1] - 4;
                num_detections_ = dims.d[2];
            }
            std::cout << "[YOLO] Output: " << dims.d[0];
            for (int d = 1; d < dims.nbDims; d++) std::cout << "x" << dims.d[d];
            std::cout << " (classes=" << num_classes_ << " dets=" << num_detections_ << ")" << std::endl;
        }
    }

    if (input_w_ == 0 || num_detections_ == 0) {
        std::cerr << "[YOLO] Failed to parse engine dimensions" << std::endl;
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
    std::cout << "[YOLO] Engine loaded: " << input_w_ << "x" << input_h_
              << " → " << num_detections_ << " candidates, "
              << num_classes_ << " classes" << std::endl;
    return true;
}

// ============================================================
// Preprocess: BGR → resize → RGB → [0,1] → CHW
// ============================================================
void YoloEngine::preprocess(const cv::Mat& bgr_frame) {
    cv::Mat resized, rgb;
    cv::resize(bgr_frame, resized, cv::Size(input_w_, input_h_));
    cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);

    // HWC → CHW, normalized to [0,1]
    int hw = input_h_ * input_w_;
    for (int c = 0; c < 3; c++) {
        for (int i = 0; i < hw; i++) {
            input_host_[c * hw + i] = rgb.data[i * 3 + c] / 255.0f;
        }
    }

    cudaMemcpyAsync(buffers_[0], input_host_.data(),
                    input_size_ * sizeof(float),
                    cudaMemcpyHostToDevice, stream_);
}

// ============================================================
// Postprocess: parse [1, 84, N] → filter → NMS
//
// YOLOv8 output layout (transposed vs v5):
//   output[row][col] where row = 0..83, col = 0..N-1
//   row 0: cx, row 1: cy, row 2: w, row 3: h
//   row 4..83: class scores (no objectness in v8)
// ============================================================
std::vector<YoloDetection> YoloEngine::postprocess(
        int orig_w, int orig_h,
        float conf_thresh, float nms_thresh, int target_class) {

    cudaMemcpyAsync(output_host_.data(), buffers_[1],
                    output_size_ * sizeof(float),
                    cudaMemcpyDeviceToHost, stream_);
    cudaStreamSynchronize(stream_);

    // Scale factors from input size to original image
    float sx = (float)orig_w / input_w_;
    float sy = (float)orig_h / input_h_;

    int stride = num_detections_;  // output is [1, 84, N] row-major
    // Access: output_host_[row * stride + col]

    std::vector<cv::Rect> boxes;
    std::vector<float> scores;
    std::vector<int> class_ids;

    for (int d = 0; d < num_detections_; d++) {
        // Find best class for this detection
        int best_cls = -1;
        float best_score = 0.0f;

        if (target_class >= 0 && target_class < num_classes_) {
            // Only check the target class
            best_cls = target_class;
            best_score = output_host_[(4 + target_class) * stride + d];
        } else {
            // Check all classes
            for (int c = 0; c < num_classes_; c++) {
                float s = output_host_[(4 + c) * stride + d];
                if (s > best_score) {
                    best_score = s;
                    best_cls = c;
                }
            }
        }

        if (best_score < conf_thresh) continue;

        // Extract bbox (in input coords)
        float cx = output_host_[0 * stride + d];
        float cy = output_host_[1 * stride + d];
        float w  = output_host_[2 * stride + d];
        float h  = output_host_[3 * stride + d];

        // Convert to corner format and scale to original image
        int x1 = (int)((cx - w / 2.0f) * sx);
        int y1 = (int)((cy - h / 2.0f) * sy);
        int bw = (int)(w * sx);
        int bh = (int)(h * sy);

        boxes.emplace_back(x1, y1, bw, bh);
        scores.push_back(best_score);
        class_ids.push_back(best_cls);
    }

    // NMS
    std::vector<int> nms_indices;
    if (!boxes.empty()) {
        cv::dnn::NMSBoxes(boxes, scores, conf_thresh, nms_thresh, nms_indices);
    }

    // Build result
    std::vector<YoloDetection> result;
    result.reserve(nms_indices.size());
    for (int idx : nms_indices) {
        const auto& b = boxes[idx];
        result.push_back({
            (float)b.x,
            (float)b.y,
            (float)(b.x + b.width),
            (float)(b.y + b.height),
            scores[idx],
            class_ids[idx]
        });
    }
    return result;
}

// ============================================================
// Full detection pipeline
// ============================================================
std::vector<YoloDetection> YoloEngine::detect(
        const cv::Mat& bgr_frame,
        float conf_thresh, float nms_thresh, int target_class) {

    preprocess(bgr_frame);
    context_->enqueueV3(stream_);
    return postprocess(bgr_frame.cols, bgr_frame.rows,
                       conf_thresh, nms_thresh, target_class);
}
