// ============================================================
// unet_engine.cpp — U-Net TensorRT inference for lane segmentation
//
// Preprocess:  grayscale 128x128 → normalize [0,1] → GPU
// Inference:   TensorRT FP16
// Postprocess: argmax → mask → centroid per row → polyfit
// ============================================================

#include "unet_engine.hpp"
#include <fstream>
#include <iostream>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <Eigen/Dense>

UNetEngine::~UNetEngine() {
    if (buffers_[0]) cudaFree(buffers_[0]);
    if (buffers_[1]) cudaFree(buffers_[1]);
    if (stream_) cudaStreamDestroy(stream_);
}

bool UNetEngine::load(const std::string& engine_path) {
    std::ifstream file(engine_path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        std::cerr << "[UNet] Cannot open: " << engine_path << std::endl;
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
            std::cout << "[UNet] Input: " << dims.d[0];
            for (int d = 1; d < dims.nbDims; d++) std::cout << "x" << dims.d[d];
            std::cout << " (" << size << " floats)" << std::endl;
        } else {
            output_idx_ = i;
            output_size_ = size;
            if (dims.nbDims >= 4) {
                num_classes_ = dims.d[1];  // [1, C, H, W]
            }
            std::cout << "[UNet] Output: " << dims.d[0];
            for (int d = 1; d < dims.nbDims; d++) std::cout << "x" << dims.d[d];
            std::cout << " (classes=" << num_classes_ << ")" << std::endl;
        }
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
    return true;
}

// ============================================================
// Preprocess: grayscale 128x128 → float [0,1]
// ============================================================
void UNetEngine::preprocess(const cv::Mat& gray_128) {
    // gray_128 is CV_8UC1, 128x128
    for (int i = 0; i < UNET_SIZE * UNET_SIZE; i++) {
        input_host_[i] = gray_128.data[i] / 255.0f;
    }

    cudaMemcpyAsync(buffers_[0], input_host_.data(),
                    input_size_ * sizeof(float),
                    cudaMemcpyHostToDevice, stream_);
}

// ============================================================
// Postprocess: output [1,3,128,128] → argmax → mask → polynomials
// ============================================================
LanePolyResult UNetEngine::postprocess(int proc_w, int proc_h) {
    // Copy output from GPU
    cudaMemcpyAsync(output_host_.data(), buffers_[1],
                    output_size_ * sizeof(float),
                    cudaMemcpyDeviceToHost, stream_);
    cudaStreamSynchronize(stream_);

    LanePolyResult result;
    int HW = UNET_SIZE * UNET_SIZE;

    // Argmax across classes → segmentation mask
    last_mask_ = cv::Mat(UNET_SIZE, UNET_SIZE, CV_8UC1);
    for (int i = 0; i < HW; i++) {
        int best_class = 0;
        float best_val = output_host_[i];  // class 0
        for (int c = 1; c < num_classes_; c++) {
            float v = output_host_[c * HW + i];
            if (v > best_val) {
                best_val = v;
                best_class = c;
            }
        }
        last_mask_.data[i] = (uchar)best_class;
    }

    // Ghost-line filter + dispersion detection:
    // Overlapping track curves produce multiple blobs per class in the mask.
    //   1. Keep only the blob whose bottom row is closest to image bottom
    //      (the real lane always reaches the robot; ghosts float higher).
    //   2. If 2+ substantial blobs exist → dispersion in that class.
    //      User's rule: LEFT class dispersion → steer RIGHT (recovery=-1)
    //                   RIGHT class dispersion → steer LEFT (recovery=+1)
    int cls_recovery[3] = {0, 0, 0};
    for (int cls = 1; cls <= 2; cls++) {
        cv::Mat cls_mask = (last_mask_ == cls);
        cv::Mat labels, stats, centroids;
        int ncc = cv::connectedComponentsWithStats(cls_mask, labels, stats, centroids, 8);
        if (ncc <= 1) continue;  // no blobs of this class

        // Find blob with max bottom row (closest to robot)
        int best_idx = -1;
        int best_bottom = -1;
        int best_area = 0;
        int sub_blobs = 0;
        for (int i = 1; i < ncc; i++) {
            int area = stats.at<int>(i, cv::CC_STAT_AREA);
            if (area < 6) continue;  // noise
            if (area >= 15) sub_blobs++;  // substantial blob (not noise)
            int top = stats.at<int>(i, cv::CC_STAT_TOP);
            int h = stats.at<int>(i, cv::CC_STAT_HEIGHT);
            int bottom = top + h - 1;
            if (bottom > best_bottom || (bottom == best_bottom && area > best_area)) {
                best_bottom = bottom;
                best_area = area;
                best_idx = i;
            }
        }
        if (best_idx < 0) continue;

        // Dispersion: 2+ substantial blobs → ghost line present
        if (sub_blobs >= 2) {
            cls_recovery[cls] = (cls == 1) ? -1 : +1;
        }

        // Zero out all other blobs of this class in the mask
        for (int r = 0; r < UNET_SIZE; r++) {
            uchar* mrow = last_mask_.ptr<uchar>(r);
            const int* lrow = labels.ptr<int>(r);
            for (int c = 0; c < UNET_SIZE; c++) {
                if (mrow[c] == cls && lrow[c] != best_idx) mrow[c] = 0;
            }
        }
    }
    result.left_recovery_side = cls_recovery[1];
    result.right_recovery_side = cls_recovery[2];

    // Extract centroids per row for each class
    float scale_x = (float)proc_w / UNET_SIZE;
    float scale_y = (float)proc_h / UNET_SIZE;

    // For each lane class (1=left, 2=right), collect row centroids
    for (int cls = 1; cls <= 2; cls++) {
        std::vector<float> rows_v, cols_v;

        for (int r = 0; r < UNET_SIZE; r++) {
            float col_sum = 0;
            float col_sq_sum = 0;
            int count = 0;
            const uchar* row_ptr = last_mask_.ptr<uchar>(r);
            for (int c = 0; c < UNET_SIZE; c++) {
                if (row_ptr[c] == cls) {
                    col_sum += c;
                    col_sq_sum += (float)c * c;
                    count++;
                }
            }
            if (count >= 2) {
                float mean = col_sum / count;
                float var = col_sq_sum / count - mean * mean;
                if (var > 100.0f) continue;  // stddev>10px in 128-space = scattered blob, skip
                rows_v.push_back(r * scale_y);
                cols_v.push_back(mean * scale_x);
            }
        }

        if ((int)rows_v.size() < 10) continue;

        // Polyfit: col = a + b*row + c*row^2 using Eigen QR
        int n = (int)rows_v.size();
        Eigen::MatrixXf A(n, 3);
        Eigen::VectorXf b(n);
        for (int i = 0; i < n; i++) {
            float r = rows_v[i];
            A(i, 0) = 1.0f;
            A(i, 1) = r;
            A(i, 2) = r * r;
            b(i) = cols_v[i];
        }
        Eigen::VectorXf x = A.colPivHouseholderQr().solve(b);

        // Reject if points are too dispersed (bad fit)
        Eigen::VectorXf residual = A * x - b;
        float mse = residual.squaredNorm() / n;
        if (mse > 100.0f) continue;  // >10px RMS = noisy, skip

        float* poly = (cls == 1) ? result.left : result.right;
        poly[0] = x(0);
        poly[1] = x(1);
        poly[2] = x(2);

        if (cls == 1) {
            result.left_ok = true;
            result.left_points = n;
        } else {
            result.right_ok = true;
            result.right_points = n;
        }
    }

    return result;
}

// ============================================================
// Full detection pipeline
// ============================================================
LanePolyResult UNetEngine::detect(const cv::Mat& birdeye_gray_128, int proc_w, int proc_h) {
    preprocess(birdeye_gray_128);
    context_->enqueueV3(stream_);
    return postprocess(proc_w, proc_h);
}
