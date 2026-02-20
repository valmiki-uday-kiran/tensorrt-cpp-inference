# 🚀 TensorRT C++ Inference Pipeline (CUDA-Accelerated Vision Deployment)

Production-style C++ inference pipeline using **NVIDIA TensorRT**, **CUDA**, and **OpenCV** to deploy deep learning models with sub-2ms latency on GPU.

This project demonstrates how to move from a framework model (ONNX) → optimized TensorRT engine → real-time C++ inference runtime — the exact workflow used in autonomous driving, robotics, and embedded AI systems.

---

## 📌 Key Highlights

* ⚡ TensorRT-optimized inference with FP16 acceleration
* 🧠 ONNX → TensorRT engine deployment pipeline
* 🖥 C++ runtime for production inference (no Python dependency)
* 🎯 OpenCV-based preprocessing for real image input
* 📊 Latency benchmarking and GPU execution measurement
* 🧩 Modular structure ready for perception / autonomous projects

---

## 🧠 Project Objective

Build a deployment-grade inference pipeline that reflects real-world NVIDIA workflows:

PyTorch/ONNX model
↓
TensorRT optimization
↓
Serialized engine (.engine)
↓
C++ runtime
↓
GPU inference
↓
Predictions + latency metrics

Focus: deployment engineering, not model training.

---

## 🏗 System Architecture

Input Image (OpenCV)
↓
Resize + Normalize
↓
Tensor conversion (HWC → CHW)
↓
GPU Memory Transfer (CUDA)
↓
TensorRT Execution Context
↓
Optimized CUDA Kernels
↓
Output Tensor
↓
Prediction Extraction

---

## ⚙️ Tech Stack

### Languages

* C++
* CUDA

### NVIDIA Stack

* TensorRT 10
* CUDA Toolkit
* cuDNN runtime (implicit via TensorRT)

### Computer Vision

* OpenCV (C++)

### Model Format

* ONNX

---

## 📊 Performance Metrics

Tested on:

* GPU: NVIDIA RTX 3050
* OS: Ubuntu 24.04
* CUDA: 13.x
* TensorRT: 10.x

| Metric            | Result    |
| ----------------- | --------- |
| Engine size       | ~49 MB    |
| GPU memory usage  | ~52 MB    |
| Inference latency | ~1.1 ms   |
| Throughput        | ~680+ FPS |

These results reflect pure GPU inference time after warm-up.

---

## 🧪 What This Project Demonstrates

This repository shows:

* how ONNX models are converted into TensorRT engines
* how GPU kernels execute neural networks in deployment
* how to allocate CUDA memory and bind tensors manually
* how to run real-time inference using C++
* how to measure latency in production environments

This mirrors deployment pipelines used in:

* autonomous driving stacks
* robotics perception
* edge AI systems
* medical imaging inference

---

## 📁 Project Structure

```
tensorrt_cpp_inference/
│
├── main.cpp              # TensorRT C++ inference runtime
├── CMakeLists.txt        # Build configuration
├── README.md
└── build/                # Build artifacts (ignored)
```

---

## 🛠 Build Instructions

### 1. Install dependencies

* CUDA Toolkit
* TensorRT
* OpenCV (C++)

```
sudo apt install libopencv-dev
```

---

### 2. Build project

```
mkdir build
cd build
cmake ..
make
```

---

### 3. Run inference

Place inside build/:

```
resnet50.engine
test.jpg
```

Run:

```
./tensorrt_infer
```

---

## 🧠 Learning Outcomes

Through this project:

* understood TensorRT engine architecture
* learned GPU memory management in deployment
* implemented CUDA-accelerated inference pipeline
* benchmarked real-time model performance
* built production-style C++ runtime

---

## 🔭 Next Steps

This inference runtime serves as the foundation for:

* real-time webcam inference
* lane detection perception pipeline
* sensor fusion systems
* embedded deployment (Jetson)
* autonomous navigation modules

Upcoming project:

Lane Detection with TensorRT + C++ deployment.

---

## 👨‍💻 Author

Valmiki Uday Kiran
Engineering student — AIML
Focus: GPU computing, perception systems, embedded AI

GitHub: [https://github.com/valmiki-uday-kiran](https://github.com/valmiki-uday-kiran)

---

## ⭐ Why This Project Matters

Most ML projects stop at training.

This project focuses on what industry actually needs:

Deploying AI models efficiently on GPU hardware.

Key hiring signals demonstrated:

* CUDA familiarity
* TensorRT deployment
* C++ systems programming
* GPU optimization mindset
* real-time inference engineering

