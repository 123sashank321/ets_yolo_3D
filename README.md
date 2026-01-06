# YOLO-3D with RealSense Integration

Real-time 3D object detection system combining Intel RealSense D435i hardware depth with AI-based depth estimation (Depth Pro / Depth Anything v2) and YOLOv11 object detection.

> **Based on:** [YOLO-3D](https://github.com/niconielsen32/YOLO-3D) by niconielsen32  
> **Enhancement:** This variant adds Intel RealSense D435i hardware integration for dual depth sensing (hardware + AI).

## Features

- **Real-time Object Detection** using YOLO (v8-v12 supported)
- **Dual Depth Sources:** RealSense hardware depth + AI depth estimation
- **Modular Camera Input:** Direct hardware mode or ROS2 topic subscription
- **Modular AI Depth Models:** Switch between Depth Pro and Depth Anything v2
- **3D Bounding Box Visualization** with accurate depth measurements
- **Kalman Filtering:** Smooth 3D position tracking (X, Y, Z coordinates)
- **Bird's Eye View (BEV)** visualization for spatial understanding
- **Object Tracking** capabilities with persistent IDs
- **Multi-Window Display:** Separate RGB Detection, RealSense Depth, and AI Depth views
- **Interactive Controls:** Mouse click for pixel-level depth measurement
- **Performance Toggles:** Enable/disable AI depth, recording, and annotations on-the-fly
- **Video Recording:** Save output with all visualizations
- **ROS2 Integration:** Full support for ROS2 ecosystem and robot integration

## Requirements

### Hardware
- **Intel RealSense D435i** camera (required for hardware depth)
- **CUDA-capable GPU** (recommended for real-time performance)

### Software
- Python 3.8+
- PyTorch 2.0+
- Intel RealSense SDK 2.0
- Other dependencies listed in `requirements.txt`

## Installation

### 1. Clone this Repository

```bash
git clone https://github.com/123sashank321/ets_yolo_3D.git
cd ets_yolo_3D
```

### 2. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 3. Install Intel RealSense SDK

Follow the [official Intel RealSense installation guide](https://github.com/IntelRealSense/librealsense/blob/master/doc/distribution_linux.md) for your platform.

For Ubuntu/Debian:
```bash
sudo apt-key adv --keyserver keyserver.ubuntu.com --recv-key F6E65AC044F831AC80A06380C8B3A55A6F3EFCDE
sudo add-apt-repository "deb https://librealsense.intel.com/Debian/apt-repo $(lsb_release -cs) main"
sudo apt-get update
sudo apt-get install librealsense2-dkms librealsense2-utils librealsense2-dev
```

### 4. Download Model Weights

Model weights will be downloaded automatically on first run:
- **YOLOv11 nano:** `yolo11n.pt` (included, 5.6MB)
- **Depth Pro:** `checkpoints/depth_pro.pt` (downloaded automatically, ~1.8GB)
- **Depth Anything v2:** Downloaded via `timm` library when selected

## Camera Input Modes

This system supports **two camera input modes**:

### 1. **Direct Mode** (Default)
Direct hardware access to RealSense camera via `pyrealsense2`

**Pros:** Lower latency, higher FPS (~50-60), simpler setup  
**Cons:** Camera must be locally connected, single consumer only

```bash
python3 run_realsense_dual_depth.py
# OR explicitly
python3 run_realsense_dual_depth.py --mode direct
```

### 2. **ROS2 Mode**
Subscribe to RealSense camera topics via ROS2

**Pros:** Decoupled architecture, rosbag support, multi-consumer, robot integration  
**Cons:** Slightly higher latency (~10-50ms), requires ROS2 setup

```bash
python3 run_realsense_dual_depth.py --mode ros2
```

**ROS2 Reference:** [IntelRealSense/realsense-ros](https://github.com/IntelRealSense/realsense-ros)

---

## ROS2 Integration

### Prerequisites

Install ROS2 and RealSense wrapper:

```bash
# Install ROS2 (if not already installed)
# Follow: https://docs.ros.org/en/humble/Installation.html

# Install RealSense ROS2 wrapper
sudo apt install ros-${ROS_DISTRO}-realsense2-camera

# Install Python ROS2 dependencies
pip install rclpy
sudo apt install ros-${ROS_DISTRO}-cv-bridge ros-${ROS_DISTRO}-message-filters
```

### Launching RealSense ROS2 Node

> **Note:** The YOLO-3D detector expects color and depth images to be in the **same resolution**. Configure ROS2 topics accordingly.

**Option 1: Standard Resolution (Recommended)**
```bash
ros2 launch realsense2_camera rs_launch.py \
  depth_module.profile:=640x480x60 \
  rgb_camera.profile:=640x480x60 \
  enable_sync:=true \
  align_depth.enable:=true
```
- Both color and depth at 640x480 @ 60 FPS

**Option 2: High Resolution**
```bash
ros2 launch realsense2_camera rs_launch.py \
  depth_module.profile:=1280x720x30 \
  rgb_camera.profile:=1280x720x30 \
  enable_sync:=true \
  align_depth.enable:=true
```
- Both at 1280x720 @ 30 FPS

### Running Detection with ROS2

```bash
# Terminal 1: Launch RealSense node
ros2 launch realsense2_camera rs_launch.py \
  depth_module.profile:=640x480x60 \
  rgb_camera.profile:=640x480x60 \
  enable_sync:=true \
  align_depth.enable:=true

# Terminal 2: Run YOLO-3D detector
python3 run_realsense_dual_depth.py --mode ros2
```

### ROS2 Command-Line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--mode` | `direct` | Camera input mode: `direct` or `ros2` |
| `--rgb-topic` | `/camera/color/image_raw` | ROS2 RGB image topic |
| `--depth-topic` | `/camera/depth/image_rect_raw` | ROS2 depth image topic |
| `--camera-info-topic` | `/camera/color/camera_info` | ROS2 camera info topic |

**Examples:**

```bash
# Default topics (matches ros2 launch output)
python3 run_realsense_dual_depth.py --mode ros2

# Custom topics
python3 run_realsense_dual_depth.py --mode ros2 \
  --rgb-topic /my_camera/rgb \
  --depth-topic /my_camera/depth \
  --camera-info-topic /my_camera/info
```

### ROS2 Topic List

When RealSense node is running, check available topics:

```bash
ros2 topic list
```

Expected output:
```
/camera/color/camera_info
/camera/color/image_raw
/camera/depth/camera_info
/camera/depth/image_rect_raw
/camera/imu
...
```

### How ROS2 Mode Works

1. **Subscribes** to RGB, Depth, and CameraInfo topics
2. **Synchronizes** RGB and depth using `ApproximateTimeSynchronizer` (100ms tolerance)
3. **Converts** ROS2 `sensor_msgs/Image` to OpenCV using `cv_bridge`
4. **Uses** color camera intrinsics for 3D reconstruction (expects depth in same resolution)

---

## Usage

### Run the Main Script

```bash
python3 run_realsense_dual_depth.py
```

### Keyboard Controls

| Key | Function |
|-----|----------|
| **'1'** | Toggle RGB Detection window |
| **'2'** | Toggle RealSense Depth window |
| **'3'** | Toggle AI Depth window |
| **'d'** | Toggle AI Depth estimation (affects FPS) |
| **'r'** | Toggle video recording |
| **'n'** | Toggle annotations (clean view) |
| **'a'** | Show all windows |
| **'q' / ESC** | Quit application |

### Mouse Interaction

- **Left Click** on any window to get precise depth measurement at that pixel

## Configuration

Edit `run_realsense_dual_depth.py` (lines ~140-160) to customize settings:

```python
# Model Settings
yolo_model_size = "nano"  # Model size (see options below)
depth_model_type = "depth_anything_v2"  # or "depth_pro"
depth_model_size = "small"  # For Depth Anything v2: "small", "base", "large"

# Detection Settings
conf_threshold = 0.5  # Confidence threshold for object detection
iou_threshold = 0.45  # IoU threshold for NMS
classes = None  # Filter by class, e.g., [0] for person only, None for all

# Feature Toggles
enable_tracking = True  # Enable object tracking with persistent IDs
enable_kalman_filter = True  # Smooth position tracking
enable_ai_depth = False  # Start with AI depth disabled for better FPS
enable_recording = False  # Auto-start recording
enable_annotations = False  # Start with clean view
```

### YOLO Model Size Options

**Legacy Format (defaults to YOLOv11):**
- `"nano"`, `"small"`, `"medium"`, `"large"`, `"extra"`

**Version-Specific Format:**
- YOLOv8: `"nano_8"`, `"small_8"`, `"medium_8"`, `"large_8"`, `"extra_8"`
- YOLOv9: `"nano_9"`, `"small_9"`, `"medium_9"`, `"large_9"`, `"extra_9"`
- YOLOv10: `"nano_10"`, `"small_10"`, `"medium_10"`, `"large_10"`, `"extra_10"`
- YOLOv11: `"nano_11"`, `"small_11"`, `"medium_11"`, `"large_11"`, `"extra_11"`
- YOLOv12: `"nano_12"`, `"small_12"`, `"medium_12"`, `"large_12"`, `"extra_12"`

**Examples:**
```python
yolo_model_size = "nano"       # YOLOv11 nano (default)
yolo_model_size = "nano_8"     # YOLOv8 nano
yolo_model_size = "medium_10"  # YOLOv10 medium
yolo_model_size = "large_11"   # YOLOv11 large
```

## Project Structure

```
ets_yolo_3D/
├── run_realsense_dual_depth.py          # Main script with ROS2 support (37KB)
├── run_realsense_dual_depth_monolithic.py  # Single-file version (28KB)
├── detection_model.py                   # YOLOv11 object detection wrapper (10.7KB)
├── depth_model.py                       # Depth Anything v2 wrapper (6.7KB)
├── depth_model_pro.py                   # Depth Pro wrapper (6.6KB)
├── bbox3d_utils.py                      # 3D bounding box & Kalman filtering (31KB)
├── load_camera_params.py                # Camera calibration utilities (4KB)
├── camera_interface.py                  # Abstract camera interface (2.2KB)
├── camera_realsense.py                  # Direct RealSense camera (5.4KB)
├── camera_ros2.py                       # ROS2 camera subscriber (11.5KB)
├── yolo11n.pt                          # YOLOv11 nano model weights (5.6MB)
├── checkpoints/                        # Depth Pro model weights
│   └── depth_pro.pt                    # (1.8GB, auto-downloaded)
├── requirements.txt                    # Python dependencies
├── ORGANIZATION.md                     # Project organization notes
└── README.md                           # This file
```

**Total Size:** ~1.85 GB (mostly Depth Pro model)

## How It Works

1. **RealSense Capture:** Intel RealSense D435i captures synchronized RGB and depth streams
2. **Object Detection:** YOLOv11 detects objects in RGB frame and provides 2D bounding boxes
3. **Hardware Depth:** RealSense infrared stereo provides accurate hardware depth map
4. **AI Depth (Optional):** Depth Pro or Depth Anything v2 generates AI-estimated depth map
5. **Dual Depth Fusion:** Combines hardware and AI depth for robust 3D localization
6. **3D Box Estimation:** Projects 2D boxes into 3D space using depth information
7. **Kalman Filtering:** Smooths object trajectories over time
8. **Visualization:** Renders 3D boxes, depth maps, and bird's eye view

### Dual Depth Architecture

```
RealSense D435i → RGB Stream    → YOLOv11 Detection → 2D Bboxes
                ↓                                      ↓
                Depth Stream   →  Hardware Depth  →  3D Projection
                                                      ↓
                RGB Stream     →  AI Depth Model  →  AI Depth (optional)
                                                      ↓
                                              Kalman Filtering
                                                      ↓
                                              3D Tracking Output
```

## Performance

| Configuration | FPS | Use Case |
|--------------|-----|----------|
| **AI Depth OFF** | ~50-60 FPS | Real-time tracking (recommended) |
| **AI Depth ON (Depth Anything v2)** | ~10-15 FPS | Balanced accuracy and speed |
| **AI Depth ON (Depth Pro)** | ~3 FPS | Maximum depth estimation accuracy |

**Recommendation:** Start with AI depth disabled (toggle with 'd' key) for real-time performance, enable when you need enhanced depth estimation.

## Output

When recording is enabled:
- **Video File:** `output_realsense.mp4`
- **Resolution:** Matches RealSense RGB stream (default 640x480)
- **Content:** Includes all enabled visualizations

## Acknowledgments

This project builds upon and extends:

- **[YOLO-3D](https://github.com/niconielsen32/YOLO-3D)** by niconielsen32 - Original 3D object detection framework using YOLO and depth estimation
- **[YOLOv11](https://github.com/ultralytics/ultralytics)** by Ultralytics - State-of-the-art object detection
- **[Depth Anything v2](https://github.com/DepthAnything/Depth-Anything-V2)** - Robust monocular depth estimation
- **[Depth Pro](https://github.com/apple/ml-depth-pro)** by Apple ML Research - High-precision depth estimation
- **[Intel RealSense](https://github.com/IntelRealSense/librealsense)** - Hardware depth sensing SDK

## License

This project extends YOLO-3D and inherits its licensing terms. Please refer to the original [YOLO-3D repository](https://github.com/niconielsen32/YOLO-3D) for license information.

## Troubleshooting

### RealSense Camera Not Detected
```bash
# Check if camera is connected
rs-enumerate-devices

# Test camera streams
realsense-viewer
```

### Low FPS
- Disable AI depth estimation (press 'd')
- Use smaller YOLO model size
- Reduce RealSense resolution in script

### CUDA Out of Memory
- Use smaller depth model: `depth_model_size = "small"`
- Reduce batch processing in depth estimation
- Lower RealSense resolution

## Contributing

Contributions are welcome! This is an enhancement of the original YOLO-3D project focused on RealSense integration.
