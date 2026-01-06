#!/usr/bin/env python3
"""
RealSense camera based Dual Depth Detection System

This module provides a complete real-time 3D object detection system that combines:
- Intel RealSense D435i hardware depth
- AI-based depth estimation (Depth Pro / Depth Anything v2)
- YOLO for object detection
- Kalman filtering for smooth 3D tracking
- Interactive visualization with separate toggleable windows

Author: ETS
License: MIT
"""

import os
import sys
import time
import argparse
from typing import Tuple, List, Dict, Optional, Any
import cv2
import numpy as np
import torch
from pathlib import Path

# RealSense import with error handling
try:
    import pyrealsense2 as rs
    REALSENSE_AVAILABLE = True
except ImportError:
    print("ERROR: pyrealsense2 not installed!")
    print("Install with: pip install pyrealsense2")
    REALSENSE_AVAILABLE = False
    sys.exit(1)

# MPS fallback for Apple Silicon
if hasattr(torch, 'backends') and hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

# Local imports
from detection_model import ObjectDetector
from bbox3d_utils import BBox3DEstimator
from load_camera_params import load_camera_params, apply_camera_params_to_estimator
from camera_interface import CameraInterface

# ============================================================================
# GLOBAL STATE MANAGEMENT
# ============================================================================
# Note: Using global state for GUI interaction (keyboard toggles)
# This is a common pattern in OpenCV applications

# Window visibility toggles (RGB ON by default for usability)
show_rgb = True
show_rs_depth = False
show_ai_depth = False

# Feature toggles
enable_ai_depth = False  # AI depth estimation (affects performance)
enable_recording = False  # Video recording
enable_annotations = False  # Bounding boxes and labels


# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    """
    Configuration container for all system settings.
    
    Centralizes all configuration parameters to make them easy to modify
    and pass between functions.
    """
    
    def __init__(self):
        """Initialize default configuration."""
        # Output settings
        self.output_path = "output_realsense.mp4"
        self.video_fps = 60
        
        # Model settings
        self.yolo_model_size = "nano"  # nano, small, medium, large
        self.depth_model_type = "depth_anything_v2"  # depth_pro or depth_anything_v2
        self.depth_model_size = "small"  # For Depth Anything v2: small, base, large
        
        # Detection settings
        self.conf_threshold = 0.4  # Confidence threshold for detections
        self.iou_threshold = 0.6  # IoU threshold for NMS
        self.classes = 0  # Object classes to detect (0 = person)
        
        # Feature flags
        self.enable_tracking = True  # Enable object tracking across frames
        self.enable_kalman_filter = True  # Enable Kalman filtering for 3D positions
        
        # Device selection (auto-detect GPU)
        self.device = self._get_device()
    
    def _get_device(self) -> str:
        """
        Auto-detect best available device for inference.
        
        Returns:
            Device string: 'cuda', 'mps', or 'cpu'
        """
        if torch.cuda.is_available():
            return 'cuda'
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return 'mps'
        else:
            print("Warning: GPU not available, using CPU")
            return 'cpu'


# ============================================================================
# REALSENSE CAMERA INTERFACE
# ============================================================================

class RealSenseCamera:
    """
    Intel RealSense D435i camera interface.
    
    Handles camera initialization, frame capture, depth queries, and provides
    camera intrinsic parameters for 3D reconstruction.
    """
    
    def __init__(self, width: int = 640, height: int = 480, fps: int = 60):
        """
        Initialize RealSense camera.
        
        Args:
            width: Frame width in pixels
            height: Frame height in pixels
            fps: Frames per second
        """
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        
        # Configure color and depth streams
        self.config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        self.config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        
        # Start pipeline
        print("Starting RealSense pipeline...")
        self.profile = self.pipeline.start(self.config)
        
        # Get depth scale (converts depth units to meters)
        depth_sensor = self.profile.get_device().first_depth_sensor()
        self.depth_scale = depth_sensor.get_depth_scale()
        print(f"Depth scale: {self.depth_scale}")
        
        # Create alignment object (align depth to color frame)
        align_to = rs.stream.color
        self.align = rs.align(align_to)
        
        # Get and print camera intrinsics
        color_stream = self.profile.get_stream(rs.stream.color)
        self.intrinsics = color_stream.as_video_stream_profile().get_intrinsics()
        print(f"Camera intrinsics: {self.intrinsics.width}x{self.intrinsics.height}")
        print(f"  fx={self.intrinsics.fx:.2f}, fy={self.intrinsics.fy:.2f}")
        print(f"  cx={self.intrinsics.ppx:.2f}, cy={self.intrinsics.ppy:.2f}")
    
    def get_frames(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get aligned color and depth frames.
        
        Returns:
            Tuple of (color_image, depth_image) as numpy arrays
        """
        # Wait for frames
        frames = self.pipeline.wait_for_frames()
        
        # Align depth to color
        aligned_frames = self.align.process(frames)
        
        # Get aligned frames
        color_frame = aligned_frames.get_color_frame()
        depth_frame = aligned_frames.get_depth_frame()
        
        if not color_frame or not depth_frame:
            return None, None
        
        # Convert to numpy arrays
        color_image = np.asanyarray(color_frame.get_data())
        depth_image = np.asanyarray(depth_frame.get_data())
        
        return color_image, depth_image
    
    def get_depth_at_pixel(self, depth_image: np.ndarray, x: int, y: int) -> Optional[float]:
        """
        Get depth value at specific pixel in meters.
        
        Args:
            depth_image: Raw depth image from RealSense
            x: X coordinate (pixel)
            y: Y coordinate (pixel)
            
        Returns:
            Depth in meters, or None if invalid
        """
        if depth_image is None:
            return None
        
        h, w = depth_image.shape
        if x < 0 or x >= w or y < 0 or y >= h:
            return None
        
        # Get depth value and convert to meters
        depth_value = depth_image[y, x] * self.depth_scale
        return depth_value
    
    def colorize_depth(self, depth_image: np.ndarray) -> np.ndarray:
        """
        Colorize depth image for visualization.
        
        Converts grayscale depth to a colormap (JET) for better visualization.
        
        Args:
            depth_image: Raw depth image
            
        Returns:
            Colorized depth image (BGR)
        """
        depth_colormap = cv2.applyColorMap(
            cv2.convertScaleAbs(depth_image, alpha=0.03), 
            cv2.COLORMAP_JET
        )
        return depth_colormap
    
    def get_camera_matrix(self) -> np.ndarray:
        """
        Get camera intrinsic matrix K for 3D reconstruction.
        
        Returns:
            3x3 intrinsic matrix K
        """
        K = np.array([
            [self.intrinsics.fx, 0, self.intrinsics.ppx],
            [0, self.intrinsics.fy, self.intrinsics.ppy],
            [0, 0, 1]
        ], dtype=np.float64)
        return K
    
    def get_projection_matrix(self) -> np.ndarray:
        """
        Get camera projection matrix P (3x4).
        
        Returns:
            3x4 projection matrix P = K [I | 0]
        """
        P = np.array([
            [self.intrinsics.fx, 0, self.intrinsics.ppx, 0],
            [0, self.intrinsics.fy, self.intrinsics.ppy, 0],
            [0, 0, 1, 0]
        ], dtype=np.float64)
        return P
    
    def stop(self):
        """Stop the camera pipeline."""
        self.pipeline.stop()


# ============================================================================
# INITIALIZATION FUNCTIONS
# ============================================================================

def initialize_models(config: Config) -> Tuple[ObjectDetector, Any]:
    """
    Initialize object detection and depth estimation models.
    
    Args:
        config: Configuration object
        
    Returns:
        Tuple of (detector, depth_estimator)
    """
    print("Initializing models...")
    
    # Initialize object detector
    try:
        detector = ObjectDetector(
            model_size=config.yolo_model_size,
            conf_thres=config.conf_threshold,
            iou_thres=config.iou_threshold,
            classes=config.classes,
            device=config.device
        )
    except Exception as e:
        print(f"Error initializing object detector: {e}")
        print("Falling back to CPU for object detection")
        detector = ObjectDetector(
            model_size=config.yolo_model_size,
            conf_thres=config.conf_threshold,
            iou_thres=config.iou_threshold,
            classes=config.classes,
            device='cpu'
        )
    
    # Initialize depth estimator based on selected model
    depth_estimator = initialize_depth_estimator(config)
    
    return detector, depth_estimator


def initialize_depth_estimator(config: Config) -> Any:
    """
    Initialize depth estimation model (Depth Pro or Depth Anything v2).
    
    Args:
        config: Configuration object
        
    Returns:
        Depth estimator instance
    """
    if config.depth_model_type == "depth_pro":
        print("Using Depth Pro model...")
        from depth_model_pro import DepthEstimatorPro
        try:
            return DepthEstimatorPro(device=config.device)
        except Exception as e:
            print(f"Error initializing Depth Pro: {e}")
            print("Falling back to CPU for depth estimation")
            return DepthEstimatorPro(device='cpu')
    else:  # depth_anything_v2
        print(f"Using Depth Anything v2 ({config.depth_model_size}) model...")
        from depth_model import DepthEstimator
        try:
            return DepthEstimator(model_size=config.depth_model_size, device=config.device)
        except Exception as e:
            print(f"Error initializing Depth Anything v2: {e}")
            print("Falling back to CPU for depth estimation")
            return DepthEstimator(model_size=config.depth_model_size, device='cpu')


def initialize_3d_estimator(camera: CameraInterface) -> BBox3DEstimator:
    """
    Initialize 3D bounding box estimator with camera calibration.
    
    Args:
        camera: Camera interface instance
        
    Returns:
        BBox3DEstimator instance configured with camera parameters
    """
    # Get camera calibration matrices
    camera_matrix = camera.get_camera_matrix()
    projection_matrix = camera.get_projection_matrix()
    
    # Print calibration info
    print(f"Using camera calibration:")
    print(f"  Camera matrix K:")
    print(f"    fx={camera.intrinsics.fx:.2f}, fy={camera.intrinsics.fy:.2f}")
    print(f"    cx={camera.intrinsics.ppx:.2f}, cy={camera.intrinsics.ppy:.2f}")
    
    # Create estimator with actual camera parameters
    return BBox3DEstimator(
        camera_matrix=camera_matrix,
        projection_matrix=projection_matrix
    )


def setup_windows() -> Dict[str, str]:
    """
    Get window names dictionary (windows created on-demand when toggled).
    
    Returns:
        Dictionary mapping window keys to window names
    """
    windows = {
        'rgb': "RGB Detection",
        'rs': "RealSense Depth",
        'ai': "Depth Pro (AI)"
    }
    
    return windows


def setup_video_writer(camera: CameraInterface, config: Config) -> cv2.VideoWriter:
    """
    Setup video writer for recording.
    
    Args:
        camera: Camera interface instance
        config: Configuration object
        
    Returns:
        Configured VideoWriter instance
    """
    # Get frame properties
    color_image, _ = camera.get_frames()
    height, width = color_image.shape[:2]
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    return cv2.VideoWriter(config.output_path, fourcc, config.video_fps, (width, height))


# ============================================================================
# FRAME PROCESSING FUNCTIONS
# ============================================================================

def process_frame(frame: np.ndarray, depth_image: np.ndarray, 
                  detector: ObjectDetector, depth_estimator: Any,
                  bbox3d_estimator: BBox3DEstimator, camera: CameraInterface,
                  config: Config) -> Tuple[np.ndarray, np.ndarray, List[Dict], List[int]]:
    """
    Process a single frame: detection, depth estimation, 3D box estimation.
    
    Args:
        frame: Input RGB frame
        depth_image: Raw depth image from RealSense
        detector: Object detector instance
        depth_estimator: Depth estimator instance
        bbox3d_estimator: 3D bounding box estimator
        camera: RealSenseCamera instance
        config: Configuration object
        
    Returns:
        Tuple of (detection_frame, ai_depth_colored, boxes_3d, active_ids)
    """
    # Step 1: Object Detection
    try:
        detection_frame, detections = detector.detect(frame, track=config.enable_tracking)
    except Exception as e:
        print(f"Error during object detection: {e}")
        detections = []
        detection_frame = frame.copy()
    
    # Step 2: AI Depth Estimation (conditional)
    if enable_ai_depth:
        ai_depth_map, ai_depth_colored = estimate_ai_depth(frame, depth_estimator)
    else:
        ai_depth_map, ai_depth_colored = create_disabled_depth_display(frame.shape)
    
    # Step 3: 3D Bounding Box Estimation
    boxes_3d, active_ids = estimate_3d_boxes(
        detections, depth_image, ai_depth_map,
        camera, depth_estimator, bbox3d_estimator, config, detector
    )
    
    # Step 4: Cleanup old trackers
    bbox3d_estimator.cleanup_trackers(active_ids)
    
    return detection_frame, ai_depth_colored, boxes_3d, active_ids


def estimate_ai_depth(frame: np.ndarray, depth_estimator: Any) -> Tuple[np.ndarray, np.ndarray]:
    """
    Estimate depth using AI model and colorize for visualization.
    
    Args:
        frame: Input RGB frame
        depth_estimator: Depth estimator instance
        
    Returns:
        Tuple of (depth_map, depth_colored)
    """
    try:
        ai_depth_map = depth_estimator.estimate_depth(frame)
        ai_depth_colored = depth_estimator.colorize_depth(ai_depth_map)
        return ai_depth_map, ai_depth_colored
    except Exception as e:
        print(f"Error during AI depth estimation: {e}")
        height, width = frame.shape[:2]
        return (np.zeros((height, width), dtype=np.float32),
                np.zeros((height, width, 3), dtype=np.uint8))


def create_disabled_depth_display(frame_shape: Tuple[int, int, int]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create placeholder for disabled AI depth estimation.
    
    Args:
        frame_shape: Shape of the frame (height, width, channels)
        
    Returns:
        Tuple of (depth_map, depth_colored) with "DISABLED" message
    """
    height, width = frame_shape[:2]
    ai_depth_map = np.zeros((height, width), dtype=np.float32)
    ai_depth_colored = np.zeros((height, width, 3), dtype=np.uint8)
    
    # Add "DISABLED" message
    cv2.putText(ai_depth_colored, "AI Depth DISABLED", (width//2 - 150, height//2),
               cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
    cv2.putText(ai_depth_colored, "Press 'd' to enable", (width//2 - 130, height//2 + 40),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    
    return ai_depth_map, ai_depth_colored


def estimate_3d_boxes(detections: List, depth_image: np.ndarray, ai_depth_map: np.ndarray,
                      camera: CameraInterface, depth_estimator: Any,
                      bbox3d_estimator: BBox3DEstimator, config: Config,
                      detector: ObjectDetector) -> Tuple[List[Dict], List[int]]:
    """
    Estimate 3D bounding boxes from 2D detections and depth.
    
    Combines RealSense hardware depth with AI depth estimation and applies
    Kalman filtering for smooth 3D position tracking.
    
    Args:
        detections: List of 2D detections from YOLO
        depth_image: Raw depth image from RealSense
        ai_depth_map: AI-estimated depth map
        camera: RealSenseCamera instance
        depth_estimator: Depth estimator instance
        bbox3d_estimator: 3D bounding box estimator
        config: Configuration object
        detector: Object detector instance
        
    Returns:
        Tuple of (boxes_3d, active_ids)
    """
    boxes_3d = []
    active_ids = []
    
    for detection in detections:
        try:
            bbox, score, class_id, obj_id = detection
            class_name = detector.get_class_names()[class_id]
            
            # Get bbox center
            center_x = int((bbox[0] + bbox[2]) / 2)
            center_y = int((bbox[1] + bbox[3]) / 2)
            
            # Get depth from both sources
            rs_depth = camera.get_depth_at_pixel(depth_image, center_x, center_y)
            ai_depth = depth_estimator.get_depth_at_point(ai_depth_map, center_x, center_y)
            
            # Prioritize RealSense depth (hardware is more reliable)
            if rs_depth is not None and rs_depth > 0:
                depth_value = rs_depth
                depth_source = "RealSense"
            else:
                depth_value = ai_depth
                depth_source = "AI"
            
            # Apply Kalman filtering for smooth tracking
            if config.enable_kalman_filter and obj_id is not None:
                box_3d_full = bbox3d_estimator.estimate_3d_box(
                    bbox, depth_value, class_name, obj_id
                )
                location_3d = box_3d_full.get('location', [center_x, center_y, depth_value])
            else:
                location_3d = [center_x, center_y, depth_value]
            
            # Create 3D box dictionary
            box_3d = {
                'bbox_2d': bbox,
                'depth_value': depth_value,
                'rs_depth': rs_depth if rs_depth else 0.0,
                'ai_depth': ai_depth,
                'depth_source': depth_source,
                'class_name': class_name,
                'object_id': obj_id,
                'score': score,
                'location_3d': location_3d,
                'kalman_filtered': config.enable_kalman_filter and obj_id is not None
            }
            
            boxes_3d.append(box_3d)
            
            if obj_id is not None:
                active_ids.append(obj_id)
                
        except Exception as e:
            print(f"Error processing detection: {e}")
            continue
    
    return boxes_3d, active_ids


# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================

def draw_annotations(frame: np.ndarray, boxes_3d: List[Dict]) -> np.ndarray:
    """
    Draw bounding boxes and labels on frame.
    
    Args:
        frame: Frame to draw on
        boxes_3d: List of 3D bounding boxes
        
    Returns:
        Annotated frame
    """
    for box_3d in boxes_3d:
        try:
            draw_single_detection(frame, box_3d)
        except Exception as e:
            print(f"Error drawing box: {e}")
            continue
    
    return frame


def draw_single_detection(frame: np.ndarray, box_3d: Dict) -> None:
    """
    Draw a single detection with bounding box and labels.
    
    Args:
        frame: Frame to draw on
        box_3d: 3D bounding box dictionary
    """
    # Determine color based on class
    color = get_class_color(box_3d['class_name'])
    
    # Draw bounding box
    bbox = box_3d['bbox_2d']
    x1, y1, x2, y2 = map(int, bbox)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    
    # Draw labels
    draw_labels(frame, box_3d, (x1, y1), color)


def get_class_color(class_name: str) -> Tuple[int, int, int]:
    """
    Get color for object class.
    
    Args:
        class_name: Name of the class
        
    Returns:
        BGR color tuple
    """
    class_name_lower = class_name.lower()
    if 'person' in class_name_lower:
        return (0, 255, 0)  # Green
    elif 'car' in class_name_lower or 'vehicle' in class_name_lower:
        return (0, 0, 255)  # Red
    else:
        return (255, 255, 255)  # White


def draw_labels(frame: np.ndarray, box_3d: Dict, position: Tuple[int, int], 
                color: Tuple[int, int, int]) -> None:
    """
    Draw detection labels (class, score, depth, 3D position).
    
    Args:
        frame: Frame to draw on
        box_3d: 3D bounding box dictionary
        position: Label position (x, y)
        color: Label color
    """
    x1, y1 = position
    y_offset = y1 - 10
    
    # Main label with Kalman filter indicator
    kf_indicator = " [KF]" if box_3d.get('kalman_filtered', False) else ""
    label = f"{box_3d['class_name']}{kf_indicator} ({box_3d['score']:.2f})"
    cv2.putText(frame, label, (x1, y_offset), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    # RealSense depth
    y_offset -= 20
    cv2.putText(frame, f"RS: {box_3d['rs_depth']:.2f}m", (x1, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    
    # AI depth
    y_offset -= 15
    cv2.putText(frame, f"AI: {box_3d['ai_depth']:.2f}m", (x1, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1)
    
    # 3D position (if Kalman filtered)
    if box_3d.get('kalman_filtered', False):
        loc = box_3d['location_3d']
        pos_str = f"Pos: ({loc[0]:.0f}, {loc[1]:.0f}, {loc[2]:.2f}m)"
        y_offset -= 15
        cv2.putText(frame, pos_str, (x1, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 0), 1)


def prepare_display_frames(result_frame: np.ndarray, rs_depth_colored: np.ndarray,
                           ai_depth_colored: np.ndarray, fps_display: str,
                           config: Config) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Prepare frames for display with titles and overlays.
    
    Args:
        result_frame: RGB frame with detections
        rs_depth_colored: Colorized RealSense depth
        ai_depth_colored: Colorized AI depth
        fps_display: FPS string
        config: Configuration object
        
    Returns:
        Tuple of (rgb_display, rs_display, ai_display)
    """
    # Create copies for display
    rgb_display = result_frame.copy()
    rs_display = rs_depth_colored.copy()
    ai_display = ai_depth_colored.copy()
    
    # Add annotations if enabled
    if enable_annotations:
        # RGB window
        cv2.putText(rgb_display, f"{fps_display} | Device: {config.device}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # RealSense depth window
        cv2.putText(rs_display, "RealSense Depth", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(rs_display, fps_display, (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # AI depth window
        cv2.putText(ai_display, "Depth Pro (Metric)", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        status_text = f"{fps_display} | AI: {'ON' if enable_ai_depth else 'OFF'}"
        status_color = (0, 255, 0) if enable_ai_depth else (0, 0, 255)
        cv2.putText(ai_display, status_text, (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
    
    return rgb_display, rs_display, ai_display


# ============================================================================
# KEYBOARD INPUT HANDLING
# ============================================================================

def handle_keyboard(key: int, windows: Dict[str, str], config: Config) -> str:
    """
    Handle keyboard input and update global state.
    
    Args:
        key: Key code from cv2.waitKey()
        windows: Dictionary of window names
        config: Configuration object
        
    Returns:
        'quit' to exit, 'continue' otherwise
    """
    global show_rgb, show_rs_depth, show_ai_depth
    global enable_ai_depth, enable_recording, enable_annotations
    
    if key == ord('q') or key == 27:  # q or ESC
        return 'quit'
    
    elif key == ord('1'):  # Toggle RGB window
        show_rgb = not show_rgb
        print(f"RGB Detection window: {'ON' if show_rgb else 'OFF'}")
        if show_rgb:
            cv2.namedWindow(windows['rgb'])
        else:
            cv2.destroyWindow(windows['rgb'])
    
    elif key == ord('2'):  # Toggle RealSense depth window
        show_rs_depth = not show_rs_depth
        print(f"RealSense Depth window: {'ON' if show_rs_depth else 'OFF'}")
        if show_rs_depth:
            cv2.namedWindow(windows['rs'])
        else:
            cv2.destroyWindow(windows['rs'])
    
    elif key == ord('3'):  # Toggle AI depth window
        show_ai_depth = not show_ai_depth
        print(f"Depth Pro window: {'ON' if show_ai_depth else 'OFF'}")
        if show_ai_depth:
            cv2.namedWindow(windows['ai'])
        else:
            cv2.destroyWindow(windows['ai'])
    
    elif key == ord('d'):  # Toggle AI depth estimation
        enable_ai_depth = not enable_ai_depth
        status = 'ENABLED (slow ~3 FPS)' if enable_ai_depth else 'DISABLED (fast ~30-60 FPS)'
        print(f"\n{'='*50}")
        print(f"AI Depth Estimation: {status}")
        print(f"{'='*50}\n")
    
    elif key == ord('r'):  # Toggle recording
        enable_recording = not enable_recording
        status = 'ENABLED' if enable_recording else 'DISABLED'
        print(f"\n{'='*50}")
        print(f"Video Recording: {status}")
        if enable_recording:
            print(f"Recording to: {config.output_path}")
        else:
            print("Video will NOT be saved")
        print(f"{'='*50}\n")
    
    elif key == ord('n'):  # Toggle annotations
        enable_annotations = not enable_annotations
        status = 'ENABLED' if enable_annotations else 'DISABLED'
        print(f"\n{'='*50}")
        print(f"Annotations: {status}")
        if not enable_annotations:
            print("Clean view - no bounding boxes or labels")
        print(f"{'='*50}\n")
    
    elif key == ord('a'):  # Show all windows
        show_rgb = show_rs_depth = show_ai_depth = True
        print("All windows ON")
        for window_name in windows.values():
            cv2.namedWindow(window_name)
    
    return 'continue'


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

class FPSTracker:
    """Simple FPS tracker."""
    
    def __init__(self):
        """Initialize FPS tracker."""
        self.frame_count = 0
        self.start_time = time.time()
        self.fps_display = "FPS: --"
    
    def update(self) -> str:
        """
        Update FPS calculation.
        
        Returns:
            FPS display string
        """
        self.frame_count += 1
        if self.frame_count % 10 == 0:
            end_time = time.time()
            elapsed_time = end_time - self.start_time
            fps_value = self.frame_count / elapsed_time
            self.fps_display = f"FPS: {fps_value:.1f}"
        return self.fps_display


def print_instructions() -> None:
    """Print keyboard controls and usage instructions."""
    print("\nStarting processing...")
    print("\nKeyboard Controls:")
    print("  '1' - Toggle RGB Detection window")
    print("  '2' - Toggle RealSense Depth window")
    print("  '3' - Toggle Depth Pro (AI) window")
    print("  'd' - Toggle AI Depth estimation ON/OFF (affects FPS)")
    print("  'r' - Toggle video Recording ON/OFF")
    print("  'n' - Toggle aNnotations ON/OFF (clean view)")
    print("  'a' - Show all windows")
    print("  'q' or ESC - Quit")
    print("\nAI Depth: press 'd' to Disable or Enable\n")


def cleanup(camera: CameraInterface, video_writer: Optional[cv2.VideoWriter], 
            config: Config, recording_used: bool = False, camera_mode: str = 'direct') -> None:
    """
    Clean up resources on exit.
    
    Args:
        camera: Camera interface instance
        video_writer: VideoWriter instance (or None if not used)
        config: Configuration object
        recording_used: Whether recording was actually used
        camera_mode: Camera mode ('direct' or 'ros2')
    """
    print("Cleaning up resources...")
    camera.stop()
    
    # Shutdown ROS2 if it was used
    if camera_mode == 'ros2':
        try:
            import rclpy
            rclpy.shutdown()
            print("ROS2 shutdown complete")
        except Exception as e:
            print(f"Error during ROS2 shutdown: {e}")
    
    if video_writer is not None:
        video_writer.release()
    
    cv2.destroyAllWindows()
    
    if recording_used:
        print(f"Processing complete. Video saved to {config.output_path}")
    else:
        print("Processing complete. No video recorded.")


# ============================================================================
# ARGUMENT PARSING AND CAMERA FACTORY
# ============================================================================

def parse_arguments():
    """
    Parse command-line arguments for camera mode selection.
    
    Returns:
        Parsed arguments namespace
    """
    parser = argparse.ArgumentParser(
        description='YOLO 3D Object Detection with RealSense (Direct or ROS2 Mode)',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--mode',
        choices=['direct', 'ros2'],
        default='direct',
        help='Camera input mode: "direct" for RealSense hardware, "ros2" for ROS2 topics'
    )
    
    # ROS2-specific arguments
    parser.add_argument(
        '--rgb-topic',
        default='/camera/color/image_raw',
        help='ROS2 RGB image topic (ros2 mode only)'
    )
    parser.add_argument(
        '--depth-topic',
        default='/camera/depth/image_rect_raw',
        help='ROS2 depth image topic (ros2 mode only)'
    )
    parser.add_argument(
        '--camera-info-topic',
        default='/camera/color/camera_info',
        help='ROS2 camera info topic (ros2 mode only)'
    )
    
    return parser.parse_args()


def create_camera(args) -> CameraInterface:
    """
    Factory function to create appropriate camera input based on mode.
    
    Args:
        args: Parsed command-line arguments
        
    Returns:
        CameraInterface implementation (DirectRealSenseCamera or ROS2CameraSubscriber)
    """
    if args.mode == 'direct':
        # Direct RealSense camera mode
        from camera_realsense import DirectRealSenseCamera
        print("=" * 60)
        print("CAMERA MODE: Direct RealSense Hardware")
        print("=" * 60)
        return DirectRealSenseCamera(width=640, height=480, fps=60)
    
    elif args.mode == 'ros2':
        # ROS2 topic subscription mode
        try:
            import rclpy
            from camera_ros2 import ROS2CameraSubscriber
        except ImportError as e:
            print("=" * 60)
            print("ERROR: ROS2 dependencies not installed!")
            print("=" * 60)
            print("Install with:")
            print("  pip install rclpy")
            print("  sudo apt install ros-<distro>-cv-bridge ros-<distro>-message-filters")
            print("=" * 60)
            sys.exit(1)
        
        # Initialize ROS2
        rclpy.init()
        
        print("=" * 60)
        print("CAMERA MODE: ROS2 Topic Subscription")
        print(f"  RGB Topic: {args.rgb_topic}")
        print(f"  Depth Topic: {args.depth_topic}")
        print(f"  Camera Info: {args.camera_info_topic}")
        print("=" * 60)
        
        return ROS2CameraSubscriber(
            rgb_topic=args.rgb_topic,
            depth_topic=args.depth_topic,
            camera_info_topic=args.camera_info_topic
        )
    
    else:
        raise ValueError(f"Unknown camera mode: {args.mode}")


# ============================================================================
# MAIN FUNCTION
# ============================================================================

def main():
    """
    Main function - orchestrates the entire system.
    
    This function:
    1. Initializes all components (camera, models, windows)
    2. Runs the main processing loop
    3. Handles user input
    4. Displays results
    5. Cleans up on exit
    """  
    # Step 1: Parse command-line arguments
    args = parse_arguments()
    
    # Step 2: Load configuration
    config = Config()
    print(f"Using device: {config.device}")
    
    # Step 3: Initialize camera (factory pattern)
    camera = create_camera(args)
    
    # For ROS2 mode, wait for camera_info before proceeding
    if args.mode == 'ros2':
        if not camera.wait_for_camera_info(timeout_sec=5.0):
            print("WARNING: Camera info not received, using estimated intrinsics")
    
    # Step 4: Initialize models
    detector, depth_estimator = initialize_models(config)
    bbox3d_estimator = initialize_3d_estimator(camera)
    
    # Step 4: Setup display and recording
    windows = setup_windows()
    
    # Only create video writer if recording will be used
    # We'll create it on-demand when recording is first enabled
    video_writer = None
    recording_used = False  # Track if recording was ever used
    
    # Step 5: Print instructions
    print_instructions()
    
    # Step 6: Initialize FPS tracker
    fps_tracker = FPSTracker()
    
    # Step 7: Main processing loop
    try:
        while True:
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if handle_keyboard(key, windows, config) == 'quit':
                break
            
            # Get frames from camera
            color_image, depth_image = camera.get_frames()
            if color_image is None or depth_image is None:
                continue
            
            # Make working copies
            original_frame = color_image.copy()
            result_frame = color_image.copy()
            
            # Process frame (detection + depth + 3D estimation)
            detection_frame, ai_depth_colored, boxes_3d, active_ids = process_frame(
                original_frame, depth_image, detector, depth_estimator,
                bbox3d_estimator, camera, config
            )
            
            # Draw annotations if enabled
            if enable_annotations:
                result_frame = draw_annotations(result_frame, boxes_3d)
            
            # Prepare depth visualizations
            rs_depth_colored = camera.colorize_depth(depth_image)
            
            # Prepare display frames with overlays
            rgb_display, rs_display, ai_display = prepare_display_frames(
                result_frame, rs_depth_colored, ai_depth_colored,
                fps_tracker.update(), config
            )
            
            # Record frame if enabled
            if enable_recording:
                # Create video writer on first use
                if video_writer is None:
                    video_writer = setup_video_writer(camera, config)
                    print(f"Started recording to {config.output_path}")
                
                video_writer.write(rgb_display)
                recording_used = True
            
            # Display windows based on toggle state (create if needed)
            if show_rgb:
                cv2.imshow(windows['rgb'], rgb_display)
            if show_rs_depth:
                cv2.imshow(windows['rs'], rs_display)
            if show_ai_depth:
                cv2.imshow(windows['ai'], ai_display)
    
    except KeyboardInterrupt:
        print("\nProgram interrupted by user (Ctrl+C)")
    
    except Exception as e:
        print(f"Error in main loop: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # Step 8: Cleanup
        cleanup(camera, video_writer, config, recording_used, args.mode)


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    main()
