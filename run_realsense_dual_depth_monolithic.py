#!/usr/bin/env python3
"""
RealSense D435i Dual Depth Integration
Combines native RealSense depth with AI depth estimation
Allows pixel-level depth queries via mouse click
"""
import os
import sys
import time
import cv2
import numpy as np
import torch
from pathlib import Path

try:
    import pyrealsense2 as rs
    REALSENSE_AVAILABLE = True
except ImportError:
    print("ERROR: pyrealsense2 not installed!")
    print("Install with: pip install pyrealsense2")
    REALSENSE_AVAILABLE = False
    sys.exit(1)

# Set MPS fallback for operations not supported on Apple Silicon
if hasattr(torch, 'backends') and hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

# Import our modules
from detection_model import ObjectDetector
from depth_model_pro import DepthEstimatorPro
from bbox3d_utils import BBox3DEstimator, BirdEyeView
from load_camera_params import load_camera_params, apply_camera_params_to_estimator

# Global variables for mouse interaction and window toggles
selected_pixel = None
mouse_x, mouse_y = 0, 0
show_rgb = True
show_rs_depth = True
show_ai_depth = False
enable_ai_depth = False  # Toggle to enable/disable AI depth estimation
enable_recording = False  # Toggle to enable/disable video recording
enable_annotations = False  # Toggle to enable/disable all annotations

def mouse_callback(event, x, y, flags, param):
    """Mouse callback to select pixels for depth measurement (works on any window)."""
    global selected_pixel, mouse_x, mouse_y
    mouse_x, mouse_y = x, y
    
    if event == cv2.EVENT_LBUTTONDOWN:
        selected_pixel = (x, y)
        print(f"Selected pixel: ({x}, {y})")

class RealSenseCamera:
    """RealSense D435i camera wrapper."""
    
    def __init__(self, width=640, height=480, fps=30):
        """Initialize RealSense camera."""
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        
        # Configure streams
        self.config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        self.config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        
        # Start pipeline
        print("Starting RealSense pipeline...")
        self.profile = self.pipeline.start(self.config)
        
        # Get depth scale (convert depth units to meters)
        depth_sensor = self.profile.get_device().first_depth_sensor()
        self.depth_scale = depth_sensor.get_depth_scale()
        print(f"Depth scale: {self.depth_scale}")
        
        # Create align object to align depth to color
        align_to = rs.stream.color
        self.align = rs.align(align_to)
        
        # Get camera intrinsics
        color_stream = self.profile.get_stream(rs.stream.color)
        self.intrinsics = color_stream.as_video_stream_profile().get_intrinsics()
        print(f"Camera intrinsics: {self.intrinsics.width}x{self.intrinsics.height}")
        print(f"  fx={self.intrinsics.fx:.2f}, fy={self.intrinsics.fy:.2f}")
        print(f"  cx={self.intrinsics.ppx:.2f}, cy={self.intrinsics.ppy:.2f}")
        
    def get_frames(self):
        """Get aligned color and depth frames."""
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
    
    def get_depth_at_pixel(self, depth_image, x, y):
        """Get depth value at specific pixel in meters."""
        if depth_image is None:
            return None
        
        h, w = depth_image.shape
        if x < 0 or x >= w or y < 0 or y >= h:
            return None
        
        # Get depth value and convert to meters
        depth_value = depth_image[y, x] * self.depth_scale
        return depth_value
    
    def colorize_depth(self, depth_image):
        """Colorize depth image for visualization."""
        # Apply colormap
        depth_colormap = cv2.applyColorMap(
            cv2.convertScaleAbs(depth_image, alpha=0.03), 
            cv2.COLORMAP_JET
        )
        return depth_colormap
    
    def get_camera_matrix(self):
        """Get camera intrinsic matrix K for 3D reconstruction."""
        K = np.array([
            [self.intrinsics.fx, 0, self.intrinsics.ppx],
            [0, self.intrinsics.fy, self.intrinsics.ppy],
            [0, 0, 1]
        ], dtype=np.float64)
        return K
    
    def get_projection_matrix(self):
        """Get camera projection matrix P (3x4)."""
        # P = K [I | 0] for a standard camera
        P = np.array([
            [self.intrinsics.fx, 0, self.intrinsics.ppx, 0],
            [0, self.intrinsics.fy, self.intrinsics.ppy, 0],
            [0, 0, 1, 0]
        ], dtype=np.float64)
        return P
    
    def stop(self):
        """Stop the pipeline."""
        self.pipeline.stop()

def main():
    """Main function."""
    global selected_pixel
    
    # Configuration variables
    # ===============================================
    
    # Output settings
    output_path = "output_realsense.mp4"
    
    # Model settings
    yolo_model_size = "nano"  # YOLOv11 model size
    
    # Depth model selection
    # depth_model_type = "depth_pro"  # Options: "depth_pro" or "depth_anything_v2"
    depth_model_type = "depth_anything_v2"  # Options: "depth_pro" or "depth_anything_v2"
    depth_model_size = "small"  # For Depth Anything v2: "small", "base", "large"
    
    # Device settings - Use GPU
    if torch.cuda.is_available():
        device = 'cuda'
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = 'mps'
    else:
        device = 'cpu'
        print("Warning: GPU not available, using CPU")
    
    # Detection settings
    conf_threshold = 0.4
    iou_threshold = 0.6
    classes = 0
    
    # Feature toggles
    enable_tracking = True  # Enable object tracking
    enable_kalman_filter = True  # Enable Kalman filtering for smooth 3D position tracking
    
    # ===============================================
    
    print(f"Using device: {device}")
    
    # Initialize RealSense camera
    print("Initializing RealSense camera...")
    camera = RealSenseCamera(width=640, height=480, fps=60)
    
    # Initialize models
    print("Initializing models...")
    try:
        detector = ObjectDetector(
            model_size=yolo_model_size,
            conf_thres=conf_threshold,
            iou_thres=iou_threshold,
            classes=classes,
            device=device
        )
    except Exception as e:
        print(f"Error initializing object detector: {e}")
        print("Falling back to CPU for object detection")
        detector = ObjectDetector(
            model_size=yolo_model_size,
            conf_thres=conf_threshold,
            iou_thres=iou_threshold,
            classes=classes,
            device='cpu'
        )
    
    # Initialize depth estimator based on selected model
    if depth_model_type == "depth_pro":
        print("Using Depth Pro model...")
        from depth_model_pro import DepthEstimatorPro
        try:
            depth_estimator = DepthEstimatorPro(device=device)
        except Exception as e:
            print(f"Error initializing Depth Pro: {e}")
            print("Falling back to CPU for depth estimation")
            depth_estimator = DepthEstimatorPro(device='cpu')
    elif depth_model_type == "depth_anything_v2":
        print(f"Using Depth Anything v2 ({depth_model_size}) model...")
        from depth_model import DepthEstimator
        try:
            depth_estimator = DepthEstimator(model_size=depth_model_size, device=device)
        except Exception as e:
            print(f"Error initializing Depth Anything v2: {e}")
            print("Falling back to CPU for depth estimation")
            depth_estimator = DepthEstimator(model_size=depth_model_size, device='cpu')
    
    # Initialize 3D bounding box estimator with actual camera parameters
    camera_matrix = camera.get_camera_matrix()
    projection_matrix = camera.get_projection_matrix()
    
    print(f"Using camera calibration:")
    print(f"  Camera matrix K:")
    print(f"    fx={camera.intrinsics.fx:.2f}, fy={camera.intrinsics.fy:.2f}")
    print(f"    cx={camera.intrinsics.ppx:.2f}, cy={camera.intrinsics.ppy:.2f}")
    
    bbox3d_estimator = BBox3DEstimator(
        camera_matrix=camera_matrix,
        projection_matrix=projection_matrix
    )
    
    # Setup windows with mouse callbacks
    window_rgb = "RGB Detection"
    window_rs = "RealSense Depth"
    window_ai = "Depth Pro (AI)"
    
    cv2.namedWindow(window_rgb)
    cv2.namedWindow(window_rs)
    cv2.namedWindow(window_ai)
    
    cv2.setMouseCallback(window_rgb, mouse_callback)
    cv2.setMouseCallback(window_rs, mouse_callback)
    cv2.setMouseCallback(window_ai, mouse_callback)
    
    # Get frame properties from first frame
    color_image, depth_image = camera.get_frames()
    height, width = color_image.shape[:2]
    fps = 60
    
    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Initialize variables for FPS calculation
    frame_count = 0
    start_time = time.time()
    fps_display = "FPS: --"
    
    print("Starting processing...")
    print("\nKeyboard Controls:")
    print("  '1' - Toggle RGB Detection window")
    print("  '2' - Toggle RealSense Depth window")
    print("  '3' - Toggle Depth Pro (AI) window")
    print("  'd' - Toggle AI Depth estimation ON/OFF (affects FPS)")
    print("  'r' - Toggle video Recording ON/OFF")
    print("  'n' - Toggle aNnotations ON/OFF (clean view)")
    print("  'a' - Show all windows")
    print("  'q' or ESC - Quit")
    print("\nAI Depth:press 'd' to Disable or Enable")
    print("\nClick on any window to measure depth at that pixel")
    print("Selected pixel will be marked in all active windows\n")

    
    # Main loop
    while True:
        # Check for key press and handle window toggles
        key = cv2.waitKey(1) & 0xFF
        
        global show_rgb, show_rs_depth, show_ai_depth, enable_ai_depth, enable_recording, enable_annotations
        
        if key == ord('q') or key == 27:
            print("Exiting program...")
            break
        elif key == ord('1'):
            show_rgb = not show_rgb
            print(f"RGB Detection window: {'ON' if show_rgb else 'OFF'}")
            if not show_rgb:
                cv2.destroyWindow(window_rgb)
        elif key == ord('2'):
            show_rs_depth = not show_rs_depth
            print(f"RealSense Depth window: {'ON' if show_rs_depth else 'OFF'}")
            if not show_rs_depth:
                cv2.destroyWindow(window_rs)
        elif key == ord('3'):
            show_ai_depth = not show_ai_depth
            print(f"Depth Pro window: {'ON' if show_ai_depth else 'OFF'}")
            if not show_ai_depth:
                cv2.destroyWindow(window_ai)
        elif key == ord('d'):
            enable_ai_depth = not enable_ai_depth
            status = 'ENABLED (slow ~3 FPS)' if enable_ai_depth else 'DISABLED (fast ~30-60 FPS)'
            print(f"\n{'='*50}")
            print(f"AI Depth Estimation: {status}")
            print(f"{'='*50}\n")
        elif key == ord('r'):
            enable_recording = not enable_recording
            status = 'ENABLED' if enable_recording else 'DISABLED'
            print(f"\n{'='*50}")
            print(f"Video Recording: {status}")
            if enable_recording:
                print(f"Recording to: {output_path}")
            else:
                print("Video will NOT be saved")
            print(f"{'='*50}\n")
        elif key == ord('n'):
            enable_annotations = not enable_annotations
            status = 'ENABLED' if enable_annotations else 'DISABLED'
            print(f"\n{'='*50}")
            print(f"Annotations: {status}")
            if not enable_annotations:
                print("Clean view - no bounding boxes or labels")
            print(f"{'='*50}\n")
        elif key == ord('a'):
            show_rgb = show_rs_depth = show_ai_depth = True
            print("All windows ON")
            cv2.namedWindow(window_rgb)
            cv2.namedWindow(window_rs)
            cv2.namedWindow(window_ai)
            cv2.setMouseCallback(window_rgb, mouse_callback)
            cv2.setMouseCallback(window_rs, mouse_callback)
            cv2.setMouseCallback(window_ai, mouse_callback)
        
        try:
            # Get frames from RealSense
            color_image, depth_image = camera.get_frames()
            
            if color_image is None or depth_image is None:
                continue
            
            # Make copies for different visualizations
            original_frame = color_image.copy()
            detection_frame = color_image.copy()
            result_frame = color_image.copy()
            
            # Step 1: Object Detection with Tracking
            try:
                detection_frame, detections = detector.detect(detection_frame, track=enable_tracking)
            except Exception as e:
                print(f"Error during object detection: {e}")
                detections = []
            
            # Step 2: AI Depth Estimation (conditional based on toggle)
            if enable_ai_depth:
                try:
                    ai_depth_map = depth_estimator.estimate_depth(original_frame)
                    ai_depth_colored = depth_estimator.colorize_depth(ai_depth_map)
                except Exception as e:
                    print(f"Error during AI depth estimation: {e}")
                    ai_depth_map = np.zeros((height, width), dtype=np.float32)
                    ai_depth_colored = np.zeros((height, width, 3), dtype=np.uint8)
            else:
                # AI depth disabled - create blank/disabled visualization
                ai_depth_map = np.zeros((height, width), dtype=np.float32)
                ai_depth_colored = np.zeros((height, width, 3), dtype=np.uint8)
                cv2.putText(ai_depth_colored, "AI Depth DISABLED", (width//2 - 150, height//2),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
                cv2.putText(ai_depth_colored, "Press 'd' to enable", (width//2 - 130, height//2 + 40),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            # Step 3: Process RealSense Depth
            rs_depth_colored = camera.colorize_depth(depth_image)
            
            # Step 4: 3D Bounding Box Estimation using both depth sources
            boxes_3d = []
            active_ids = []
            
            for detection in detections:
                try:
                    bbox, score, class_id, obj_id = detection
                    class_name = detector.get_class_names()[class_id]
                    
                    # Get center point
                    center_x = int((bbox[0] + bbox[2]) / 2)
                    center_y = int((bbox[1] + bbox[3]) / 2)
                    
                    # Get depth from RealSense (ground truth)
                    rs_depth = camera.get_depth_at_pixel(depth_image, center_x, center_y)
                    
                    # Get depth from AI model
                    ai_depth = depth_estimator.get_depth_at_point(ai_depth_map, center_x, center_y)
                    
                    # Use RealSense depth if available, otherwise AI depth
                    if rs_depth is not None and rs_depth > 0:
                        depth_value = rs_depth
                        depth_source = "RealSense"
                    else:
                        depth_value = ai_depth
                        depth_source = "AI"
                    
                    # Use Kalman filtering for smooth 3D position tracking
                    if enable_kalman_filter and obj_id is not None:
                        # Estimate 3D box with Kalman filtering (smooths X, Y, Z positions)
                        box_3d_full = bbox3d_estimator.estimate_3d_box(
                            bbox, depth_value, class_name, obj_id
                        )
                        # Extract 3D location (X, Y, Z) from Kalman-filtered estimate
                        location_3d = box_3d_full.get('location', [center_x, center_y, depth_value])
                    else:
                        # No Kalman filtering - use raw values
                        location_3d = [center_x, center_y, depth_value]
                    
                    box_3d = {
                        'bbox_2d': bbox,
                        'depth_value': depth_value,
                        'rs_depth': rs_depth if rs_depth else 0.0,
                        'ai_depth': ai_depth,
                        'depth_source': depth_source,
                        'class_name': class_name,
                        'object_id': obj_id,
                        'score': score,
                        'location_3d': location_3d,  # Kalman-filtered 3D position (X, Y, Z)
                        'kalman_filtered': enable_kalman_filter and obj_id is not None
                    }
                    
                    boxes_3d.append(box_3d)
                    
                    if obj_id is not None:
                        active_ids.append(obj_id)
                except Exception as e:
                    print(f"Error processing detection: {e}")
                    continue
            
            # Clean up trackers
            bbox3d_estimator.cleanup_trackers(active_ids)
            
            # Step 5: Visualization (conditional based on annotations toggle)
            if enable_annotations:
                # Draw boxes with dual depth info
                for box_3d in boxes_3d:
                    try:
                        # Determine color based on class
                        class_name = box_3d['class_name'].lower()
                        if 'person' in class_name:
                            color = (0, 255, 0)  # Green
                        elif 'car' in class_name or 'vehicle' in class_name:
                            color = (0, 0, 255)  # Red
                        else:
                            color = (255, 255, 255)  # White
                        
                        # Draw bounding box
                        bbox = box_3d['bbox_2d']
                        x1, y1, x2, y2 = map(int, bbox)
                        cv2.rectangle(result_frame, (x1, y1), (x2, y2), color, 2)
                        
                        # Prepare label with dual depth info and Kalman status
                        kf_indicator = " [KF]" if box_3d.get('kalman_filtered', False) else ""
                        label = f"{box_3d['class_name']}{kf_indicator} ({box_3d['score']:.2f})"
                        rs_depth_str = f"RS: {box_3d['rs_depth']:.2f}m"
                        ai_depth_str = f"AI: {box_3d['ai_depth']:.2f}m"
                        
                        # Show 3D position if Kalman filtered
                        if box_3d.get('kalman_filtered', False):
                            loc = box_3d['location_3d']
                            pos_str = f"Pos: ({loc[0]:.0f}, {loc[1]:.0f}, {loc[2]:.2f}m)"
                        
                        # Draw labels
                        y_offset = y1 - 10
                        cv2.putText(result_frame, label, (x1, y_offset), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                        y_offset -= 20
                        cv2.putText(result_frame, rs_depth_str, (x1, y_offset), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
                        y_offset -= 15
                        cv2.putText(result_frame, ai_depth_str, (x1, y_offset), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1)
                        
                        # Draw 3D position if Kalman filtered
                        if box_3d.get('kalman_filtered', False):
                            y_offset -= 15
                            cv2.putText(result_frame, pos_str, (x1, y_offset), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 0), 1)
                        
                    except Exception as e:
                        print(f"Error drawing box: {e}")
                        continue
            
            # Draw selected pixel information
            if selected_pixel is not None:
                px, py = selected_pixel
                
                # Get depth at selected pixel from both sources
                rs_pixel_depth = camera.get_depth_at_pixel(depth_image, px, py)
                ai_pixel_depth = depth_estimator.get_depth_at_point(ai_depth_map, px, py)
                
                # Draw crosshair at selected pixel
                cv2.drawMarker(result_frame, (px, py), (0, 255, 255), 
                              cv2.MARKER_CROSS, 20, 2)
                
                # Draw depth information box
                info_text = [
                    f"Pixel: ({px}, {py})",
                    f"RealSense: {rs_pixel_depth:.3f}m" if rs_pixel_depth else "RealSense: N/A",
                    f"AI Model: {ai_pixel_depth:.3f}m",
                ]
                
                # Calculate difference if both available
                if rs_pixel_depth and rs_pixel_depth > 0:
                    diff = abs(rs_pixel_depth - ai_pixel_depth)
                    info_text.append(f"Difference: {diff:.3f}m")
                
                # Draw semi-transparent background for text
                box_h = len(info_text) * 25 + 10
                box_w = 250
                overlay = result_frame.copy()
                cv2.rectangle(overlay, (10, height - box_h - 10), 
                            (box_w, height - 10), (0, 0, 0), -1)
                cv2.addWeighted(overlay, 0.7, result_frame, 0.3, 0, result_frame)
                
                # Draw text
                for i, text in enumerate(info_text):
                    cv2.putText(result_frame, text, (20, height - box_h + i * 25 + 10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            
            # Draw current mouse position depth
            if 0 <= mouse_x < width and 0 <= mouse_y < height:
                rs_mouse_depth = camera.get_depth_at_pixel(depth_image, mouse_x, mouse_y)
                if rs_mouse_depth and rs_mouse_depth > 0:
                    depth_text = f"{rs_mouse_depth:.3f}m"
                    cv2.putText(result_frame, depth_text, (mouse_x + 10, mouse_y - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            
            # Calculate and display FPS
            frame_count += 1
            if frame_count % 10 == 0:
                end_time = time.time()
                elapsed_time = end_time - start_time
                fps_value = frame_count / elapsed_time
                fps_display = f"FPS: {fps_value:.1f}"
            
            # Add FPS and device info to RGB detection frame (conditional)
            if enable_annotations:
                cv2.putText(result_frame, f"{fps_display} | Device: {device}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Prepare depth visualizations (full size, not thumbnails)
            rs_depth_display = rs_depth_colored.copy()
            ai_depth_display = ai_depth_colored.copy()
            
            # Add title labels to depth windows (conditional)
            if enable_annotations:
                cv2.putText(rs_depth_display, "RealSense Depth", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(rs_depth_display, fps_display, (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                cv2.putText(ai_depth_display, "Depth Pro (Metric)", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                status_text = f"{fps_display} | AI: {'ON' if enable_ai_depth else 'OFF'}"
                status_color = (0, 255, 0) if enable_ai_depth else (0, 0, 255)
                cv2.putText(ai_depth_display, status_text, (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
            
            # Draw synchronized crosshair marker on all windows if pixel selected (conditional)
            if selected_pixel is not None and enable_annotations:
                px, py = selected_pixel
                
                # Draw crosshair in all windows
                for frame in [result_frame, rs_depth_display, ai_depth_display]:
                    cv2.drawMarker(frame, (px, py), (0, 255, 255), cv2.MARKER_CROSS, 30, 3)
                    cv2.circle(frame, (px, py), 5, (0, 255, 255), -1)
                
                # Get depth at selected pixel from both sources
                rs_pixel_depth = camera.get_depth_at_pixel(depth_image, px, py)
                ai_pixel_depth = depth_estimator.get_depth_at_point(ai_depth_map, px, py)
                
                # Display depth info on all windows
                info_text = [
                    f"Pixel: ({px}, {py})",
                    f"RS: {rs_pixel_depth:.3f}m" if rs_pixel_depth else "RS: N/A",
                    f"DP: {ai_pixel_depth:.3f}m",
                ]
                
                # Calculate difference if both available
                if rs_pixel_depth and rs_pixel_depth > 0:
                    diff = abs(rs_pixel_depth - ai_pixel_depth)
                    pct = (diff/rs_pixel_depth*100)
                    info_text.append(f"Diff: {diff:.3f}m ({pct:.1f}%)")
                
                # Draw info box in bottom-left of each window
                box_h = len(info_text) * 25 + 10
                box_w = 280
                
                for frame in [result_frame, rs_depth_display, ai_depth_display]:
                    overlay = frame.copy()
                    cv2.rectangle(overlay, (10, height - box_h - 10), 
                                (box_w, height - 10), (0, 0, 0), -1)
                    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
                    
                    for i, text in enumerate(info_text):
                        cv2.putText(frame, text, (20, height - box_h + i * 25 + 10), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            
            # Write frame to output video (conditional based on recording toggle)
            if enable_recording:
                out.write(result_frame)
            
            # Display windows based on toggle state
            if show_rgb:
                cv2.imshow(window_rgb, result_frame)
            if show_rs_depth:
                cv2.imshow(window_rs, rs_depth_display)
            if show_ai_depth:
                cv2.imshow(window_ai, ai_depth_display)
            
        except Exception as e:
            print(f"Error processing frame: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Clean up
    print("Cleaning up resources...")
    camera.stop()
    out.release()
    cv2.destroyAllWindows()
    
    print(f"Processing complete. Output saved to {output_path}")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nProgram interrupted by user (Ctrl+C)")
        cv2.destroyAllWindows()
