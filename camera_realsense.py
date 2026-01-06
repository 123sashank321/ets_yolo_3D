"""
Direct Intel RealSense D435i camera interface.

Provides direct hardware access to RealSense camera implementing the
CameraInterface for modular input architecture.
"""

import pyrealsense2 as rs
import numpy as np
import cv2
from typing import Tuple, Optional
from camera_interface import CameraInterface


class DirectRealSenseCamera(CameraInterface):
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
        self._intrinsics = color_stream.as_video_stream_profile().get_intrinsics()
        print(f"Camera intrinsics: {self._intrinsics.width}x{self._intrinsics.height}")
        print(f"  fx={self._intrinsics.fx:.2f}, fy={self._intrinsics.fy:.2f}")
        print(f"  cx={self._intrinsics.ppx:.2f}, cy={self._intrinsics.ppy:.2f}")
    
    def get_frames(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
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
            [self._intrinsics.fx, 0, self._intrinsics.ppx],
            [0, self._intrinsics.fy, self._intrinsics.ppy],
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
            [self._intrinsics.fx, 0, self._intrinsics.ppx, 0],
            [0, self._intrinsics.fy, self._intrinsics.ppy, 0],
            [0, 0, 1, 0]
        ], dtype=np.float64)
        return P
    
    @property
    def width(self) -> int:
        """Frame width in pixels."""
        return self._intrinsics.width
    
    @property
    def height(self) -> int:
        """Frame height in pixels."""
        return self._intrinsics.height
    
    @property
    def intrinsics(self):
        """Camera intrinsics object."""
        return self._intrinsics
    
    def stop(self):
        """Stop the camera pipeline."""
        self.pipeline.stop()
