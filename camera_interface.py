"""
Abstract camera interface for YOLO-3D detection system.

Provides a common interface for different camera input sources:
- Direct hardware camera (RealSense)
- ROS2 topic subscription
"""

from abc import ABC, abstractmethod
from typing import Tuple, Optional
import numpy as np


class CameraInterface(ABC):
    """Abstract base class for camera input sources."""
    
    @abstractmethod
    def get_frames(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Get RGB and depth frames.
        
        Returns:
            Tuple of (color_image, depth_image) as numpy arrays.
            Returns (None, None) if frames are not available.
        """
        pass
    
    @abstractmethod
    def get_camera_matrix(self) -> np.ndarray:
        """
        Get camera intrinsic matrix K.
        
        Returns:
            3x3 intrinsic matrix K:
            [[fx,  0, cx],
             [ 0, fy, cy],
             [ 0,  0,  1]]
        """
        pass
    
    @abstractmethod
    def get_depth_at_pixel(self, depth_image: np.ndarray, x: int, y: int) -> Optional[float]:
        """
        Get depth value at specific pixel.
        
        Args:
            depth_image: Raw depth image
            x: X coordinate (pixel)
            y: Y coordinate (pixel)
            
        Returns:
            Depth in meters, or None if invalid
        """
        pass
    
    @abstractmethod
    def colorize_depth(self, depth_image: np.ndarray) -> np.ndarray:
        """
        Colorize depth image for visualization.
        
        Args:
            depth_image: Raw depth image
            
        Returns:
            Colorized depth image (BGR) for display
        """
        pass
    
    @abstractmethod
    def stop(self):
        """Stop the camera and cleanup resources."""
        pass
    
    @property
    @abstractmethod
    def width(self) -> int:
        """Frame width in pixels."""
        pass
    
    @property
    @abstractmethod
    def height(self) -> int:
        """Frame height in pixels."""
        pass
    
    @property
    @abstractmethod
    def intrinsics(self):
        """
        Camera intrinsics object.
        
        Should have attributes: width, height, fx, fy, ppx, ppy
        """
        pass
