"""
ROS2 camera input via topic subscription.

Subscribes to ROS2 RGB and Depth image topics with message synchronization,
implementing the CameraInterface for modular input architecture.
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge
import message_filters
import numpy as np
import cv2
from typing import Tuple, Optional
from camera_interface import CameraInterface


class ROS2CameraSubscriber(CameraInterface, Node):
    """
    ROS2 camera input via topic subscription.
    
    Subscribes to synchronized RGB and depth image topics and provides
    the same interface as direct camera for seamless integration.
    """
    
    def __init__(self, 
                 rgb_topic='/camera/color/image_raw',
                 depth_topic='/camera/depth/image_rect_raw',
                 camera_info_topic='/camera/color/camera_info'):
        """
        Initialize ROS2 camera subscriber.
        
        Args:
            rgb_topic: ROS2 topic for RGB images
            depth_topic: ROS2 topic for depth images
            camera_info_topic: ROS2 topic for camera intrinsics
        """
        # Initialize ROS2 node
        Node.__init__(self, 'yolo_3d_camera_subscriber')
        
        # CV Bridge for image conversion
        self.bridge = CvBridge()
        
        # Latest synchronized frames
        self.latest_color = None
        self.latest_depth = None
        self._camera_info_color = None
        self._camera_info_depth = None
        
        # Default dimensions (updated when camera_info received)
        self._width = 640
        self._height = 480
        
        # Subscribe to both camera info topics
        self.color_info_sub = self.create_subscription(
            CameraInfo,
            camera_info_topic,
            self.color_camera_info_callback,
            10
        )
        
        # Subscribe to depth camera info (replace /color/ with /depth/ in topic)
        depth_info_topic = camera_info_topic.replace('/color/', '/depth/')
        self.depth_info_sub = self.create_subscription(
            CameraInfo,
            depth_info_topic,
            self.depth_camera_info_callback,
            10
        )
        
        # Create synchronized subscribers for RGB + Depth
        rgb_sub = message_filters.Subscriber(self, Image, rgb_topic)
        depth_sub = message_filters.Subscriber(self, Image, depth_topic)
        
        # Approximate time synchronizer (allows small timestamp differences)
        self.ts = message_filters.ApproximateTimeSynchronizer(
            [rgb_sub, depth_sub],
            queue_size=10,
            slop=0.1  # 100ms tolerance for synchronization
        )
        self.ts.registerCallback(self.sync_callback)
        
        self.get_logger().info(f"Subscribed to:")
        self.get_logger().info(f"  RGB: {rgb_topic}")
        self.get_logger().info(f"  Depth: {depth_topic}")
        self.get_logger().info(f"  Color Info: {camera_info_topic}")
        self.get_logger().info(f"  Depth Info: {depth_info_topic}")
    
    def sync_callback(self, rgb_msg: Image, depth_msg: Image):
        """
        Callback for synchronized RGB and depth messages.
        
        Args:
            rgb_msg: RGB image message
            depth_msg: Depth image message
        """
        try:
            # Convert ROS Image messages to OpenCV format
            self.latest_color = self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding='bgr8')
            
            # Depth can be in different formats (uint16 mm or float32 meters)
            self.latest_depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough')
            
        except Exception as e:
            self.get_logger().error(f"Image conversion error: {e}")
    
    def color_camera_info_callback(self, msg: CameraInfo):
        """
        Callback for color camera info messages.
        
        Args:
            msg: CameraInfo message with color camera intrinsics
        """
        if self._camera_info_color is None:
            self._camera_info_color = msg
            self._width = msg.width
            self._height = msg.height
            
            self.get_logger().info(
                f"Received COLOR camera info: {msg.width}x{msg.height}"
            )
            self.get_logger().info(
                f"  fx={msg.k[0]:.2f}, fy={msg.k[4]:.2f}, "
                f"cx={msg.k[2]:.2f}, cy={msg.k[5]:.2f}"
            )
    
    def depth_camera_info_callback(self, msg: CameraInfo):
        """
        Callback for depth camera info messages.
        
        Args:
            msg: CameraInfo message with depth camera intrinsics
        """
        if self._camera_info_depth is None:
            self._camera_info_depth = msg
            
            self.get_logger().info(
                f"Received DEPTH camera info: {msg.width}x{msg.height}"
            )
            self.get_logger().info(
                f"  fx={msg.k[0]:.2f}, fy={msg.k[4]:.2f}, "
                f"cx={msg.k[2]:.2f}, cy={msg.k[5]:.2f}"
            )
    
    def wait_for_camera_info(self, timeout_sec: float = 5.0) -> bool:
        """
        Wait for camera_info messages to arrive.
        
        Waits for color camera_info (depth expected to be in same resolution).
        
        Args:
            timeout_sec: Maximum time to wait in seconds
            
        Returns:
            True if camera_info received, False if timeout
        """
        import time
        start_time = time.time()
        
        self.get_logger().info("Waiting for color camera_info...")
        
        while self._camera_info_color is None:
            rclpy.spin_once(self, timeout_sec=0.1)
            
            if time.time() - start_time > timeout_sec:
                self.get_logger().warning(
                    f"Timeout waiting for color camera_info after {timeout_sec}s"
                )
                return False
        
        return True

    
    def get_frames(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Get latest synchronized frames.
        
        This is non-blocking and processes any pending ROS2 callbacks.
        
        Returns:
            Tuple of (color_image, depth_image) as numpy arrays
        """
        # Process ROS2 callbacks (non-blocking)
        rclpy.spin_once(self, timeout_sec=0.01)
        
        return self.latest_color, self.latest_depth
    
    def get_camera_matrix(self) -> np.ndarray:
        """
        Get camera intrinsic matrix K from color camera_info.
        
        Uses color camera intrinsics (depth expected in same resolution).
        
        Returns:
            3x3 intrinsic matrix K
        """
        if self._camera_info_color is not None:
            # camera_info.K is a list [fx, 0, cx, 0, fy, cy, 0, 0, 1]
            K = np.array(self._camera_info_color.k).reshape(3, 3)
            return K
        
        # Fallback to estimated intrinsics if camera_info not received
        self.get_logger().warning("Camera info not available, using estimated intrinsics")
        return np.array([
            [600.0, 0, self._width / 2.0],
            [0, 600.0, self._height / 2.0],
            [0, 0, 1]
        ], dtype=np.float64)
    
    def get_projection_matrix(self) -> np.ndarray:
        """
        Get camera projection matrix P (3x4) from color camera_info.
        
        Uses color camera intrinsics (depth expected in same resolution).
        
        Returns:
            3x4 projection matrix P = K [I | 0]
        """
        if self._camera_info_color is not None:
            K = self._camera_info_color.k
            P = np.array([
                [K[0], 0, K[2], 0],
                [0, K[4], K[5], 0],
                [0, 0, 1, 0]
            ], dtype=np.float64)
            return P
        
        # Fallback if camera_info not received
        return np.array([
            [600.0, 0, self._width / 2.0, 0],
            [0, 600.0, self._height / 2.0, 0],
            [0, 0, 1, 0]
        ], dtype=np.float64)

    
    def get_depth_at_pixel(self, depth_image: np.ndarray, x: int, y: int) -> Optional[float]:
        """
        Get depth value at specific pixel in meters.
        
        Args:
            depth_image: Raw depth image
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
        
        depth_value = depth_image[y, x]
        
        # Handle different depth formats
        if depth_image.dtype == np.uint16:
            # Assume millimeters, convert to meters
            return depth_value / 1000.0 if depth_value > 0 else None
        elif depth_image.dtype == np.float32:
            # Assume already in meters
            return float(depth_value) if depth_value > 0 else None
        else:
            # Unknown format, try as-is
            return float(depth_value) if depth_value > 0 else None
    
    def colorize_depth(self, depth_image: np.ndarray) -> np.ndarray:
        """
        Colorize depth image for visualization.
        
        Args:
            depth_image: Raw depth image
            
        Returns:
            Colorized depth image (BGR)
        """
        if depth_image is None:
            return np.zeros((self._height, self._width, 3), dtype=np.uint8)
        
        # Normalize depth to 0-255 range
        depth_normalized = cv2.normalize(
            depth_image, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U
        )
        
        # Apply JET colormap
        depth_colormap = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_JET)
        
        return depth_colormap
    
    @property
    def width(self) -> int:
        """Frame width in pixels."""
        return self._width
    
    @property
    def height(self) -> int:
        """Frame height in pixels."""
        return self._height
    
    @property
    def intrinsics(self):
        """
        Camera intrinsics in RealSense-compatible format.
        
        Uses color camera intrinsics (depth expected in same resolution).
        """
        if self._camera_info_color is not None:
            class Intrinsics:
                """Simple intrinsics container."""
                def __init__(self, info: CameraInfo):
                    self.width = info.width
                    self.height = info.height
                    self.fx = info.k[0]
                    self.fy = info.k[4]
                    self.ppx = info.k[2]  # principal point x (cx)
                    self.ppy = info.k[5]  # principal point y (cy)
            
            return Intrinsics(self._camera_info_color)
        
        # Fallback intrinsics
        class FallbackIntrinsics:
            def __init__(self, width, height):
                self.width = width
                self.height = height
                self.fx = 600.0
                self.fy = 600.0
                self.ppx = width / 2.0
                self.ppy = height / 2.0
        
        return FallbackIntrinsics(self._width, self._height)
    
    def stop(self):
        """Stop the ROS2 node and cleanup."""
        self.get_logger().info("Shutting down ROS2 camera subscriber")
        self.destroy_node()
