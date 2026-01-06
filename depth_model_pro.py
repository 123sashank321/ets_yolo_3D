import os
import torch
import torch.nn as nn
import numpy as np
import cv2
from PIL import Image
import depth_pro

class DepthEstimatorPro:
    """
    Depth estimation using Apple's Depth Pro
    Provides metric depth with absolute scale
    """
    def __init__(self, device=None):
        """
        Initialize the Depth Pro estimator
        
        Args:
            device (str): Device to run inference on ('cuda', 'cpu', 'mps')
        """
        # Determine device
        if device is None:
            if torch.cuda.is_available():
                device = 'cuda'
            elif hasattr(torch, 'backends') and hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                device = 'mps'
            else:
                device = 'cpu'
        
        self.device = device
        
        # Set MPS fallback for operations not supported on Apple Silicon
        if self.device == 'mps':
            print("Using MPS device with CPU fallback for unsupported operations")
            os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
        
        print(f"Using device: {self.device} for Depth Pro estimation")
        
        # Load Depth Pro model and transforms
        try:
            print("Loading Depth Pro model...")
            self.model, self.transform = depth_pro.create_model_and_transforms(device=self.device)
            self.model.eval()
            print(f"Loaded Depth Pro model on {self.device}")
        except Exception as e:
            print(f"Error loading Depth Pro model on {self.device}: {e}")
            if self.device != 'cpu':
                print("Falling back to CPU for Depth Pro")
                self.device = 'cpu'
                self.model, self.transform = depth_pro.create_model_and_transforms(device=self.device)
                self.model.eval()
                print(f"Loaded Depth Pro model on CPU (fallback)")
            else:
                raise
    
    def estimate_depth(self, image):
        """
        Estimate metric depth from an image
        
        Args:
            image (numpy.ndarray): Input image (BGR format)
            
        Returns:
            numpy.ndarray: Depth map in meters (absolute scale)
        """
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Convert to PIL Image
        pil_image = Image.fromarray(image_rgb)
        
        # Apply transform
        image_tensor = self.transform(pil_image)
        
        # Run inference
        try:
            with torch.no_grad():
                prediction = self.model.infer(image_tensor, f_px=None)
            
            # Extract depth (already in meters with absolute scale)
            depth_map = prediction["depth"].cpu().numpy()
            
            # Also get focal length if needed
            self.last_focal_length_px = prediction.get("focallength_px", None)
            
        except RuntimeError as e:
            # Handle potential device errors during inference
            if self.device == 'mps':
                print(f"MPS error during depth estimation: {e}")
                print("Temporarily falling back to CPU for this frame")
                # Move model to CPU temporarily
                self.model.to('cpu')
                with torch.no_grad():
                    prediction = self.model.infer(image_tensor.to('cpu'), f_px=None)
                depth_map = prediction["depth"].cpu().numpy()
                self.last_focal_length_px = prediction.get("focallength_px", None)
                # Move back to MPS
                self.model.to(self.device)
            else:
                raise
        
        return depth_map
    
    def colorize_depth(self, depth_map, cmap=cv2.COLORMAP_INFERNO):
        """
        Colorize depth map for visualization
        
        Args:
            depth_map (numpy.ndarray): Depth map in meters
            cmap (int): OpenCV colormap
            
        Returns:
            numpy.ndarray: Colorized depth map (BGR format)
        """
        # Normalize depth to 0-255 for visualization
        # Use percentile-based normalization for better visualization
        depth_min = np.percentile(depth_map, 2)
        depth_max = np.percentile(depth_map, 98)
        
        if depth_max > depth_min:
            depth_normalized = np.clip((depth_map - depth_min) / (depth_max - depth_min), 0, 1)
        else:
            depth_normalized = np.zeros_like(depth_map)
        
        depth_map_uint8 = (depth_normalized * 255).astype(np.uint8)
        colored_depth = cv2.applyColorMap(depth_map_uint8, cmap)
        
        return colored_depth
    
    def get_depth_at_point(self, depth_map, x, y):
        """
        Get depth value at a specific point
        
        Args:
            depth_map (numpy.ndarray): Depth map
            x (int): X coordinate
            y (int): Y coordinate
            
        Returns:
            float: Depth value at (x, y) in meters
        """
        if 0 <= y < depth_map.shape[0] and 0 <= x < depth_map.shape[1]:
            return float(depth_map[y, x])
        return 0.0
    
    def get_depth_in_region(self, depth_map, bbox, method='median'):
        """
        Get depth value in a region defined by a bounding box
        
        Args:
            depth_map (numpy.ndarray): Depth map
            bbox (list): Bounding box [x1, y1, x2, y2]
            method (str): Method to compute depth ('median', 'mean', 'min')
            
        Returns:
            float: Depth value in the region (in meters)
        """
        x1, y1, x2, y2 = [int(coord) for coord in bbox]
        
        # Ensure coordinates are within image bounds
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(depth_map.shape[1] - 1, x2)
        y2 = min(depth_map.shape[0] - 1, y2)
        
        # Extract region
        region = depth_map[y1:y2, x1:x2]
        
        if region.size == 0:
            return 0.0
        
        # Compute depth based on method
        if method == 'median':
            return float(np.median(region))
        elif method == 'mean':
            return float(np.mean(region))
        elif method == 'min':
            return float(np.min(region))
        else:
            return float(np.median(region))
    
    def get_focal_length(self):
        """
        Get the estimated focal length from the last inference
        
        Returns:
            float or None: Focal length in pixels, or None if not available
        """
        return getattr(self, 'last_focal_length_px', None)
