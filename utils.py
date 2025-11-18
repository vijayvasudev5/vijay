"""
Utility functions for solar panel defect detection
"""

import cv2
import numpy as np
from typing import Tuple, List
import matplotlib.pyplot as plt


def advanced_preprocessing(image: np.ndarray) -> dict:
    """
    Advanced preprocessing pipeline with multiple outputs
    
    Args:
        image: Input BGR image
    
    Returns:
        Dictionary containing various processed versions
    """
    results = {}
    
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    results['gray'] = gray
    
    # CLAHE for contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    results['clahe'] = clahe.apply(gray)
    
    # Bilateral filter (edge-preserving smoothing)
    results['bilateral'] = cv2.bilateralFilter(gray, 9, 75, 75)
    
    # Gaussian blur
    results['gaussian'] = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Non-local means denoising
    results['denoised'] = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
    
    # Histogram equalization
    results['hist_eq'] = cv2.equalizeHist(gray)
    
    return results


def detect_cracks_advanced(image: np.ndarray, 
                           canny_low: int = 100, 
                           canny_high: int = 200,
                           min_length: int = 50) -> Tuple[List, np.ndarray, List]:
    """
    Advanced crack detection using multiple methods
    
    Args:
        image: Grayscale input image
        canny_low: Lower Canny threshold
        canny_high: Upper Canny threshold
        min_length: Minimum crack length
    
    Returns:
        Tuple of (contours, mask, hough_lines)
    """
    # Method 1: Edge detection + Contour analysis
    blurred = cv2.GaussianBlur(image, (5, 5), 0)
    edges = cv2.Canny(blurred, canny_low, canny_high)
    
    # Morphological operations
    kernel_line = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5))
    dilated = cv2.dilate(edges, kernel_line, iterations=1)
    
    kernel_close = np.ones((3, 3), np.uint8)
    closed = cv2.morphologyEx(dilated, cv2.MORPH_CLOSE, kernel_close, iterations=2)
    
    # Find contours
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Filter crack contours
    crack_contours = []
    crack_mask = np.zeros_like(image)
    
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 100:
            continue
        
        # Calculate properties
        perimeter = cv2.arcLength(contour, True)
        if perimeter == 0:
            continue
        
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = max(w, h) / (min(w, h) + 1e-5)
        
        # Crack characteristics:
        # - High aspect ratio (elongated)
        # - Not too large area
        # - High perimeter to area ratio
        circularity = (4 * np.pi * area) / (perimeter ** 2) if perimeter > 0 else 0
        
        if aspect_ratio > 3 and area < 10000 and circularity < 0.3:
            crack_contours.append(contour)
            cv2.drawContours(crack_mask, [contour], -1, 255, -1)
    
    # Method 2: Hough Line Transform for linear cracks
    hough_lines = cv2.HoughLinesP(
        edges, 
        rho=1, 
        theta=np.pi/180, 
        threshold=50,
        minLineLength=min_length, 
        maxLineGap=10
    )
    
    return crack_contours, crack_mask, hough_lines


def detect_dust_color_based(image: np.ndarray, 
                            lower_threshold: int = 100,
                            upper_threshold: int = 180) -> Tuple[List, np.ndarray]:
    """
    Dust detection using color-based segmentation
    
    Args:
        image: BGR input image
        lower_threshold: Lower threshold for dust detection
        upper_threshold: Upper threshold for dust detection
    
    Returns:
        Tuple of (dust_regions, dust_mask)
    """
    # Convert to HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # Define range for dust (brownish/grayish tones)
    # Dust typically has low saturation and low value
    lower_dust = np.array([0, 0, lower_threshold])
    upper_dust = np.array([180, 50, upper_threshold])
    
    # Create mask
    dust_mask = cv2.inRange(hsv, lower_dust, upper_dust)
    
    # Also check grayscale for dark spots
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, dark_mask = cv2.threshold(gray, lower_threshold, 255, cv2.THRESH_BINARY_INV)
    
    # Combine masks
    combined_mask = cv2.bitwise_and(dust_mask, dark_mask)
    
    # Morphological operations
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel, iterations=2)
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    
    # Find dust regions
    contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Filter regions
    dust_regions = []
    filtered_mask = np.zeros_like(combined_mask)
    
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > 200:  # Filter small noise
            dust_regions.append(contour)
            cv2.drawContours(filtered_mask, [contour], -1, 255, -1)
    
    return dust_regions, filtered_mask


def calculate_metrics(mask: np.ndarray, image_shape: tuple) -> dict:
    """
    Calculate comprehensive metrics for defect analysis
    
    Args:
        mask: Binary mask of detected defects
        image_shape: Shape of original image
    
    Returns:
        Dictionary of metrics
    """
    total_pixels = image_shape[0] * image_shape[1]
    defect_pixels = np.sum(mask > 0)
    
    metrics = {
        'affected_pixels': int(defect_pixels),
        'total_pixels': int(total_pixels),
        'coverage_percentage': (defect_pixels / total_pixels) * 100,
        'affected_area_ratio': defect_pixels / total_pixels
    }
    
    # Find connected components
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    
    # Exclude background (label 0)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        metrics['num_regions'] = num_labels - 1
        metrics['average_region_size'] = np.mean(areas)
        metrics['largest_region_size'] = np.max(areas)
        metrics['smallest_region_size'] = np.min(areas)
    else:
        metrics['num_regions'] = 0
        metrics['average_region_size'] = 0
        metrics['largest_region_size'] = 0
        metrics['smallest_region_size'] = 0
    
    return metrics


def estimate_efficiency_loss(crack_percentage: float, dust_percentage: float) -> dict:
    """
    Estimate power efficiency loss based on defects
    
    Research-based estimates:
    - Cracks: 25-40% efficiency loss per cracked cell
    - Dust: ~0.4% loss per 1% coverage
    
    Args:
        crack_percentage: Percentage of panel affected by cracks
        dust_percentage: Percentage of panel covered by dust
    
    Returns:
        Dictionary with efficiency estimates
    """
    # Crack impact (assuming linear relationship - simplified model)
    crack_loss = min(crack_percentage * 3.0, 40.0)  # Cap at 40%
    
    # Dust impact
    dust_loss = dust_percentage * 0.4
    
    # Combined loss (not simply additive due to interaction effects)
    combined_loss = crack_loss + dust_loss * (1 - crack_loss/100)
    
    return {
        'crack_efficiency_loss': round(crack_loss, 2),
        'dust_efficiency_loss': round(dust_loss, 2),
        'total_estimated_loss': round(combined_loss, 2),
        'remaining_efficiency': round(100 - combined_loss, 2)
    }


def generate_severity_classification(metrics: dict) -> str:
    """
    Classify defect severity based on multiple metrics
    
    Args:
        metrics: Dictionary of calculated metrics
    
    Returns:
        Severity level string
    """
    percentage = metrics['coverage_percentage']
    num_regions = metrics['num_regions']
    
    if percentage < 0.5 and num_regions < 2:
        return "Minimal"
    elif percentage < 2 and num_regions < 5:
        return "Minor"
    elif percentage < 8 and num_regions < 15:
        return "Moderate"
    elif percentage < 20:
        return "Severe"
    else:
        return "Critical"


def create_heatmap(mask: np.ndarray, original_image: np.ndarray) -> np.ndarray:
    """
    Create a heatmap visualization of defects
    
    Args:
        mask: Binary mask of defects
        original_image: Original RGB image
    
    Returns:
        Heatmap overlay image
    """
    # Create colored heatmap
    heatmap = cv2.applyColorMap(mask, cv2.COLORMAP_JET)
    
    # Blend with original image
    overlay = cv2.addWeighted(original_image, 0.7, heatmap, 0.3, 0)
    
    # Only show heatmap where defects exist
    overlay[mask == 0] = original_image[mask == 0]
    
    return overlay


def draw_analysis_grid(image: np.ndarray, grid_size: int = 4) -> np.ndarray:
    """
    Draw analysis grid on image for detailed region analysis
    
    Args:
        image: Input image
        grid_size: Number of grid divisions (NxN)
    
    Returns:
        Image with grid overlay
    """
    output = image.copy()
    h, w = image.shape[:2]
    
    # Draw vertical lines
    for i in range(1, grid_size):
        x = int(w * i / grid_size)
        cv2.line(output, (x, 0), (x, h), (0, 255, 0), 2)
    
    # Draw horizontal lines
    for i in range(1, grid_size):
        y = int(h * i / grid_size)
        cv2.line(output, (0, y), (w, y), (0, 255, 0), 2)
    
    return output


def compare_before_after(original: np.ndarray, 
                         processed: np.ndarray, 
                         title1: str = "Original",
                         title2: str = "Processed") -> np.ndarray:
    """
    Create side-by-side comparison image
    
    Args:
        original: Original image
        processed: Processed image
        title1: Title for original image
        title2: Title for processed image
    
    Returns:
        Combined comparison image
    """
    # Ensure both images have same height
    h1, w1 = original.shape[:2]
    h2, w2 = processed.shape[:2]
    
    if h1 != h2:
        scale = h1 / h2
        processed = cv2.resize(processed, (int(w2 * scale), h1))
    
    # Create comparison
    comparison = np.hstack([original, processed])
    
    # Add titles
    cv2.putText(comparison, title1, (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(comparison, title2, (w1 + 10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    return comparison