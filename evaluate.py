"""
Evaluation script for solar panel defect detection
Tests the model on a dataset and calculates performance metrics
"""

import cv2
import numpy as np
import os
from pathlib import Path
import pandas as pd
from typing import Dict, List, Tuple
import json
from datetime import datetime


class DetectionEvaluator:
    """Evaluate detection performance with ground truth data"""
    
    def __init__(self, ground_truth_path: str):
        """
        Initialize evaluator with ground truth annotations
        
        Args:
            ground_truth_path: Path to CSV with ground truth data
        """
        self.gt_data = pd.read_csv(ground_truth_path)
        self.results = []
        
    def calculate_iou(self, mask1: np.ndarray, mask2: np.ndarray) -> float:
        """
        Calculate Intersection over Union between two masks
        
        Args:
            mask1: First binary mask
            mask2: Second binary mask
        
        Returns:
            IoU score (0-1)
        """
        intersection = np.logical_and(mask1, mask2).sum()
        union = np.logical_or(mask1, mask2).sum()
        
        if union == 0:
            return 1.0 if intersection == 0 else 0.0
        
        return intersection / union
    
    def calculate_pixel_metrics(self, pred_mask: np.ndarray, 
                                true_mask: np.ndarray) -> Dict[str, float]:
        """
        Calculate pixel-level classification metrics
        
        Args:
            pred_mask: Predicted binary mask
            true_mask: Ground truth binary mask
        
        Returns:
            Dictionary of metrics
        """
        # Convert to binary
        pred_mask = (pred_mask > 0).astype(int)
        true_mask = (true_mask > 0).astype(int)
        
        # Calculate confusion matrix elements
        tp = np.sum((pred_mask == 1) & (true_mask == 1))
        tn = np.sum((pred_mask == 0) & (true_mask == 0))
        fp = np.sum((pred_mask == 1) & (true_mask == 0))
        fn = np.sum((pred_mask == 0) & (true_mask == 1))
        
        # Calculate metrics
        accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        # IoU
        iou = self.calculate_iou(pred_mask, true_mask)
        
        # Dice coefficient
        dice = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score,
            'specificity': specificity,
            'iou': iou,
            'dice_coefficient': dice,
            'true_positives': int(tp),
            'true_negatives': int(tn),
            'false_positives': int(fp),
            'false_negatives': int(fn)
        }
    
    def evaluate_classification(self, predictions: List[Dict], 
                                ground_truth: List[Dict]) -> Dict[str, float]:
        """
        Evaluate classification accuracy (has defect or not)
        
        Args:
            predictions: List of prediction dictionaries
            ground_truth: List of ground truth dictionaries
        
        Returns:
            Classification metrics
        """
        correct = 0
        total = len(predictions)
        
        tp_crack = fp_crack = tn_crack = fn_crack = 0
        tp_dust = fp_dust = tn_dust = fn_dust = 0
        
        for pred, gt in zip(predictions, ground_truth):
            # Crack classification
            if pred['has_crack'] == gt['has_crack']:
                if gt['has_crack']:
                    tp_crack += 1
                else:
                    tn_crack += 1
            else:
                if pred['has_crack']:
                    fp_crack += 1
                else:
                    fn_crack += 1
            
            # Dust classification
            if pred['has_dust'] == gt['has_dust']:
                if gt['has_dust']:
                    tp_dust += 1
                else:
                    tn_dust += 1
            else:
                if pred['has_dust']:
                    fp_dust += 1
                else:
                    fn_dust += 1
            
            # Overall correct
            if pred['has_crack'] == gt['has_crack'] and pred['has_dust'] == gt['has_dust']:
                correct += 1
        
        # Calculate metrics for cracks
        crack_precision = tp_crack / (tp_crack + fp_crack) if (tp_crack + fp_crack) > 0 else 0
        crack_recall = tp_crack / (tp_crack + fn_crack) if (tp_crack + fn_crack) > 0 else 0
        crack_f1 = 2 * (crack_precision * crack_recall) / (crack_precision + crack_recall) if (crack_precision + crack_recall) > 0 else 0
        
        # Calculate metrics for dust
        dust_precision = tp_dust / (tp_dust + fp_dust) if (tp_dust + fp_dust) > 0 else 0
        dust_recall = tp_dust / (tp_dust + fn_dust) if (tp_dust + fn_dust) > 0 else 0
        dust_f1 = 2 * (dust_precision * dust_recall) / (dust_precision + dust_recall) if (dust_precision + dust_recall) > 0 else 0
        
        return {
            'overall_accuracy': correct / total if total > 0 else 0,
            'crack_precision': crack_precision,
            'crack_recall': crack_recall,
            'crack_f1': crack_f1,
            'dust_precision': dust_precision,
            'dust_recall': dust_recall,
            'dust_f1': dust_f1
        }
    
    def evaluate_coverage_accuracy(self, pred_percentage: float, 
                                   true_percentage: float,
                                   tolerance: float = 5.0) -> Dict[str, float]:
        """
        Evaluate accuracy of coverage percentage estimation
        
        Args:
            pred_percentage: Predicted coverage percentage
            true_percentage: Ground truth coverage percentage
            tolerance: Acceptable error tolerance
        
        Returns:
            Coverage evaluation metrics
        """
        absolute_error = abs(pred_percentage - true_percentage)
        relative_error = absolute_error / (true_percentage + 1e-5) * 100
        within_tolerance = absolute_error <= tolerance
        
        return {
            'absolute_error': absolute_error,
            'relative_error': relative_error,
            'within_tolerance': within_tolerance
        }
    
    def generate_confusion_matrix(self, predictions: List[int], 
                                  ground_truth: List[int],
                                  labels: List[str]) -> pd.DataFrame:
        """
        Generate confusion matrix
        
        Args:
            predictions: List of predicted labels
            ground_truth: List of true labels
            labels: Label names
        
        Returns:
            Confusion matrix as DataFrame
        """
        n_classes = len(labels)
        cm = np.zeros((n_classes, n_classes), dtype=int)
        
        for pred, true in zip(predictions, ground_truth):
            cm[true][pred] += 1
        
        df_cm = pd.DataFrame(cm, index=labels, columns=labels)
        return df_cm
    
    def save_results(self, output_path: str):
        """
        Save evaluation results to file
        
        Args:
            output_path: Path to save results JSON
        """
        with open(output_path, 'w') as f:
            json.dump(self.results, f, indent=4)
        
        print(f"Results saved to {output_path}")


class PerformanceBenchmark:
    """Benchmark detection speed and resource usage"""
    
    def __init__(self):
        self.timing_results = []
    
    def benchmark_detection_speed(self, detector, test_images: List[np.ndarray],
                                  num_runs: int = 10) -> Dict[str, float]:
        """
        Benchmark detection speed
        
        Args:
            detector: Detection model/function
            test_images: List of test images
            num_runs: Number of runs for averaging
        
        Returns:
            Speed metrics
        """
        import time
        
        times = []
        
        for run in range(num_runs):
            start_time = time.time()
            
            for img in test_images:
                _ = detector.detect(img)
            
            end_time = time.time()
            times.append(end_time - start_time)
        
        avg_time = np.mean(times)
        std_time = np.std(times)
        fps = len(test_images) / avg_time
        
        return {
            'avg_time_seconds': avg_time,
            'std_time_seconds': std_time,
            'fps': fps,
            'images_processed': len(test_images),
            'num_runs': num_runs
        }


def run_evaluation(test_dir: str, ground_truth_csv: str, 
                  detector, output_dir: str = 'evaluation_results'):
    """
    Run complete evaluation pipeline
    
    Args:
        test_dir: Directory with test images
        ground_truth_csv: Path to ground truth annotations
        detector: Detection model instance
        output_dir: Directory to save results
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Initialize evaluator
    evaluator = DetectionEvaluator(ground_truth_csv)
    
    # Load ground truth
    gt_df = pd.read_csv(ground_truth_csv)
    
    all_results = []
    all_crack_metrics = []
    all_dust_metrics = []
    
    print("Starting evaluation...")
    
    # Process each test image
    for idx, row in gt_df.iterrows():
        image_path = os.path.join(test_dir, row['filename'])
        
        if not os.path.exists(image_path):
            print(f"Warning: Image not found: {image_path}")
            continue
        
        # Load image
        image = cv2.imread(image_path)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Run detection
        crack_mask, dust_mask, predictions = detector.detect(image_rgb)
        
        # Load ground truth masks (if available)
        gt_crack_mask_path = os.path.join(test_dir, 'masks', 'crack', 
                                         row['filename'].replace('.jpg', '_mask.png'))
        gt_dust_mask_path = os.path.join(test_dir, 'masks', 'dust', 
                                        row['filename'].replace('.jpg', '_mask.png'))
        
        # Evaluate if masks exist
        if os.path.exists(gt_crack_mask_path):
            gt_crack_mask = cv2.imread(gt_crack_mask_path, cv2.IMREAD_GRAYSCALE)
            crack_metrics = evaluator.calculate_pixel_metrics(crack_mask, gt_crack_mask)
            all_crack_metrics.append(crack_metrics)
        
        if os.path.exists(gt_dust_mask_path):
            gt_dust_mask = cv2.imread(gt_dust_mask_path, cv2.IMREAD_GRAYSCALE)
            dust_metrics = evaluator.calculate_pixel_metrics(dust_mask, gt_dust_mask)
            all_dust_metrics.append(dust_metrics)
        
        # Store results
        result = {
            'filename': row['filename'],
            'predicted_has_crack': predictions['has_crack'],
            'predicted_has_dust': predictions['has_dust'],
            'true_has_crack': row['has_crack'],
            'true_has_dust': row['has_dust']
        }
        all_results.append(result)
        
        print(f"Processed {idx + 1}/{len(gt_df)}: {row['filename']}")
    
    # Calculate aggregate metrics
    print("\n=== Evaluation Results ===\n")
    
    # Crack detection metrics
    if all_crack_metrics:
        avg_crack_metrics = {
            metric: np.mean([m[metric] for m in all_crack_metrics])
            for metric in all_crack_metrics[0].keys()
            if isinstance(all_crack_metrics[0][metric], (int, float))
        }
        print("Crack Detection Metrics:")
        for metric, value in avg_crack_metrics.items():
            print(f"  {metric}: {value:.4f}")
    
    # Dust detection metrics
    if all_dust_metrics:
        avg_dust_metrics = {
            metric: np.mean([m[metric] for m in all_dust_metrics])
            for metric in all_dust_metrics[0].keys()
            if isinstance(all_dust_metrics[0][metric], (int, float))
        }
        print("\nDust Detection Metrics:")
        for metric, value in avg_dust_metrics.items():
            print(f"  {metric}: {value:.4f}")
    
    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = os.path.join(output_dir, f'evaluation_results_{timestamp}.json')
    
    final_results = {
        'timestamp': timestamp,
        'num_images': len(all_results),
        'crack_metrics': avg_crack_metrics if all_crack_metrics else {},
        'dust_metrics': avg_dust_metrics if all_dust_metrics else {},
        'individual_results': all_results
    }
    
    with open(results_file, 'w') as f:
        json.dump(final_results, f, indent=4)
    
    print(f"\nResults saved to: {results_file}")
    
    return final_results


if __name__ == "__main__":
    # Example usage
    print("Solar Panel Detection Evaluation Script")
    print("=" * 50)
    
    # You would import your actual detector here
    # from app import SolarPanelDetector
    # detector = SolarPanelDetector()
    
    # Run evaluation
    # results = run_evaluation(
    #     test_dir='data/test',
    #     ground_truth_csv='data/test/annotations.csv',
    #     detector=detector,
    #     output_dir='evaluation_results'
    # )