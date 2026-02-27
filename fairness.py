"""
Responsible AI & Fairness Framework
Implements demographic parity, equalized odds, and fairness metrics for ML models.

Author: Vijaya Kumar Sala
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix, precision_score, recall_score, 
    f1_score, roc_auc_score, accuracy_score
)
from typing import Dict, List, Tuple, Optional
from datetime import datetime
import json


class FairnessMetrics:
    """Compute fairness metrics for classification models"""
    
    def __init__(self):
        """Initialize fairness metrics calculator"""
        self.results = {}
    
    @staticmethod
    def demographic_parity(
        predictions: np.ndarray,
        protected_attribute: np.ndarray,
        positive_label: int = 1
    ) -> Dict[str, float]:
        """
        Demographic Parity: P(Y_hat=1 | A=a) ≈ P(Y_hat=1 | A=b)
        Measures if prediction rate is equal across groups
        
        Args:
            predictions: Model predictions
            protected_attribute: Protected attribute values (0, 1)
            positive_label: Positive class label
            
        Returns:
            Dictionary with demographic parity metrics
        """
        group_0_positive_rate = np.mean(predictions[protected_attribute == 0] == positive_label)
        group_1_positive_rate = np.mean(predictions[protected_attribute == 1] == positive_label)
        
        disparity_ratio = group_0_positive_rate / (group_1_positive_rate + 1e-10)
        disparity_diff = abs(group_0_positive_rate - group_1_positive_rate)
        
        return {
            'group_0_positive_rate': float(group_0_positive_rate),
            'group_1_positive_rate': float(group_1_positive_rate),
            'disparity_ratio': float(disparity_ratio),
            'disparity_diff': float(disparity_diff),
            'demographic_parity_ratio': float(min(disparity_ratio, 1/disparity_ratio + 1e-10))
        }
    
    @staticmethod
    def equalized_odds(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        protected_attribute: np.ndarray,
        positive_label: int = 1
    ) -> Dict[str, float]:
        """
        Equalized Odds: TPR(A=a) ≈ TPR(A=b) and FPR(A=a) ≈ FPR(A=b)
        True positive rate and false positive rate should be equal across groups
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            protected_attribute: Protected attribute values
            positive_label: Positive class label
            
        Returns:
            Dictionary with equalized odds metrics
        """
        results = {}
        
        for group in [0, 1]:
            mask = protected_attribute == group
            group_true = y_true[mask]
            group_pred = y_pred[mask]
            
            # True Positive Rate
            tp = np.sum((group_pred == positive_label) & (group_true == positive_label))
            actual_positives = np.sum(group_true == positive_label)
            tpr = tp / (actual_positives + 1e-10)
            
            # False Positive Rate
            fp = np.sum((group_pred == positive_label) & (group_true != positive_label))
            actual_negatives = np.sum(group_true != positive_label)
            fpr = fp / (actual_negatives + 1e-10)
            
            results[f'group_{group}_tpr'] = float(tpr)
            results[f'group_{group}_fpr'] = float(fpr)
        
        # Calculate disparities
        tpr_disparity = abs(results['group_0_tpr'] - results['group_1_tpr'])
        fpr_disparity = abs(results['group_0_fpr'] - results['group_1_fpr'])
        
        results['tpr_disparity'] = float(tpr_disparity)
        results['fpr_disparity'] = float(fpr_disparity)
        results['equalized_odds_score'] = float(1 - (tpr_disparity + fpr_disparity) / 2)
        
        return results
    
    @staticmethod
    def calibration_gap(
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        protected_attribute: np.ndarray,
        positive_label: int = 1
    ) -> Dict[str, float]:
        """
        Calibration Gap: Predicted probabilities should match actual outcomes for each group
        
        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
            protected_attribute: Protected attribute values
            positive_label: Positive class label
            
        Returns:
            Dictionary with calibration metrics
        """
        results = {}
        
        for group in [0, 1]:
            mask = protected_attribute == group
            group_true = y_true[mask]
            group_proba = y_pred_proba[mask]
            
            # Calibration error
            calibration_error = np.mean(np.abs(group_proba - group_true))
            results[f'group_{group}_calibration_error'] = float(calibration_error)
        
        gap = abs(results['group_0_calibration_error'] - results['group_1_calibration_error'])
        results['calibration_gap'] = float(gap)
        
        return results
    
    @staticmethod
    def threshold_optimization(
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        protected_attribute: np.ndarray,
        target_fpr_diff: float = 0.05,
        positive_label: int = 1
    ) -> Dict:
        """
        Find optimal decision thresholds to minimize fairness gap
        
        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities (0 to 1)
            protected_attribute: Protected attribute values
            target_fpr_diff: Target FPR difference
            positive_label: Positive class label
            
        Returns:
            Dictionary with optimal thresholds and metrics
        """
        thresholds = np.linspace(0, 1, 100)
        best_thresholds = {}
        best_gap = float('inf')
        
        for thresh_0 in thresholds:
            for thresh_1 in thresholds:
                # Apply different thresholds to each group
                pred = np.zeros_like(y_pred_proba)
                
                mask_0 = protected_attribute == 0
                mask_1 = protected_attribute == 1
                
                pred[mask_0] = (y_pred_proba[mask_0] >= thresh_0).astype(int)
                pred[mask_1] = (y_pred_proba[mask_1] >= thresh_1).astype(int)
                
                # Calculate FPR for each group
                fpr_0 = np.sum((pred[mask_0] == positive_label) & (y_true[mask_0] != positive_label))
                fpr_0 /= (np.sum(y_true[mask_0] != positive_label) + 1e-10)
                
                fpr_1 = np.sum((pred[mask_1] == positive_label) & (y_true[mask_1] != positive_label))
                fpr_1 /= (np.sum(y_true[mask_1] != positive_label) + 1e-10)
                
                gap = abs(fpr_0 - fpr_1)
                
                if gap < best_gap:
                    best_gap = gap
                    best_thresholds = {
                        'threshold_group_0': float(thresh_0),
                        'threshold_group_1': float(thresh_1),
                        'fpr_group_0': float(fpr_0),
                        'fpr_group_1': float(fpr_1),
                        'fpr_gap': float(gap),
                        'accuracy': float(accuracy_score(y_true, pred))
                    }
        
        return best_thresholds


class FairnessAudit:
    """Conduct fairness audits on ML models"""
    
    def __init__(self, model_name: str, timestamp: Optional[str] = None):
        """
        Initialize fairness audit
        
        Args:
            model_name: Name of the model being audited
            timestamp: Audit timestamp (default: now)
        """
        self.model_name = model_name
        self.timestamp = timestamp or datetime.now().isoformat()
        self.audit_report = {}
    
    def audit_model(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_pred_proba: np.ndarray,
        protected_attributes: Dict[str, np.ndarray],
        positive_label: int = 1
    ) -> Dict:
        """
        Comprehensive fairness audit
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Predicted probabilities
            protected_attributes: Dictionary of protected attributes (e.g., {'gender': array, 'race': array})
            positive_label: Positive class label
            
        Returns:
            Audit report dictionary
        """
        fm = FairnessMetrics()
        
        self.audit_report = {
            'model_name': self.model_name,
            'timestamp': self.timestamp,
            'overall_metrics': {
                'accuracy': float(accuracy_score(y_true, y_pred)),
                'precision': float(precision_score(y_true, y_pred, average='weighted')),
                'recall': float(recall_score(y_true, y_pred, average='weighted')),
                'f1_score': float(f1_score(y_true, y_pred, average='weighted')),
            },
            'fairness_analysis': {}
        }
        
        # Analyze each protected attribute
        for attr_name, attr_values in protected_attributes.items():
            fairness_metrics = {
                'demographic_parity': fm.demographic_parity(y_pred, attr_values, positive_label),
                'equalized_odds': fm.equalized_odds(y_true, y_pred, attr_values, positive_label),
                'calibration': fm.calibration_gap(y_true, y_pred_proba, attr_values, positive_label),
                'threshold_optimization': fm.threshold_optimization(
                    y_true, y_pred_proba, attr_values, positive_label=positive_label
                )
            }
            
            self.audit_report['fairness_analysis'][attr_name] = fairness_metrics
        
        # Determine fairness status
        self.audit_report['fairness_status'] = self._assess_fairness()
        
        return self.audit_report
    
    def _assess_fairness(self) -> Dict[str, str]:
        """Assess overall fairness status"""
        status = {}
        
        for attr_name, metrics in self.audit_report['fairness_analysis'].items():
            dem_parity_ratio = metrics['demographic_parity']['demographic_parity_ratio']
            fpr_gap = metrics['equalized_odds']['fpr_disparity']
            
            # Fairness criteria: Demographic Parity Ratio close to 1 (0.8-1.25)
            # and FPR gap small (< 0.1)
            if 0.8 <= dem_parity_ratio <= 1.25 and fpr_gap < 0.1:
                status[attr_name] = "FAIR"
            elif 0.6 <= dem_parity_ratio <= 1.5 or fpr_gap < 0.2:
                status[attr_name] = "CAUTION"
            else:
                status[attr_name] = "UNFAIR"
        
        return status
    
    def generate_report(self, output_path: Optional[str] = None) -> str:
        """
        Generate readable audit report
        
        Args:
            output_path: Path to save report (optional)
            
        Returns:
            Report as string
        """
        report = f"""
{'='*80}
FAIRNESS AUDIT REPORT
{'='*80}

Model: {self.audit_report['model_name']}
Timestamp: {self.audit_report['timestamp']}

OVERALL PERFORMANCE METRICS
{'-'*80}
"""
        
        for metric, value in self.audit_report['overall_metrics'].items():
            report += f"{metric:.<30} {value:.4f}\n"
        
        report += f"\n{'FAIRNESS ANALYSIS':^80}\n{'-'*80}\n"
        
        for attr_name, metrics in self.audit_report['fairness_analysis'].items():
            status = self.audit_report['fairness_status'][attr_name]
            report += f"\n{attr_name.upper()} | Status: {status}\n"
            report += "-" * 80 + "\n"
            
            # Demographic Parity
            dem = metrics['demographic_parity']
            report += f"Demographic Parity:\n"
            report += f"  Group 0 Positive Rate: {dem['group_0_positive_rate']:.4f}\n"
            report += f"  Group 1 Positive Rate: {dem['group_1_positive_rate']:.4f}\n"
            report += f"  Disparity Ratio: {dem['demographic_parity_ratio']:.4f} (ideal: ~1.0)\n"
            
            # Equalized Odds
            eq = metrics['equalized_odds']
            report += f"\nEqualized Odds:\n"
            report += f"  TPR Disparity: {eq['tpr_disparity']:.4f}\n"
            report += f"  FPR Disparity: {eq['fpr_disparity']:.4f}\n"
            report += f"  Equalized Odds Score: {eq['equalized_odds_score']:.4f}\n"
        
        report += f"\n{'='*80}\n"
        
        # Save report if path provided
        if output_path:
            with open(output_path, 'w') as f:
                f.write(report)
        
        return report


# Example usage
def create_sample_biased_dataset(n_samples: int = 1000) -> Tuple:
    """Create sample dataset with potential bias for demonstration"""
    
    np.random.seed(42)
    
    # Create features
    X = np.random.randn(n_samples, 5)
    
    # Create target (True label) based on features
    y_true = (X[:, 0] + X[:, 1] > 0).astype(int)
    
    # Create predictions with slight bias against group 1
    y_pred = y_true.copy()
    noise_indices = np.random.choice(n_samples, size=int(0.2 * n_samples), replace=False)
    y_pred[noise_indices] = 1 - y_pred[noise_indices]  # Flip some predictions
    
    # Add bias: higher error rate for group 1
    group_1_mask = np.arange(n_samples) % 2 == 0
    group_1_noise = np.random.choice(
        np.where(group_1_mask)[0],
        size=int(0.15 * np.sum(group_1_mask)),
        replace=False
    )
    y_pred[group_1_noise] = 1 - y_pred[group_1_noise]
    
    # Predicted probabilities
    y_pred_proba = np.random.uniform(0.3, 0.7, n_samples)
    y_pred_proba[y_pred == 1] = np.random.uniform(0.6, 0.95, np.sum(y_pred == 1))
    
    # Protected attributes
    protected_gender = (np.arange(n_samples) % 2).astype(int)
    protected_race = np.random.binomial(1, 0.4, n_samples)
    
    return y_true, y_pred, y_pred_proba, {
        'gender': protected_gender,
        'race': protected_race
    }


if __name__ == "__main__":
    # Create sample data
    y_true, y_pred, y_pred_proba, protected_attrs = create_sample_biased_dataset()
    
    # Conduct fairness audit
    audit = FairnessAudit(model_name="Claims_Prediction_Model_v1")
    audit_report = audit.audit_model(y_true, y_pred, y_pred_proba, protected_attrs)
    
    # Display report
    report = audit.generate_report('fairness_audit_report.txt')
    print(report)
    
    print("\nReport saved to fairness_audit_report.txt")
