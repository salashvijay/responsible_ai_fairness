"""
Example usage of Responsible AI & Fairness Framework
"""

from fairness import FairnessAudit, FairnessMetrics, create_sample_biased_dataset
import numpy as np
import json


def example_1_basic_fairness_audit():
    """Example 1: Basic fairness audit"""
    print("=" * 80)
    print("Example 1: Basic Fairness Audit")
    print("=" * 80)
    
    # Create sample data
    y_true, y_pred, y_pred_proba, protected_attrs = create_sample_biased_dataset(n_samples=1000)
    
    # Create and run audit
    audit = FairnessAudit(model_name="CreditApprovalModel_v1")
    report = audit.audit_model(y_true, y_pred, y_pred_proba, protected_attrs)
    
    # Display summary
    print("\nOverall Model Metrics:")
    print("-" * 80)
    for metric, value in report['overall_metrics'].items():
        print(f"  {metric:.<30} {value:.4f}")
    
    print("\nFairness Status:")
    print("-" * 80)
    for attr, status in report['fairness_status'].items():
        print(f"  {attr:.<30} {status}")


def example_2_demographic_parity():
    """Example 2: Detailed demographic parity analysis"""
    print("\n" + "=" * 80)
    print("Example 2: Demographic Parity Analysis")
    print("=" * 80)
    
    y_true, y_pred, y_pred_proba, protected_attrs = create_sample_biased_dataset()
    
    fm = FairnessMetrics()
    metrics = fm.demographic_parity(y_pred, protected_attrs['gender'])
    
    print("\nDemographic Parity Metrics (Gender):")
    print("-" * 80)
    print(f"Group 0 (M) Positive Rate: {metrics['group_0_positive_rate']:.4f}")
    print(f"Group 1 (F) Positive Rate: {metrics['group_1_positive_rate']:.4f}")
    print(f"Disparity Difference:      {metrics['disparity_diff']:.4f}")
    print(f"Demographic Parity Ratio:  {metrics['demographic_parity_ratio']:.4f}")
    
    # Interpretation
    print("\nInterpretation:")
    if metrics['demographic_parity_ratio'] >= 0.8 and metrics['demographic_parity_ratio'] <= 1.25:
        print("✓ FAIR: Similar approval rates across groups")
    else:
        print("⚠ POTENTIAL BIAS: Approval rates differ significantly")


def example_3_equalized_odds():
    """Example 3: Equalized odds analysis"""
    print("\n" + "=" * 80)
    print("Example 3: Equalized Odds Analysis")
    print("=" * 80)
    
    y_true, y_pred, y_pred_proba, protected_attrs = create_sample_biased_dataset()
    
    fm = FairnessMetrics()
    metrics = fm.equalized_odds(y_true, y_pred, protected_attrs['gender'])
    
    print("\nEqualized Odds Metrics (Gender):")
    print("-" * 80)
    print(f"Group 0 TPR (True Positive): {metrics['group_0_tpr']:.4f}")
    print(f"Group 1 TPR (True Positive): {metrics['group_1_tpr']:.4f}")
    print(f"TPR Disparity:               {metrics['tpr_disparity']:.4f}")
    
    print(f"\nGroup 0 FPR (False Positive): {metrics['group_0_fpr']:.4f}")
    print(f"Group 1 FPR (False Positive): {metrics['group_1_fpr']:.4f}")
    print(f"FPR Disparity:                {metrics['fpr_disparity']:.4f}")
    
    print(f"\nEqualized Odds Score: {metrics['equalized_odds_score']:.4f}")
    print("(Range 0-1, higher is better)")


def example_4_threshold_optimization():
    """Example 4: Find optimal thresholds for fairness"""
    print("\n" + "=" * 80)
    print("Example 4: Threshold Optimization")
    print("=" * 80)
    
    y_true, y_pred, y_pred_proba, protected_attrs = create_sample_biased_dataset()
    
    fm = FairnessMetrics()
    optimal = fm.threshold_optimization(
        y_true, y_pred_proba, protected_attrs['gender']
    )
    
    print("\nOptimal Thresholds for Fairness:")
    print("-" * 80)
    print(f"Group 0 Threshold: {optimal['threshold_group_0']:.4f}")
    print(f"Group 1 Threshold: {optimal['threshold_group_1']:.4f}")
    
    print(f"\nFairness Metrics with Optimal Thresholds:")
    print(f"  Group 0 FPR: {optimal['fpr_group_0']:.4f}")
    print(f"  Group 1 FPR: {optimal['fpr_group_1']:.4f}")
    print(f"  FPR Gap:     {optimal['fpr_gap']:.4f}")
    print(f"  Accuracy:    {optimal['accuracy']:.4f}")
    
    print("\nInterpretation:")
    if optimal['fpr_gap'] < 0.1:
        print("✓ FAIR: Using different thresholds achieves fairness")
    else:
        print("⚠ Additional bias mitigation strategies needed")


def example_5_multi_attribute_audit():
    """Example 5: Audit across multiple protected attributes"""
    print("\n" + "=" * 80)
    print("Example 5: Multi-Attribute Fairness Audit")
    print("=" * 80)
    
    y_true, y_pred, y_pred_proba, protected_attrs = create_sample_biased_dataset(n_samples=2000)
    
    # Run comprehensive audit
    audit = FairnessAudit(model_name="LoanApprovalModel_v2")
    report = audit.audit_model(y_true, y_pred, y_pred_proba, protected_attrs)
    
    print("\nAudit Results by Protected Attribute:")
    print("-" * 80)
    
    for attr_name, metrics in report['fairness_analysis'].items():
        status = report['fairness_status'][attr_name]
        print(f"\n{attr_name.upper()} [Status: {status}]")
        
        dem_par = metrics['demographic_parity']
        eq_odds = metrics['equalized_odds']
        
        print(f"  Demographic Parity Ratio: {dem_par['demographic_parity_ratio']:.4f}")
        print(f"  Equalized Odds Score:     {eq_odds['equalized_odds_score']:.4f}")


def example_6_audit_report():
    """Example 6: Generate complete audit report"""
    print("\n" + "=" * 80)
    print("Example 6: Generate Audit Report")
    print("=" * 80)
    
    y_true, y_pred, y_pred_proba, protected_attrs = create_sample_biased_dataset()
    
    audit = FairnessAudit(model_name="InsuranceClaimsModel_v3")
    audit_report = audit.audit_model(y_true, y_pred, y_pred_proba, protected_attrs)
    
    # Generate report
    report_text = audit.generate_report('fairness_audit_report.txt')
    
    # Display first part
    print("\nAudit Report (First 1000 chars):")
    print("-" * 80)
    print(report_text[:1000])
    print("...[Report truncated - Full report saved to fairness_audit_report.txt]")


def example_7_fairness_trends():
    """Example 7: Track fairness improvements over time"""
    print("\n" + "=" * 80)
    print("Example 7: Fairness Trends")
    print("=" * 80)
    
    print("\nSimulating Model Versions with Fairness Improvements:")
    print("-" * 80)
    
    fm = FairnessMetrics()
    
    # Simulate 3 model versions with improving fairness
    for version in range(1, 4):
        y_true, y_pred, _, protected_attrs = create_sample_biased_dataset(n_samples=500)
        
        # Gradually reduce bias
        for i in range(version * 5):
            bias_indices = np.random.choice(len(y_pred), size=10, replace=False)
            y_pred[bias_indices] = y_true[bias_indices]  # Correct some predictions
        
        dem_par = fm.demographic_parity(y_pred, protected_attrs['gender'])
        eq_odds = fm.equalized_odds(y_true, y_pred, protected_attrs['gender'])
        
        print(f"\nModel v{version}:")
        print(f"  Demographic Parity Ratio: {dem_par['demographic_parity_ratio']:.4f}")
        print(f"  Equalized Odds Score:     {eq_odds['equalized_odds_score']:.4f}")


def example_8_fairness_vs_accuracy():
    """Example 8: Fairness vs Accuracy Trade-off"""
    print("\n" + "=" * 80)
    print("Example 8: Fairness vs Accuracy Trade-off")
    print("=" * 80)
    
    from sklearn.metrics import accuracy_score
    
    y_true, y_pred, y_pred_proba, protected_attrs = create_sample_biased_dataset()
    
    fm = FairnessMetrics()
    
    # Original predictions
    original_acc = accuracy_score(y_true, y_pred)
    original_eo = fm.equalized_odds(y_true, y_pred, protected_attrs['gender'])['equalized_odds_score']
    
    # Optimized thresholds
    optimal = fm.threshold_optimization(y_true, y_pred_proba, protected_attrs['gender'])
    optimal_acc = optimal['accuracy']
    
    print("\nFairness vs Accuracy Trade-off Analysis:")
    print("-" * 80)
    print(f"Original Model:")
    print(f"  Accuracy:           {original_acc:.4f}")
    print(f"  Equalized Odds:     {original_eo:.4f}")
    
    print(f"\nOptimized for Fairness:")
    print(f"  Accuracy:           {optimal_acc:.4f}")
    print(f"  FPR Gap:            {optimal['fpr_gap']:.4f}")
    
    accuracy_loss = original_acc - optimal_acc
    fairness_gain = optimal['fpr_gap']
    
    print(f"\nTrade-off:")
    print(f"  Accuracy Loss:      {accuracy_loss:.4f}")
    print(f"  Fairness Gain:      {fairness_gain:.4f}")


if __name__ == "__main__":
    example_1_basic_fairness_audit()
    example_2_demographic_parity()
    example_3_equalized_odds()
    example_4_threshold_optimization()
    example_5_multi_attribute_audit()
    example_6_audit_report()
    example_7_fairness_trends()
    example_8_fairness_vs_accuracy()
    
    print("\n" + "=" * 80)
    print("All examples completed successfully!")
    print("=" * 80)
