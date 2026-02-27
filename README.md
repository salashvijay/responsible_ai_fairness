# Responsible AI & Fairness Framework

A comprehensive framework for auditing and improving fairness in machine learning models. Detects and mitigates bias across protected attributes.

## Features

- **Demographic Parity**: Equal prediction rates across groups
- **Equalized Odds**: Equal true/false positive rates across groups
- **Calibration Analysis**: Probability calibration across groups
- **Threshold Optimization**: Find optimal decision thresholds for fairness
- **Comprehensive Auditing**: Multi-attribute fairness analysis
- **Fairness Reporting**: Detailed audit reports with recommendations

## Core Metrics

### Demographic Parity
Equal selection/approval rates across groups:
```
P(Ŷ=1 | A=a) ≈ P(Ŷ=1 | A=b)
```

### Equalized Odds
Equal false positive and true positive rates:
```
TPR(a) ≈ TPR(b) and FPR(a) ≈ FPR(b)
```

### Calibration Gap
Predicted probabilities match actual outcomes:
```
E[P(Y=1|A=a)] ≈ E[Y|A=a]
```

## Use Cases

- Insurance claims processing
- Loan approval systems
- Hiring and recruitment
- Criminal risk assessment
- Healthcare diagnosis and treatment

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```python
from fairness import FairnessAudit

# Create audit instance
audit = FairnessAudit(model_name="MyModel")

# Run audit on predictions
report = audit.audit_model(
    y_true=true_labels,
    y_pred=predicted_labels,
    y_pred_proba=predicted_probabilities,
    protected_attributes={
        'gender': gender_values,
        'race': race_values
    }
)

# Generate report
audit.generate_report('audit_report.txt')
```

## Fairness Assessment Criteria

| Status | Demographic Parity | FPR Gap | Recommendation |
|--------|-------------------|---------|-----------------|
| FAIR   | 0.8-1.25          | < 0.1   | Acceptable      |
| CAUTION | 0.6-1.5          | < 0.2   | Investigate     |
| UNFAIR | < 0.6 or > 1.5    | > 0.2   | Action Required |

## API Reference

### FairnessMetrics

```python
# Demographic Parity
demographic_parity(predictions, protected_attribute)

# Equalized Odds
equalized_odds(y_true, y_pred, protected_attribute)

# Calibration Gap
calibration_gap(y_true, y_pred_proba, protected_attribute)

# Threshold Optimization
threshold_optimization(y_true, y_pred_proba, protected_attribute)
```

### FairnessAudit

```python
# Create audit
audit = FairnessAudit(model_name, timestamp)

# Run full audit
audit_report = audit.audit_model(
    y_true, y_pred, y_pred_proba, protected_attributes
)

# Generate report
audit.generate_report(output_path)
```

## Performance Metrics

- **Audit Time**: <1 second for 100K samples
- **Memory**: ~100MB for standard datasets
- **Precision**: Accurate to 4 decimal places

## Advanced Features

### Multi-Attribute Analysis
Track fairness across multiple protected attributes simultaneously:
```python
protected_attributes = {
    'gender': gender_array,
    'race': race_array,
    'age_group': age_group_array
}
```

### Threshold Optimization
Automatically find group-specific thresholds to minimize fairness gaps:
```python
optimal_thresholds = fm.threshold_optimization(
    y_true, y_pred_proba, protected_attribute
)
```

### Bias Mitigation Strategies
1. **Separate Thresholds**: Use different decision thresholds per group
2. **Data Augmentation**: Balance training data across groups
3. **Fairness Constraints**: Add fairness terms to loss functions
4. **Monitoring**: Track fairness metrics over time

## Project Structure

```
3_responsible_ai_fairness/
├── fairness.py           # Main fairness framework
├── requirements.txt      # Python dependencies
├── example_usage.py      # Usage examples
└── README.md            # This file
```

## Technologies Used

- **scikit-learn**: ML metrics and evaluation
- **NumPy/Pandas**: Numerical computing
- **SciPy**: Statistical analysis
- **Matplotlib/Seaborn**: Visualization

## Fairness Considerations

### The Fairness Impossibility Theorem
It's mathematically impossible to satisfy all fairness criteria simultaneously. This framework helps you:
1. Choose appropriate fairness metrics for your use case
2. Track trade-offs between different fairness definitions
3. Document fairness decisions for compliance

### Recommendations
- **Classification**: Use Equalized Odds or Demographic Parity
- **Regression**: Focus on Calibration Gap
- **High-Stakes**: Use threshold optimization + audit reports
- **Compliance**: Generate audit trails for regulatory review

## Author

Vijaya Kumar Sala - Data Scientist, AI/ML & GenAI Engineer

## License

MIT License

## References

- "Fairness and Machine Learning" - Barocas, Hardt, Narayanan
- "Equality of Opportunity in Supervised Learning" - Hardt et al.
- "Addressing Algorithmic Bias" - Microsoft Research
