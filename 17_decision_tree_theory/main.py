"""
Assignment: Decision Trees — Theory
"""

answers = {
    "1. Decision Tree & Predictions": (
        "A non-parametric supervised algorithm that recursively splits data into a tree structure. "
        "Predictions are made by traversing from the root node down to a leaf node via if-else "
        "feature thresholds, outputting the majority class (classification) or mean value (regression)."
    ),
    "2. Pure vs Impure Nodes": (
        "Pure node: 100% of samples belong to a single class (impurity = 0). "
        "Impure node: Contains a mix of different target classes."
    ),
    "3. Role of Entropy & Gini": (
        "They quantify node disorder/impurity to evaluate split quality. "
        "Gini = 1 - sum(p_i^2); Entropy = -sum(p_i * log2(p_i))."
    ),
    "4. Information Gain (IG)": (
        "IG = Parent_Impurity - Weighted_Avg_Child_Impurity. "
        "Used to find the optimal feature and threshold that yields the purest child nodes."
    ),
    "5. Why Greedy?": (
        "At each step, the tree makes the locally optimal split that maximizes immediate "
        "impurity reduction without looking ahead or backtracking to find a globally optimal tree."
    ),
    "6. Why Deep Trees Overfit": (
        "They partition the feature space into tiny, hyper-specific regions (often 1 sample per leaf), "
        "memorizing training noise and outliers instead of learning general patterns."
    ),
    "7. Bias-Variance Tradeoff": (
        "Shallow trees: High bias, low variance (underfit, overly simple). "
        "Deep trees: Low bias, high variance (overfit, sensitive to minor data fluctuations)."
    ),
    "8. Pruning": (
        "Restricting tree growth (pre-pruning via max_depth) or trimming weak branches (post-pruning via ccp_alpha). "
        "Necessary to reduce variance, prevent overfitting, and improve generalization."
    ),
    "9. No Feature Scaling Needed": (
        "Splits rely on single-feature rank ordering (x <= threshold), not geometric distances. "
        "Monotonic scaling shifts the threshold value but keeps the exact same data split."
    ),
    "10. Advantage & Limitation": (
        "Advantage: Highly interpretable ('white-box') and handles non-linear/mixed data naturally. "
        "Limitation: High variance/instability—small data changes can alter the entire tree structure."
    )
}

if __name__ == "__main__":
    for question, answer in answers.items():
        print(f"{question}\n -> {answer}\n")