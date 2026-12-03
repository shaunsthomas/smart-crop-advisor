"""
Soil Health Diagnosis Module.
Evaluates N, P, K, and soil pH against standard agricultural thresholds
and returns status labels with actionable tips.
"""


def _evaluate_range(value, low_limit, high_limit, labels, tips):
    """Classify a numeric soil reading into low, optimal, or high ranges."""
    if value < low_limit:
        return labels[0], tips[0]
    if value <= high_limit:
        return labels[1], tips[1]
    return labels[2], tips[2]


def diagnose_soil(nitrogen, phosphorus, potassium, ph):
    """Return a health report dictionary for N, P, K, and pH."""
    nutrient_labels = ("Low / Deficient", "Optimal", "High / Excessive")
    ph_labels = ("Acidic", "Ideal / Neutral", "Alkaline")

    return {
        "Nitrogen (N)": _evaluate_range(
            nitrogen, 40, 90, nutrient_labels,
            (
                "Needs Urea or compost for leafy growth",
                "Healthy level for vegetative growth",
                "Reduce Nitrogen to prevent crop burn",
            ),
        ),
        "Phosphorus (P)": _evaluate_range(
            phosphorus, 30, 75, nutrient_labels,
            (
                "Add DAP or phosphate for strong roots",
                "Good for root & flower development",
                "Adequate Phosphorus reserve in soil",
            ),
        ),
        "Potassium (K)": _evaluate_range(
            potassium, 30, 80, nutrient_labels,
            (
                "Apply Potash (MOP) for disease resistance",
                "Good drought & stress resilience",
                "Adequate Potassium reserve in soil",
            ),
        ),
        "Soil pH": _evaluate_range(
            ph, 5.5, 7.5, ph_labels,
            (
                "Add agricultural lime to reduce acidity",
                "Best pH range for nutrient uptake",
                "Add gypsum or organic compost to lower pH",
            ),
        ),
    }
