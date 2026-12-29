from collections import Counter, defaultdict


def analyze_game_history(history, labels):
    total = len(history)

    counts = Counter(history)

    frequencies = {}
    for label in labels:
        frequencies[label] = {
            "count": counts.get(label, 0),
            "percentage": (
                counts.get(label, 0) / total * 100
                if total else 0
            )
        }

    transitions = defaultdict(Counter)

    for previous, current in zip(history, history[1:]):
        transitions[previous][current] += 1

    transition_matrix = {}

    for previous in labels:
        row = {}
        row_total = sum(transitions[previous].values())

        for current in labels:
            observed = transitions[previous][current]

            row[current] = {
                "count": observed,
                "probability": (
                    (observed + 1) / (row_total + len(labels))
                    if labels else 0
                )
            }

        transition_matrix[previous] = row

    return {
        "total": total,
        "unique": len(counts),
        "frequencies": frequencies,
        "transitions": transition_matrix,
        "transition_count": max(0, total - 1)
    }


def adaptive_probabilities(history, labels, alpha=1.0):
    """
    حساب احتمالات العناصر اعتماداً على النتائج الحقيقية السابقة.
    alpha يحدد مقدار التنعيم الاحتمالي.
    """
    if not labels:
        return {}

    counts = Counter(history)
    k = len(labels)
    total = sum(counts.get(label, 0) for label in labels)

    probabilities = {}

    for label in labels:
        probabilities[label] = (
            counts.get(label, 0) + alpha / k
        ) / (total + alpha)

    return probabilities
