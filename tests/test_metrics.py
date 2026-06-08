from face_antispoofing.metrics import confusion_counts, evaluate_binary_scores


def test_confusion_counts() -> None:
    counts = confusion_counts(labels=[1, 1, 0, 0], scores=[0.9, 0.4, 0.8, 0.1], threshold=0.5)
    assert counts == {"tp": 1, "tn": 1, "fp": 1, "fn": 1}


def test_evaluate_binary_scores() -> None:
    metrics = evaluate_binary_scores(labels=[1, 1, 0, 0], scores=[0.9, 0.7, 0.3, 0.1])
    assert metrics.accuracy == 1.0
    assert metrics.tpr == 1.0
    assert metrics.fpr == 0.0
