"""Shared five-class probability gate used by webcam and saved-video replay."""
from __future__ import annotations

from collections import deque


def within_label_changes(samples):
    """Count displayed-state changes across adjacent samples with the same known label.

    Supply (video_id, time_s, labeled_truth_or_None, displayed_state) in time order.
    Missing annotations, clip boundaries and sampling gaps break continuity.
    """
    pairs = changes = 0
    previous = None
    for video, time_s, truth, state in samples:
        if previous is not None:
            old_video, old_time, old_truth, old_state = previous
            if (truth is not None and truth == old_truth and video == old_video
                    and 0 < time_s - old_time <= .75):
                pairs += 1
                changes += state != old_state
        previous = video, time_s, truth, state
    return {'adjacent_labeled_pairs': pairs, 'display_changes_within_label': changes}


def stabilize(probabilities: dict[str, float], candidates: deque[str],
              min_confidence: float, min_margin: float,
              stabilization_frames: int) -> tuple[str, float | None, float | None]:
    ranked = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)
    if not ranked:
        candidates.clear()
        return 'UNCERTAIN', None, None
    label, confidence = ranked[0]
    margin = float(confidence - (ranked[1][1] if len(ranked) > 1 else 0.0))
    if confidence < min_confidence or margin < min_margin:
        candidates.clear()
        return 'UNCERTAIN', float(confidence), margin
    candidates.append(label)
    if len(candidates) == stabilization_frames and all(value == label for value in candidates):
        return label, float(confidence), margin
    return 'UNCERTAIN', float(confidence), margin
