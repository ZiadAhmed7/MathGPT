"""
order.py

Organizes isolated contours into coherent mathematical expressions.

Steps:
1. Multi-stroke Merging: Combines separate pieces of single symbols (e.g., '=' top/bottom bars).
2. Sorting: Organizes final symbol boxes into left-to-right reading order.
"""

from typing import List, Any


def _should_merge(boxA: List[int], boxB: List[int], v_gap_max: int = 16, h_gap_max: int = 3) -> bool:
    """
    Checks if two bounding boxes belong to the same symbol using overlapping geometry.
    v_gap_max and h_gap_max are passed in scaled to the median symbol height so the
    thresholds work correctly regardless of camera distance / image resolution.
    """
    ax1, ay1, aw, ah = boxA
    ax2, ay2 = ax1 + aw, ay1 + ah

    bx1, by1, bw, bh = boxB
    bx2, by2 = bx1 + bw, by1 + bh

    # Calculate horizontal overlap size
    h_overlap = max(0, min(ax2, bx2) - max(ax1, bx1))

    # Calculate vertical overlap size
    v_overlap = max(0, min(ay2, by2) - max(ay1, by1))

    # --- GEOMETRIC HEURISTIC 1: VERTICALLY STACKED STROKES ---
    # Used for double-bar equals signs (=) and division operators (÷).
    if h_overlap > 0:
        v_gap = max(0, max(ay1, by1) - min(ay2, by2))
        if v_gap <= v_gap_max:
            return True

    # --- GEOMETRIC HEURISTIC 2: SIDE-BY-SIDE SPLITS ---
    # Used if a single stroke got binarized with a tiny hairline break.
    h_gap = max(0, max(ax1, bx1) - min(ax2, bx2))
    if h_gap <= h_gap_max and v_overlap > 0:
        return True

    return False


def merge_overlapping_boxes(boxes: List[List[int]]) -> List[List[int]]:
    """
    Iteratively aggregates individual stroke boxes into composite symbol boxes.
    Gap thresholds are scaled relative to the median symbol height so they work
    correctly for both canvas-drawn and camera-captured images at any scale.
    """
    if not boxes:
        return []

    # Compute a scale-relative vertical gap threshold from the median symbol height
    heights = [b[3] for b in boxes]
    median_h = float(sorted(heights)[len(heights) // 2])
    v_gap_max = max(4, int(median_h * 0.55))   # ~55% of a typical symbol height
    h_gap_max = max(2, int(median_h * 0.08))   # ~8%  of a typical symbol height

    # Copy boxes to keep source data clean
    merged = [b[:] for b in boxes]

    while True:
        again = False
        next_merged = []
        for box in merged:
            has_merged = False
            for i, m_box in enumerate(next_merged):
                if _should_merge(m_box, box, v_gap_max=v_gap_max, h_gap_max=h_gap_max):
                    # Compute a single bounding box representing the geometric Union of both
                    mx1, my1, mw, mh = m_box
                    bx1, by1, bw, bh = box

                    new_x = min(mx1, bx1)
                    new_y = min(my1, by1)
                    new_right = max(mx1 + mw, bx1 + bw)
                    new_bottom = max(my1 + mh, by1 + bh)

                    next_merged[i] = [new_x, new_y, new_right - new_x, new_bottom - new_y]
                    has_merged = True
                    again = True
                    break
            if not has_merged:
                next_merged.append(box)
        merged = next_merged
        if not again:
            break

    return merged


def order_symbols(boxes: List[Any]) -> List[Any]:
    """
    Sorts boxes strictly from left to right to match standard mathematical reading sequence.
    If x positions are identical, sorts top-to-bottom.
    """
    if not boxes:
        return []

    def get_sort_key(s):
        if isinstance(s, dict):
            return (float(s.get("x", 0)), float(s.get("y", 0)))
        else:
            return (float(s[0]), float(s[1]))

    return sorted(boxes, key=get_sort_key)
