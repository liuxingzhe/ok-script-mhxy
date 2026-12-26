import re


def text_at(boxes, pattern, bounds):
    left, top, right, bottom = bounds
    matches = []
    for box in boxes:
        x, y = box.center()
        if left <= x < right and top <= y < bottom and re.search(pattern, box.name):
            matches.append(box)
    return matches[0] if len(matches) == 1 else None


def stable(check):
    previous = None

    def confirm():
        nonlocal previous
        value = check()
        matched = value and value == previous
        previous = value
        return value if matched else None

    return confirm
