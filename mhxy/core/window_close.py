from random import choice, randint


def close_areas(cross_x, title_y, title_span, footer_y=None):
    """Safe center lines in game pixels, leaving room for cursor error."""
    areas = [(cross_x, cross_x, title_y, "left"), (*title_span, title_y, "right")]
    if footer_y is not None:
        areas.append((cross_x-505, cross_x-25, footer_y, "right"))
    return [(a, b, y, key) for a, b, y, key in areas
            if 12 <= a <= b < 635 and 6 <= y < 474]


def close_point(areas):
    if not areas:
        raise RuntimeError("No visible window close area")
    a, b, y, key = choice(areas)
    return randint(a, b), y, key
