"""PIL-only reference patch grid rendering."""
from PIL import ImageDraw


def reference_grid_image(image, stride):
    """Draw model-input patch boundaries without rescaling."""
    if not isinstance(stride, int) or isinstance(stride, bool) or stride <= 0:
        raise ValueError("Patch stride must be a positive integer.")
    if min(image.size) < stride:
        raise ValueError("Reference is smaller than one patch.")
    grid = image.convert("RGB").copy()
    width, height = grid.size
    covered_w, covered_h = width // stride * stride, height // stride * stride
    draw = ImageDraw.Draw(grid)
    for x in range(0, covered_w, stride):
        draw.line((x, 0, x, covered_h - 1), fill=(255, 220, 80))
    for y in range(0, covered_h, stride):
        draw.line((0, y, covered_w - 1, y), fill=(255, 220, 80))
    draw.line((covered_w - 1, 0, covered_w - 1, covered_h - 1), fill=(255, 220, 80))
    draw.line((0, covered_h - 1, covered_w - 1, covered_h - 1), fill=(255, 220, 80))
    return grid
