from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pdfscanfix_app import App
from pdfscanfix_preview import PreviewView


class CanvasRecorder:
    def __init__(self):
        self.rectangles = []
        self.lines = []

    def create_rectangle(self, *coords, **style):
        self.rectangles.append((coords, style))

    def create_line(self, *coords, **style):
        self.lines.append((coords, style))


@pytest.mark.parametrize("ratio, expected", [
    (0.10, (30, 42, 190, 138)),
    (0.20, (50, 54, 170, 126)),
])
def test_center_guide_insets_from_page_edges(ratio, expected):
    canvas = CanvasRecorder()
    PreviewView._guides(canvas, 10, 30, 200, 120, (ratio, ratio, 0, 0, 0, 0))
    assert canvas.rectangles[0][0] == pytest.approx(expected)
    assert len([style for _, style in canvas.rectangles if "dash" in style]) == 1


def test_four_independent_edges_and_direct_bottom_drag():
    canvas = CanvasRecorder()
    canvas.canvasy = lambda y: y
    handles = PreviewView._guides(canvas, 10, 30, 200, 120, (0, 0, 0.06, 0.03, 0.02, 0.05))
    assert {handle.setting: handle.position for handle in handles} == pytest.approx(
        {"edge_top": 37.2, "edge_bottom": 146.4, "edge_left": 14, "edge_right": 200}
    )

    app = App.__new__(App)
    app.step = "edge"
    app.values = {handle.setting: Mock() for handle in handles}
    view = PreviewView.__new__(PreviewView)
    view.dragging = next(handle for handle in handles if handle.setting == "edge_bottom")
    view.guide_change = app.drag_guide
    view._drag(SimpleNamespace(widget=canvas, x=95, y=141.0744))
    app.values["edge_bottom"].set.assert_called_once_with("7.44")
    for key in ("edge_top", "edge_left", "edge_right"):
        app.values[key].set.assert_not_called()
