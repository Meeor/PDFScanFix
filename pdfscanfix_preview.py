"""Fit, zoom, and overlay document previews without changing saved pixels."""

import tkinter as tk
from tkinter import ttk
from typing import NamedTuple

from PIL import Image, ImageTk


PANEL = "#edf1f7"
INK = "#172b46"
ORANGE = "#a65109"
BLUE = "#195aa8"
GREEN = "#16714c"
RED = "#e84650"


class GuideHandle(NamedTuple):
    setting: str
    axis: str
    position: float
    first: float
    last: float
    origin: float
    extent: float
    direction: int


class PreviewView(ttk.Frame):
    def __init__(self, parent, labels, guide_change=None):
        super().__init__(parent, style="Preview.TFrame")
        self.canvases = []
        self.photos = []
        self.frames = [None] * len(labels)
        self.zoom = 1.0
        self.overlays = True
        self.pending = None
        self.guide_change = guide_change
        self.handles = {}
        self.dragging = None
        self.grid_rowconfigure(1, weight=1)
        for column, label in enumerate(labels):
            self.grid_columnconfigure(column, weight=1, uniform="previews")
            title = ttk.Label(self, text=label, style="PreviewTitle.TLabel", anchor="center")
            title.grid(row=0, column=column, sticky="ew", pady=(8, 6))
            canvas = tk.Canvas(self, background=PANEL, highlightthickness=0, width=10, height=10)
            canvas.grid(row=1, column=column, sticky="nsew", padx=5, pady=(0, 6))
            canvas.bind("<Configure>", self._queue_draw)
            canvas.bind("<Motion>", self._hover)
            canvas.bind("<ButtonPress-1>", self._press)
            canvas.bind("<B1-Motion>", self._drag)
            canvas.bind("<ButtonRelease-1>", self._release)
            self.canvases.append(canvas)

    def show(self, frames, zoom=1, overlays=True):
        if (len(frames) == len(self.frames)
                and all(frame == previous for frame, previous in zip(frames, self.frames))
                and zoom == self.zoom and overlays == self.overlays):
            return
        self.frames = frames
        self.zoom = zoom
        self.overlays = overlays
        self._queue_draw()

    def _queue_draw(self, _event=None):
        if self.pending is None:
            self.pending = self.after_idle(self._draw)

    def _draw(self):
        self.pending = None
        self.photos.clear()
        common = 3
        for canvas, frame in zip(self.canvases, self.frames):
            if frame is not None:
                image = frame[0]
                common = min(common, max(1, canvas.winfo_width() - 20) / image.width,
                             max(1, canvas.winfo_height() - 20) / image.height)
        for canvas, frame in zip(self.canvases, self.frames):
            canvas.delete("all")
            self.handles[canvas] = ()
            cw, ch = canvas.winfo_width(), canvas.winfo_height()
            if frame is None:
                canvas.create_text(cw / 2, ch / 2, text="미리보기 대기 중", fill=INK, width=max(50, cw - 24))
                continue
            image, mask, candidate, applied, guides = frame
            scale = common * self.zoom
            width, height = max(1, round(image.width * scale)), max(1, round(image.height * scale))
            area_w, area_h = max(width + 20, cw), max(height + 20, ch)
            left, top = (area_w - width) / 2, (area_h - height) / 2
            canvas.configure(scrollregion=(0, 0, area_w, area_h))
            canvas.xview_moveto((area_w - cw) / (2 * area_w))
            canvas.yview_moveto((area_h - ch) / (2 * area_h))
            canvas.create_rectangle(left + 2, top + 3, left + width + 4, top + height + 5,
                                    fill="#c4cfdd", outline="")
            photo = ImageTk.PhotoImage(image.resize((width, height), Image.Resampling.BILINEAR),
                                       master=canvas)
            self.photos.append(photo)
            canvas.create_image(left, top, image=photo, anchor="nw")
            if not self.overlays:
                continue
            if mask is not None:
                alpha = mask.resize((width, height), Image.Resampling.NEAREST).point(
                    lambda pixel: 145 if pixel else 0
                )
                layer = Image.new("RGBA", (width, height), RED)
                layer.putalpha(alpha)
                overlay = ImageTk.PhotoImage(layer, master=canvas)
                self.photos.append(overlay)
                canvas.create_image(left, top, image=overlay, anchor="nw")
            if candidate:
                coords = [value for x, y in candidate for value in (left + x * width, top + y * height)]
                canvas.create_polygon(coords, outline=GREEN, width=2, fill="", dash=(5, 3))
            if applied:
                coords = [value for x, y in applied for value in (left + x * width, top + y * height)]
                canvas.create_polygon(coords, outline=GREEN, width=3, fill="")
            if guides is not None:
                self.handles[canvas] = self._guides(canvas, left, top, width, height, guides)

    def _handle_at(self, event):
        canvas = event.widget
        x, y = canvas.canvasx(event.x), canvas.canvasy(event.y)
        matches = []
        for handle in self.handles.get(canvas, ()):
            pos, cross = (x, y) if handle.axis == "x" else (y, x)
            distance = abs(pos - handle.position)
            if distance <= 7 and handle.first - 5 <= cross <= handle.last + 5:
                matches.append((distance, handle))
        return min(matches, key=lambda match: match[0])[1] if matches else None

    def _hover(self, event):
        if self.guide_change is None or self.dragging is not None:
            return
        handle = self._handle_at(event)
        cursor = {"x": "sb_h_double_arrow", "y": "sb_v_double_arrow"}[handle.axis] if handle else ""
        event.widget.configure(cursor=cursor)

    def _press(self, event):
        self.dragging = self._handle_at(event) if self.guide_change is not None else None
        if self.dragging is None:
            event.widget.scan_mark(event.x, event.y)

    def _drag(self, event):
        canvas = event.widget
        handle = self.dragging
        if handle is None:
            canvas.scan_dragto(event.x, event.y, gain=1)
            return
        pos = canvas.canvasx(event.x) if handle.axis == "x" else canvas.canvasy(event.y)
        if handle.extent:
            self.guide_change(handle.setting, (pos - handle.origin) * handle.direction / handle.extent * 100)

    def _release(self, event):
        self.dragging = None
        self._hover(event)

    @staticmethod
    def _guides(canvas, left, top, width, height, guides):
        x, y, edge_top, edge_bottom, edge_left, edge_right = guides
        right, bottom = left + width, top + height
        handles = []
        top_line, bottom_line = top + height * edge_top, bottom - height * edge_bottom
        left_line, right_line = left + width * edge_left, right - width * edge_right
        for fraction, rect, handle in (
            (edge_top, (left, top, right, top_line),
             GuideHandle("edge_top", "y", top_line, left, right, top, height, 1)),
            (edge_bottom, (left, bottom_line, right, bottom),
             GuideHandle("edge_bottom", "y", bottom_line, left, right, bottom, height, -1)),
            (edge_left, (left, top, left_line, bottom),
             GuideHandle("edge_left", "x", left_line, top, bottom, left, width, 1)),
            (edge_right, (right_line, top, right, bottom),
             GuideHandle("edge_right", "x", right_line, top, bottom, right, width, -1)),
        ):
            if fraction:
                canvas.create_rectangle(*rect, fill=ORANGE, stipple="gray25", outline=ORANGE, dash=(3, 2))
                handles.append((handle, ORANGE))
        if x or y:
            horizontal = width * x
            vertical = height * y
            inside_left, inside_right = left + horizontal, right - horizontal
            inside_top, inside_bottom = top + vertical, bottom - vertical
            canvas.create_rectangle(inside_left, inside_top, inside_right, inside_bottom,
                                    outline=BLUE, width=2, dash=(5, 4))
            middle_x, middle_y = (left + right) / 2, (top + bottom) / 2
            if x:
                handles.extend((
                    (GuideHandle("x_max", "x", inside_left, inside_top, inside_bottom, left, width, 1), BLUE),
                    (GuideHandle("x_max", "x", inside_right, inside_top, inside_bottom, right, width, -1), BLUE),
                ))
            if y:
                handles.extend((
                    (GuideHandle("y_max", "y", inside_top, inside_left, inside_right, top, height, 1), BLUE),
                    (GuideHandle("y_max", "y", inside_bottom, inside_left, inside_right, bottom, height, -1), BLUE),
                ))
            if horizontal >= 13:
                canvas.create_line(left + 3, middle_y, inside_left - 2, middle_y,
                                   fill=BLUE, width=2, arrow=tk.LAST)
                canvas.create_line(right - 3, middle_y, inside_right + 2, middle_y,
                                   fill=BLUE, width=2, arrow=tk.LAST)
            if vertical >= 13:
                canvas.create_line(middle_x, top + 3, middle_x, inside_top - 2,
                                   fill=BLUE, width=2, arrow=tk.LAST)
                canvas.create_line(middle_x, bottom - 3, middle_x, inside_bottom + 2,
                                   fill=BLUE, width=2, arrow=tk.LAST)
        for handle, color in handles:
            middle = (handle.first + handle.last) / 2
            px, py = (handle.position, middle) if handle.axis == "x" else (middle, handle.position)
            canvas.create_rectangle(px - 3, py - 3, px + 3, py + 3, fill="white", outline=color, width=2)
        return [handle for handle, _ in handles]

    def destroy(self):
        if self.pending is not None:
            self.after_cancel(self.pending)
        super().destroy()


def example(parent, feature):
    """Simple before/after line drawings for the wizard."""
    canvas = tk.Canvas(parent, height=108, width=250, highlightthickness=0, background="#edf1f7")
    canvas.create_text(62, 15, text="보정 전", fill=INK)
    canvas.create_text(185, 15, text="보정 후", fill=INK)
    canvas.create_text(124, 62, text="→", fill=BLUE, font=("", 14, "bold"))
    for x, after in ((22, False), (145, True)):
        background = "#ccdde4" if feature in {"background", "perspective"} and not after else "white"
        canvas.create_rectangle(x, 30, x + 80, 98, fill=background, outline="#93a7bd")
        if feature == "shadows" and not after:
            canvas.create_polygon(x, 30, x + 54, 30, x + 22, 98, x, 98, fill="#bcc3cd")
        if feature in {"background", "perspective"}:
            if not after and feature == "perspective":
                canvas.create_polygon(x + 12, 41, x + 62, 35, x + 70, 84, x + 8, 92,
                                      fill="white", outline=BLUE)
            else:
                canvas.create_rectangle(x + 10, 37, x + 70, 91, outline=BLUE, fill="white")
        dx = -10 if feature == "center" and not after else 0
        slope = -8 if (feature in {"deskew", "perspective"} and not after) else 0
        color = "#9ba8ba" if (feature == "sharpen" and not after) else INK
        for offset in range(47, 87, 11):
            canvas.create_line(x + 24 + dx, offset, x + 57 + dx, offset + slope, width=2, fill=color)
        if feature == "edge" and not after:
            canvas.create_rectangle(x + 1, 30, x + 6, 98, fill=RED, outline="")
    return canvas

