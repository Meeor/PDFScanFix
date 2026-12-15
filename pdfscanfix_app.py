"""PDFScanFix desktop interface and Windows launcher."""

import multiprocessing as mp

if __name__ == "__main__":
    mp.freeze_support()

import io
import os
import queue
import sys
import tempfile
import time
import tkinter as tk
import tkinter.font as tkfont
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from tkinter import filedialog, ttk
from uuid import uuid4

from PIL import Image

from pdfscanfix_core import (
    AppError, CHOICE_OPTIONS, EDGE_DIRECTIONS, InputSource, NUMBER_OPTIONS, QUALITY, Settings,
    io_message, load_settings, publish_output, safe_pdf_name, save_settings,
)
from pdfscanfix_preview import PreviewView, example
from pdfscanfix_worker import ProcessingJob, diagnostic_log, exception_details, run_worker

try:
    from tkinterdnd2 import COPY, DND_FILES, TkinterDnD
except ImportError:
    COPY = DND_FILES = TkinterDnD = None


BG, WHITE, INK, MUTED = "#f2f5fa", "#ffffff", "#172b46", "#4f627b"
ACCENT, FOCUS, RED = "#2456cb", "#0b78d1", "#a92938"
FONT = "맑은 고딕" if sys.platform == "win32" else "TkDefaultFont"
MODES = {
    "quick": ("빠른 설정", "기능별로 사용 여부만 선택합니다. 보정 수치와 화질은 기본값을 사용합니다."),
    "wizard": ("단계별 상세 설정", "질문에 답하면서 미리보기를 확인하고, 보정 범위와 화질을 조절합니다."),
}
FEATURES = {
    "photo": ("사진 문서 보정", "휴대폰으로 찍은 문서의 주변 배경을 정리하고 문서 모양을 반듯하게 보정합니다."),
    "background": ("주변 배경 제거", "확인된 종이 바깥의 책상이나 바닥을 제거합니다."),
    "perspective": ("원근 보정", "비스듬히 찍은 종이를 반듯하게 펼칩니다. 배경 제거가 꺼지면 사진 전체를 펼칩니다."),
    "shadows": ("그림자 완화", "종이 위의 밝기 차이를 완화하고 글자와 색을 보존합니다."),
    "deskew": ("기울기 자동 보정", "기울어진 글줄과 내부 구조선을 확인해 문서를 돌립니다."),
    "horizontal": ("좌우 중앙정렬", "내용을 좌우 가운데로 옮깁니다."),
    "vertical": ("상하 중앙정렬", "내용을 위아래 가운데로 옮깁니다."),
    "sharpen": ("선명도 개선", "흐릿한 글자와 선을 선명하게 합니다."),
    "edge": ("가장자리 정리", "안전하게 제거할 수 있는 가장자리 얼룩을 정리합니다. 사진 외곽 제거와는 별개 기능입니다."),
    "edge_boundary": ("페이지 경계 자동 인식", "직선과 색상 경계를 함께 살펴 종이와 얼룩을 구분합니다."),
}
QUESTIONS = {
    "file": "어떤 파일을 보정할까요?",
    "name": "어떤 이름으로 저장할까요?",
    "kind": "어떤 방식으로 만든 문서인가요?",
    "photo": "촬영한 사진의 문서 보정을 사용할까요?",
    "background": "문서 주변의 책상이나 바닥을 제거할까요?",
    "perspective": "비스듬히 촬영된 문서를 반듯하게 펼칠까요?",
    "shadows": "문서에 생긴 그림자를 줄일까요?",
    "deskew": "기울어진 문서를 바로잡을까요?",
    "center": "문서 내용을 중앙에 맞출까요?",
    "horizontal": "문서 내용을 좌우 가운데로 맞출까요?",
    "vertical": "문서 내용을 위아래 가운데로 맞출까요?",
    "sharpen": "글자를 더 선명하게 만들까요?",
    "edge": "가장자리의 불필요한 부분을 정리할까요?",
    "quality": "어떤 화질로 저장할까요?",
    "confirm": "설정한 내용으로 보정할까요?",
}
PHOTO_OPTIONS = ("background", "perspective", "shadows")
QUICK_OPTIONS = ("deskew", "horizontal", "vertical", "sharpen", "edge", "photo", *PHOTO_OPTIONS)
NUMBERS = {
    "ocr_dpi": ("OCR 분석 기준 DPI", ""), "x_max": ("좌우 최대 이동", "%"), "x_min": ("좌우 최소 이동", "px"),
    "y_max": ("상하 최대 이동", "%"), "y_min": ("상하 최소 이동", "px"),
    "angle_max": ("최대 감지 각도", "°"), "angle_min": ("최소 보정 각도", "°"),
    "edge_top": ("상단 최대", "%"), "edge_bottom": ("하단 최대", "%"),
    "edge_left": ("왼쪽 최대", "%"), "edge_right": ("오른쪽 최대", "%"),
}
SETTING_GROUPS = {
    "x_max": "horizontal", "x_min": "horizontal", "y_max": "vertical", "y_min": "vertical",
    "angle_max": "deskew", "angle_min": "deskew", **dict.fromkeys(EDGE_DIRECTIONS, "edge"),
}


def reveal_output(path):
    """Open the actual containing folder and select the result by its shell PIDL."""
    import ctypes
    from ctypes import wintypes

    if not path.is_file():
        raise FileNotFoundError
    shell = ctypes.windll.shell32
    ole = ctypes.windll.ole32
    coinit = ole.CoInitialize(None)
    pidl = ctypes.c_void_p()
    try:
        if coinit < 0:
            raise OSError("COM initialization failed")
        parse = shell.SHParseDisplayName
        parse.argtypes = (wintypes.LPCWSTR, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
                          wintypes.ULONG, ctypes.c_void_p)
        parse.restype = ctypes.c_long
        select = shell.SHOpenFolderAndSelectItems
        select.argtypes = (ctypes.c_void_p, wintypes.UINT, ctypes.c_void_p, wintypes.DWORD)
        select.restype = ctypes.c_long
        if parse(str(path), None, ctypes.byref(pidl), 0, None) < 0 or not pidl.value:
            raise OSError("The result has no Windows Shell item")
        if select(pidl, 0, None, 0) < 0:
            raise OSError("Windows Explorer could not select the result")
    except OSError:
        os.startfile(path.parent)
    finally:
        if pidl:
            ole.CoTaskMemFree.argtypes = (ctypes.c_void_p,)
            ole.CoTaskMemFree(pidl)
        if coinit >= 0:
            ole.CoUninitialize()


class ScrollForm(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent)
        self.canvas = tk.Canvas(self, background=WHITE, highlightthickness=0, width=16, height=16)
        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.update_scrollbar)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self.content = ttk.Frame(self.canvas, style="Card.TFrame", padding=(17, 12))
        region = self.canvas.create_window(0, 0, anchor="nw", window=self.content)
        self.canvas.bind("<Configure>", lambda event: self.canvas.itemconfigure(region, width=event.width))
        self.content.bind("<Configure>", lambda _event: self.canvas.configure(scrollregion=self.canvas.bbox("all")))

    def update_scrollbar(self, first, last):
        self.scrollbar.set(first, last)
        if float(first) <= 0 and float(last) >= 1:
            self.scrollbar.grid_remove()
        elif not self.scrollbar.winfo_manager():
            self.scrollbar.grid(row=0, column=1, sticky="ns")

    def focus_visible(self, widget):
        if not str(widget).startswith(str(self.content) + "."):
            return
        top = widget.winfo_rooty() - self.content.winfo_rooty()
        height = self.canvas.winfo_height()
        current = self.canvas.canvasy(0)
        bottom = top + widget.winfo_height()
        if top < current:
            self.canvas.yview_moveto(max(0, (top - 6) / max(1, self.content.winfo_height())))
        elif bottom > current + height:
            self.canvas.yview_moveto(max(0, (bottom - height + 6) / max(1, self.content.winfo_height())))


class App:
    def __init__(self, root):
        self.root = root
        root.title("PDFScanFix | 문서 보정 · Edge v2")
        width, height = root.winfo_screenwidth(), root.winfo_screenheight()
        root.geometry(f"{min(1080, width - 55)}x{min(710, height - 100)}")
        root.minsize(min(580, width - 25), min(430, height - 65))
        root.configure(background=BG)
        self.styles()
        root.bind("<FocusIn>", self.on_focus, add="+")
        root.bind("<MouseWheel>", self.on_wheel, add="+")
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="input-preview")
        self.file_future = self.page_future = None
        self.file_version = self.page_version = 0
        self.last = load_settings()
        self.mode = "home"
        self.process = None
        self.closing = False
        self.overlay_var = tk.BooleanVar(master=root, value=True)
        self.kind_selection = tk.StringVar(master=root)
        self.name = tk.StringVar(master=root)
        self.name_trace = self.name.trace_add("write", self.name_changed)
        self.values = {}
        self.option_traces = {}
        self.home()

    def styles(self):
        for name in ("TkDefaultFont", "TkTextFont"):
            tkfont.nametofont(name, root=self.root).configure(family=FONT, size=10)
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(".", font=(FONT, 10), foreground=INK, background=BG)
        style.configure("TFrame", background=BG)
        style.configure("Card.TFrame", background=WHITE)
        style.configure("Preview.TFrame", background="#edf1f7")
        style.configure("TLabel", background=BG, foreground=INK)
        style.configure("Heading.TLabel", font=(FONT, 21, "bold"))
        style.configure("Muted.TLabel", foreground=MUTED)
        style.configure("Card.TLabel", background=WHITE, foreground=INK)
        style.configure("Subheading.TLabel", background=WHITE, font=(FONT, 13, "bold"))
        style.configure("Hint.TLabel", background=WHITE, foreground=MUTED)
        style.configure("Error.TLabel", background=WHITE, foreground=RED)
        style.configure("PreviewTitle.TLabel", background="#edf1f7", font=(FONT, 10, "bold"))
        style.configure("TButton", padding=(10, 7), background=WHITE, bordercolor="#a7b9d0", focuscolor=FOCUS)
        style.map("TButton", background=[("disabled", "#e9edf4"), ("active", "#e8effd")],
                  foreground=[("disabled", "#697584")], bordercolor=[("focus", FOCUS)])
        style.configure("Primary.TButton", background=ACCENT, foreground="white", bordercolor=ACCENT,
                        focuscolor="#daebff", padding=(13, 8))
        style.map("Primary.TButton", background=[("disabled", "#e6ebf3"), ("active", "#1c459e")],
                  foreground=[("disabled", "#697584"), ("!disabled", "white")])
        for variant in ("Home.TButton", "HomePrimary.TButton"):
            style.configure(variant, font=(FONT, 12, "bold"), padding=(16, 12), anchor="w",
                            background="#e8f0ff" if variant.startswith("HomePrimary") else "#f6f8fc",
                            bordercolor="#bacbe4", focuscolor=FOCUS)
            style.map(variant, background=[("active", "#dceaff")], bordercolor=[("focus", FOCUS)])
        style.configure("On.TButton", background="#d9f0e8", foreground="#155c43")
        style.map("On.TButton", background=[("active", "#c7e6da")])
        style.configure("TRadiobutton", background=WHITE, padding=(6, 9), focuscolor=FOCUS)
        style.map("TRadiobutton", background=[("selected", "#e9f0ff"), ("active", "#f0f4fb")])
        style.configure("TCheckbutton", background=BG, padding=5, focuscolor=FOCUS)
        style.configure("Horizontal.TProgressbar", background=ACCENT, troughcolor="#dce4f1", thickness=13)
        style.configure("TEntry", padding=4, fieldbackground=WHITE, insertcolor=INK)
        style.configure("TSpinbox", padding=3, fieldbackground=WHITE)

    def paragraph(self, parent, text, style="Hint.TLabel", pad=(0, 6)):
        label = ttk.Label(parent, text=text, style=style, justify="left", wraplength=360)
        label.pack(fill="x", pady=pad)
        label.bind("<Configure>", lambda event: label.configure(wraplength=max(85, event.width - 4)))
        return label

    def clear(self, title, intro=None):
        self.form = self.action = self.preview_view = self.file_status = None
        self.name_hint = self.name_error = self.detail_error = self.page_label = self.image_list = None
        if hasattr(self, "screen"):
            self.screen.destroy()
        self.screen = ttk.Frame(self.root, padding=(17, 11))
        self.screen.pack(fill="both", expand=True)
        ttk.Label(self.screen, text=title, style="Heading.TLabel").pack(anchor="w", pady=(0, 6))
        if intro:
            self.paragraph(self.screen, intro, "Muted.TLabel")
        self.notice_host = ttk.Frame(self.screen)
        self.notice_host.pack(fill="x")

    def notice(self, title, message, action=None):
        self.dismiss_notice()
        panel = ttk.Frame(self.notice_host, style="Card.TFrame", padding=(12, 8))
        panel.pack(fill="x", pady=(1, 7))
        self.paragraph(panel, title, "Subheading.TLabel", (0, 2))
        self.paragraph(panel, message, "Card.TLabel", (1, 5))
        row = ttk.Frame(panel, style="Card.TFrame")
        row.pack(fill="x")
        if action is not None:
            ttk.Button(row, text="취소", command=self.dismiss_notice, width=6).pack(side="right")
        button = ttk.Button(row, text="확인", command=action or self.dismiss_notice,
                            style="Primary.TButton", width=6)
        button.pack(side="right", padx=(0, 5))
        button.focus_set()

    def dismiss_notice(self):
        for panel in self.notice_host.winfo_children():
            panel.destroy()

    def on_focus(self, event):
        if self.form and isinstance(event.widget, tk.Widget):
            self.form.focus_visible(event.widget)

    def on_wheel(self, event):
        if self.form and str(event.widget).startswith(str(self.form)) and not isinstance(event.widget, tk.Listbox):
            self.form.canvas.yview_scroll(-1 if event.delta > 0 else 1, "units")

    def home(self):
        self.mode = "home"
        self.file_version += 1
        self.page_version += 1
        self.source = self.pre_image = None
        self.clear("PDFScanFix", "스캔 문서와 휴대폰으로 찍은 문서를 PDF로 보정합니다.")
        self.form = ScrollForm(self.screen)
        self.form.pack(fill="both", expand=True)
        choices = ttk.Frame(self.form.content, style="Card.TFrame")
        choices.pack(fill="x", padx=8, pady=(13, 7))
        for mode, (title, description) in MODES.items():
            row = ttk.Frame(choices, style="Card.TFrame", padding=(2, 7))
            row.pack(fill="x")
            ttk.Button(row, text=title, command=lambda selected=mode: self.enter(selected),
                       style="HomePrimary.TButton" if mode == "quick" else "Home.TButton").pack(fill="x")
            self.paragraph(row, description, pad=(6, 1))

    def enter(self, mode):
        self.source = self.pre_image = None
        self.pre_index = 0
        self.pending = self.editing = False
        defaults = Settings()
        self.mode, self.step, self.kind = mode, "file", "photo" if defaults.photo else "scan"
        self.zoom = 1
        self.overlay_var.set(True)
        self.name.set("")
        self.name_edited = False
        self.set_options(defaults)
        self.draw_settings()

    def set_options(self, settings):
        for key, value in asdict(settings).items():
            if key in self.values:
                self.values[key].set(value)
                continue
            var = tk.BooleanVar(master=self.root, value=value) if isinstance(value, bool) else tk.StringVar(
                master=self.root, value=value
            )
            self.option_traces[key] = var.trace_add("write", self.option_changed)
            self.values[key] = var

    def settings(self, strict=True):
        current = {key: var.get() for key, var in self.values.items()}
        if self.mode == "quick":
            return replace(Settings(), **{key: current[key] for key in QUICK_OPTIONS})
        defaults = Settings()
        for key, (lower, upper, _increment) in NUMBER_OPTIONS.items():
            try:
                value = float(current[key])
                if not lower <= value <= upper or (key in {"ocr_dpi", "x_min", "y_min"} and value != int(value)):
                    raise ValueError
                if key in EDGE_DIRECTIONS and value != round(value, 2):
                    if strict and current["edge"]:
                        raise AppError("가장자리 최대 비율은 소수점 둘째 자리까지 입력해 주세요.")
                    value = round(value, 2)
            except ValueError:
                active = current.get(SETTING_GROUPS.get(key)) if key != "ocr_dpi" else (
                    current["horizontal"] or current["vertical"] or current["edge"]
                )
                if active and strict:
                    raise AppError(f"{NUMBERS[key][0]} 값을 {lower:g}~{upper:g} 범위로 입력해 주세요.")
                value = getattr(defaults, key)
            current[key] = value
        current["output_dpi"] = int(current["output_dpi"])
        if self.mode == "wizard":
            current["photo"] = self.kind == "photo"
        settings = Settings(**current)
        return settings.regularized() if strict else settings

    def steps(self):
        if self.mode == "quick":
            photo_options = PHOTO_OPTIONS if self.values["photo"].get() else ()
            return ("file", "deskew", "horizontal", "vertical", "sharpen", "edge", "photo", *photo_options, "confirm")
        photo_questions = PHOTO_OPTIONS if self.kind == "photo" else ()
        return ("file", "name", "kind", *photo_questions, "deskew", "center", "sharpen", "edge", "quality", "confirm")

    def option_changed(self, *_args):
        if self.mode in MODES:
            self.update_pre_preview()
            self.refresh_validity()

    def name_changed(self, *_args):
        if self.mode in MODES:
            self.name_edited = True
            self.refresh_validity()

    def go(self, offset):
        if self.editing and offset > 0:
            self.step = "confirm"
        else:
            steps = self.steps()
            self.step = steps[steps.index(self.step) + offset]
        self.editing = False
        self.draw_settings()

    def draw_settings(self):
        self.clear(MODES[self.mode][0])
        step = self.step
        quick_choice = self.mode == "quick" and step in QUICK_OPTIONS
        quick_confirm = self.mode == "quick" and step == "confirm"
        if self.mode == "wizard":
            steps = self.steps()
            self.step_label = self.paragraph(self.screen, f"{steps.index(step) + 1} / {len(steps)} 단계", "Muted.TLabel")
        bottom = ttk.Frame(self.screen)
        bottom.pack(side="bottom", fill="x", pady=(9, 0))
        ttk.Button(bottom, text="취소", command=self.home).pack(side="left")
        if step != "file":
            ttk.Button(bottom, text="이전", command=lambda: self.go(-1)).pack(side="left", padx=5)
        if not quick_choice and not quick_confirm:
            final = step == "confirm"
            label = "PDF 보정 시작" if final else "확인으로 돌아가기" if self.editing else "다음"
            self.action = ttk.Button(bottom, text=label, style="Primary.TButton",
                                     command=self.start_job if final else lambda: self.go(1))
            self.action.pack(side="right")
        body = ttk.Frame(self.screen)
        body.pack(fill="both", expand=True)
        preview = self.mode == "wizard" and step in {"file", "center", "edge"}
        if preview:
            body.columnconfigure(0, weight=3, uniform="settings")
            body.columnconfigure(1, weight=2, uniform="settings")
        else:
            body.columnconfigure(0, weight=1)
        body.rowconfigure(0, weight=1)
        if quick_choice or quick_confirm:
            form = ttk.Frame(body, style="Card.TFrame", padding=(22, 16))
            form.place(relx=0.5, rely=0.42, anchor="center", width=425)
            body.bind("<Configure>", lambda e: form.place_configure(width=min(530, max(260, e.width - 20))))
        else:
            self.form = ScrollForm(body)
            self.form.grid(row=0, column=0, sticky="nsew")
            form = self.form.content
        self.paragraph(form, QUESTIONS.get(step, "보정 기능을 설정하세요"), "Subheading.TLabel", (0, 10))
        if step == "file":
            self.file_controls(form)
            if self.mode == "quick":
                self.name_controls(form)
            else:
                row = ttk.Frame(form, style="Card.TFrame")
                row.pack(fill="x", pady=(5, 0))
                if self.last is not None:
                    ttk.Button(row, text="이전 설정 불러오기", command=self.use_last).pack(side="left")
                ttk.Button(row, text="기본값 복원", command=self.restore_defaults).pack(side="left", padx=4)
        elif step == "name":
            self.name_controls(form)
        elif step == "kind":
            self.kind_controls(form)
        elif step == "confirm":
            if self.mode == "quick":
                self.quick_confirmation(form)
            else:
                self.confirm_controls(form)
        elif step == "quality":
            self.paragraph(form, "잘 모르겠다면 일반 화질을 선택하세요.")
            self.quality_controls(form)
            self.number(form, "ocr_dpi")
            self.paragraph(form, "이미지 보정과 사진 출력에 화질을 적용합니다. 중앙정렬만 하는 PDF는 벡터를 유지합니다.")
            self.detail_error = self.paragraph(form, "", "Error.TLabel")
        elif quick_choice:
            self.quick_question(form, step)
        else:
            self.feature_question(form, step)
        if preview:
            self.make_pre_preview(body)
        self.update_pre_preview()
        self.refresh_validity()

    def make_pre_preview(self, body):
        right = ttk.Frame(body)
        right.grid(row=0, column=1, padx=(9, 0), sticky="nsew")
        self.preview_view = PreviewView(right, ("원본 미리보기",), guide_change=self.drag_guide)
        self.preview_view.pack(fill="both", expand=True)
        row = ttk.Frame(right)
        row.pack(fill="x", pady=(5, 0))
        self.previous_page = ttk.Button(row, text="이전", width=5, command=lambda: self.set_page(self.pre_index - 1))
        self.previous_page.pack(side="left")
        self.page_label = ttk.Label(row, anchor="center", style="Muted.TLabel")
        self.page_label.pack(side="left", expand=True, padx=3)
        self.next_page = ttk.Button(row, text="다음", width=5, command=lambda: self.set_page(self.pre_index + 1))
        self.next_page.pack(side="right")
        if self.step == "file":
            self.drop_target(self.preview_view.canvases[0])
        else:
            caption = "파란 사각형 · 이동 기준  |  선을 끌어 이동 범위 조절" if self.step == "center" else (
                "주황 점선 · 최대 정리 범위  |  선을 끌어 방향별 비율 조절"
            )
            self.paragraph(right, caption, "Muted.TLabel", (5, 0))

    def drop_target(self, widget):
        if TkinterDnD is not None and hasattr(widget, "drop_target_register"):
            def received(event):
                self.choose_files(tuple(self.root.tk.splitlist(event.data)))
                return COPY

            widget.drop_target_register(DND_FILES)
            widget.dnd_bind("<<Drop>>", received)

    def file_controls(self, form):
        picker = ttk.Button(form, text="파일 변경" if self.source else "파일 선택", command=self.browse)
        picker.pack(anchor="w", pady=(0, 6))
        self.drop_target(picker)
        if self.pending:
            status = "파일을 확인하는 중입니다…"
        elif self.source is not None:
            status = f"{Path(self.source.paths[0]).name} · {self.source.count}페이지"
        else:
            status = "PDF 한 개나 JPG·PNG 사진을 선택해 주세요."
            if TkinterDnD is not None:
                status += " 이곳에 파일을 끌어다 놓을 수도 있어요."
        self.file_status = self.paragraph(form, status, "Card.TLabel")
        self.drop_target(self.file_status)
        if self.source and not self.source.is_pdf and self.source.count > 1:
            self.image_list = tk.Listbox(form, height=min(4, self.source.count), activestyle="dotbox",
                                         exportselection=False, highlightcolor=FOCUS, selectbackground=ACCENT)
            self.image_list.pack(fill="x", pady=(3, 5))
            for path in self.source.paths:
                self.image_list.insert("end", Path(path).name)
            self.image_list.selection_set(self.pre_index)
            self.image_list.see(self.pre_index)
            self.image_list.bind("<<ListboxSelect>>", self.on_image_selected)
            row = ttk.Frame(form, style="Card.TFrame")
            row.pack(anchor="w", pady=(0, 5))
            ttk.Button(row, text="순서 위로", command=lambda: self.move_image(-1)).pack(side="left")
            ttk.Button(row, text="순서 아래로", command=lambda: self.move_image(1)).pack(side="left", padx=5)

    def name_controls(self, form):
        if self.step != "name":
            self.paragraph(form, "저장 파일 이름", "Subheading.TLabel", (8, 4))
        row = ttk.Frame(form, style="Card.TFrame")
        row.pack(fill="x", pady=(1, 6))
        entry = ttk.Entry(row, textvariable=self.name, width=10)
        entry.pack(side="left", fill="x", expand=True)
        ttk.Label(row, text=".pdf", style="Card.TLabel").pack(side="left", padx=(5, 0))
        if self.step == "name":
            self.root.after_idle(lambda: entry.focus_set() if entry.winfo_exists() else None)
        self.name_hint = self.paragraph(form, "")
        self.paragraph(form, "같은 이름의 파일이 있으면 이름 뒤에 번호를 붙여 저장합니다.")
        self.name_error = self.paragraph(form, "", "Error.TLabel")

    def refresh_validity(self):
        if self.action is None or self.mode not in MODES:
            return
        error = ""
        if self.source:
            try:
                safe_pdf_name(self.name.get())
            except AppError as exc:
                error = str(exc)
        if self.name_hint is not None:
            self.name_hint.configure(text=self.source.saving_hint if self.source else
                                     "완성된 파일은 원본과 같은 폴더에 저장됩니다.")
        if self.name_error is not None:
            self.name_error.configure(text=error)
        valid = self.source is not None and not self.pending and not error
        if self.mode == "wizard":
            try:
                self.settings()
            except AppError as exc:
                valid = False
                if self.detail_error is not None:
                    self.detail_error.configure(text=str(exc))
            else:
                if self.detail_error is not None:
                    self.detail_error.configure(text="")
        self.action.state(["!disabled"] if valid else ["disabled"])

    def browse(self):
        selection = filedialog.askopenfilenames(parent=self.root, title="보정할 문서 선택",
                                               filetypes=[("PDF 및 사진", "*.pdf *.jpg *.jpeg *.png"),
                                                          ("PDF", "*.pdf"), ("사진", "*.jpg *.jpeg *.png")])
        if selection:
            self.choose_files(tuple(selection))

    def watch(self, future, version, field, succeed, fail):
        if self.closing or version != getattr(self, field):
            return
        if not future.done():
            self.root.after(35, self.watch, future, version, field, succeed, fail)
            return
        try:
            value = future.result()
        except Exception as exc:
            fail(exc)
        else:
            succeed(value)

    def choose_files(self, paths):
        if self.mode not in MODES or self.step != "file" or not paths:
            return
        self.file_version += 1
        self.page_version += 1
        self.pending = True
        self.file_status.configure(text="파일을 확인하는 중입니다…")
        self.refresh_validity()
        if self.file_future is not None:
            self.file_future.cancel()
        preview = self.mode == "wizard"

        def inspect():
            source = InputSource.inspect(paths)
            return source, source.preview(0) if preview else None

        self.file_future = self.pool.submit(inspect)
        self.watch(self.file_future, self.file_version, "file_version", self.files_ready, self.files_error)

    def files_ready(self, data):
        self.source, self.pre_image = data
        self.pre_index = 0
        self.pending = False
        self.default_name()
        self.draw_settings()

    def files_error(self, exc):
        self.pending = False
        self.draw_settings()
        self.notice("파일 확인", io_message(exc))
        if self.mode == "wizard" and self.source is not None and self.pre_image is None:
            self.set_page(self.pre_index, force=True)

    def default_name(self):
        self.name.set(self.source.default_name)
        self.name_edited = False

    def on_image_selected(self, _event):
        selection = self.image_list.curselection() if self.image_list is not None else ()
        if selection:
            self.set_page(selection[0])

    def move_image(self, offset):
        old, new = self.pre_index, self.pre_index + offset
        if self.pending or not 0 <= new < self.source.count:
            return
        paths = list(self.source.paths)
        paths[old], paths[new] = paths[new], paths[old]
        self.source = replace(self.source, paths=tuple(paths))
        if not self.name_edited:
            self.default_name()
        self.set_page(new, force=True)
        self.draw_settings()

    def set_page(self, index, force=False):
        if (not self.source or self.pending or not 0 <= index < self.source.count
                or (index == self.pre_index and not force)):
            return
        self.pre_index, self.pre_image = index, None
        if self.mode == "quick":
            return
        self.page_version += 1
        if self.page_future is not None:
            self.page_future.cancel()
        self.update_pre_preview()
        self.page_future = self.pool.submit(self.source.preview, index)
        self.watch(self.page_future, self.page_version, "page_version", self.page_ready,
                   lambda exc: self.notice("미리보기", io_message(exc)))

    def page_ready(self, image):
        self.pre_image = image
        self.update_pre_preview()

    def update_pre_preview(self):
        if self.mode not in MODES or self.preview_view is None:
            return
        s = self.settings(strict=False)
        guide = self.step != "file"
        center = (s.x_max / 100 if s.horizontal and guide and self.step != "edge" else 0,
                  s.y_max / 100 if s.vertical and guide and self.step != "edge" else 0)
        edges = tuple(getattr(s, key) / 100 if s.edge and self.step == "edge" else 0
                      for key in EDGE_DIRECTIONS)
        ranges = (*center, *edges)
        frame = (self.pre_image, None, None, None, ranges) if self.pre_image is not None else None
        self.preview_view.show([frame])
        count = self.source.count if self.source else 0
        self.page_label.configure(text=f"{self.pre_index + 1} / {count}" if count else "0 / 0")
        self.previous_page.state(["!disabled"] if self.pre_index else ["disabled"])
        self.next_page.state(["!disabled"] if self.pre_index + 1 < count else ["disabled"])
        if self.image_list is not None and self.image_list.curselection() != (self.pre_index,):
            self.image_list.selection_clear(0, "end")
            self.image_list.selection_set(self.pre_index)
            self.image_list.see(self.pre_index)

    def drag_guide(self, key, percent):
        if self.step not in {"center", "edge"} or key not in self.values:
            return
        lower, upper, _ = NUMBER_OPTIONS[key]
        bounded = min(upper, max(lower, percent))
        self.values[key].set(f"{bounded:.2f}")

    def kind_controls(self, form):
        self.kind_selection.set(self.kind)

        def changed():
            self.kind = self.kind_selection.get()
            self.step_label.configure(text=f"{self.steps().index(self.step) + 1} / {len(self.steps())} 단계")

        for value, label in (("scan", "스캐너로 스캔한 문서"), ("photo", "휴대폰 또는 카메라로 촬영한 문서"),
                             ("unknown", "잘 모르겠어요")):
            ttk.Radiobutton(form, text=label, value=value, variable=self.kind_selection,
                            command=changed).pack(fill="x", pady=4)
        self.paragraph(form, "촬영한 문서를 선택하면 배경, 원근, 그림자 옵션을 설정할 수 있습니다.", pad=(6, 3))

    def toggle(self, form, key):
        title, description = FEATURES[key]
        variable = self.values[key]
        row = ttk.Frame(form, style="Card.TFrame", padding=(0, 5))
        row.pack(fill="x")
        button = ttk.Button(row, width=7, command=lambda: variable.set(not variable.get()), takefocus=True)
        button.pack(side="right", padx=(6, 0))
        self.paragraph(row, title, "Subheading.TLabel", (0, 3))
        self.paragraph(row, description, pad=(0, 1))

        def sync(*_args):
            active = variable.get()
            button.configure(text="켜짐 ●" if active else "○ 꺼짐", style="On.TButton" if active else "TButton")

        trace = variable.trace_add("write", sync)
        row.bind("<Destroy>", lambda e: variable.trace_remove("write", trace) if e.widget is row else None)
        sync()

    def when_enabled(self, form, feature, build, expandable=False):
        slot = ttk.Frame(form, style="Card.TFrame")
        slot.pack(fill="x")
        inner = ttk.Frame(slot, style="Card.TFrame", padding=(8, 2))
        build(inner)
        enabled = self.values[feature]
        expanded = not expandable

        def toggle_range():
            nonlocal expanded
            expanded = not expanded
            sync()

        disclosure = ttk.Button(slot, command=toggle_range) if expandable else None

        def sync(*_args):
            if disclosure is not None:
                disclosure.configure(text="이동 범위 접기" if expanded else "이동 범위 조절")
                if enabled.get():
                    disclosure.pack(anchor="w", pady=(0, 4))
                else:
                    disclosure.pack_forget()
            if enabled.get() and expanded:
                inner.pack(fill="x", pady=(0, 6))
            else:
                inner.pack_forget()

        enabled_trace = enabled.trace_add("write", sync)

        def remove(event):
            if event.widget is slot:
                enabled.trace_remove("write", enabled_trace)

        slot.bind("<Destroy>", remove)
        sync()

    def number(self, form, key):
        label, unit = NUMBERS[key]
        lower, upper, increment = NUMBER_OPTIONS[key]
        row = ttk.Frame(form, style="Card.TFrame", padding=(0, 3))
        row.pack(fill="x")
        ttk.Label(row, text=label, style="Card.TLabel").pack(anchor="w")
        fields = ttk.Frame(row, style="Card.TFrame")
        fields.pack(fill="x")
        formatting = {"format": "%.2f"} if key in EDGE_DIRECTIONS else {}
        ttk.Spinbox(fields, from_=lower, to=upper, increment=increment, textvariable=self.values[key],
                    width=7, **formatting).pack(side="left")
        ttk.Label(fields, text=f"기본값 {getattr(Settings(), key):g}{unit}",
                  style="Hint.TLabel").pack(side="left", padx=(6, 0))

    def choice(self, form, key, label):
        self.paragraph(form, label, "Card.TLabel", (4, 2))
        ttk.Combobox(form, textvariable=self.values[key], values=CHOICE_OPTIONS[key],
                     state="readonly", width=11).pack(anchor="w")
        self.paragraph(form, f"기본값 {getattr(Settings(), key)}", pad=(3, 2))

    def quality_controls(self, form):
        var = self.values["output_dpi"]
        for dpi, (label, description) in QUALITY.items():
            ttk.Radiobutton(form, text=f"{label} · {dpi} DPI", value=dpi, variable=var).pack(fill="x")
            self.paragraph(form, description, pad=(2, 7))

    def center_controls(self, form):
        for feature, axis in (("horizontal", "x"), ("vertical", "y")):
            self.toggle(form, feature)

            def build(inner, axis=axis):
                self.number(inner, f"{axis}_max")
                self.number(inner, f"{axis}_min")

            self.when_enabled(form, feature, build, expandable=True)
        self.paragraph(form, "이동 비율을 높이면 파란 경계가 안쪽으로 들어옵니다. 실제 이동은 문서 내용을 확인한 뒤 결정됩니다.")

    def edge_controls(self, form):
        self.toggle(form, "edge")

        def build(inner):
            for direction in EDGE_DIRECTIONS:
                self.number(inner, direction)
            self.paragraph(inner, "표시 범위 안에서 안전하다고 확인된 얼룩만 제거합니다.")
            ttk.Checkbutton(inner, text="과다검출 시 설정값 그대로 자르기",
                            variable=self.values["edge_use_limit"]).pack(anchor="w", pady=(3, 2))
            self.paragraph(inner, "켜면 방향별 최대치, 끄면 최대 5% 안에서 다시 확인합니다. 글자와 도형 보호는 계속 적용됩니다.")
            self.choice(inner, "edge_strength", "가장자리 정리 강도")
            self.toggle(inner, "edge_boundary")

        self.when_enabled(form, "edge", build)

    def feature_question(self, form, step):
        example(form, step).pack(anchor="w", pady=(0, 7))
        if step == "center":
            self.center_controls(form)
        elif step == "edge":
            self.edge_controls(form)
        else:
            self.toggle(form, step)
        if step == "deskew":
            def angles(inner):
                self.number(inner, "angle_max")
                self.number(inner, "angle_min")

            self.when_enabled(form, "deskew", angles)
        if step == "sharpen":
            self.when_enabled(form, "sharpen", lambda inner: self.choice(inner, "sharpness", "선명도 강도"))
        defaults = Settings()
        enabled_text = ("좌우 켜짐 · 상하 켜짐" if step == "center"
                        else "켜짐" if getattr(defaults, step) else "꺼짐")
        self.paragraph(form, f"기본값 · {enabled_text}", pad=(6, 4))
        if step in {"deskew", "center", "edge"}:
            self.detail_error = self.paragraph(form, "", "Error.TLabel")

    def restore_defaults(self):
        defaults = Settings()
        self.kind = "photo" if defaults.photo else "scan"
        self.set_options(defaults)
        self.draw_settings()

    def use_last(self):
        self.kind = "photo" if self.last.photo else "scan"
        self.set_options(self.last)
        self.draw_settings()
        self.notice("이전 설정을 불러왔습니다", "현재 선택한 파일과 저장 이름을 사용합니다.")

    def quick_question(self, form, step):
        self.paragraph(form, FEATURES[step][1], "Card.TLabel", (1, 10))
        current = self.values[step].get()
        self.paragraph(form, "기본값 · 사용" if getattr(Settings(), step) else "기본값 · 미사용")
        choices = ttk.Frame(form, style="Card.TFrame")
        choices.pack(fill="x", pady=(3, 8))

        def select(enabled):
            self.values[step].set(enabled)
            self.go(1)

        for enabled, label in ((True, "사용"), (False, "미사용")):
            ttk.Button(choices, text=label, command=lambda value=enabled: select(value),
                       style="Primary.TButton" if current == enabled else "TButton",
                       width=10).pack(side="left", padx=(0, 7))

    def quick_confirmation(self, form):
        settings = self.settings()
        chosen = [FEATURES[key][0] for key in QUICK_OPTIONS
                  if getattr(settings, key) and (key not in PHOTO_OPTIONS or settings.photo)]
        self.paragraph(form, f"{Path(self.source.paths[0]).name} · {self.source.count}페이지", "Card.TLabel")
        self.paragraph(form, f"저장 이름 · {safe_pdf_name(self.name.get())}", "Card.TLabel")
        self.paragraph(form, f"사용 기능 · {', '.join(chosen) if chosen else '선택 없음'}", "Card.TLabel")
        self.paragraph(form, f"{QUALITY[settings.output_dpi][0]} · {self.source.saving_hint}")
        self.action = ttk.Button(form, text="확인", command=self.start_job, style="Primary.TButton", width=9)
        self.action.pack(anchor="e", pady=(5, 0))

    def confirm_controls(self, form):
        settings = self.settings()

        def edit(step):
            self.editing, self.step = True, step
            self.draw_settings()

        file_name = Path(self.source.paths[0]).name
        if not self.source.is_pdf and self.source.count > 1:
            file_name += f" 외 {self.source.count - 1}개"
        rows = [
            ("선택한 파일", f"{file_name} · {self.source.count}페이지", "file"),
            ("저장 이름", safe_pdf_name(self.name.get()), "name"),
            (FEATURES["photo"][0], "켜짐" if settings.photo_active else "꺼짐", "kind"),
        ]
        fields = [(key, key) for key in PHOTO_OPTIONS] if settings.photo else []
        fields.extend((("deskew", "deskew"), ("horizontal", "center"), ("vertical", "center"),
                       ("sharpen", "sharpen"), ("edge", "edge")))
        rows.extend((FEATURES[key][0], "켜짐" if getattr(settings, key) else "꺼짐", step) for key, step in fields)
        rows.append(("출력 화질", QUALITY[settings.output_dpi][0], "quality"))
        for label, value, step in rows:
            row = ttk.Frame(form, style="Card.TFrame")
            row.pack(fill="x", pady=3)
            ttk.Button(row, text="수정", command=lambda target=step: edit(target)).pack(side="right", padx=(5, 0))
            self.paragraph(row, f"{label} · {value}", "Card.TLabel", (7, 1))
        self.paragraph(form, self.source.saving_hint, pad=(8, 2))

    def start_job(self):
        if self.process is not None or not self.source or self.pending:
            return
        try:
            name = safe_pdf_name(self.name.get())
            settings = self.settings()
            temp = tempfile.TemporaryDirectory(prefix=".pdfscanfix-", dir=self.source.directory)
        except (AppError, OSError) as exc:
            self.notice("보정 준비", io_message(exc, saving=True))
            return
        ctx = mp.get_context("spawn")
        reader = writer = previews = process = None
        token = uuid4().hex[:12]
        try:
            reader, writer = ctx.Pipe(duplex=False)
            previews = ctx.Queue(maxsize=3)
            stop = ctx.Event()
            staging = Path(temp.name) / "result.pdf"
            job = ProcessingJob(self.source.paths, settings, str(staging))
            process = ctx.Process(target=run_worker, args=(job, writer, previews, stop, token), daemon=False)
            process.start()
        except (OSError, RuntimeError) as exc:
            for endpoint in (reader, writer):
                if endpoint is not None:
                    endpoint.close()
            if previews is not None:
                previews.close()
            temp.cleanup()
            diagnostic_log(token).error("프로세스 시작 실패 %s", exception_details(exc))
            self.notice("보정 준비", "보정 작업을 시작할 수 없습니다. 프로그램을 다시 열어 주세요.")
            return
        writer.close()
        self.process, self.reader, self.previews, self.stop = process, reader, previews, stop
        self.temp, self.staging, self.output_name, self.token = temp, staging, name, token
        self.terminal = self.cancel_at = None
        self.resume_frames_at = 0
        self.original = self.result = None
        self.photo_candidate = self.photo_applied = None
        self.page_number, self.page_sequence = 0, 0
        self.completed, self.count = 0, self.source.count
        self.reviews = {}
        self.photo_skipped = 0
        self.page_version += 1
        self.last = settings
        try:
            save_settings(settings)
        except OSError as exc:
            diagnostic_log(token).warning("설정 저장 실패 %s", exception_details(exc))
        self.show_progress()
        self.root.after(35, self.poll)

    def show_progress(self):
        self.mode = "progress"
        self.clear("문서 보정 중")
        self.overall_text = self.paragraph(self.screen, f"전체 진행 · 0 / {self.count}페이지 (0%)", "Muted.TLabel")
        self.overall = ttk.Progressbar(self.screen, maximum=100)
        self.overall.pack(fill="x", pady=(0, 7))
        self.page_text = self.paragraph(self.screen, "현재 페이지 · 준비 중", "Muted.TLabel")
        self.page_bar = ttk.Progressbar(self.screen, maximum=100)
        self.page_bar.pack(fill="x", pady=(0, 7))
        self.status = self.paragraph(self.screen, "문서 준비 중…", "Muted.TLabel")
        self.paragraph(self.screen, "현재 페이지 진행률은 완료한 처리 단계의 비율입니다.", "Muted.TLabel", (0, 6))

        bottom = ttk.Frame(self.screen)
        bottom.pack(side="bottom", fill="x", pady=(6, 0))
        self.cancel_button = ttk.Button(bottom, text="작업 취소", command=self.request_cancel)
        self.cancel_button.pack(side="right")
        row = ttk.Frame(self.screen)
        row.pack(side="bottom", fill="x", pady=(6, 1))
        self.preview_tools(row)
        legend = ttk.Frame(self.screen)
        legend.pack(side="bottom", fill="x")
        self.paragraph(legend, "초록 점선 · 외곽 후보  |  초록 실선 · 적용 외곽  |  빨간 음영 · 정리 영역",
                       "Muted.TLabel", (4, 0))
        self.preview_host = ttk.Frame(self.screen)
        self.preview_host.pack(fill="both", expand=True)
        self.preview_view = PreviewView(self.preview_host, ("원본", "보정 결과"))
        self.preview_view.pack(fill="both", expand=True)

    def preview_tools(self, parent):
        ttk.Button(parent, text="축소", command=lambda: self.change_zoom(1 / 1.3)).pack(side="left", padx=(0, 3))
        ttk.Button(parent, text="확대", command=lambda: self.change_zoom(1.3)).pack(side="left", padx=(0, 3))
        ttk.Button(parent, text="화면 맞춤", command=lambda: self.change_zoom(None)).pack(side="left", padx=(0, 4))
        ttk.Checkbutton(parent, text="범위 표시", variable=self.overlay_var, command=self.show_frames).pack(side="left")

    def change_zoom(self, factor):
        self.zoom = 1 if factor is None else min(3, max(0.65, self.zoom * factor))
        self.show_frames()

    def show_frames(self):
        if self.mode != "progress":
            return
        before = (self.original, None, self.photo_candidate, self.photo_applied, None) if self.original else None
        self.preview_view.show([before, self.result], self.zoom, self.overlay_var.get())

    def begin_page(self, number, total):
        if number <= self.page_number:
            return
        self.page_number, self.count, self.page_sequence = number, total, 0
        self.original = self.result = None
        self.photo_candidate = self.photo_applied = None
        self.page_bar.configure(value=0)
        self.page_text.configure(text=f"현재 페이지 · {number} / {total} (0%)")
        self.show_frames()

    @staticmethod
    def decode_preview(data):
        with Image.open(io.BytesIO(data)) as image:
            return image.copy()

    def event(self, packet):
        kind, *args = packet
        if kind == "begin":
            self.begin_page(*args)
        elif kind == "original" and args[0] == self.page_number:
            self.original = self.decode_preview(args[1])
            self.show_frames()
        elif kind == "frame" and args[0] == self.page_number and args[1] > self.page_sequence:
            _, self.page_sequence, image, mask, candidate, applied = args
            self.result = (self.decode_preview(image), self.decode_preview(mask) if mask else None,
                           None, None, None)
            if candidate or applied:
                self.photo_candidate, self.photo_applied = candidate, applied
            self.show_frames()
            if mask is not None and self.overlay_var.get():
                self.resume_frames_at = time.monotonic() + 2.0
        elif kind == "advance" and args[0] == self.page_number:
            self.page_bar.configure(value=args[1])
            self.page_text.configure(text=f"현재 페이지 · {self.page_number} / {self.count} ({args[1]}%)")
        elif kind == "complete_page":
            self.completed = max(self.completed, args[0])
            percent = min(99, self.completed * 100 // self.count)
            self.overall.configure(value=percent)
            self.overall_text.configure(text=f"전체 진행 · {self.completed} / {self.count}페이지 ({percent}%)")
        elif kind == "status" and self.cancel_at is None:
            self.status.configure(text=args[0])
        elif kind == "review":
            self.reviews[args[0]] = args[1]
        elif kind == "photo_skipped":
            self.photo_skipped += 1
        elif kind == "saving" and self.cancel_at is None:
            self.status.configure(text="PDF 파일 저장 중…")
            self.page_text.configure(text="현재 페이지 · 모든 페이지 반영 완료")
            self.page_bar.configure(mode="indeterminate", value=0)
            self.page_bar.start()
        elif kind in {"ready", "error", "cancelled"}:
            self.terminal = (kind, args[0] if args else None)

    def poll(self):
        if self.process is None:
            return
        now = time.monotonic()
        if self.cancel_at is None and now < self.resume_frames_at:
            self.root.after(45, self.poll)
            return
        try:
            for _ in range(12):
                if not self.reader.poll():
                    break
                self.event(self.reader.recv())
                if self.cancel_at is None and self.resume_frames_at > now:
                    self.root.after(45, self.poll)
                    return
        except (EOFError, OSError):
            pass
        if self.cancel_at is None:
            try:
                for _ in range(3):
                    self.event(self.previews.get_nowait())
            except (queue.Empty, EOFError, OSError):
                pass
        if self.process.is_alive():
            if self.cancel_at is not None and now - self.cancel_at > 2:
                self.process.terminate()
            self.root.after(45, self.poll)
            return
        # Pending terminal events can follow the child's exit by one polling cycle.
        if self.terminal is None:
            try:
                if self.reader.poll():
                    self.event(self.reader.recv())
                    self.root.after(25, self.poll)
                    return
            except (EOFError, OSError):
                pass
        self.finish_job()

    def request_cancel(self):
        if self.process is None or self.cancel_at is not None:
            return
        self.notice("작업 취소", "진행 중인 보정을 취소할까요?", self.cancel_work)

    def cancel_work(self):
        self.dismiss_notice()
        self.cancel_at = time.monotonic()
        self.stop.set()
        self.cancel_button.state(["disabled"])
        self.status.configure(text="작업을 취소하고 임시 파일을 정리하는 중…")

    def finish_job(self):
        self.process.join()
        self.process.close()
        self.process = None
        self.reader.close()
        self.previews.close()
        self.page_bar.stop()
        kind, error = self.terminal or ("error", "보정 작업이 중단되었습니다. 화질을 낮추거나 프로그램을 다시 열어 주세요.")
        published = None
        if self.cancel_at is not None:
            kind = "cancelled"
        try:
            if kind == "ready":
                published = publish_output(self.staging, self.source.directory, self.output_name)
        except (OSError, AppError) as exc:
            error = io_message(exc, saving=True)
            diagnostic_log(self.token).error("최종 파일 확정 실패 %s", exception_details(exc))
            kind = "error"
        finally:
            try:
                self.temp.cleanup()
            except OSError as exc:
                diagnostic_log(self.token).warning("임시 파일 정리 실패 %s", exception_details(exc))
        if self.closing:
            self.shutdown()
        elif published is not None:
            self.overall.configure(value=100)
            self.overall_text.configure(text=f"전체 진행 · {self.count} / {self.count}페이지 (100%)")
            self.status.configure(text="작업 완료")
            self.root.after(175, self.complete, published)
        else:
            self.home()
            if kind == "error":
                self.notice("보정 오류", error)

    def complete(self, path):
        self.mode = "complete"
        self.clear("PDF 보정 완료")
        result = ScrollForm(self.screen)
        result.pack(fill="both", expand=True)
        self.form = result
        body = result.content
        self.paragraph(body, path.name, "Subheading.TLabel", (2, 7))
        self.paragraph(body, f"{self.count}페이지 처리 완료", "Card.TLabel")
        self.paragraph(body, self.source.saving_hint)
        if self.photo_skipped:
            self.paragraph(body, f"사진 외곽 보정을 건너뛴 페이지 · {self.photo_skipped}페이지")
        if self.reviews:
            self.paragraph(body, "확인할 페이지", "Subheading.TLabel", (9, 4))
            by_reason = {}
            for page, reason in sorted(self.reviews.items()):
                by_reason.setdefault(reason, []).append(page)
            for reason, pages in by_reason.items():
                page_label = ", ".join(str(page) for page in pages[:12]) + "페이지"
                if len(pages) > 12:
                    page_label += f" 외 {len(pages) - 12}페이지"
                self.paragraph(body, f"{page_label} · {reason}", "Card.TLabel")
        actions = ttk.Frame(self.screen)
        actions.pack(fill="x", pady=(10, 0))
        state = "normal" if path.is_file() else "disabled"
        ttk.Button(actions, text="파일 열기", style="Primary.TButton", state=state,
                   command=lambda: self.open_result(path, reveal=False)).pack(side="left")
        ttk.Button(actions, text="탐색기에서 보기", state=state,
                   command=lambda: self.open_result(path, reveal=True)).pack(side="left", padx=6)
        ttk.Button(actions, text="완료", command=self.home).pack(side="right")

    def open_result(self, path, reveal):
        error_title = "탐색기에서 보기" if reveal else "파일 열기"
        error_text = (
            "결과 폴더를 열 수 없습니다. 원본 폴더에서 결과 파일을 확인해 주세요." if reveal else
            "결과 파일을 열 수 없습니다. 원본 폴더에서 결과 파일을 확인해 주세요."
        )
        if reveal:
            future = self.pool.submit(reveal_output, path)
            self.watch(future, self.file_version, "file_version", lambda _result: None,
                       lambda _exc: self.notice(error_title, error_text))
            return
        try:
            if not path.is_file():
                raise FileNotFoundError
            os.startfile(path)
        except (OSError, AttributeError):
            self.notice(error_title, error_text)

    def close(self):
        if self.process is None:
            self.shutdown()
        elif self.cancel_at is not None:
            self.closing = True
        else:
            def confirm_close():
                self.closing = True
                self.cancel_work()

            self.notice("프로그램 닫기", "현재 작업을 취소한 뒤 프로그램을 닫을까요?", confirm_close)

    def shutdown(self):
        self.closing = True
        self.pool.shutdown(wait=False, cancel_futures=True)
        # Release Tcl variables on the Tk thread while Tcl is still alive.
        self.screen.destroy()
        for key, token in self.option_traces.items():
            self.values[key].trace_remove("write", token)
        self.values.clear()
        self.name.trace_remove("write", self.name_trace)
        del self.name, self.kind_selection, self.overlay_var
        self.root.destroy()


def launch():
    if sys.platform == "win32":
        import ctypes

        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            ctypes.windll.user32.SetProcessDPIAware()
    root = TkinterDnD.Tk() if TkinterDnD is not None else tk.Tk()
    icon = Path(__file__).with_name("pdfscanfix.ico")
    if not icon.is_file():
        icon = Path(__file__).with_name("packaging") / icon.name
    if icon.is_file() and sys.platform == "win32":
        root.iconbitmap(default=str(icon))
    App(root)
    root.update_idletasks()
    root.mainloop()


if __name__ == "__main__":
    launch()
