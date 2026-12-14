"""
SecureGuard - AI-Based Smart Phishing Detection Agent

Bright, professional Tkinter interface for URL, message and email security analysis.
The presentation layer calls the existing LangGraph, email and Gmail backend functions.
"""

import csv
import ctypes
import json
import sys
import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

HISTORY_FILE = PROJECT_ROOT / "data" / "scan_history.json"
MAX_HISTORY = 200

try:
    from config import GROQ_API_KEY, MODEL_NAME, PROJECT_NAME
except Exception:
    GROQ_API_KEY = None
    MODEL_NAME = "unknown"
    PROJECT_NAME = "AI-Based Smart Phishing Detection Agent"


BG = "#F5F7FA"
WHITE = "#FFFFFF"
BLUE = "#2563EB"
BLUE_DARK = "#1D4ED8"
BLUE_LIGHT = "#EFF6FF"
GREEN = "#16A34A"
GREEN_LIGHT = "#ECFDF5"
RED = "#DC2626"
RED_LIGHT = "#FEF2F2"
ORANGE = "#D97706"
ORANGE_LIGHT = "#FFFBEB"
TEXT = "#1E293B"
SECONDARY = "#64748B"
BORDER = "#E2E8F0"
SOFT = "#F8FAFC"
FONT = "Segoe UI"


def enable_windows_dpi():
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


class ScrollFrame(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, bg=BG)
        self.canvas = tk.Canvas(self, bg=BG, highlightthickness=0)
        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.inner = tk.Frame(self.canvas, bg=BG)
        self.window = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")

        self.scrollbar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.inner.bind("<Configure>", self._inner_changed)
        self.canvas.bind("<Configure>", self._canvas_changed)
        self.canvas.bind_all("<MouseWheel>", self._mouse_wheel)

    def _inner_changed(self, _event):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _canvas_changed(self, event):
        self.canvas.itemconfigure(self.window, width=event.width)

    def _mouse_wheel(self, event):
        if self.winfo_ismapped():
            self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def scroll_to_top(self):
        self.canvas.yview_moveto(0)


class Card(tk.Frame):
    def __init__(self, parent, **kwargs):
        super().__init__(
            parent,
            bg=WHITE,
            highlightbackground=BORDER,
            highlightthickness=1,
            padx=20,
            pady=18,
            **kwargs,
        )


class PrimaryButton(tk.Button):
    def __init__(self, parent, text, command, **kwargs):
        super().__init__(
            parent,
            text=text,
            command=command,
            bg=BLUE,
            fg=WHITE,
            activebackground=BLUE_DARK,
            activeforeground=WHITE,
            relief="flat",
            bd=0,
            cursor="hand2",
            padx=18,
            pady=10,
            font=(FONT, 10, "bold"),
            **kwargs,
        )


class SecondaryButton(tk.Button):
    def __init__(self, parent, text, command, **kwargs):
        super().__init__(
            parent,
            text=text,
            command=command,
            bg=WHITE,
            fg=TEXT,
            activebackground=SOFT,
            activeforeground=TEXT,
            relief="flat",
            bd=1,
            cursor="hand2",
            padx=14,
            pady=9,
            font=(FONT, 10),
            **kwargs,
        )


class PhishingApp:
    def __init__(self, root):
        self.root = root
        self.root.title(PROJECT_NAME)
        self.root.geometry("1280x820")
        self.root.minsize(980, 680)
        self.root.configure(bg=BG)

        self.run_agent = None
        self.engine_error = None
        self.engine_ready = threading.Event()
        self.busy = False
        self.gmail_service = None
        self.gmail_messages = []
        self.gmail_current = {}
        self.current_entry = None
        self.history = self.load_history()

        self.setup_styles()
        self.build_shell()
        self.show_page("dashboard")
        self.refresh_dashboard()
        self.start_engine()

    def setup_styles(self):
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Vertical.TScrollbar", background=BORDER, troughcolor=BG, borderwidth=0)
        style.configure(
            "Correction.Treeview",
            background=WHITE,
            fieldbackground=WHITE,
            foreground=TEXT,
            rowheight=34,
            borderwidth=0,
        )
        style.configure(
            "Correction.Treeview.Heading",
            background=SOFT,
            foreground=TEXT,
            relief="flat",
            font=(FONT, 9, "bold"),
        )

    def build_shell(self):
        self.root.grid_rowconfigure(0, weight=1)
        self.root.grid_columnconfigure(1, weight=1)

        sidebar = tk.Frame(self.root, bg=WHITE, width=230, highlightbackground=BORDER, highlightthickness=1)
        sidebar.grid(row=0, column=0, sticky="ns")
        sidebar.grid_propagate(False)

        brand = tk.Frame(sidebar, bg=WHITE)
        brand.pack(fill="x", padx=22, pady=(24, 18))
        tk.Label(brand, text="SecureGuard", bg=WHITE, fg=TEXT, font=(FONT, 16, "bold")).pack(anchor="w")
        tk.Label(brand, text="Phishing Detection", bg=WHITE, fg=SECONDARY, font=(FONT, 9)).pack(anchor="w", pady=(2, 0))

        nav_label = tk.Label(sidebar, text="MAIN MENU", bg=WHITE, fg=SECONDARY, font=(FONT, 8, "bold"))
        nav_label.pack(anchor="w", padx=22, pady=(8, 6))

        self.nav_buttons = {}
        sections = (
            ("dashboard", "Dashboard"),
            ("url", "URL Checker"),
            ("message", "Message Checker"),
            ("email", "Email Security"),
            ("history", "History"),
        )
        for key, label in sections:
            button = tk.Button(
                sidebar,
                text=label,
                command=lambda k=key: self.show_page(k),
                bg=WHITE,
                fg=SECONDARY,
                activebackground=BLUE_LIGHT,
                activeforeground=BLUE,
                relief="flat",
                anchor="w",
                padx=18,
                pady=11,
                font=(FONT, 10, "bold"),
                cursor="hand2",
            )
            button.pack(fill="x", padx=10, pady=2)
            self.nav_buttons[key] = button

        status = tk.Frame(sidebar, bg=SOFT, highlightbackground=BORDER, highlightthickness=1)
        status.pack(side="bottom", fill="x", padx=14, pady=16)
        tk.Label(status, text="SYSTEM STATUS", bg=SOFT, fg=SECONDARY, font=(FONT, 8, "bold")).pack(anchor="w", padx=12, pady=(10, 4))
        self.engine_status = tk.Label(status, text="Loading...", bg=SOFT, fg=ORANGE, font=(FONT, 9, "bold"))
        self.engine_status.pack(anchor="w", padx=12, pady=(0, 10))

        main = tk.Frame(self.root, bg=BG)
        main.grid(row=0, column=1, sticky="nsew")
        main.grid_rowconfigure(1, weight=1)
        main.grid_columnconfigure(0, weight=1)

        header = tk.Frame(main, bg=WHITE, height=74, highlightbackground=BORDER, highlightthickness=1)
        header.grid(row=0, column=0, sticky="ew")
        header.grid_propagate(False)
        self.page_title = tk.Label(header, text="", bg=WHITE, fg=TEXT, font=(FONT, 16, "bold"))
        self.page_title.pack(side="left", padx=28)
        self.page_subtitle = tk.Label(header, text="", bg=WHITE, fg=SECONDARY, font=(FONT, 9))
        self.page_subtitle.pack(side="left", padx=(0, 28))

        content = tk.Frame(main, bg=BG)
        content.grid(row=1, column=0, sticky="nsew")
        content.grid_rowconfigure(0, weight=1)
        content.grid_columnconfigure(0, weight=1)

        self.frames = {}
        for key in ("dashboard", "url", "message", "email", "history"):
            scroll = ScrollFrame(content)
            scroll.grid(row=0, column=0, sticky="nsew")
            self.frames[key] = scroll

        self.build_dashboard_page()
        self.build_url_page()
        self.build_message_page()
        self.build_email_page()
        self.build_history_page()

    def show_page(self, key):
        for name, frame in self.frames.items():
            frame.grid_remove()
        self.frames[key].grid()
        self.frames[key].scroll_to_top()
        for name, button in self.nav_buttons.items():
            if name == key:
                button.configure(bg=BLUE_LIGHT, fg=BLUE)
            else:
                button.configure(bg=WHITE, fg=SECONDARY)

        titles = {
            "dashboard": ("Dashboard", "Review activity and start a security check"),
            "url": ("URL Checker", "Check whether a website address appears suspicious"),
            "message": ("Message Checker", "Analyze a text message or email message"),
            "email": ("Email Security", "Import or sign in to inspect email safely"),
            "history": ("History", "Review previous scans and corrections"),
        }
        title, subtitle = titles[key]
        self.page_title.configure(text=title)
        self.page_subtitle.configure(text=subtitle)
        if key == "dashboard":
            self.refresh_dashboard()
        elif key == "history":
            self.refresh_history()

    def page_inner(self, key):
        frame = tk.Frame(self.frames[key].inner, bg=BG)
        frame.pack(fill="both", expand=True, padx=28, pady=24)
        return frame

    def start_engine(self):
        self.engine_status.configure(text="Loading...", fg=ORANGE)

        def work():
            try:
                from src.agent.workflow import run_agent
                self.run_agent = run_agent
                self.root.after(0, lambda: self.engine_status.configure(text="Ready", fg=GREEN))
            except Exception as error:
                self.engine_error = str(error)
                self.root.after(0, lambda: self.engine_status.configure(text="Unavailable", fg=RED))
            finally:
                self.engine_ready.set()

        threading.Thread(target=work, daemon=True).start()

    # ---------------- Dashboard ----------------
    def build_dashboard_page(self):
        page = self.page_inner("dashboard")

        Card(page).pack(fill="x")
        welcome = page.winfo_children()[0]
        tk.Label(welcome, text="Welcome to SecureGuard", bg=WHITE, fg=TEXT, font=(FONT, 22, "bold")).pack(anchor="w")
        tk.Label(
            welcome,
            text="Choose a security check below. The system will show the result and explain the main reason.",
            bg=WHITE,
            fg=SECONDARY,
            font=(FONT, 10),
            justify="left",
        ).pack(anchor="w", pady=(6, 0))

        cards = tk.Frame(page, bg=BG)
        cards.pack(fill="x", pady=18)
        for index, (title, subtitle, key, color) in enumerate((
            ("URL Checker", "Check a website address", "url", BLUE),
            ("Message Checker", "Review a text message", "message", ORANGE),
            ("Email Security", "Import or read email", "email", GREEN),
            ("History", "View previous scans", "history", SECONDARY),
        )):
            card = Card(cards)
            card.grid(row=index // 2, column=index % 2, sticky="nsew", padx=(0 if index % 2 == 0 else 9, 9 if index % 2 == 0 else 0), pady=(0, 9))
            cards.grid_columnconfigure(index % 2, weight=1)
            tk.Frame(card, bg=color, height=4).pack(fill="x")
            tk.Label(card, text=title, bg=WHITE, fg=TEXT, font=(FONT, 13, "bold")).pack(anchor="w", pady=(12, 4))
            tk.Label(card, text=subtitle, bg=WHITE, fg=SECONDARY, font=(FONT, 9)).pack(anchor="w")
            SecondaryButton(card, "Open", lambda k=key: self.show_page(k)).pack(anchor="w", pady=(16, 0))

        stats = tk.Frame(page, bg=BG)
        stats.pack(fill="x", pady=(0, 18))
        self.dashboard_stats = {}
        for title, key in (("Total checks", "total"), ("Safe", "safe"), ("Danger", "danger"), ("Review", "review")):
            card = Card(stats)
            card.pack(side="left", fill="x", expand=True, padx=(0, 10))
            tk.Label(card, text=title, bg=WHITE, fg=SECONDARY, font=(FONT, 9)).pack(anchor="w")
            value = tk.Label(card, text="0", bg=WHITE, fg=TEXT, font=(FONT, 20, "bold"))
            value.pack(anchor="w", pady=(4, 0))
            self.dashboard_stats[key] = value

        recent_card = Card(page)
        recent_card.pack(fill="x")
        tk.Label(recent_card, text="Recent activity", bg=WHITE, fg=TEXT, font=(FONT, 13, "bold")).pack(anchor="w")
        self.recent_frame = tk.Frame(recent_card, bg=WHITE)
        self.recent_frame.pack(fill="x", pady=(12, 0))

    def refresh_dashboard(self):
        if not hasattr(self, "dashboard_stats"):
            return
        records = self.history
        total = len(records)
        safe = sum(1 for r in records if r.get("prediction") in ("LEGITIMATE", "LIKELY LEGITIMATE", "SAFE"))
        danger = sum(1 for r in records if r.get("prediction") in ("PHISHING", "SCAM", "SPAM", "THREAT", "EXTORTION", "FINANCIAL_SCAM"))
        review = total - safe - danger
        for key, value in (("total", total), ("safe", safe), ("danger", danger), ("review", review)):
            self.dashboard_stats[key].configure(text=str(value))

        for child in self.recent_frame.winfo_children():
            child.destroy()
        if not records:
            tk.Label(self.recent_frame, text="No scans yet. Start with URL, Message or Email Security.", bg=WHITE, fg=SECONDARY, font=(FONT, 10)).pack(anchor="w")
            return
        for entry in records[:5]:
            row = tk.Frame(self.recent_frame, bg=WHITE)
            row.pack(fill="x", pady=4)
            prediction = str(entry.get("prediction", "UNKNOWN"))
            color = result_color(prediction)
            tk.Label(row, text=entry.get("time", ""), bg=WHITE, fg=SECONDARY, width=18, anchor="w", font=(FONT, 9)).pack(side="left")
            tk.Label(row, text=entry.get("type", "").title(), bg=WHITE, fg=TEXT, width=12, anchor="w", font=(FONT, 9, "bold")).pack(side="left")
            tk.Label(row, text=prediction.replace("_", " "), bg=WHITE, fg=color, width=18, anchor="w", font=(FONT, 9, "bold")).pack(side="left")
            text = str(entry.get("input", "")).replace("\r", " ").replace("\n", " ")
            if len(text) > 72:
                text = text[:72] + "..."
            tk.Label(row, text=text, bg=WHITE, fg=SECONDARY, anchor="w", font=(FONT, 9)).pack(side="left", fill="x", expand=True)

    # ---------------- URL Checker ----------------
    def build_url_page(self):
        page = self.page_inner("url")
        card = Card(page)
        card.pack(fill="x")
        tk.Label(card, text="Enter a website address", bg=WHITE, fg=TEXT, font=(FONT, 12, "bold")).pack(anchor="w")
        self.url_input = tk.Entry(card, bg=SOFT, fg=TEXT, relief="flat", insertbackground=TEXT, font=(FONT, 11))
        self.url_input.pack(fill="x", ipady=10, pady=(8, 12))
        actions = tk.Frame(card, bg=WHITE)
        actions.pack(fill="x")
        PrimaryButton(actions, "Analyze URL", self.analyze_url).pack(side="left")
        SecondaryButton(actions, "Clear", self.clear_url).pack(side="left", padx=(8, 0))

        self.url_result_card = Card(page)
        self.url_result_card.pack(fill="x", pady=(16, 0))
        self.url_result_title = tk.Label(self.url_result_card, text="RESULT", bg=WHITE, fg=SECONDARY, font=(FONT, 9, "bold"))
        self.url_result_title.pack(anchor="w")
        self.url_result_name = tk.Label(self.url_result_card, text="Waiting for analysis", bg=WHITE, fg=TEXT, font=(FONT, 20, "bold"))
        self.url_result_name.pack(anchor="w", pady=(8, 4))
        self.url_result_text = tk.Label(self.url_result_card, text="Enter an address and select Analyze URL.", bg=WHITE, fg=SECONDARY, font=(FONT, 10), justify="left", wraplength=850)
        self.url_result_text.pack(anchor="w")
        self.url_result_details = tk.Label(self.url_result_card, text="", bg=WHITE, fg=TEXT, font=(FONT, 9), justify="left", wraplength=850)
        self.url_result_details.pack(anchor="w", pady=(10, 0))
        correction_actions = tk.Frame(self.url_result_card, bg=WHITE)
        correction_actions.pack(anchor="w", pady=(12, 0))
        for label in ("YES", "NO", "REVIEW"):
            SecondaryButton(correction_actions, "Correct: " + label, lambda value=label: self.record_correction(value)).pack(
                side="left", padx=(0, 8)
            )

    def analyze_url(self):
        text = self.url_input.get().strip()
        if not text:
            messagebox.showwarning("Website required", "Enter a website address first.")
            return
        self.run_backend(text, "url")

    def clear_url(self):
        self.url_input.delete(0, "end")
        self.set_url_result("Waiting for analysis", "Enter an address and select Analyze URL.", "", SECONDARY)

    def set_url_result(self, name, explanation, details, color):
        self.url_result_name.configure(text=name, fg=color)
        self.url_result_text.configure(text=explanation)
        self.url_result_details.configure(text=details)

    # ---------------- Message Checker ----------------
    def build_message_page(self):
        page = self.page_inner("message")
        card = Card(page)
        card.pack(fill="x")
        tk.Label(card, text="Enter the message text", bg=WHITE, fg=TEXT, font=(FONT, 12, "bold")).pack(anchor="w")
        self.message_input = tk.Text(card, bg=SOFT, fg=TEXT, relief="flat", font=(FONT, 11), wrap="word", height=7, padx=12, pady=12)
        self.message_input.pack(fill="x", pady=(8, 12))
        actions = tk.Frame(card, bg=WHITE)
        actions.pack(fill="x")
        PrimaryButton(actions, "Analyze Message", self.analyze_message).pack(side="left")
        SecondaryButton(actions, "Clear", self.clear_message).pack(side="left", padx=(8, 0))

        self.message_result_card = Card(page)
        self.message_result_card.pack(fill="x", pady=(16, 0))
        tk.Label(self.message_result_card, text="RESULT", bg=WHITE, fg=SECONDARY, font=(FONT, 9, "bold")).pack(anchor="w")
        self.message_result_name = tk.Label(self.message_result_card, text="Waiting for analysis", bg=WHITE, fg=TEXT, font=(FONT, 20, "bold"))
        self.message_result_name.pack(anchor="w", pady=(8, 4))
        self.message_result_text = tk.Label(self.message_result_card, text="Enter message text and select Analyze Message.", bg=WHITE, fg=SECONDARY, font=(FONT, 10), justify="left", wraplength=850)
        self.message_result_text.pack(anchor="w")
        self.message_result_details = tk.Label(self.message_result_card, text="", bg=WHITE, fg=TEXT, font=(FONT, 9), justify="left", wraplength=850)
        self.message_result_details.pack(anchor="w", pady=(10, 0))
        correction_actions = tk.Frame(self.message_result_card, bg=WHITE)
        correction_actions.pack(anchor="w", pady=(12, 0))
        for label in ("YES", "NO", "REVIEW"):
            SecondaryButton(correction_actions, "Correct: " + label, lambda value=label: self.record_correction(value)).pack(
                side="left", padx=(0, 8)
            )

    def analyze_message(self):
        text = self.message_input.get("1.0", "end-1c").strip()
        if not text:
            messagebox.showwarning("Message required", "Enter message text first.")
            return
        self.run_backend(text, "message")

    def clear_message(self):
        self.message_input.delete("1.0", "end")
        self.set_message_result("Waiting for analysis", "Enter message text and select Analyze Message.", "", SECONDARY)

    def set_message_result(self, name, explanation, details, color):
        self.message_result_name.configure(text=name, fg=color)
        self.message_result_text.configure(text=explanation)
        self.message_result_details.configure(text=details)

    # ---------------- Email Security ----------------
    def build_email_page(self):
        page = self.page_inner("email")

        top = tk.Frame(page, bg=BG)
        top.pack(fill="x")
        import_card = Card(top)
        import_card.pack(side="left", fill="both", expand=True, padx=(0, 8))
        tk.Label(import_card, text="Import an email", bg=WHITE, fg=TEXT, font=(FONT, 12, "bold")).pack(anchor="w")
        tk.Label(import_card, text="Open a .eml file from this computer.", bg=WHITE, fg=SECONDARY, font=(FONT, 9)).pack(anchor="w", pady=(4, 10))
        SecondaryButton(import_card, "Choose Email File", self.open_email_file).pack(anchor="w")

        gmail_card = Card(top)
        gmail_card.pack(side="left", fill="both", expand=True, padx=(8, 0))
        tk.Label(gmail_card, text="Read Gmail", bg=WHITE, fg=TEXT, font=(FONT, 12, "bold")).pack(anchor="w")
        self.gmail_status = tk.Label(gmail_card, text="Not signed in", bg=WHITE, fg=SECONDARY, font=(FONT, 9))
        self.gmail_status.pack(anchor="w", pady=(4, 10))
        gmail_actions = tk.Frame(gmail_card, bg=WHITE)
        gmail_actions.pack(fill="x")
        PrimaryButton(gmail_actions, "Sign in", self.gmail_sign_in).pack(side="left")
        self.gmail_load_button = SecondaryButton(gmail_actions, "Load Recent", self.gmail_load_recent)
        self.gmail_load_button.configure(state="disabled")
        self.gmail_load_button.pack(side="left", padx=(8, 0))

        body = tk.Frame(page, bg=BG)
        body.pack(fill="both", expand=True, pady=(16, 0))

        left = Card(body)
        left.pack(side="left", fill="both", expand=True, padx=(0, 8))
        tk.Label(left, text="Email details", bg=WHITE, fg=TEXT, font=(FONT, 12, "bold")).pack(anchor="w")
        self.gmail_list = tk.Listbox(left, bg=SOFT, fg=TEXT, relief="flat", font=(FONT, 9), height=8)
        self.gmail_list.pack(fill="x", pady=(8, 10))
        self.email_from = tk.Label(left, text="Sender: —", bg=WHITE, fg=SECONDARY, font=(FONT, 9), anchor="w")
        self.email_from.pack(fill="x", pady=2)
        self.email_subject = tk.Label(left, text="Subject: —", bg=WHITE, fg=SECONDARY, font=(FONT, 9), anchor="w")
        self.email_subject.pack(fill="x", pady=2)
        self.email_body = tk.Text(left, bg=SOFT, fg=TEXT, relief="flat", font=(FONT, 9), height=10, wrap="word")
        self.email_body.pack(fill="both", expand=True, pady=(10, 0))

        right = Card(body)
        right.pack(side="left", fill="both", expand=True, padx=(8, 0))
        tk.Label(right, text="Recommendation", bg=WHITE, fg=SECONDARY, font=(FONT, 9, "bold")).pack(anchor="w")
        self.email_recommendation = tk.Label(right, text="REVIEW", bg=ORANGE_LIGHT, fg=ORANGE, font=(FONT, 18, "bold"), padx=14, pady=8)
        self.email_recommendation.pack(anchor="w", pady=(8, 10))
        self.email_result_text = tk.Label(right, text="Import or select an email to begin.", bg=WHITE, fg=SECONDARY, font=(FONT, 10), justify="left", wraplength=410)
        self.email_result_text.pack(anchor="w")
        self.email_indicators = tk.Label(right, text="", bg=WHITE, fg=TEXT, font=(FONT, 9), justify="left", wraplength=410)
        self.email_indicators.pack(anchor="w", pady=(10, 10))

        actions = tk.Frame(right, bg=WHITE)
        actions.pack(fill="x")
        PrimaryButton(actions, "Analyze Selected", self.analyze_selected_email).pack(side="left")
        SecondaryButton(actions, "Draft Reply", self.draft_email_reply).pack(side="left", padx=(8, 0))
        correction_actions = tk.Frame(right, bg=WHITE)
        correction_actions.pack(fill="x", pady=(10, 0))
        for label in ("YES", "NO", "REVIEW"):
            SecondaryButton(correction_actions, "Correct: " + label, lambda value=label: self.record_correction(value)).pack(
                side="left", padx=(0, 8)
            )

        draft_card = Card(right)
        draft_card.pack(fill="x", pady=(12, 0))
        tk.Label(draft_card, text="Reply draft", bg=WHITE, fg=TEXT, font=(FONT, 11, "bold")).pack(anchor="w")
        self.reply_draft = tk.Text(draft_card, bg=SOFT, fg=TEXT, relief="flat", font=(FONT, 9), height=7, wrap="word")
        self.reply_draft.pack(fill="x", pady=(8, 8))
        SecondaryButton(draft_card, "Copy Draft", self.copy_reply_draft).pack(anchor="w")

    def open_email_file(self):
        path = filedialog.askopenfilename(
            title="Choose an email file",
            filetypes=[("Email files", "*.eml"), ("Text files", "*.txt"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            raw = Path(path).read_bytes()
            text = raw.decode("utf-8", errors="replace")
            self.gmail_current = {"raw": raw, "text": text}
            self.gmail_list.delete(0, "end")
            self.gmail_list.insert("end", Path(path).name)
            self.gmail_list.selection_set(0)
            self.show_email_details(text)
        except OSError as error:
            messagebox.showerror("Cannot open email", str(error))

    def show_email_details(self, text):
        try:
            from src.email_security.email_parser import parse_email_bytes
            parsed = parse_email_bytes(text.encode("utf-8", errors="replace"))
            sender = parsed.get("from_address") or "(sender unavailable)"
            subject = parsed.get("subject") or "(no subject)"
            body = parsed.get("body") or ""
        except Exception:
            sender, subject, body = "(sender unavailable)", "(no subject)", text[:10000]
        self.email_from.configure(text="Sender: " + sender)
        self.email_subject.configure(text="Subject: " + subject)
        self.email_body.delete("1.0", "end")
        self.email_body.insert("1.0", body)

    def gmail_sign_in(self):
        def work():
            try:
                from src.email_security.gmail_oauth import authenticate
                result = authenticate(open_browser=True)
                self.root.after(0, lambda: self.finish_gmail_signin(result))
            except Exception as error:
                self.root.after(0, lambda: messagebox.showerror("Gmail sign-in failed", str(error)))
        threading.Thread(target=work, daemon=True).start()

    def finish_gmail_signin(self, result):
        status = result.get("status")
        if status == "connected":
            self.gmail_service = result.get("service")
            self.gmail_status.configure(text="Signed in with read-only Gmail access", fg=GREEN)
            self.gmail_load_button.configure(state="normal")
        elif status == "missing_credentials":
            self.gmail_status.configure(text="OAuth credentials missing", fg=RED)
            messagebox.showwarning("Gmail setup required", "Place your OAuth client file at:\ndata/gmail_credentials.json")
        else:
            self.gmail_status.configure(text="Sign-in unavailable", fg=RED)
            messagebox.showerror("Gmail sign-in failed", result.get("error", "The sign-in could not be completed"))

    def gmail_load_recent(self):
        if self.gmail_service is None:
            messagebox.showwarning("Gmail required", "Sign in to Gmail before loading messages.")
            return

        def work():
            try:
                from src.email_security.gmail_oauth import list_message_ids
                ids = list_message_ids(self.gmail_service, max_results=20)
                self.root.after(0, lambda: self.show_gmail_ids(ids))
            except Exception as error:
                self.root.after(0, lambda: messagebox.showerror("Cannot load Gmail", str(error)))
        threading.Thread(target=work, daemon=True).start()

    def show_gmail_ids(self, ids):
        self.gmail_current = {}
        self.gmail_messages = ids
        self.gmail_list.delete(0, "end")
        if not ids:
            self.gmail_list.insert("end", "No recent messages")
        else:
            for index, message_id in enumerate(ids, start=1):
                self.gmail_list.insert("end", "Gmail message " + str(index))

    def analyze_selected_email(self):
        if getattr(self, "gmail_current", {}).get("text"):
            text = self.gmail_current["text"]
        elif self.gmail_messages:
            selection = self.gmail_list.curselection()
            index = selection[0] if selection else 0
            if index >= len(self.gmail_messages):
                messagebox.showwarning("Email required", "Select a Gmail message first.")
                return

            def work():
                try:
                    from src.email_security.gmail_oauth import fetch_raw_message
                    raw = fetch_raw_message(self.gmail_service, self.gmail_messages[index])
                    text = raw.decode("utf-8", errors="replace")
                    self.gmail_current = {"raw": raw, "text": text}
                    self.root.after(0, lambda: self.finish_gmail_email(text))
                except Exception as error:
                    self.root.after(0, lambda: messagebox.showerror("Cannot read email", str(error)))
            threading.Thread(target=work, daemon=True).start()
            return
        else:
            messagebox.showwarning("Email required", "Choose an .eml file or load a Gmail message.")
            return
        self.run_backend(text, "email")

    def finish_gmail_email(self, text):
        self.show_email_details(text)
        self.run_backend(text, "email")

    def draft_email_reply(self):
        if self.current_entry is None or self.current_entry.get("type") != "email":
            messagebox.showinfo("Reply draft unavailable", "Choose an analyzed legitimate email first.")
            return
        if self.current_entry.get("reply_recommendation", {}).get("decision") != "YES":
            messagebox.showinfo("Reply draft unavailable", "Reply drafts are generated only for legitimate emails.")
            return

        def work():
            try:
                from src.agent.groq_explainer import generate_reply_draft
                result = generate_reply_draft(
                    {
                        "label": self.current_entry.get("prediction"),
                        "reply_recommendation": self.current_entry.get("reply_recommendation"),
                    },
                    self.current_entry.get("input", ""),
                    reply_intent="Reply politely and address the email clearly.",
                    tone="professional",
                )
                self.root.after(0, lambda: self.finish_reply_draft(result))
            except Exception as error:
                self.root.after(0, lambda: messagebox.showerror("Reply draft failed", str(error)))
        threading.Thread(target=work, daemon=True).start()

    def finish_reply_draft(self, result):
        self.reply_draft.delete("1.0", "end")
        if result.get("status") == "draft":
            self.reply_draft.insert("1.0", result.get("draft", ""))
        elif result.get("reason") == "missing_groq_api_key":
            messagebox.showwarning("Groq not configured", "Set GROQ_API_KEY in the .env file.")
        else:
            messagebox.showinfo("Reply draft unavailable", "No draft was generated.")

    def copy_reply_draft(self):
        text = self.reply_draft.get("1.0", "end-1c").strip()
        if not text:
            messagebox.showinfo("Nothing to copy", "Generate a reply draft first.")
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        messagebox.showinfo("Copied", "Reply draft copied.")

    # ---------------- History ----------------
    def build_history_page(self):
        page = self.page_inner("history")
        toolbar = tk.Frame(page, bg=BG)
        toolbar.pack(fill="x", pady=(0, 12))
        SecondaryButton(toolbar, "Clear History", self.clear_history).pack(side="left")
        SecondaryButton(toolbar, "Export CSV", self.export_history).pack(side="left", padx=(8, 0))
        SecondaryButton(toolbar, "Export Approved Corrections", self.export_approved_corrections).pack(side="left", padx=(8, 0))

        card = Card(page)
        card.pack(fill="x")
        tk.Label(card, text="Scan history", bg=WHITE, fg=TEXT, font=(FONT, 12, "bold")).pack(anchor="w")

        columns = ("date", "type", "prediction", "risk")
        self.history_table = ttk.Treeview(card, columns=columns, show="headings", height=12, style="Correction.Treeview")
        headings = {"date": "Date", "type": "Type", "prediction": "Result", "risk": "Risk"}
        widths = {"date": 180, "type": 100, "prediction": 180, "risk": 80}
        for column in columns:
            self.history_table.heading(column, text=headings[column])
            self.history_table.column(column, width=widths[column], anchor="w")
        self.history_table.pack(fill="x", pady=(10, 10))
        self.history_table.bind("<Double-1>", self.view_history_item)

        correction_card = Card(page)
        correction_card.pack(fill="x", pady=(16, 0))
        tk.Label(correction_card, text="Corrections awaiting review", bg=WHITE, fg=TEXT, font=(FONT, 12, "bold")).pack(anchor="w")
        correction_columns = ("status", "type", "corrected", "original")
        self.correction_table = ttk.Treeview(correction_card, columns=correction_columns, show="headings", height=8, style="Correction.Treeview")
        correction_headings = {"status": "Status", "type": "Type", "corrected": "Correction", "original": "Original"}
        for column in correction_columns:
            self.correction_table.heading(column, text=correction_headings[column])
            self.correction_table.column(column, width=220, anchor="w")
        self.correction_table.pack(fill="x", pady=(10, 10))
        correction_actions = tk.Frame(correction_card, bg=WHITE)
        correction_actions.pack(fill="x")
        SecondaryButton(correction_actions, "Approve", lambda: self.update_correction("approved")).pack(side="left")
        SecondaryButton(correction_actions, "Reject", lambda: self.update_correction("rejected")).pack(side="left", padx=(8, 0))

    def refresh_history(self):
        if not hasattr(self, "history_table"):
            return
        for item in self.history_table.get_children():
            self.history_table.delete(item)
        for entry in self.history:
            risk = entry.get("score")
            risk_text = "{}%".format(risk) if risk not in (None, "") else "—"
            self.history_table.insert("", "end", iid=str(entry.get("id")), values=(
                entry.get("time", ""),
                str(entry.get("type", "")).title(),
                str(entry.get("prediction", "UNKNOWN")).replace("_", " "),
                risk_text,
            ), tags=(str(entry.get("prediction", "")),))
        self.refresh_corrections()

    def refresh_corrections(self):
        if not hasattr(self, "correction_table"):
            return
        from src.learning.correction_store import load
        for item in self.correction_table.get_children():
            self.correction_table.delete(item)
        self.correction_records = load()
        for record in self.correction_records:
            self.correction_table.insert("", "end", iid=record["id"], values=(
                record.get("status", "pending").title(),
                str(record.get("input_type", "")).title(),
                record.get("corrected_label", ""),
                record.get("original_prediction", ""),
            ))

    def view_history_item(self, _event):
        selection = self.history_table.selection()
        if not selection:
            return
        entry = next((item for item in self.history if str(item.get("id")) == selection[0]), None)
        if entry is None:
            return
        self.current_entry = entry
        self.show_result_entry(entry)

    def clear_history(self):
        if not self.history:
            return
        if messagebox.askyesno("Clear history", "Remove all saved scans?"):
            self.history = []
            self.save_history()
            self.refresh_history()
            self.refresh_dashboard()

    def export_history(self):
        if not self.history:
            messagebox.showinfo("No history", "There are no scans to export.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV file", "*.csv")])
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.writer(handle)
            writer.writerow(["Date", "Type", "Prediction", "Risk", "Input"])
            for entry in self.history:
                writer.writerow([
                    entry.get("time"),
                    entry.get("type"),
                    entry.get("prediction"),
                    entry.get("score"),
                    entry.get("input"),
                ])
        messagebox.showinfo("Export complete", "Scan history exported.")

    def export_approved_corrections(self):
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV file", "*.csv")])
        if not path:
            return
        try:
            from src.learning.correction_store import export_approved_csv
            count = export_approved_csv(path)
            messagebox.showinfo("Export complete", "{} approved correction(s) exported.".format(count))
        except Exception as error:
            messagebox.showerror("Export failed", str(error))

    def update_correction(self, status):
        selection = self.correction_table.selection()
        if not selection:
            messagebox.showinfo("Select a correction", "Choose one row first.")
            return
        if status == "approved" and not messagebox.askyesno("Approve correction", "Approve this correction for controlled learning/export?"):
            return
        try:
            from src.learning.correction_store import set_status
            set_status(selection[0], status, approved_by="gui-user")
            self.refresh_corrections()
            messagebox.showinfo("Correction updated", "Correction status changed to " + status + ".")
        except Exception as error:
            messagebox.showerror("Could not update correction", str(error))

    # ---------------- Backend and Results ----------------
    def record_correction(self, corrected_label):
        if self.current_entry is None:
            messagebox.showinfo("Correction unavailable", "Analyze this content before recording a correction.")
            return
        try:
            from src.learning.correction_store import record_correction
            record_correction(
                input_text=self.current_entry.get("input", ""),
                input_type=self.current_entry.get("type", "unknown"),
                original_prediction=self.current_entry.get("prediction", "UNKNOWN"),
                corrected_label=corrected_label,
                original_risk_score=self.current_entry.get("score"),
                evidence={
                    "indicators": self.current_entry.get("indicators", []),
                    "reply_recommendation": self.current_entry.get("reply_recommendation"),
                },
            )
            messagebox.showinfo("Correction saved", "The correction is pending review. It will not retrain a model automatically.")
            self.refresh_history()
        except Exception as error:
            messagebox.showerror("Could not save correction", str(error))

    def run_backend(self, text, input_type):
        if self.busy:
            return
        self.busy = True
        self.root.config(cursor="watch")

        def work():
            try:
                self.engine_ready.wait(timeout=240)
                if self.engine_error:
                    raise RuntimeError("AI engine failed to load: " + self.engine_error)
                if self.run_agent is None:
                    raise RuntimeError("AI engine is not available.")
                result = self.run_agent(text)
                self.root.after(0, lambda: self.finish_analysis(result, text, input_type))
            except Exception as error:
                message = str(error) or error.__class__.__name__
                self.root.after(0, lambda: self.finish_error(message))

        threading.Thread(target=work, daemon=True).start()

    def finish_analysis(self, result, original, input_type):
        detection = result.get("detection") or {}
        explanation = result.get("explanation") or "AI explanation is unavailable."
        category = detection.get("category")
        is_email = input_type == "email" or category == "EMAIL"
        prediction = detection.get("label") if is_email else detection.get("prediction", "UNKNOWN")
        score = detection.get("risk_score", 0)
        entry = {
            "id": time_ns(),
            "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "type": "email" if is_email else input_type,
            "input": detection.get("url") or detection.get("message") or original,
            "prediction": prediction,
            "score": score,
            "indicators": list(detection.get("indicators", [])),
            "explanation": explanation,
            "reply_recommendation": detection.get("reply_recommendation"),
        }
        self.history.insert(0, entry)
        del self.history[MAX_HISTORY:]
        self.save_history()
        self.busy = False
        self.root.config(cursor="")
        self.current_entry = entry
        self.show_result_entry(entry)
        self.refresh_dashboard()
        self.refresh_history()

    def finish_error(self, message):
        self.busy = False
        self.root.config(cursor="")
        messagebox.showerror("Analysis could not be completed", message)

    def show_result_entry(self, entry):
        prediction = str(entry.get("prediction", "UNKNOWN")).upper()
        score = entry.get("score", 0)
        try:
            score_text = "{:.0f}% risk".format(float(score))
        except (TypeError, ValueError):
            score_text = "Risk not available"
        indicators = entry.get("indicators", [])
        details = "\n".join("- " + str(item) for item in indicators[:8]) or "No security indicators were returned."
        explanation = result_explanation(prediction)

        if entry.get("type") == "url":
            if prediction == "UNAVAILABLE":
                name = "UNAVAILABLE"
            else:
                name = "SAFE" if prediction in ("LEGITIMATE", "LIKELY LEGITIMATE") else ("PHISHING" if prediction == "PHISHING" else "REVIEW")
            self.set_url_result(name + "  •  " + score_text, explanation, details, result_color(name))
            self.show_page("url")
        elif entry.get("type") == "message":
            if prediction == "UNAVAILABLE":
                name = "UNAVAILABLE"
            else:
                name = "SAFE" if prediction in ("LIKELY LEGITIMATE", "LEGITIMATE") else ("SCAM" if prediction in ("SCAM", "SPAM") else "REVIEW")
            self.set_message_result(name + "  •  " + score_text, explanation, details, result_color(name))
            self.show_page("message")
        else:
            recommendation = entry.get("reply_recommendation", {}).get("decision")
            name = recommendation or ("YES" if prediction == "LEGITIMATE" else ("NO" if prediction in ("PHISHING", "SPAM") else "REVIEW"))
            self.email_recommendation.configure(
                text=name,
                bg=YES_BG(name),
                fg=result_color(name),
            )
            self.email_result_text.configure(text=explanation)
            self.email_indicators.configure(text=details)
            self.show_page("email")

    def load_history(self):
        try:
            data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except (OSError, json.JSONDecodeError):
            return []

    def save_history(self):
        try:
            HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
            HISTORY_FILE.write_text(json.dumps(self.history, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError:
            pass


def time_ns():
    return datetime.now().strftime("%Y%m%d%H%M%S") + "-" + str(datetime.now().microsecond)


def result_color(name):
    name = str(name).upper()
    if name == "UNAVAILABLE":
        return ORANGE
    if name in ("SAFE", "YES", "LEGITIMATE", "LIKELY LEGITIMATE"):
        return GREEN
    if name in ("PHISHING", "SCAM", "SPAM", "NO", "THREAT", "EXTORTION", "FINANCIAL_SCAM"):
        return RED
    return ORANGE


def YES_BG(name):
    name = str(name).upper()
    if name in ("YES", "SAFE"):
        return GREEN_LIGHT
    if name in ("NO", "PHISHING", "SCAM", "SPAM"):
        return RED_LIGHT
    return ORANGE_LIGHT


def result_explanation(prediction):
    prediction = str(prediction).upper()
    if prediction in ("SAFE", "YES", "LEGITIMATE", "LIKELY LEGITIMATE"):
        return "This content appears legitimate based on the available security checks."
    if prediction in ("PHISHING", "SCAM", "SPAM", "NO"):
        return "This content contains suspicious indicators. Do not open links or share personal information."
    return "The system cannot confidently determine whether this content is safe. Manual verification is recommended."


def main():
    enable_windows_dpi()
    root = tk.Tk()
    PhishingApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
