import ast
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


APP_FILE = PROJECT_ROOT / "gui" / "app.py"


def load_app_module():
    namespace = {
        "__name__": "gui.app.test",
        "__file__": str(APP_FILE),
    }
    source = APP_FILE.read_text(encoding="utf-8")
    exec(compile(source, str(APP_FILE), "exec"), namespace)
    return namespace


def test_gui_light_theme_palette():
    namespace = load_app_module()
    assert namespace["BG"] == "#F5F7FA"
    assert namespace["WHITE"] == "#FFFFFF"
    assert namespace["BLUE"] == "#2563EB"
    assert namespace["GREEN"] == "#16A34A"
    assert namespace["RED"] == "#DC2626"
    assert namespace["ORANGE"] == "#D97706"


def test_gui_has_all_required_pages():
    namespace = load_app_module()
    app_class = namespace["PhishingApp"]
    source = APP_FILE.read_text(encoding="utf-8")
    tree = ast.parse(source)
    methods = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
    }
    assert "build_dashboard_page" in methods
    assert "build_url_page" in methods
    assert "build_message_page" in methods
    assert "build_email_page" in methods
    assert "build_history_page" in methods


def test_gui_preserves_backend_connections():
    source = APP_FILE.read_text(encoding="utf-8")
    assert "src.agent.workflow" in source
    assert "src.email_security.gmail_oauth" in source
    assert "generate_reply_draft" in source
    assert "src.learning.correction_store" in source
    assert "run_backend" in source


def test_dark_theme_is_removed():
    source = APP_FILE.read_text(encoding="utf-8").lower()
    assert "#0a1020" not in source
    assert "#121b30" not in source
    assert "#22d3ee" not in source


def test_gui_unavailable_predictions_are_not_mapped_to_safe():
    namespace = load_app_module()
    source = APP_FILE.read_text(encoding="utf-8")
    assert source.count('name = "UNAVAILABLE"') >= 2
    assert 'score_text = "Risk not available"' in source
    assert namespace["result_color"]("UNAVAILABLE") == namespace["ORANGE"]


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print("PASS", name)
        except Exception as error:
            failed += 1
            print("FAIL", name, "->", type(error).__name__, error)
    raise SystemExit(1 if failed else 0)
