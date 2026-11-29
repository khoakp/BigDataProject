"""The Streamlit entrypoint now opens the GOAL 04 research application."""
import unittest
from pathlib import Path

from src.app.goal04_live import available

try:
    from streamlit.testing.v1 import AppTest
except ImportError:
    AppTest = None


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(AppTest is not None, "Streamlit unavailable")
class Goal05StreamlitAppTest(unittest.TestCase):
    def test_shared_navigation_mode_default_and_cold_fallback(self):
        app = AppTest.from_file(str(ROOT / "src/app/streamlit_app.py"),
                                default_timeout=180).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(app.title[0].value, "Overview")
        self.assertEqual(len(app.sidebar.button), 5)
        app.sidebar.radio[0].set_value("User Mode").run()
        self.assertEqual(app.title[0].value, "Recommendations")
        self.assertFalse(app.exception)
        if available()[0]:
            self.assertEqual(app.session_state["mg_rank_view"], "Danh sách phim")
            self.assertEqual(app.session_state["mg_strategy"], "S1")
            self.assertFalse(app.warning)
            next(item for item in app.text_input if item.label.startswith("Tìm tên")).set_value("318").run()
            self.assertFalse(app.exception)
            self.assertEqual(next(item for item in app.selectbox if item.label.startswith("Chi tiết phim")).value, 318)
            self.assertFalse(app.exception)
            next(item for item in app.text_input if item.label.startswith("Tìm tên")).set_value("").run()
            next(item for item in app.selectbox if item.label == "Lọc thể loại").set_value("Comedy").run()
            self.assertFalse(app.exception)
            self.assertTrue(next(item for item in app.selectbox if item.label.startswith("Chi tiết phim")).options)
            app.toggle[0].set_value(True).run()
            self.assertFalse(app.exception)
            self.assertTrue(any("S2" in item.value for item in app.info))
        else:
            self.assertTrue(app.warning)
        app.sidebar.radio[0].set_value("Research Mode").run()
        self.assertEqual(app.title[0].value, "Overview")
        self.assertFalse(app.exception)
        next(item for item in app.sidebar.button if item.label == "Recommendations").click().run()
        self.assertEqual(app.session_state["mg_rank_view"], "So sánh S0/S1/S2")
        next(item for item in app.sidebar.button if item.label == "Graph Explorer").click().run()
        next(item for item in app.sidebar.button if item.label == "Recommendations").click().run()
        self.assertEqual(app.session_state["mg_rank_view"], "So sánh S0/S1/S2")


if __name__ == "__main__":
    unittest.main()
