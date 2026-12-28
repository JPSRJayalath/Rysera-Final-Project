import unittest

from streamlit.testing.v1 import AppTest


class ButtonSelectorTests(unittest.TestCase):
    def test_button_selects_option_and_updates_selected_value(self):
        app = AppTest.from_string(
            """
import streamlit as st
from src.ui_components import button_selector

selected = button_selector("Pick one", ["Alpha", "Beta"], "test_choice", default="Alpha")
st.text(f"Selected: {selected}")
"""
        ).run()

        self.assertFalse(app.exception)
        self.assertEqual(app.text[0].value, "Selected: Alpha")

        app.button[1].click().run()

        self.assertFalse(app.exception)
        self.assertEqual(app.text[0].value, "Selected: Beta")

    def test_terminal_output_panel_renders(self):
        app = AppTest.from_string(
            """
from src.ui_components import terminal_output_panel

terminal_output_panel("first line\\nsecond line")
"""
        ).run()

        self.assertFalse(app.exception)


if __name__ == "__main__":
    unittest.main()
