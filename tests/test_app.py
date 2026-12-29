"""The web page with the model stored in the repository, as a visitor gets it."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"


@pytest.mark.parametrize("example, verdict", [("Prize scam", "Spam"), ("Chat with a friend", "Not spam")])
def test_examples_get_the_expected_verdict(example, verdict):
    page = AppTest.from_file(str(APP), default_timeout=30).run()
    next(b for b in page.button if b.label == example).click().run()
    next(b for b in page.button if b.label == "Check message").click().run()
    assert not page.exception
    assert [s.value for s in page.subheader] == [verdict]
