from pathlib import Path
import pytest
pytest.importorskip("bhruler3");pytest.importorskip("vig");pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest
def test_staged_app():
    app=AppTest.from_file(Path(__file__).resolve().parents[1]/"USRF/observatory.py",default_timeout=30).run()
    assert not app.exception
    app.sidebar.radio[0].set_value("Optics").run()
    app.button[0].click().run()
    assert not app.exception and len(app.dataframe)>0
