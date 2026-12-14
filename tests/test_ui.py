"""Optional Streamlit smoke tests; require the ui extra."""
from pathlib import Path
import pytest
pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

@pytest.mark.parametrize("panel",["Geometry explorer","Fingerprint atlas","Interior laboratory","Physical admissibility","Inverse observatory","Mathematical laboratory","Research catalog","Scientific documentation"])
def test_panel(panel):
    app=AppTest.from_file(Path(__file__).resolve().parents[1]/"research_ui.py",default_timeout=30).run()
    assert not app.exception
    app.sidebar.radio[0].set_value(panel).run()
    assert not app.exception

def test_reconstruction_workspace():
    pytest.importorskip("vig")
    a=AppTest.from_file(Path(__file__).resolve().parents[1]/"research_ui.py",default_timeout=30).run()
    a.sidebar.radio[0].set_value("Reconstruction Observatory").run()
    a.button[0].click().run()
    assert not a.exception and not a.error
    assert len(a.dataframe)>0

def test_unified_compute():
    pytest.importorskip("bhruler3");pytest.importorskip("vig")
    a=AppTest.from_file(Path(__file__).resolve().parents[1]/"research_ui.py",default_timeout=30).run()
    a.sidebar.radio[0].set_value("Unified consistency").run()
    a.button[0].click().run()
    assert not a.exception and not a.error and len(a.dataframe)>0
