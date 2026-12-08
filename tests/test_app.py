from pathlib import Path
from streamlit.testing.v1 import AppTest
import pytest


def test_home_page_works_without_weights():
    root=Path(__file__).resolve().parents[1]
    app=AppTest.from_file(str(root/"app.py"),default_timeout=30).run()
    assert not app.exception
    assert any("Thương hiệu" in metric.label for metric in app.metric)


@pytest.mark.parametrize("page",["02_image","03_video","04_camera","05_dashboard","06_models","07_guide"])
def test_other_pages_render_without_weights(page):
    root=Path(__file__).resolve().parents[1]
    app=AppTest.from_file(str(root/"app.py"),default_timeout=30).run()
    app.switch_page("pages/"+page+".py").run()
    assert not app.exception
