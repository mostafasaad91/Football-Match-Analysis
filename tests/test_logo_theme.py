"""The badge is processed for the theme it is drawn on.

logo_image() memoised its first result in a single slot, so a process that
asked for the dark (brightened) badge first and then switched the theme kept
handing out the dark version on the light page.
"""

import pytest

from football_analysis.visuals import crests


@pytest.fixture(autouse=True)
def _fresh_memo():
    saved = crests._LOGO_MEMO.copy() if hasattr(crests._LOGO_MEMO, "copy") else None
    crests._LOGO_MEMO.clear()
    yield
    crests._LOGO_MEMO.clear()
    if saved:
        crests._LOGO_MEMO.update(saved) if isinstance(saved, dict) else crests._LOGO_MEMO.extend(
            saved
        )


def test_the_badge_follows_the_theme_in_one_process(monkeypatch):
    if not crests.LOGO_PATH.exists():
        pytest.skip("badge asset not present")
    monkeypatch.setenv("MATCH_ANALYSIS_THEME", "dark")
    dark = crests.logo_image()
    monkeypatch.setenv("MATCH_ANALYSIS_THEME", "light")
    light = crests.logo_image()
    assert dark is not None and light is not None
    # The dark badge is brightened; the light one keeps the original strokes.
    assert dark[..., :3].mean() > light[..., :3].mean()
