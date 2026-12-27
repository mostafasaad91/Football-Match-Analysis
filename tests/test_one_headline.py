"""The story cover and the article open on the same sentence.

The article's headline came from ``tactical_article.headline`` and the story
cover's from ``publication_v2.cover_headline`` (the findings engine), so every
package read two different headlines for one match. ``cover_headline`` now
takes the package folder and defers to ``tactical_article.package_headline``.
"""

import inspect

import pandas as pd

import pytest


@pytest.fixture()
def package(sample_package_dir):
    return sample_package_dir


def _frames(out):
    read = lambda name: pd.read_csv(out / name, encoding="utf-8-sig", low_memory=False)  # noqa: E731
    import json

    info = json.loads((out / "match_info.json").read_text(encoding="utf-8"))
    return (
        read("events.csv"),
        read("xg.csv"),
        read("team_advanced_metrics.csv"),
        read("player_sequence_metrics.csv"),
        info,
    )


def test_story_cover_headline_is_the_articles_title(package):
    from football_analysis.prose.publication_v2 import cover_headline
    from football_analysis.prose.tactical_article import build_tactical_article

    article = build_tactical_article(package, _frames(package)[4])
    assert article is not None
    events, xg, team_metrics, player_metrics, info = _frames(package)
    story = cover_headline(events, xg, team_metrics, player_metrics, info, package)
    assert story == article.title


def test_the_renderer_hands_the_story_the_package_folder():
    from football_analysis.visuals import visual_redesign_full as full

    source = inspect.getsource(full)
    assert "cover_headline(events, xg, team_metrics, player_metrics, match_info, OUT)" in source


def test_a_match_info_file_with_a_byte_order_mark_is_read(package, tmp_path):
    """Ipswich 2-4 Arsenal was saved with one, and lost its article to the fallback."""
    import shutil

    from football_analysis.prose.tactical_article import build_tactical_article

    marked = tmp_path / package.name
    shutil.copytree(package, marked)
    saved = (marked / "match_info.json").read_text(encoding="utf-8-sig")
    (marked / "match_info.json").write_text(saved, encoding="utf-8-sig")
    article = build_tactical_article(marked, _frames(package)[4])
    assert article.title == build_tactical_article(package, _frames(package)[4]).title
