from football_analysis.visuals import visual_redesign_full as visual


def test_interval_substitute_only_appears_in_second_half():
    events, players, *_ = visual.load_all()
    first, *_ = visual._half_network_data(events, players, visual.HOME_ID, 1)
    second, *_ = visual._half_network_data(events, players, visual.HOME_ID, 2)

    assert "Ousmane Dembélé" not in first.index
    assert "Ousmane Dembélé" in second.index


def test_first_half_log_does_not_name_interval_arrival():
    events, players, *_ = visual.load_all()
    *_, substitutions, _ = visual._half_network_data(events, players, visual.HOME_ID, 1)

    assert all(on_name == "—" for minute, on_name, _ in substitutions if minute == 45)


def test_an_interval_change_is_marked_in_the_second_half_only(monkeypatch):
    """The man taken off at half time played the whole first half."""
    events, players, *_ = visual.load_all()
    subs = events[
        events["type"].astype(str).eq("SubstitutionOff")
        & events["period_code"].astype(str).str.lower().eq("2h")
        & events["minute"].eq(45)
    ]
    assert len(subs), "the sample match should hold an interval change"
    for team_id, gone in zip(subs["team_id"], subs["player"]):
        first = visual._half_network_data(events, players, team_id, 1)
        second = visual._half_network_data(events, players, team_id, 2)
        assert gone in first[0].index and gone not in first[3]
        assert gone in second[3]
        drawn = []
        monkeypatch.setattr(visual, "save", lambda fig, name: drawn.append(fig) or name)
        visual.pass_network(events, players, team_id, 5, 2)
        assert "46′" in [text.get_text() for text in drawn[0].texts]
