"""An offside pass is still a pass.

The parser listed "OffsidPass" (a typo) among the pass types, so every
OffsidePass event came out with is_pass False. Those passes dropped out of
pass counts, PPDA's passes allowed and field tilt.
"""

from football_analysis.pipeline import football_match_analysis as pipeline


def _event(eid, etype, outcome):
    return {
        "id": eid,
        "eventId": eid,
        "teamId": 1,
        "playerId": 10,
        "type": {"displayName": etype},
        "period": {"displayName": "FirstHalf"},
        "outcomeType": {"displayName": outcome},
        "minute": eid,
        "second": 0,
        "x": 50,
        "y": 50,
        "endX": 80,
        "endY": 40,
        "qualifiers": [],
    }


def test_an_offside_pass_is_parsed_as_a_pass():
    match = {
        "home": {"teamId": 1, "name": "A"},
        "away": {"teamId": 2, "name": "B"},
        "score": "0 : 0",
        "playerIdNameDictionary": {"10": "P"},
        "events": [_event(1, "OffsidePass", "Unsuccessful"), _event(2, "Pass", "Successful")],
    }
    _info, events, _players = pipeline.parse_all(match)
    offside = events[events["type"].eq("OffsidePass")]
    assert len(offside) == 1
    assert bool(offside["is_pass"].iloc[0]), "OffsidePass must count as a pass"
