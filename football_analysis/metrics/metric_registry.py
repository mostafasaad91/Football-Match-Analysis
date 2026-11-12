"""Publishing names, units and limitations shared by every output."""

from dataclasses import dataclass, asdict
import math

METRIC_VERSION = "2.2.0"


@dataclass(frozen=True)
class MetricSpec:
    key: str
    label: str
    unit: str
    definition: str
    model: str = "event-derived"
    lower_is_better: bool = False
    # How a printer renders the full-precision value (``str.format`` pattern).
    # facts.json keeps every number unrounded; this is the one place that says
    # how many digits a page shows, so two pages cannot round differently.
    format: str = ""
    # The facts id this key is another spelling of (the older per-player and
    # table keys for what facts.json carries as xg / xgot). An alias shares its
    # target's label on purpose; any other shared label is a second measure
    # wearing the same name.
    alias_of: str = ""


SPECS = [
    MetricSpec(
        "xGChain",
        "xGChain",
        "goals",
        "Non-penalty possession xG credited to every participant; overlapping credits are not additive.",
    ),
    MetricSpec(
        "xGBuildup",
        "xGBuildup",
        "goals",
        "Non-penalty possession xG credit excluding the shooter and key-pass provider.",
    ),
    MetricSpec(
        "xT_per_100_touches",
        "xT / 100 touches",
        "model units",
        "Positive successful-movement xT / recorded touches × 100.",
    ),
    MetricSpec(
        "progressive_pass_pct",
        "Progressive pass share",
        "%",
        "Progressive passes / completed passes × 100.",
    ),
    MetricSpec(
        "xA",
        "Inferred xA",
        "goals",
        "Shot xG credited to a successful key pass in the same possession, within 15 seconds.",
    ),
    MetricSpec(
        "xA_per_100_passes", "xA / 100 passes", "goals", "Inferred xA / attempted passes × 100."
    ),
    MetricSpec(
        "xG",
        "Expected goals",
        "goals",
        "Chance quality before the shot; provider or versioned local model.",
        alias_of="xg",
    ),
    MetricSpec(
        "xGoT",
        "Post-shot xG",
        "goals",
        "Chance of an on-target shot beating the keeper, from the pre-shot xG, where it crossed the line and the body part; fitted to Opta's xGOT. Excludes shot velocity and keeper position.",
        "fitted",
        alias_of="xgot",
    ),
    MetricSpec(
        "field_tilt",
        "Field tilt",
        "%",
        "Share of both teams' completed passes ending in the final third.",
        format="{:.0f}%",
    ),
    MetricSpec(
        "pitch_control",
        "Time-weighted touch influence",
        "%",
        "Duration-weighted short touch-position windows, split at substitutions/cards; includes contested space. Not tracking-based control.",
        "heuristic-v2",
    ),
    MetricSpec(
        "possession_share",
        "Possession share",
        "%",
        "Controlled-possession share under the local event model.",
        format="{:.0f}%",
    ),
    MetricSpec(
        "ppda",
        "PPDA",
        "passes/action",
        "Opponent passes per defensive action in the defined pressing zone.",
        lower_is_better=True,
        format="{:.1f}",
    ),
    MetricSpec(
        "sequence_xT",
        "Positive sequence xT",
        "model units",
        "Sum of positive movement values; not net expected goals or additive player credit.",
        "local zone model",
    ),
    MetricSpec(
        "rest_defence_vulnerability",
        "Danger after advanced losses",
        "%",
        "Advanced open-play losses followed within 12 seconds by a dangerous counter.",
        lower_is_better=True,
    ),
    MetricSpec("shots", "Shots", "count", "Shot events excluding shootouts.", format="{:.0f}"),
    MetricSpec(
        "big_chances", "Big chances", "count", "Source-tagged big chances.", format="{:.0f}"
    ),
    MetricSpec(
        "final_third_entries",
        "Final-third entries",
        "count",
        "Successful controlled movements crossing into the final third.",
        format="{:.0f}",
    ),
    MetricSpec(
        "box_entries",
        "Box entries",
        "count",
        "Successful controlled movements into the box from outside.",
        format="{:.0f}",
    ),
]

# Match-level (per side) metrics: the ids facts.json is keyed by. Each has one
# fixed English label, a unit and the format a printer applies. The values come
# from the single-definition functions named in metrics/facts.py.
_COUNT = "{:.0f}"
_GOALS = "{:.2f}"
SIDE_SPECS = [
    MetricSpec(
        "xg",
        "Expected goals",
        "goals",
        "Chance quality before the shot; provider or versioned local model.",
        format=_GOALS,
    ),
    MetricSpec(
        "xgot",
        "Post-shot xG",
        "goals",
        "Chance of an on-target shot beating the keeper, from the pre-shot xG and where it crossed the line.",
        "fitted",
        format=_GOALS,
    ),
    MetricSpec("on_target", "Shots on target", "count", "Saved shots and goals.", format=_COUNT),
    MetricSpec("goals", "Goals", "count", "Goals from shots; own goals excluded.", format=_COUNT),
    MetricSpec(
        "box_entries_to_shot",
        "Box entries that led to a shot",
        "count",
        "Box entries whose possession went on to a shot.",
        format=_COUNT,
    ),
    MetricSpec(
        "high_regains",
        "High regains",
        "count",
        "Possessions won back high up the pitch.",
        format=_COUNT,
    ),
    MetricSpec(
        "high_regains_to_shot",
        "High regains that led to a shot",
        "count",
        "High-regain possessions with a shot.",
        format=_COUNT,
    ),
    MetricSpec(
        "high_regain_xg",
        "xG from high regains",
        "goals",
        "xG of the high-regain possessions that ended in a shot.",
        format=_GOALS,
    ),
    MetricSpec(
        "possession_regains",
        "Possessions won back",
        "count",
        "Possessions that began with a recovery or an opponent turnover.",
        format=_COUNT,
    ),
    MetricSpec(
        "ball_winning_actions",
        "Ball-winning actions",
        "count",
        "Tackles won, interceptions and recoveries.",
        format=_COUNT,
    ),
    MetricSpec(
        "ball_winning_height_m",
        "Ball-winning height",
        "m",
        "Average distance from the team's own goal at which it won the ball.",
        format="{:.0f} m",
    ),
    MetricSpec(
        "dead_ball_xg",
        "Dead-ball xG",
        "goals",
        "xG from corners and free kicks; penalties and throw-ins excluded.",
        format=_GOALS,
    ),
    MetricSpec(
        "dead_ball_goals",
        "Dead-ball goals",
        "count",
        "Goals from corners and free kicks; penalties excluded.",
        format=_COUNT,
    ),
    MetricSpec(
        "dead_ball_shots",
        "Dead-ball shots",
        "count",
        "Shots from corners and free kicks; penalties excluded.",
        format=_COUNT,
    ),
    MetricSpec("penalty_xg", "Penalty xG", "goals", "xG from penalties.", format=_GOALS),
    MetricSpec(
        "corners_taken",
        "Corners taken",
        "count",
        "Events carrying the CornerTaken qualifier.",
        format=_COUNT,
    ),
    MetricSpec(
        "xt_net_sequence",
        "Net xT",
        "model units",
        "Net sum of every event's xT change (the package xT total in xg.csv).",
        "local zone model",
        format="{:.1f}",
    ),
    MetricSpec(
        "xt_positive_pass",
        "Positive pass xT",
        "model units",
        "Sum of the positive xT of successful passes (carries are not counted); the figure the statistics board prints.",
        "local zone model",
        format="{:.1f}",
    ),
    MetricSpec(
        "progressive_passes",
        "Progressive passes",
        "count",
        "Passes that move the ball decisively toward goal.",
        format=_COUNT,
    ),
    MetricSpec(
        "line_breaking_completed",
        "Line-breaking passes completed",
        "count",
        "Passes from behind the opponent's line to beyond it that arrived.",
        format=_COUNT,
    ),
    MetricSpec(
        "line_breaking_attempted",
        "Line-breaking passes attempted",
        "count",
        "Passes from behind the opponent's line to beyond it.",
        format=_COUNT,
    ),
    MetricSpec(
        "funnel_possessions",
        "Possessions",
        "count",
        "Possessions in the possession funnel.",
        format=_COUNT,
    ),
    MetricSpec(
        "funnel_final_third",
        "Reached final third",
        "count",
        "Possessions that reached the final third.",
        format=_COUNT,
    ),
    MetricSpec(
        "funnel_box",
        "Then box",
        "count",
        "Possessions that went on to reach the box after the final third.",
        format=_COUNT,
    ),
    MetricSpec(
        "funnel_shot",
        "Then shot",
        "count",
        "Possessions with a shot after reaching the box.",
        format=_COUNT,
    ),
    MetricSpec(
        "funnel_on_target",
        "On target",
        "count",
        "Possessions with a shot on target after reaching the box.",
        format=_COUNT,
    ),
]
SPECS.extend(SIDE_SPECS)
METRICS = {s.key: s for s in SPECS}


def label(key):
    return METRICS[key].label if key in METRICS else key.replace("_", " ").capitalize()


def format_value(value, unit="", digits=1):
    try:
        n = float(value)
        if not math.isfinite(n):
            return "Unavailable"
    except (TypeError, ValueError):
        return "Unavailable"
    return f"{n:.{digits}f}{unit}"


def format_metric(metric_id, value):
    """A metric value as a page prints it, using the registry's one format.

    "Unavailable" for a missing or non-finite value, the same word
    :func:`format_value` uses. An id with no format prints the bare number.
    """
    try:
        n = float(value)
        if not math.isfinite(n):
            return "Unavailable"
    except (TypeError, ValueError):
        return "Unavailable"
    pattern = METRICS[metric_id].format or "{}"
    return pattern.format(n)


def definitions():
    return [asdict(s) for s in SPECS]
