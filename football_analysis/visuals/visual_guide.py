"""Reader-facing metric purpose for every production chart family."""

GUIDES = [
    # Specific families first: the lookup takes the first token found in the
    # file name, and "defensive_shape" was answered by "defensive_activity"'s
    # text about tackles, while three pages fell through to the generic line.
    (
        "xpass_risk_reward",
        "Each bubble plots a player's average pass difficulty (1 − xPass) against total positive threat added (+xT), sized by pass volume. The right panel ranks players by xPass Δ (actual minus expected completion rate).",
    ),
    (
        "crosses_cutbacks",
        "Attacking-half delivery map classifying every cross and cutback into Cutback, Low / Driven, Aerial, Early Cross, or Set-Piece. Thicker bright arrows completed or produced a shot within 6 seconds; bars count target box zones.",
    ),
    (
        "carries_progression",
        "Progressive ball carries inferred between consecutive live same-team events (≥5 m, ≤15 s), gold when entering the penalty area. Compare carry vs. pass progressive metres and top individual carriers on the right.",
    ),
    (
        "pass_archetypes",
        "Compares how each team distributes its passes across 8 K-Means spatial/directional archetypes (with Wide Cross and Set-Piece overrides). The right panel shows percentage-point differences between the two sides.",
    ),
    (
        "counterpress_5s",
        "Links every open-play ball loss (x ≥ 15) to the losing side's first defensive action or regain within 5 seconds. Green links won the ball back in ≤2.5s, gold in 2.5–5.0s, red marks a challenge/foul without regain.",
    ),
    (
        "buildup_tempo",
        "Plots each possession's forward build-up speed (m/s) against directness (forward m/pass), highlighting shot sequences with gold rings. The Sankey flows trace Origin → Phase → Outcome for both teams.",
    ),
    (
        "set_piece_routines",
        "Maps corners and attacking-half free kicks by delivery type (In-swinger, Out-swinger, Short, Delivered FK), target box zone, first contact won, and shots produced within 10 seconds.",
    ),
    (
        "gk_distribution",
        "Maps each goalkeeper's defensive/handling footprint (sweeps, claims, punches, pickups, saves) and pass distribution split into Short (<25m), Medium (25–45m), and Long (45m+) with xPass comparison.",
    ),
    (
        "defensive_shape",
        "Lines are a rolling median of five-minute windows: how high each side made its defensive actions, and how far apart its touches were spread up the pitch. Higher on the first panel is a higher block; lower on the second is a more compact team.",
    ),
    (
        "press_profile",
        "Six measures of one press on fixed floors and ceilings, so two matches can be compared. PPDA and losses punished are inverted, so further from the centre is better on every axis; the figures beside each axis are the raw values.",
    ),
    (
        "pass_sonar",
        "Each wedge is a direction of pass: its length the median distance, its opacity the completion rate, the figure the number attempted. Direction is the pass angle, not the passer's body shape.",
    ),
    (
        "finishing_quality",
        "Pre-shot xG prices the chance, post-shot xG prices the strike once its placement is known, and goals are what the keeper let through. The verdict compares the strike with every chance created, misses included.",
    ),
    (
        "xg_flow",
        "Each step adds the xG of a shot; flat sections contain no new shot xG. Compare the timing and quality of chances with the score.",
    ),
    (
        "match_statistic",
        "One page of counted actions for both sides, plus the pressing rate. Every figure is a count from the event stream over the whole match: each pair of bars splits the row between the two sides, so the gap between them is how one-sided that row was.",
    ),
    (
        "shot_map",
        "Location shows where attempts were taken; circle size encodes xG. A filled circle is a goal, a dimmed one a save, an open one a block, a crossed one off target, and an open one with a strong ring hit the woodwork. Use this to separate shot volume from the quality and location of chances.",
    ),
    (
        "pass_network",
        "Circles are touch-based average player locations within the named half, numbered by shirt and named beside it. Each line joins a pair, its weight the completed passes between them in both directions. A faded, ringed player went off and a square came on; an interval change counts from the start of the second half. Weight shows volume, not off-ball positioning.",
    ),
    (
        "xt_map",
        "Positive xT is the increase in local zone threat from successful passes or explicit carries, summed in 8 by 12 squares where each began. Both teams share one colour scale; it is not a probability of scoring.",
    ),
    (
        "pass_map",
        "Each pitch holds the passes played from one third: completed in the team colour, incomplete in grey, key passes drawn thicker. Read the build-up, the progression and the final third separately, and the line under each title for how often the ball went on to the next stage.",
    ),
    (
        "goalkeeper",
        "Prevented = post-shot xG faced minus goals conceded, penalties and own goals left out; post-shot xG prices each attempt from its chance and where it crossed the line. Handling reads where each save sent the ball.",
    ),
    (
        "zone14",
        "Zone 14 is the central space immediately outside the penalty area. These actions locate access to a potentially useful shooting and passing area.",
    ),
    (
        "xt_per_minute",
        "Cumulative positive xT from successful passes and carries. A steep climb is a spell of pressure, including possessions that produced no shot; the end of each line is the side's total.",
    ),
    (
        "progressive",
        "Progressive passes move the ball materially closer to goal under the local distance rule. Read origin and destination as well as the total.",
    ),
    (
        "cross",
        "Cross arrows show delivery location and outcome. A completed cross is a delivery event, not automatically a chance or an assist.",
    ),
    (
        "defens",
        "Ball-winning actions (tackles won, interceptions, recoveries) on the left, actions that only stopped the attack (clearances, fouls, blocks) on the right. Event locations do not measure positioning away from the ball.",
    ),
    (
        "dominat",
        "Zone shares compare each team’s recorded involvement in the same area. Territorial activity can be high without creating high-quality shots.",
    ),
    (
        "attacking_zones",
        "Each side’s final-third entries are split across the three lateral corridors, read where the entry landed rather than where it began. A share describes the route taken, not its quality: the corridor that carried the most entries need not be the one that produced the chances.",
    ),
    (
        "box_entries",
        "Successful movements from outside into the penalty area; the stronger ones were followed by a shot in the same possession. Repeated entries in one possession count separately.",
    ),
    (
        "high_regain",
        "A high regain is an open-play recovery in the attacking 40%. Each is marked by what the possession went on to do: nothing, a box entry, or a shot.",
    ),
    (
        "pass_target",
        "Targets are inferred from the next compatible controlled touch after a successful pass. Unmatched passes do not establish a known receiver.",
    ),
    (
        "ppda",
        "PPDA divides opponent passes by defensive actions in the defined pressing zone. Lower values mean fewer opponent passes per action; it is not a direct measure of pressing success.",
    ),
    (
        "transition",
        "Transitions are inferred rapid attacks following possession changes. Compare their frequency, duration and shot output using the stated time window.",
    ),
    (
        "game_state",
        "The score when a possession starts defines its state. Compare output with the minutes spent level, leading or trailing, including added time.",
    ),
    (
        "player_sequence",
        "xGChain credits every participant in a non-penalty shot possession; xGBuildup excludes shooters and key-pass providers. Teammate credits overlap and cannot be added.",
    ),
    (
        "momentum",
        "Threat added by successful moves, totalled over a rolling eight minutes and weighted towards the middle of that window. Pressure that never produced a shot is counted; the spells below are cut where the share of threat turned, and each is priced in the shot xG it produced.",
    ),
    (
        "set_piece",
        "Restart categories separate corners, free kicks and penalties. Compare the number of deliveries or possessions with the xG of the resulting shots.",
    ),
    (
        "ball_losses",
        "The maps locate open-play losses and immediate opponent output within 12 seconds. Marker outcomes describe the following possession, not off-ball defensive shape.",
    ),
    (
        "shape",
        "Player touch positions are averaged within time windows. Changes can reflect personnel, possession and score state; these are not tracking-based formations.",
    ),
    (
        "creation_corridors",
        "Each pitch maps completed passes into central Zone 14 and the left/right half-spaces outside the box, alongside cutbacks and through-balls. Compare interior pocket access on the pitch with each corridor's pass total.",
    ),
    (
        "shot_zones_map",
        "Shading separates the 6-yard box, the rest of the 18-yard box and outside the box; marker shape identifies headed vs first-touch efforts and size scales with xG. Non-penalty xG (npxG) and zone totals sit beneath each pitch.",
    ),
    (
        "high_turnovers_errors",
        "Each pitch plots attacking-third turnovers forced above x = 66.7 (connected by dashed lines to resulting shots) alongside opposition errors forced near their goal. The summary strip contrasts high-press danger, errors, xPts and squad age.",
    ),
    (
        "channels_and_shot_zones",
        "Creation corridors count completed passes into central Zone 14 and the half-spaces outside the box, alongside through-balls and cutbacks. Shot zones split non-own-goal attempts into the 6-yard box, 18-yard box and outside, while high turnovers and errors measure pressing disruption vs costly mistakes.",
    ),
    (
        "win_probability",
        "This score/xG heuristic illustrates changing result estimates. It is uncalibrated; the terminal result is known once a completed match is observed.",
    ),
    (
        "playing_through",
        "Event-based receptions and subsequent progression identify candidate routes through the opponent. Confirm pressure, orientation and positioning in video.",
    ),
    (
        "action_value",
        "Local action values rank the recorded contributions under the named model. They are model estimates, not an all-round player rating.",
    ),
    (
        "pitch_control",
        "Time-weighted touch-location windows estimate influence on a 105 × 68 m grid. Substitutions and cards split windows; contested space remains explicit.",
    ),
    (
        "sequence_types",
        "Possessions are grouped by the recorded sequence rule. Their shots and xG describe output; category names do not prove the coach’s intended approach.",
    ),
    (
        "goal_origins",
        "Each goal is linked to its recorded buildup sequence and elapsed event time. Use the chain to locate the entry and final action before the finish.",
    ),
    (
        "press_triggers",
        "Pressing-trigger counts are event-based review cues. They identify sequences to inspect and cannot confirm coordinated pressing without video.",
    ),
]


def guide(path):
    from pathlib import Path

    stem = Path(path).stem.lower()
    return next(
        (text for token, text in GUIDES if token in stem),
        "Read the stated event, time window and denominator before comparing the teams. The figure describes recorded actions in this match.",
    )
