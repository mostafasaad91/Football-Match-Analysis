"""The writing rules for every sentence the report prints, as patterns to check.

The report is written by templates, so a phrase that reads as machine prose is
printed in every match until somebody notices it. The article carried twenty
paragraphs of that kind: "Tactical context — ...", "Next visual — ...", "That is
not bad luck; it is ...", the same words each time with the club names changed.

The rules are the ``human-writing`` skill's, narrowed to what a template can get
wrong:

- Print the fact and stop. No clause explaining why the fact matters, and no
  sentence announcing the section or figure that comes next.
- Say what happened. "Not X, it is Y" and "Y rather than X" argue with a claim
  nobody made.
- Leave out what event data cannot see: what a side wanted, how it felt, what a
  manager was trying to do.
- Ordinary verbs, and no em dash inside a sentence.

``prose_hygiene`` repairs broken text and stops a broken document. This module
only reports: a match already on disk keeps the words it shipped with, and a
new sentence that breaks a rule is caught by ``tests/test_house_style.py`` and
named in the build log.

A person can write any one of these phrases. They are held to zero here because
a template repeats its one use in every match.
"""

from __future__ import annotations

import re

_RULES: tuple[tuple[str, str], ...] = (
    ("em dash", r"\s—\s"),
    (
        "announces what comes next",
        r"^(?:Tactical context|Phase transition|Next visual|Next section|Position)\b"
        r"|\bThat leads into\b|\bis the next question\b|\bthe next section\b"
        r"|\bfor everything below\b",
    ),
    (
        "argues with a claim nobody made",
        r"\brather than\b|\bas opposed to\b|\bnot (?:just|only|merely|simply)\b"
        r"|\b(?:is|are|was|were) not [^.;:]{1,80}[;:] (?:it|they|that) (?:is|are|was|were)\b"
        r"|\bis not [^.;]{1,60} but (?:where|how|what|when)\b",
    ),
    (
        "explains why the fact matters",
        r"\bsays everything about\b|\bwhich (?:says|tells|shows|means) (?:that )?the\b"
        r"|\bspeaks volumes\b|\bis worth (?:saying|holding|noting)\b"
        r"|\b(?:underlin|underscor|highlight|showcas)(?:es|ed|ing)\b|\btestament to\b"
        r"|\bdeserves his own\b|\bmore revealing\b|\bThe comparison is stark\b",
    ),
    (
        "claims a mood or an intention",
        r"\b(?:happy|comfortable|content) (?:to|without|with)\b|\bwith intent\b"
        r"|\bcomposure\b|\bwould have liked\b|\bwaiting for an? (?:opening|gap)\b"
        r"|\b(?:was|were) trying to\b|\bclear plan\b|\b(?:he|she|it|they|side) wanted\b",
    ),
    (
        "stock phrase",
        r"\b(?:delv(?:e|es|ing)|tapestry|pivotal|crucial|seamless(?:ly)?|robust|leverag(?:e|es|ing)"
        r"|utili[sz](?:e|es|ed|ing)|boasts?|masterclass|incisive)\b"
        r"|\b(?:serves|stands) as\b|\bplay(?:s|ed) an? \w+ role\b|\bexported with the package\b",
    ),
)
RULES = tuple((name, re.compile(pattern, re.IGNORECASE)) for name, pattern in _RULES)


def tells(text) -> list[str]:
    """Each rule the text breaks, with the words that break it."""
    if not isinstance(text, str):
        return []
    return [
        f"{name}: {found.group(0).strip()!r}"
        for name, rule in RULES
        if (found := rule.search(text))
    ]


def article_tells(article) -> list[str]:
    """The same over a built article: its title, standfirst and every paragraph."""
    out = [f"{tell} in the title" for tell in tells(article.title)]
    out += [f"{tell} in the standfirst" for tell in tells(article.standfirst)]
    for section in article.sections:
        for paragraph in [section.heading, *section.paragraphs]:
            out += [f"{tell} in “{section.heading}”" for tell in tells(paragraph)]
    return out
