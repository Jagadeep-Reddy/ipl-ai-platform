"""
rag/doc_generator.py
────────────────────
Phase 1 Day 3 – Generate 200+ rich narrative documents for the RAG
knowledge base. Supports two modes:

  LLM mode (default):   Uses OpenAI gpt-4o-mini to write narrative text.
  Template mode:        Falls back to pure Jinja2 templates with no LLM call.
                        Activated when USE_LLM_FOR_DOCS=false in .env or
                        when OPENAI_API_KEY is missing.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import pandas as pd
from jinja2 import Environment, BaseLoader

logger = logging.getLogger(__name__)

# ── Detect LLM mode ───────────────────────────────────────────────────────────
_USE_LLM = (
    bool(os.environ.get("OPENAI_API_KEY"))
    and os.environ.get("USE_LLM_FOR_DOCS", "true").lower() != "false"
)

if _USE_LLM:
    from openai import OpenAI
    logger.info("doc_generator: LLM mode (gpt-4o-mini)")
else:
    logger.info("doc_generator: Template-only mode (no LLM cost)")

# ── Jinja2 prompt templates (used by LLM) ────────────────────────────────────

SEASON_PROMPT = """
You are an expert cricket journalist. Write a rich 400-600 word narrative summary of the {{ season }} IPL season.
Use ONLY the facts provided below. Do not invent statistics.

Facts:
- Champion: {{ champion }}
- Runner-up: {{ runner_up }}
- Top scorer: {{ top_scorer }} ({{ top_runs }} runs)
- Top wicket-taker: {{ top_bowler }} ({{ top_wickets }} wickets)
- Total matches: {{ total_matches }}
- Average first innings score: {{ avg_score }}

Write flowing prose covering team journeys, key player performances, memorable matches,
and what made this season distinctive. End with the title-winning moment.
"""

PLAYER_PROMPT = """
Write a 300-500 word cricket profile for {{ player_name }}.
Use only the statistics below. Do not invent facts.

Career stats across phases:
Batting:
{% for row in batting_stats %}
  Season {{ row.season }}, Phase {{ row.phase }}: {{ row.runs }} runs, SR {{ row.strike_rate }}, Avg {{ row.average }}
{% endfor %}

Bowling:
{% for row in bowling_stats %}
  Season {{ row.season }}, Phase {{ row.phase }}: {{ row.wickets }} wkts, Economy {{ row.economy }}
{% endfor %}

Key head-to-head records (as batter vs top bowlers):
{% for h in h2h %}
  vs {{ h.bowler }} ({{ h.phase }}): {{ h.balls }} balls, SR {{ h.strike_rate }}, {{ h.wickets }} dismissals
{% endfor %}

Describe playing style, phase-wise strengths and weaknesses, notable head-to-head battles,
and overall IPL legacy. Be specific and analytical.
"""

VENUE_PROMPT = """
Write a 250-350 word venue analysis for {{ venue }}.

Stats:
- Average first innings score: {{ avg_score }}
- Win % batting first: {{ bat_first_win }}%
- Avg run rates – Powerplay {{ pp_rr }}, Middle {{ mid_rr }}, Death {{ death_rr }}

Cover pitch characteristics, dew factor if relevant, typical match patterns,
and which playing styles (pace/spin/big-hitting) tend to thrive here.
"""

# ── Jinja2 no-LLM output templates ───────────────────────────────────────────

SEASON_TEXT = """
IPL {{ season }} Season Summary
================================
Champion: {{ champion }}
Runner-up: {{ runner_up }}
Total Matches: {{ total_matches }}
Average First Innings Score: {{ avg_score }}

Top Batter: {{ top_scorer }} — {{ top_runs }} runs across the season.
Top Bowler: {{ top_bowler }} — {{ top_wickets }} wickets across the season.

{{ champion }} claimed the IPL {{ season }} title, finishing the season as the
strongest side. {{ top_scorer }} was the standout batter of the tournament,
accumulating {{ top_runs }} runs. With the ball, {{ top_bowler }} led the
wicket-takers chart with {{ top_wickets }} dismissals. Across {{ total_matches }}
matches the average first innings total was {{ avg_score }} runs.
"""

PLAYER_TEXT = """
Player Profile: {{ player_name }}
===================================
Batting Record by Phase and Season:
{% for row in batting_stats %}
  [{{ row.season }}] {{ row.phase | title }}: {{ row.runs }} runs | SR {{ row.strike_rate }} | Avg {{ row.average }}
{% endfor %}

Bowling Record by Phase and Season:
{% for row in bowling_stats %}
  [{{ row.season }}] {{ row.phase | title }}: {{ row.wickets }} wickets | Economy {{ row.economy }}
{% endfor %}

Head-to-Head Highlights (batting):
{% for h in h2h %}
  vs {{ h.bowler }} ({{ h.phase }}): {{ h.balls }} balls faced | SR {{ h.strike_rate }} | dismissed {{ h.wickets }} times
{% endfor %}

{{ player_name }} is one of the prominent players in IPL history. The statistics
above reflect career performance across multiple seasons and match phases
(powerplay, middle overs, death overs).
"""

VENUE_TEXT = """
Venue Profile: {{ venue }}
===========================
Average First Innings Score : {{ avg_score }}
Win % Batting First          : {{ bat_first_win }}%
Powerplay Run Rate           : {{ pp_rr }} per over
Middle Overs Run Rate        : {{ mid_rr }} per over
Death Overs Run Rate         : {{ death_rr }} per over

{{ venue }} has hosted numerous IPL matches. Teams batting first average
{{ avg_score }} runs here, with a {{ bat_first_win }}% win rate when setting
a target. The powerplay yields {{ pp_rr }} runs per over on average, while
the death overs accelerate to {{ death_rr }} per over.
"""

TEAM_TEXT = """
Team Profile: {{ team }}
=========================
Seasons Played : {{ seasons }}
Titles Won     : {{ titles }}
Total Wins     : {{ wins }}
Total Losses   : {{ losses }}
Top Players    : {{ top_players }}

{{ team }} has been one of the IPL franchises since the tournament's inception.
Over {{ seasons }} seasons they have registered {{ wins }} wins against
{{ losses }} losses, claiming {{ titles }} title(s). Their squad has featured
outstanding players including {{ top_players }}.
"""


def _render(template_str: str, **kwargs) -> str:
    env = Environment(loader=BaseLoader())
    return env.from_string(template_str).render(**kwargs)


def _call_llm(prompt: str, max_tokens: int = 600) -> str:
    client = OpenAI()
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=0.4,
    )
    return response.choices[0].message.content.strip()


def _generate_text(prompt_template: str, text_template: str,
                   max_tokens: int = 600, **kwargs) -> str:
    """Use LLM if available, otherwise fall back to plain template."""
    if _USE_LLM:
        prompt = _render(prompt_template, **kwargs)
        return _call_llm(prompt, max_tokens=max_tokens)
    return _render(text_template, **kwargs)


# ── Document generators ───────────────────────────────────────────────────────

def generate_season_docs(engine, out_dir: Path) -> list[dict]:
    docs = []
    seasons_df = pd.read_sql(
        "SELECT DISTINCT season FROM matches WHERE season IS NOT NULL ORDER BY season",
        engine,
    )
    for season in seasons_df["season"]:
        season_matches = pd.read_sql(
            f"SELECT * FROM matches WHERE season={int(season)}", engine
        )
        winner_mode = season_matches["winner"].dropna().mode()
        champion = winner_mode.iloc[0] if len(winner_mode) else "Unknown"
        top_scorer_row = pd.read_sql(
            f"""SELECT player, SUM(runs) as total FROM player_career_stats
                WHERE season={int(season)} AND role='batsman'
                GROUP BY player ORDER BY total DESC LIMIT 1""",
            engine,
        )
        top_bowler_row = pd.read_sql(
            f"""SELECT player, SUM(wickets) as total FROM player_career_stats
                WHERE season={int(season)} AND role='bowler'
                GROUP BY player ORDER BY total DESC LIMIT 1""",
            engine,
        )
        avg_score_row = pd.read_sql(
            f"""SELECT ROUND(AVG(avg_first_inn), 1) as avg_score
                FROM venue_stats WHERE season={int(season)}""",
            engine,
        )
        avg_score = float(avg_score_row["avg_score"].iloc[0] or 0)

        kwargs = dict(
            season=int(season),
            champion=champion,
            runner_up="Runner-up",
            top_scorer=top_scorer_row["player"].iloc[0] if len(top_scorer_row) else "N/A",
            top_runs=int(top_scorer_row["total"].iloc[0]) if len(top_scorer_row) else 0,
            top_bowler=top_bowler_row["player"].iloc[0] if len(top_bowler_row) else "N/A",
            top_wickets=int(top_bowler_row["total"].iloc[0]) if len(top_bowler_row) else 0,
            total_matches=len(season_matches),
            avg_score=avg_score,
        )
        text = _generate_text(SEASON_PROMPT, SEASON_TEXT, max_tokens=700, **kwargs)
        docs.append({
            "doc_id": f"season_{season}",
            "doc_type": "season_summary",
            "season": int(season),
            "team": None,
            "player": None,
            "venue": None,
            "text": text,
        })
        logger.info("Generated season doc: %s", season)
    return docs


def generate_player_docs(engine, top_n: int = 100) -> list[dict]:
    top_players = pd.read_sql(
        f"""SELECT player FROM player_career_stats WHERE role='batsman'
            GROUP BY player ORDER BY SUM(runs) DESC LIMIT {top_n}""",
        engine,
    )
    docs = []
    for player in top_players["player"]:
        # Sanitise player name for SQL (avoid injection via quotes in names)
        safe = player.replace("'", "''")
        batting = pd.read_sql(
            f"SELECT * FROM player_career_stats WHERE player='{safe}' AND role='batsman'",
            engine,
        ).to_dict("records")
        bowling = pd.read_sql(
            f"SELECT * FROM player_career_stats WHERE player='{safe}' AND role='bowler'",
            engine,
        ).to_dict("records")
        h2h = pd.read_sql(
            f"SELECT * FROM h2h_records WHERE batter='{safe}' ORDER BY balls DESC LIMIT 5",
            engine,
        ).to_dict("records")
        kwargs = dict(
            player_name=player,
            batting_stats=batting,
            bowling_stats=bowling,
            h2h=h2h,
        )
        text = _generate_text(PLAYER_PROMPT, PLAYER_TEXT, max_tokens=600, **kwargs)
        docs.append({
            "doc_id": f"player_{player.replace(' ', '_')}",
            "doc_type": "player_profile",
            "season": None,
            "team": None,
            "player": player,
            "venue": None,
            "text": text,
        })
        logger.info("Generated player doc: %s", player)
    return docs


def generate_venue_docs(engine) -> list[dict]:
    venues = pd.read_sql(
        "SELECT DISTINCT venue FROM venue_stats WHERE venue IS NOT NULL ORDER BY venue",
        engine,
    )
    docs = []
    for venue in venues["venue"]:
        safe = venue.replace("'", "''")
        stats = pd.read_sql(
            f"""SELECT AVG(avg_first_inn) as avg_score,
                       AVG(win_bat_first_pct) as bat_first_win,
                       AVG(avg_powerplay_rr) as pp_rr,
                       AVG(avg_middle_rr) as mid_rr,
                       AVG(avg_death_rr) as death_rr
                FROM venue_stats WHERE venue='{safe}'""",
            engine,
        ).iloc[0]
        kwargs = dict(
            venue=venue,
            avg_score=round(float(stats.avg_score or 0), 1),
            bat_first_win=round(float(stats.bat_first_win or 0), 1),
            pp_rr=round(float(stats.pp_rr or 0), 2),
            mid_rr=round(float(stats.mid_rr or 0), 2),
            death_rr=round(float(stats.death_rr or 0), 2),
        )
        text = _generate_text(VENUE_PROMPT, VENUE_TEXT, max_tokens=400, **kwargs)
        docs.append({
            "doc_id": f"venue_{venue.replace(' ', '_').replace(',', '')}",
            "doc_type": "venue_analysis",
            "season": None,
            "team": None,
            "player": None,
            "venue": venue,
            "text": text,
        })
        logger.info("Generated venue doc: %s", venue)
    return docs


def save_docs(docs: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(docs, f, ensure_ascii=False, indent=2)
    logger.info("Saved %d documents to %s", len(docs), out_path)


def generate_all(
    db_url: str,
    out_path: Path = Path("rag/documents.json"),
) -> list[dict]:
    from sqlalchemy import create_engine
    engine = create_engine(db_url)
    all_docs: list[dict] = []
    all_docs += generate_season_docs(engine, Path("rag"))
    all_docs += generate_player_docs(engine, top_n=100)
    all_docs += generate_venue_docs(engine)
    save_docs(all_docs, out_path)
    return all_docs


if __name__ == "__main__":
    import os
    logging.basicConfig(level=logging.INFO)
    generate_all(os.environ["DATABASE_URL"])