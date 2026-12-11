"""Time helpers shared by the daily job and the web API.

Two rules live here. Timestamps are stored in UTC, in the format the NHL API uses. And
"today" always means the league's Eastern calendar date, because that is what
`game_date` is.
"""

from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

# zoneinfo reads the system's time zone database. Windows does not ship one, which is
# why `tzdata` is in requirements.txt.
EASTERN = ZoneInfo("America/New_York")


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def eastern_date(moment: datetime) -> date:
    """The league's calendar date at this moment. At 03:00 UTC it is still yesterday there."""
    return moment.astimezone(EASTERN).date()


def parse_utc(text: str) -> datetime:
    """'2026-11-17T00:30:00Z' as a timezone-aware datetime."""
    # Older Pythons' fromisoformat does not accept the trailing Z, so spell out the offset.
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def format_utc(moment: datetime) -> str:
    """The same format the NHL API uses, so the two timestamps in a row look alike."""
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
