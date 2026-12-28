"""The crop calendars a season forecast is made in, one per crop with its own timing.

The winter-wheat study (`docs/research/forecasting.md`, "Review 2026-10-18") found
that a season-scale forecast lives or dies by knowing the crop calendar: what this
crop usually does on these dates. A calendar only means something for crops that
share it, so this module groups SNAR codes by *timing*, which is finer than
`sources.crop.CROP_GROUPS`:

* `oilseed` there pools winter rapeseed (harvested in early July) with soybean,
  sunflower and oil pumpkin (sown in May, harvested in September). One climatology
  over all four would be the average of two crops that are never green at the same
  time.
* `maize` pools grain maize with silage maize, which is cut four to six weeks earlier.
* Winter barley ripens about three weeks before winter wheat.

Each calendar also fixes *when* a forecast is made and *where* it ends, as
(month, day) pairs applied inside the harvest year, so "from 1 June to 30 September"
means the same dates in every season. The dates follow the Austrian calendar: the
first origin is the earliest date the canopy carries information about this season,
the horizon end is past the harvest of almost every stand.

Pure data, no I/O.
"""

from __future__ import annotations

from calendar import monthrange
from dataclasses import dataclass
from datetime import date

#: `(label, (month, day))`, the form `evaluate.load_origin_windows` takes.
Origin = tuple[str, tuple[int, int]]


def season_start(day: date, autumn_sown: bool) -> date:
    """The first day of the crop season `day` lies in: 1 October before the harvest year
    for an autumn-sown crop, else 1 January. In November a winter crop's season is the
    one just sown, not the one harvested in summer."""
    if not autumn_sown:
        return date(day.year, 1, 1)
    return date(day.year if day.month >= 10 else day.year - 1, 10, 1)


def season_end(
    day: date, autumn_sown: bool, horizon_end: tuple[int, int], since: date | None = None
) -> date:
    """The horizon end of the crop season `day` lies in (`season_start`): where a forecast
    of it stops, and past which the crop counts as harvested.

    `since` is the first day of the series `day` ends. In the autumn, a winter crop's
    series that reaches back to the harvest before is about that season, not the one
    just sown (the web app's default range ends on 28 October).
    """
    year = season_start(day, autumn_sown).year + int(autumn_sown)
    if since is not None and day.year < year and since <= date(day.year, *horizon_end):
        year = day.year
    return date(year, *horizon_end)


@dataclass(frozen=True)
class CropCalendar:
    """One crop's season: which SNAR codes, when we forecast, where it ends."""

    key: str
    label: str
    label_de: str
    snar_codes: tuple[str, ...]
    origins: tuple[Origin, ...]
    horizon_end: tuple[int, int]
    #: Sown in the autumn before the harvest year. Decides where the climatology's
    #: cut of a site-year starts: 1 October of the previous year for a winter crop,
    #: 1 January for a spring-sown one — otherwise the previous crop's summer would be
    #: pooled into this crop's calendar.
    autumn_sown: bool
    #: Cut several times a season. Its calendar is a smeared average of cutting
    #: dates, so it is a weaker reference and the results say so separately.
    multi_cut: bool = False

    @property
    def season_start(self) -> tuple[int, int]:
        """First (month, day) of a site-year's cut, for `load_crop_curves`."""
        return (10, 1) if self.autumn_sown else (1, 1)

    @property
    def season_start_previous_year(self) -> bool:
        return self.autumn_sown

    def season_began(self, day: date) -> date:
        """First day of this crop's season that `day` lies in (`season_start`)."""
        return season_start(day, self.autumn_sown)

    def season_ends(self, day: date, since: date | None = None) -> date:
        """The horizon end of this crop's season that `day` lies in (`season_end`)."""
        return season_end(day, self.autumn_sown, self.horizon_end, since)

    def first_scored_origin(self, day: date) -> date:
        """The first date of the season `day` lies in that a forecast was scored from:
        the backtest starts at the first named origin."""
        harvest_year = self.season_began(day).year + int(self.season_start_previous_year)
        return date(harvest_year, *self.origins[0][1])

    def not_scored_before(self, first_step: date) -> date | None:
        """The season's first scored origin if a forecast whose first step is `first_step`
        was made before it, else `None`."""
        first = self.first_scored_origin(first_step)
        return first if first_step < first else None

    def harvest_year(self, day: date) -> int:
        """The harvest year of this crop a forecast made on `day` is for. From 1 August a
        winter crop's is the next; a crop sown in spring is this year's until December."""
        return day.year + int(self.autumn_sown and day.month >= 8)

    @property
    def season_end(self) -> tuple[int, int]:
        """Last (month, day) of a site-year's cut: a month past the horizon end, so
        the climatology is defined across the whole horizon and the harvest after it."""
        month, _ = self.horizon_end
        following = min(month + 1, 12)
        # A non-leap year: 28 February is a valid date in every season's year.
        return (following, monthrange(2023, following)[1])


_WINTER_ORIGINS: tuple[Origin, ...] = (
    ("apr15", (4, 15)),
    ("may15", (5, 15)),
    ("jun15", (6, 15)),
)
_FORAGE_CODES = ("115", "633", "634", "635", "636", "637", "638", "642", "679")
_GRASSLAND_CODES = ("701", "704", "707", "708", "710", "715", "716", "717")

_SUMMER_ORIGINS: tuple[Origin, ...] = (
    ("jun01", (6, 1)),
    ("jul01", (7, 1)),
    ("aug01", (8, 1)),
)

CROP_CALENDARS: dict[str, CropCalendar] = {
    calendar.key: calendar
    for calendar in (
        CropCalendar(
            key="winter_wheat",
            label="Winter wheat",
            label_de="Winterweizen",
            # Soft and durum wheat, spelt, and winter mixed cereal — the last is
            # mostly wheat and ripens with it.
            snar_codes=("138", "165", "145", "113"),
            origins=_WINTER_ORIGINS,
            horizon_end=(7, 31),
            autumn_sown=True,
        ),
        CropCalendar(
            key="winter_barley",
            label="Winter barley",
            label_de="Wintergerste",
            snar_codes=("110",),
            origins=_WINTER_ORIGINS,
            horizon_end=(7, 15),
            autumn_sown=True,
        ),
        CropCalendar(
            key="winter_rye_triticale",
            label="Winter rye & triticale",
            label_de="Winterroggen & Wintertriticale",
            snar_codes=("116", "142", "112", "181"),
            origins=_WINTER_ORIGINS,
            horizon_end=(7, 31),
            autumn_sown=True,
        ),
        CropCalendar(
            key="winter_rapeseed",
            label="Winter rapeseed",
            label_de="Winterraps",
            snar_codes=("301", "302"),
            origins=(("mar15", (3, 15)), ("apr15", (4, 15)), ("may15", (5, 15))),
            horizon_end=(7, 15),
            autumn_sown=True,
        ),
        CropCalendar(
            key="spring_cereal",
            label="Spring cereals",
            label_de="Sommergetreide",
            snar_codes=("111", "114", "137", "141", "146", "155", "157", "166"),
            origins=(("may01", (5, 1)), ("jun01", (6, 1)), ("jul01", (7, 1))),
            horizon_end=(8, 15),
            autumn_sown=False,
        ),
        CropCalendar(
            key="grain_maize",
            label="Grain maize",
            label_de="Körnermais",
            snar_codes=("105", "106", "173"),
            origins=_SUMMER_ORIGINS,
            horizon_end=(9, 30),
            autumn_sown=False,
        ),
        CropCalendar(
            key="silage_maize",
            label="Silage maize",
            label_de="Silomais",
            snar_codes=("109",),
            origins=_SUMMER_ORIGINS,
            horizon_end=(9, 15),
            autumn_sown=False,
        ),
        CropCalendar(
            key="soybean",
            label="Soybean",
            label_de="Sojabohne",
            snar_codes=("308",),
            origins=_SUMMER_ORIGINS,
            horizon_end=(9, 30),
            autumn_sown=False,
        ),
        CropCalendar(
            key="sunflower_pumpkin",
            label="Sunflower & oil pumpkin",
            label_de="Sonnenblume & Ölkürbis",
            # Pooled because neither has enough site-years alone (15 and 40). Both
            # are sown in late April and harvested in September.
            snar_codes=("307", "751", "506"),
            origins=_SUMMER_ORIGINS,
            horizon_end=(9, 15),
            autumn_sown=False,
        ),
        CropCalendar(
            key="sugar_beet",
            label="Sugar beet",
            label_de="Zuckerrübe",
            snar_codes=("651",),
            origins=_SUMMER_ORIGINS,
            horizon_end=(10, 15),
            autumn_sown=False,
        ),
        CropCalendar(
            key="potato",
            label="Potato",
            label_de="Kartoffel",
            snar_codes=("513", "519", "524", "525"),
            origins=_SUMMER_ORIGINS,
            horizon_end=(9, 15),
            autumn_sown=False,
        ),
        CropCalendar(
            key="pulses",
            label="Peas & field beans",
            label_de="Körnererbse & Ackerbohne",
            snar_codes=("201", "202", "208", "211", "212", "213", "214", "622", "625"),
            origins=(("may01", (5, 1)), ("jun01", (6, 1)), ("jul01", (7, 1))),
            horizon_end=(8, 15),
            autumn_sown=False,
        ),
        CropCalendar(
            key="grassland_forage",
            label="Grassland & clover grass",
            label_de="Grünland & Feldfutter",
            # Clover grass, lucerne and ley (forage_legume_grass) with permanent
            # grassland: both are cut, and neither has enough site-years alone.
            snar_codes=(*_FORAGE_CODES, *_GRASSLAND_CODES),
            origins=(("may01", (5, 1)), ("jun15", (6, 15)), ("aug01", (8, 1))),
            horizon_end=(9, 30),
            autumn_sown=False,
            multi_cut=True,
        ),
    )
}

_BY_CODE: dict[str, str] = {
    code: calendar.key for calendar in CROP_CALENDARS.values() for code in calendar.snar_codes
}


def calendar_for(snar_code: str | None) -> CropCalendar | None:
    """The calendar a SNAR code is forecast in, or `None` when it has none."""
    if snar_code is None:
        return None
    key = _BY_CODE.get(str(snar_code))
    return CROP_CALENDARS[key] if key else None


__all__ = ["CROP_CALENDARS", "CropCalendar", "Origin", "calendar_for", "season_start"]
