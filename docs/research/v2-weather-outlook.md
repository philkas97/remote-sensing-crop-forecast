# v2: Bringt eine Wetteraussicht der Saisonprognose etwas?

Stand: 2026-12-08. Zweig `v2/weather-outlook`. Vorgeschichte: `seasonal-weather.md`
(Literatur-Spike) und die Subseasonal-PoC im Zweig `poc/austria-s2s` (blend40:
EC46 gemischt mit dem 40-jährigen Trend, RPSS Temperatur Woche 3–4 0,085).

## Schritt 1: Die Obergrenze (Orakel)

`scripts/experiments/v2_weather_oracle.py`. Die Korrektur des Saisonprognostikers
(`forecast/correction.py`) wird neu gefittet, mit dem Wetter, das zwischen
Prognosetermin und jedem Horizontschritt *tatsächlich* fiel: Gradtage und Regen
aufsummiert, mittleres Tagesmaximum, Wasserdefizit am Schritt (SPARTACUS und
Bodenwasser-Bucket aus den Site-Serien, 5-Tages-Schritte). Kein Vorhersagemodell
kann mehr wissen als das.

Aufbau:

- 318 Sites (`data/sites`, `data/wheat`), 13 Kulturen, Saisonen 2019–2021 und 2023–2026,
  feste Prognosetermine je Kultur bis Saisonende. 88 928 Horizontschritte, davon
  52 114 mit wolkenfreier Wahrheit.
- Jede Saison mit Kalendern ohne sie (out of fold, wie `crop_backtest._out_of_fold`),
  die Bäume ebenfalls saisonweise kreuzgefittet: eine Saison trainiert nie ihre
  eigenen Zeilen.
- Arme: `base` (ausgelieferte Merkmale), `clim` (+ das übliche Wetter des Horizonts an
  dieser Site, Mittel der anderen Jahre — Kontrolle, dass die Merkmale nicht bloß Ort
  und Kalender kodieren), `oracle` (+ beobachtete Abweichung davon), `oracle_wk`
  (Orakel nur für die ersten 42 Tage, danach Klimatologie — das Maximum einer
  EC46-Aussicht).
- MAE des LAI-Medians, Gewinn gegen `base`, 95 %-Intervall per Bootstrap über
  Site-Saisonen.

| Horizont | n Schritte | MAE base | `clim` | `oracle` | `oracle_wk` (6 Wochen) |
|---|---:|---:|---|---|---|
| alle | 52 114 | 0,791 | −0,1 % [−0,4; 0,1] | **+4,2 %** [3,4; 5,2] | **+2,9 %** [2,4; 3,4] |
| ≤ 6 Wochen | 23 994 | 0,740 | −0,2 % | +2,5 % [1,8; 3,1] | +1,9 % [1,4; 2,4] |
| 6–12 Wochen | 19 355 | 0,864 | −0,1 % | +5,2 % [4,0; 6,3] | +4,3 % [3,7; 5,0] |
| > 12 Wochen | 8 765 | 0,769 | −0,1 % | +6,5 % [4,6; 8,4] | +2,1 % [1,2; 3,1] |

Je Kultur (Orakel, alle Horizonte): Körnermais +7,6 %, Soja +7,1 %, Silomais +6,9 %,
Sommergetreide +4,5 %, Sonnenblume/Kürbis +4,5 %, Kartoffel +3,8 %, Zuckerrübe +2,5 %,
Winterweizen +1,4 %, Roggen/Triticale +1,7 %, Wintergerste −2,4 %, Raps −0,3 %.

**Lesart.**

1. Selbst perfektes Wissen über das Wetter der Saison senkt den Fehler nur um 4 %.
   Die Seasonal-Spike-Schwelle war "unter ~5 % ist das Thema erledigt": knapp darunter.
   Der LAI-Verlauf hängt mehr am Feld (Sorte, Saat, Bestand, Bewirtschaftung) als am
   Wetter der kommenden Wochen, und das Wetter bis zum Termin kennt die Korrektur schon.
2. Das sechswöchige Orakel holt 70 % davon (2,9 von 4,2 %). Eine echte Aussicht hat
   aber nur einen Bruchteil des Orakelwissens: blend40 erklärt in Woche 3–4 etwa 8 %
   der Temperaturunsicherheit (RPSS), Niederschlag ab Woche 3 nichts. Realistisch
   bleibt **unter 1 %**, eher in den Wochen 1–2 als später.
3. Wenn überhaupt, dann bei den Sommerkulturen (Mais, Soja, Sonnenblume): Ihr Horizont
   liegt im Juli/August, wo Hitze und Trockenheit den Verlauf treiben, und dort hat
   blend40 seinen besten Temperatur-Skill (JJA, Hitzetage Woche 3–4 RPSS 0,13).
   Wintergetreide und Raps profitieren nicht einmal vom Orakel.
4. `clim` ist null: Die Merkmale kodieren nicht heimlich Ort oder Kalender.

Grenzen: Das Orakel nutzt vier grobe Größen auf 5-Tages-Schritten. Reichere
Merkmale (Hitzetage über 30 °C, Strahlung, Bodenfeuchte aus EC46) könnten die Decke
etwas anheben — der Download dazu läuft (`poc/austria-s2s`, `--groups tmax land`).

## Nächster Schritt (offen)

Statt des Orakels die echte Aussicht einsetzen, nur für die Sommerkulturen und die
ersten sechs Wochen: EC46-Lauf am letzten Donnerstag vor dem Prognosetermin (Archiv
2019–2025 auf dem 1,5°-Gitter liegt vor), blend40-kalibriert, als erwartete
Gradtage/Regen/Tmax-Abweichung. Erwartung nach Schritt 1: +0,5 bis +1,5 % bei Mais und
Soja, sonst nichts. Lohnt sich nur, wenn der Aufwand klein bleibt.

# v3, erster Versuch: Pflanzenentwicklung statt Wetteraussicht

`scripts/experiments/v3_phenology.py`, auf denselben Zeilen und mit demselben saisonweisen
Kreuzfit. Ein Wang-Engel-Phänologiemodell (Wang & Engel 1998: Entwicklungsrate =
r_max · f(T) · f(Tageslänge) · f(Vernalisation), jede Reaktion mit Kardinalwerten)
läuft je Site vom Saisonbeginn (Winterkulturen 1. Oktober, sonst 1. März) bis zum
Prognosetermin, auf der eigenen SPARTACUS-Temperatur (TN/TM/TX der 5-Tages-Schritte).
Kardinaltemperaturen je Kultur aus Modell-Standardwerten, nicht kalibriert;
Tageslänge nur für Langtagspflanzen, Vernalisation nur für Winterkulturen.
Alle Merkmale sind am Prognosetermin bekannt, kein Horizontwetter.

| Arm (Gewinn gegen `base`, MAE) | alle (52 114) | Test 2024–26 (20 393) | Fit 2019–23 (31 721) |
|---|---|---|---|
| `gdd_anom`: Gradtag-Abweichung zum Termin (Kontrolle) | +1,6 % [1,0; 2,3] | | |
| `dev_anom`: Entwicklungsvorsprung gegen das Mittel der Site | **+3,4 %** [2,7; 4,1] | **+6,3 %** [5,2; 7,3] | +1,3 % [0,3; 2,2] |
| `dev_origin`, `dev_ahead`, `daylen` einzeln | +0,3 / +0,2 / −0,1 % | | |
| alle fünf Phänologie-Merkmale | +3,5 % [2,7; 4,2] | +6,7 % [5,5; 7,8] | +1,1 % [0,0; 2,1] |

Je Saison (alle fünf): 2019 +1,0, 2020 +0,1, 2021 −0,9, 2023 +4,3, 2024 +6,2,
2025 +8,7, 2026 −2,7 %. Je Kultur: Zuckerrübe +9,0, Körnermais +7,2, Kartoffel +5,7,
Soja +3,8, Silomais +3,0 %, Wintergetreide +0,8 bis +2,3, Sommergetreide −3,0 %.

**Lesart.** Der Gewinn ist ein einziges Merkmal: *wie weit die Entwicklung dem
Normaljahr der Site voraus ist*, gemessen mit kulturspezifischen Temperaturgrenzen
und Vernalisation. Das ist doppelt so viel wie die schlichte Gradtag-Abweichung, und
fast so viel wie das ganze Wetter-Orakel aus Schritt 1 — aber operativ, ohne
Vorhersage. Es trägt in warmen, frühen Jahren (2023–2025) und kostet in normalen
nichts oder wenig; 2026 −2,7 %. Mit sieben Saisonen ist der Jahreseffekt die
eigentliche Unsicherheit: Das Bootstrap-Intervall über Site-Saisonen erfasst sie nicht.

Vorsicht vor dem Weiterbauen: Die Merkmalsauswahl ist hier auf allen Saisonen
gesehen. Vor dem Ausliefern gehört `dev_anom` in `correction.py` und durch
`crop_backtest.py` (Fit 2019–2023, Test 2024–2026, wie gehabt), mit Kardinalwerten
nicht nachjustiert.

## v3, ehrlicher Test: eingebaut und durch den Backtest (2026-12-08)

`dev_anom` wurde in `correction.SITE_FEATURES` eingebaut (`forecast/phenology.py`;
Tagestemperaturen TN/TM/TX als Kovariaten), strenger als im Experiment: das
Normaljahr nur aus den **früheren** Saisonen des Kontexts. Dann `crop_backtest.py`
zweimal auf denselben Daten, `main` und mit dem Merkmal, Fit 2019–2023, Test
2024–2026, paarweise je Fenster (`scripts/experiments/v3_compare_backtests.py`):

| | MAE main | MAE mit `dev_anom` | Gewinn [95 %] |
|---|---:|---:|---|
| alle 1994 Fenster | 0,738 | 0,742 | **−0,5 %** [−1,0; −0,1] |
| 2024 / 2025 / 2026 | | | −0,8 / −0,3 / −0,4 % |
| Winterweizen (630) | 0,515 | 0,524 | −1,8 % [−2,9; −0,7] |
| Roggen/Triticale (69) | 0,465 | 0,452 | +2,9 % [1,1; 4,8] |

CRPS −0,8 %, Band-Abdeckung unverändert (0,848 / 0,847).

Warum das Experiment +3,4 % zeigte: Dort trainierten die Bäume für 2024 auch auf
2025 und umgekehrt. Auf denselben Experiment-Zeilen, nur mit 2019–2023 trainiert:
2024 +0,6 %, 2025 +0,4 %; mit allen anderen Saisonen: +6,2 / +8,0 %. Vorwärts rollend
(jede Saison nur mit den früheren trainiert): 2023 +1,4, 2024 +0,6, **2025 +10,5**,
**2026 −4,4 %**. Der Zusammenhang wird erst gelernt, wenn ein warmes, frühes Jahr im
Training war, und er kippt im nächsten Jahr wieder.

**Entscheidung:** nicht ausgeliefert. `forecast/phenology.py` bleibt (getestet, rein),
Korrektur und ausgeliefertes Modell sind auf `main` zurückgesetzt; der Lauf mit dem
Merkmal liegt unter `data/experiments/backtest_compare/dev/`. Wieder ansehen, wenn
2027 als Testsaison dazukommt oder mehr Sites (Sammlung läuft) den Jahreseffekt
stabiler machen.

## v3: Google Satellite Embedding (AlphaEarth Foundations) — kein Gewinn (2026-12-09)

`scripts/experiments/v3_embeddings.py`. Jährliche 64-dim Einbettungen je 10-m-Pixel (Google und
Google DeepMind, CC BY 4.0), anonym als COGs auf Source Cooperative (`tge-labs/aef`,
direkter S3-Endpunkt ~10x schneller als `data.source.coop`; die COGs sind "bottom-up",
Zeile aus der eigenen Transformation). 2225 Site-Jahre (318 Sites, 2018–2025 ohne 2021),
3×3-Pixel-Mittel, ~42 MB Download pro Site-Jahr (64 Blöcke à ~650 kB). Eine Saison
sieht nur das **Vorjahr** — das eigene Jahr fasst die Saison zusammen, die vorhergesagt
wird.

Auf den Zeilen des Orakels, saisonweise kreuzgefittet (dasselbe großzügige Setup, das
`dev_anom` +3,4 % gab), 51 493 Schritte:

| Arm | Gewinn gegen `base` |
|---|---|
| Vorjahr, 8 Hauptkomponenten | −0,5 % [−0,9; −0,1] |
| Vorjahr, 16 Hauptkomponenten | −0,5 % |
| Mittel aller früheren Jahre, 16 Komponenten (feste Feldbeschreibung) | +0,1 % |
| `dev_anom` + Vorjahr | +2,5 % (weniger als `dev_anom` allein, +3,5 %) |

**Lesart:** Was die Einbettung über ein Feld weiß (Kultur, Bewirtschaftung, Boden,
Vorjahresbestand), hat die Korrektur schon aus der eigenen Sentinel-2-Reihe
(`memory`, frühere Saisonen) und aus eBOD. Für die LAI-Saisonprognose nicht
weiterverfolgen. Denkbar bleibt sie für andere Fragen: Kulturklassifikation ohne
INVEKOS, ähnliche Felder finden, Zonen.
