# v3: Experimente des Praxispakets

Zweig `v3/practical`, Spec `docs/specs/practical/spec.md`. Je Ticket ein eigener
Abschnitt mit Frage, Kriterium, Ergebnis und Urteil. Die Modellläufe der Saisonprognose
stehen außerdem je mit einer Zeile in der Tabelle unten, gemessen an v2 (Lauf
`crop_season_extra`, `release/v2`), auch die verworfenen.

## Spielregeln (ADR-0006, ADR-0014)

- Fit 2019–2023, Test 2024–2026, gepaart je Prognosefenster gegen das ausgelieferte
  Modell (v2), Bootstrap-95 %-Intervall über Feld-Saisonen
  (`evaluate.paired_comparison`).
- **Fähigkeiten** (Prognose von jedem Tag, Neustart nach Ereignissen): nicht gesichert
  schlechter auf allen Rasterterminen **und** auf den drei alten Terminen je Kultur,
  und keine Kultur gesichert schlechter. Ein Gewinn ist nicht nötig.
- **Merkmale und Methoden** (Fine-Tune, gelernter Detektor, neue Bandmethode):
  gesicherter Gewinn gepoolt und keine Kultur gesichert schlechter.
- **Daten**: nicht gesichert schlechter.

## Saisonprognose (LAI bis Saisonende)

| # | Experiment | Frage | Ergebnis (MAE-Gewinn [95 %]) | Urteil |
|---|---|---|---|---|
| 1 | Prognose von jedem Tag (`--all-origins`, [T2](#t2--prognose-von-jedem-tag)) | Korrektur und Band auf allen Rasterterminen gefittet: nicht schlechter als v2? | alle Termine −0,1 % [−0,8; 0,5]; alte Termine **−0,7 %** [−1,3; −0,2]; Körnermais −2,1 %, Zuckerrübe −6,4 %, Kartoffel −7,7 % gesichert schlechter | **verfehlt** (Fähigkeitsregel); ausgeliefert bleibt v2s Fit. Neue Kopfzahl: v2 auf allen Terminen +14,4 % [12,7; 16,0] gegen den verankerten Kalender |

## T2 — Prognose von jedem Tag

**Was sich ändert.** Bisher wurden die Korrekturbäume und die Bandskalen nur auf den
drei benannten Terminen je Kultur gefittet und bewertet (Winterweizen 15.4., 15.5.,
15.6.). Mit `crop_backtest.py --all-origins` ist jeder 5-Tage-Rasterschritt vom ersten
benannten Termin bis zum Saisonende ein Prognosetermin, mit demselben Mindestanteil
beobachteten Kontexts (15 %). Die benannten Termine behalten Namen und Fenster, die
Schritte dazwischen heißen nach ihrem Abstand („apr15+10“); so lässt sich jeder Lauf auf
den alten Terminen mit v2 paaren. Die Modelldatei hält `origins: all` und
`band_method` fest; eine v2-Datei lädt als `named` / `per_crop` und prognostiziert
unverändert.

**Fenster.** Fit 6674 → 49 429, Test 3416 → 25 065 (×7,3). Laufzeit auf MPS 2 h 18 min
(Out-of-fold-Merkmale und Bäume 58 min, Bewertung 76 min), ohne Auslieferungs-Refit.
Die Bandskalen auf allen Terminen sind meist eine bis zwei Stufen enger als im
bewerteten v2-Modell (Winterweizen 1,00 → 0,95, Kartoffel 1,20 → 1,10, Hülsenfrüchte
1,25 → 1,15; Zuckerrübe unverändert 1,25): Die vielen kurzen Vorläufe brauchen ein
schmaleres Band, und eine Skala je Kultur gibt es den langen mit.

**Vergleich.** Im selben Lauf bewertet `--reference-model` v2s `scored_model.json` als
`crop_season_ref` auf denselben 25 065 Testfenstern; auf den alten Terminen reproduziert
das v2s Lauf `crop_season_extra` auf 0,01 % genau. Gepaart, Bootstrap über 1139
Feld-Saisonen:

| | alle Termine (n) | Gewinn [95 %] | alte Termine (n) | Gewinn [95 %] |
|---|---:|---|---:|---|
| **alle** | 25 065 | −0,1 % [−0,8; 0,5] | 3416 | **−0,7 %** [−1,3; −0,2] |
| 2024 | 10 026 | **−3,8 %** [−4,9; −2,8] | 1361 | **−2,8 %** [−3,7; −1,9] |
| 2025 | 9888 | +2,6 % [1,8; 3,5] | 1341 | +0,6 % [−0,3; 1,6] |
| 2026 | 5151 | +2,5 % [1,4; 3,6] | 714 | +1,1 % [−0,1; 2,3] |
| Winterweizen | 7511 | +2,2 % [1,0; 3,4] | 1077 | +0,4 % [−1,0; 1,6] |
| Raps / Roggen-Triticale / Wintergerste | 701 / 1024 / 1291 | +3,8 / +4,0 / +2,5 %, gesichert | 87 / 150 / 222 | +4,8 % gesichert / +2,2 / +2,2 % |
| Sommergetreide | 850 | +2,1 % [0,1; 4,5] | 120 | +2,5 % [0,5; 4,8] |
| Soja / Sonnenblume-Kürbis / Grünland | 2253 / 1059 / 1895 | +0,8 / +1,0 / +0,3 % | 291 / 156 / 194 | **−2,1 %** gesichert / +0,5 / 0,0 % |
| Hülsenfrüchte / Silomais | 151 / 1775 | +1,0 / −0,4 % | 21 / 261 | 0,0 / −1,5 % |
| **Körnermais** | 5043 | **−2,1 %** [−3,3; −0,9] | 651 | **−2,0 %** [−3,1; −0,9] |
| **Zuckerrübe** | 1142 | **−6,4 %** [−10,8; −1,8] | 132 | **−4,3 %** [−8,4; −0,4] |
| **Kartoffel** | 370 | **−7,7 %** [−12,4; −2,8] | 54 | **−8,3 %** [−12,9; −3,5] |

Abdeckung des 80-%-Bands auf allen Terminen 0,861 (v2) → 0,841, auf den alten 0,868 →
0,845. CRPS gepoolt −0,2 % [−0,7; 0,4].

Nach Horizontlänge (alle Termine): bis 20 Tage +3,8 % [1,6; 6,0], 25–40 Tage +2,4 %
[0,9; 3,9], 45–60 Tage −1,8 % [−3,0; −0,7], 65–90 Tage −0,5 % [−1,3; 0,2], ab 95 Tagen
−0,7 % [−1,3; 0,0].

**Urteil.** Die Fähigkeitsregel (ADR-0014) ist verfehlt: gepoolt auf allen Terminen
nicht schlechter, aber auf den alten Terminen gesichert schlechter, und drei Kulturen
(Körnermais, Zuckerrübe, Kartoffel; auf den alten Terminen auch Soja) verlieren
gesichert. Das Muster gleicht den verworfenen Merkmalen aus v2: Der Verlust sitzt in
2024, dem warmen, frühen Jahr, 2025 und 2026 gewinnen. Die Bäume lernen aus den
siebenmal zahlreicheren, aber eng korrelierten Fenstern derselben Feld-Saisonen vor
allem kurze Vorläufe besser und lange etwas schlechter; die Sommer-Hackfrüchte mit
wenigen Fit-Saisonen tragen das nicht.

Die Fähigkeit selbst braucht den neuen Fit nicht: Das ausgelieferte v2-Modell
prognostiziert schon von jedem Tag (die API tat das immer), und jetzt ist es dort auch
bewertet. **Auf allen 25 065 Testterminen schlägt v2 den verankerten Kalender um
+14,4 %** [12,7; 16,0], auf den alten Terminen um +15,8 % [14,2; 17,4]; das ist die
neue Kopfzahl. Ausgeliefert bleibt v2s Fit; `--all-origins` und die gepaarte Bewertung
auf allen Terminen bleiben im Code. Ob kurze Vorläufe vom Fit auf allen Terminen
profitieren (etwa ein Fit je Vorlaufbereich), darf nur auf den Fit-Saisonen gewählt
werden; die Testsaisonen sind mit diesem Lauf angesehen. Die Bandfrage geht an T3.

**Nachrechnen** (Daten aus `rscf-release/data`, ~2,3 h auf MPS):

```bash
nice -n 10 uv run --extra train --extra forecast python scripts/crop_backtest.py \
    --device mps --fit-years 2019 2020 2021 2022 2023 \
    --sites data/sites data/wheat data/extra_legume data/extra_oilseed \
            data/extra_root_crop data/extra_spring_cereal \
    --all-origins --reference-model data/experiments/crop_season_extra/scored_model.json \
    --out-dir data/experiments/v3_anyday --results-dir data/experiments/v3_anyday/results \
    --model-out ''
uv run python scripts/experiments/v3_compare_backtests.py \
    data/experiments/crop_season_extra/windows.csv data/experiments/v3_anyday/windows.csv \
    --named-origins --out data/experiments/v3_anyday/compare_v2run_named.csv
```

Ergebnisse: `data/experiments/v3_anyday/compare_all.csv` (alle Termine gegen
`crop_season_ref`), `compare_named.csv` (alte Termine, im selben Lauf),
`compare_v2run_named.csv` (alte Termine gegen v2s Lauf; dieselben Zahlen auf ±0,02
Prozentpunkte).

## T8 — Kulturdaten

**Frage.** Wie genau sagt die Feldprognose Höhepunkt, Reife und Ernte eines Feldes
voraus, in Tagen, und um wie viel genauer als der verankerte Kulturkalender allein?

**Definitionen** (Spec Q6, `forecast/crop_dates.py`), gleich für Prognose und Wahrheit:

- **Höhepunkt**: der Tag mit dem höchsten LAI der Saison.
- **Reife**: der erste Tag nach dem Höhepunkt mit LAI unter 50 % des Höhepunkts; für
  Getreide (Körnermais eingeschlossen), Raps, Hülsenfrüchte, Sonnenblume und Ölkürbis,
  Soja.
- **Ernte**: das Ernte-Ereignis aus T4, sobald es gesehen ist; davor dieselbe Regel auf
  der Prognose (zwei Schritte in Folge im Erntefenster unter Brache plus 35 % der
  Amplitude).
- Grünland bekommt keine Daten (nur seine Schnitte als Ereignisse), Zuckerrübe und
  Kartoffel nur den Höhepunkt, Silomais Höhepunkt und Ernte (grün geschnitten, vor
  der Reife).

Gelesen wird auf den klaren Szenen des Felds bis zum Stichtag (Dunstspitzen entfernt,
ADR-0005; ein gescheiterter Bestand verborgen wie in der Feldprognose), gefolgt vom
Median des Fächers. Die Spanne kommt aus einem Kantenpaar des Fächers auf dem Niveau
des Medians: Die untere Kante fällt zuerst unter das Reife- oder Ernteniveau
(frühestes Datum), die obere zuletzt (spätestes); beim Höhepunkt sind es die Tage, an
denen die obere Kante den erwarteten Höhepunkt erreicht. Die Wahrheit liest dieselbe
Funktion auf der ganzen beobachteten Saison bis zum Saisonende. Die Feldprognose
liefert die Daten jetzt in `crop_dates` (ADR-0015: ein Leser für API, Vorberechnung
und Backtest).

**Auf den Fit-Saisonen festgelegt** (2019–2023, 49 429 Fenster auf allen Terminen,
Test nicht gelesen; Commit 6d87133 vor der Testrechnung):

- **Lesefenster ab 1. Januar des Erntejahrs.** In 29 von 901 Fit-Saisonen der
  Winterkulturen war der Herbstbestand höher als der Bestand im Frühjahr (Raps 9 von
  68); als Höhepunkt gelesen verschob er auch die Reife in den Winter.
- **Kantenpaar je Datum**, das 80 % der wahren Daten der Fit-Saisonen hält (Abdeckung
  bei vorausliegendem Datum):

  | Kanten | 40/60 % | 30/70 % | 20/80 % | 10/90 % |
  |---|---:|---:|---:|---:|
  | Höhepunkt | 0,68 | **0,84** | 0,92 | 0,95 |
  | Reife | 0,51 | 0,71 | **0,85** | 0,94 |
  | Ernte | 0,56 | **0,75** | 0,88 | 0,96 |

  Die 10/90-%-Kanten selbst halten 94–96 %: Sie sind Quantile des LAI an jedem Tag,
  nicht des Datums, und ein Feld mit niedrigem Bestand reift auch auf niedrigerem
  Niveau (halber eigener Höhepunkt), so dass die 10-%-Kante auf dem Niveau des Medians
  zu früh unterschreitet. Die Fit-Fächer sind für die Bäume in der Stichprobe (die
  Bandskalen out of fold); die Wahl kann daher auf den Testsaisonen zu eng ausfallen.

**Rechnung.** Die Fächer des ausgelieferten v2-Fits (`crop_season_extra/
scored_model.json`) und des verankerten Kalenders auf allen 25 065 Testfenstern von T2,
gebündelt nach Horizont wie im Backtest (durch `field_outlook` Fenster für Fenster
wären es zehn Stunden); also ohne Neustart nach Ereignissen, wie T2 sie bewertet hat
(den Neustart bewertet T7). Ein Datum zählt, wo Wahrheit, Prognose und Kalender es
haben; Vorlauf ist der Abstand vom Termin zum wahren Datum. „Voraus“ heißt: das wahre
Datum liegt nicht vor dem Termin. Gewinn = MAE des Kalenders − MAE der Prognose in
Tagen, Bootstrap-95-%-Intervall über Feld-Saisonen (`evaluate.crop_date_errors`).

**Ergebnis auf den Testsaisonen 2024–2026** (Datum voraus):

| | Prognosen (Feld-Saisonen) | MAE Prognose | MAE Kalender | Gewinn [95 %] | Bias | Abdeckung |
|---|---:|---:|---:|---|---:|---:|
| **Ernte**, alle | 12 069 (774) | 8,0 | 9,0 | **+1,0** [0,8; 1,2] | +4,2 | 0,68 |
| **Reife**, alle | 13 780 (885) | 8,5 | 9,1 | **+0,6** [0,3; 0,8] | +2,4 | 0,86 |
| **Höhepunkt**, alle | 9854 (1040) | 14,3 | 14,7 | **+0,4** [0,0; 0,8] | −5,2 | 0,85 |

Je Kultur (MAE Prognose / Kalender in Tagen, Gewinn [95 %], Abdeckung; fett: Intervall
ganz über 0, kursiv: ganz unter 0):

| Kultur | Höhepunkt | Reife | Ernte |
|---|---|---|---|
| Winterweizen | 10,3 / 12,0, **+1,7** [1,1; 2,2], 0,93 | 6,7 / 7,3, **+0,6** [0,4; 0,8], 0,86 | 6,3 / 7,0, **+0,7** [0,4; 1,0], 0,73 |
| Wintergerste | 9,5 / 11,9, **+2,4** [1,4; 3,5], 0,93 | 6,4 / 7,0, +0,5 [0,0; 1,1], 0,84 | 7,3 / 7,5, +0,2 [−0,3; 0,8], 0,62 |
| Roggen-Triticale | 9,5 / 11,6, **+2,1** [0,8; 3,7], 0,96 | 8,6 / 9,1, +0,5 [−0,5; 1,5], 0,75 | 7,2 / 8,2, +1,1 [0,0; 2,3], 0,67 |
| Winterraps | 14,2 / 14,3, +0,1 [−0,6; 0,8], 0,76 | 4,7 / 5,1, +0,4 [−0,4; 1,2], 0,99 | 4,6 / 4,3, −0,2 [−0,9; 0,5], 0,79 |
| Sommergetreide | 16,3 / 18,4, **+2,1** [0,9; 3,5], 0,83 | 9,6 / 11,0, **+1,4** [0,7; 2,1], 0,87 | 8,4 / 9,9, **+1,5** [0,5; 2,6], 0,73 |
| Körnermais | 11,2 / 10,8, −0,4 [−0,9; 0,0], 0,87 | 10,9 / 11,8, **+0,9** [0,4; 1,4], 0,82 | 12,0 / 14,2, **+2,2** [1,6; 2,9], 0,50 |
| Silomais | 33,8 / 34,1, +0,3 [−0,2; 0,8], 0,65 | – | 5 Prognosen |
| Soja | 12,8 / 11,8, −1,0 [−2,3; 0,2], 0,88 | 7,8 / 7,5, −0,3 [−1,1; 0,4], 0,93 | 6,5 / 6,2, −0,3 [−1,0; 0,3], 0,84 |
| Sonnenblume-Kürbis | 19,0 / 18,3, −0,7 [−4,7; 1,8], 0,74 | 15,3 / 16,2, +0,9 [−2,6; 3,4], 0,86 | 12,5 / 15,7, **+3,2** [1,4; 5,3], 0,63 |
| Zuckerrübe | 17,9 / 16,8, −1,1 [−3,9; 1,9], 0,78 | – | – |
| Kartoffel | 20,7 / 14,0, −6,7 [−20,1; 0,8], 0,90 (16 Feld-Saisonen) | – | – |
| Hülsenfrüchte | 19,7 / 19,5, −0,2 [−2,7; 1,9], 0,46 (7) | 11,4 / 12,4, +1,0 [−0,7; 2,7], 0,98 (6) | 11,8 / 12,2, +0,5 [−2,2; 2,4], 0,86 (5) |

Nach Vorlauf (alle Kulturen; Gewinn in Tagen):

| Vorlauf | Höhepunkt | Reife | Ernte |
|---|---|---|---|
| 0–30 Tage | 12,8 / 13,5, **+0,7** | 7,7 / 8,6, **+0,9** | 6,9 / 8,1, **+1,2** |
| 31–60 Tage | 15,8 / 15,6, −0,2 | 9,4 / 9,8, **+0,5** | 8,6 / 9,7, **+1,1** |
| 61–90 Tage | 30,5 / 29,8, −0,7 (322) | 9,3 / 9,3, −0,1 | 9,3 / 9,8, **+0,5** |
| ab 91 Tagen | 13 Prognosen | 6,7 / 7,7, **+1,0** | 7,8 / 8,0, +0,3 |

Liegt das Datum schon hinter dem Termin, ist es gesehen: Ernte und Reife dann im
Mittel auf 0,0 und 0,1 Tage, der Höhepunkt auf 2,1 Tage (der Fächer kann einen
gesehenen Höhepunkt noch übertreffen).

**Befunde.**

- **Die Prognose ist bei allen drei Daten gepoolt gesichert genauer als der Kalender**,
  aber um wenig: einen Tag bei der Ernte, einen halben bei der Reife und beim
  Höhepunkt. Am meisten gewinnt sie bei den Wintergetreiden am Höhepunkt (+1,7 bis
  +2,4 Tage), bei Sommergetreide überall und bei der Ernte von Körnermais und
  Sonnenblume-Kürbis. Gesichert schlechter ist keine Kultur bei keinem Datum.
- **Die Ernte kommt in den Testsaisonen früher, als die Prognose sagt** (Bias +4,2
  Tage, Körnermais +10,7), und ihre Spanne hält nur 68 % (Körnermais 50 %,
  Wintergerste 62 %). Das ist dasselbe frühe Reifen der Jahre 2024–2026, das schon v2
  und T2 zeigten; der Kalender aus 2019–2023 liegt dort noch weiter daneben. Reife
  (0,86) und Höhepunkt (0,85) halten ihre Spanne gepoolt.
- **Der Höhepunkt ist das unschärfste Datum** (14 Tage): Ein Bestand steht wochenlang
  auf seinem Plateau, und der höchste klare Wert darin fällt auf einen fast zufälligen
  Tag. Die Prognose setzt ihn im Mittel 5 Tage früher. Bei Silomais liegt sie 34 Tage
  daneben (Bias −26, der Kalender ebenso); in den Fit-Saisonen lag sein beobachteter
  Höhepunkt meist im August, der Grund für den frühen Prognose-Höhepunkt ist nicht
  untersucht. Die Ernte von Silomais liegt fast nie vor dem Saisonende
  am 15. September im Erntefenster (5 Prognosen) und ist damit nicht bewertet.
- **Kleine Kulturen**: Kartoffel (16 Feld-Saisonen) und Hülsenfrüchte (5–7) sind zu
  wenige für ein Urteil; ihre Intervalle sind weit.
- 283 Ernteprognosen haben kein Datum, wo die Wahrheit eines hat: Der Median fällt bis
  zum Saisonende nicht unter das Ernteniveau.

**Urteil.** Die Kulturdaten sind ein Produkt, keine Modelländerung: Sie gehen mit
diesen Definitionen und Kanten in die Feldprognose. Gemessen an ihrem eigenen Maß
(Fehler in Tagen gegen den Kalender) sind sie besser als der Kalender, aber nur um 0,4
bis 1,0 Tage; der Wert liegt in Feldern, die vom Kalender abweichen, nicht im Mittel.
Die Erntespanne ist für die frühen Testjahre zu eng (0,68); ob sie für T16 breiter
gewählt wird, darf nur auf den Fit-Saisonen entschieden werden, etwa mit Fit-Fächern
out of fold, und ist ein offener Punkt für T3/T16.

**Nachrechnen** (Daten aus `rscf-release/data`; Fächer ~40 min je Saisonsatz auf MPS):

```bash
for seasons in fit test; do
  nice -n 10 uv run --extra train --extra forecast python \
      scripts/experiments/v3_crop_dates.py fans --seasons $seasons --device mps
done
uv run python scripts/experiments/v3_crop_dates.py dates --seasons fit --levels 0.6 0.7 0.8 0.9
uv run python scripts/experiments/v3_crop_dates.py dates --seasons test
```

Ergebnisse: `data/experiments/v3_crop_dates/{fit,test}/errors.csv` (je Kultur, Datum
und Vorlauf), `dates.csv` (je Prognose und Datum), dazu die Fächer je Kultur
(`<crop>.npz`, Modell und Kalender auf allen Terminen) und die beobachteten
Saisonen (`<crop>_seasons.pkl`), die T3 und T9 wiederverwenden können.

## T10 — Produktivitätsindex gegen die amtlichen Erträge

### Kriterium (festgelegt vor der Rechnung, 2026-12-13)

Frage: Trennt die über die Saison absorbierte Strahlung (FAPAR × Einstrahlung nach
Monteith, `apar_mj` aus `productivity.py`) innerhalb eines Bundeslandes das gute vom
schlechten Jahr so, wie es die amtliche Statistik sieht?

- Index je Feld-Saison aus `productivity.py`, gemittelt je Kultur × Bundesland × Jahr.
- Vergleich mit den amtlichen Erträgen (Eurostat `apro_cpshr`, NUTS-2, Ertrag =
  Erntemenge / Fläche) für 2019–2025, gerechnet mit `scripts/validate_yield.py`.
- Zellen (Kultur × Bundesland × Jahr) mit weniger als 5 Feldern bleiben draußen.
- **Bestanden**, wenn für **Winterweizen und Körnermais**, jede Kultur für sich, die
  Anomalie-Korrelation innerhalb des Bundeslandes (`r_within`: Index und Ertrag je
  nach Abzug des Mittels von Kultur × Bundesland) **r ≥ 0,5** beträgt **und** ihr
  95-%-Intervall **über 0** liegt.
- Verfehlt eine der beiden Kulturen das Kriterium, ist der Test nicht bestanden: Der
  Index wird nicht ausgeliefert, das Ergebnis wird hier beschrieben. Besteht er, kann
  die Feldprognose den Index liefern (eingeschaltet in T16).

Das Kriterium wird nach der Rechnung nicht geändert.

### Ergebnis (2026-12-13): nicht bestanden

| Kultur | Zellen (Bundesländer) | Jahre | r_within `apar_mj` | 95 %-Intervall | r ≥ 0,5 | Intervall > 0 | Urteil |
|---|---|---|---|---|---|---|---|
| Winterweizen | 22 (4: AT11, AT12, AT22, AT31) | 2019–2024 | 0,35 | [0,02; 0,67] | nein | ja | verfehlt |
| Körnermais | 34 (5: AT11, AT12, AT21, AT22, AT31) | 2019–2025 | 0,45 | [0,21; 0,65] | nein | ja | verfehlt |

Beide Kulturen liegen unter r = 0,5. **Der Produktivitätsindex wird nicht
ausgeliefert**; die Feldprognose liefert ihn nicht (T16 schaltet ihn nicht ein).

Wie gerechnet:

- 488 Sites aus `data/sites`, `data/wheat`, `data/extra_*` (jede Site einmal).
  Winterweizen = SNAR 138, 145 (Eurostat C1111, Weichweizen und Dinkel), Körnermais =
  SNAR 105, 106 (C1500, Körnermais und CCM). Hartweizen, Wintermenggetreide und
  Saatmais bleiben draußen, weil Eurostat sie anders zählt.
- Je Feld-Saison integriert von der Emergenz bis zum Zusammenbruch des Bestands
  (`yield_validation.season_metrics`); beim Winterweizen erst ab dem Wintertief, damit
  die Vorfrucht im August nicht als Weizen zählt. 1201 Feld-Saisonen nutzbar (635
  Weizen, 566 Mais); 73 ohne lesbaren Zyklus und 99 mit weniger als 30 % beobachteten
  Schritten fielen heraus.
- 77 Zellen, davon 62 mit mindestens 5 Feldern (5 bis 59 Felder je Zelle), 57 mit einem
  amtlichen Ertrag. **Winterweizen 2025 ist bei Eurostat auf NUTS-2 noch nicht
  veröffentlicht** (Stand der Daten 2026-12-01), daher fehlen die fünf
  Weizenzellen 2025. Für Weizen bleibt AT21 mit nur einer Zelle draußen (eine Anomalie
  aus einer Zelle ist auf beiden Seiten null).
- Intervall: Perzentil-Bootstrap über die Zellen (2000 Ziehungen, Seed 0). Zellen eines
  Jahres teilen das Wetter über die Bundesländer hinweg; das Intervall ist daher eher
  zu eng als zu weit.

Zur Einordnung, nicht zur Entscheidung: Die anderen Kandidaten liegen beim Weizen alle
darunter (r_within 0,15–0,27, alle Intervalle schließen 0 ein). Beim Mais erreichen
`lai_integral` (0,60 [0,38; 0,77]) und `fapar_days` (0,58 [0,37; 0,76]) die Schwelle.
Das ist ein Befund über zwölf Kennzahl-Kultur-Paare, nach der Rechnung gesehen, und kein
bestandener Test; ein Maisindex aus dem LAI-Integral bräuchte ein eigenes, vorher
festgelegtes Kriterium auf neuen Jahren.

Nachrechnen (leicht, ohne Netz bis auf den gecachten Eurostat-Abruf):

```
uv run python scripts/validate_yield.py \
    --sites data/sites data/wheat data/extra_legume data/extra_oilseed \
            data/extra_root_crop data/extra_spring_cereal \
    --out data/experiments/v3_yield_validation/cells.csv
```
