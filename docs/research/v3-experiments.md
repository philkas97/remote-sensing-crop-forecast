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
| 2 | Neustart nach Ereignissen ([T7](#t7--ereignisse-gegen-die-handlabels)) | Prognose nach Schnitt oder Neuansaat neu gestartet: besser als v2 auf den Fenstern danach? | nach Schnitt **+1,6 %** [0,4; 2,9] (1063 Fenster); nach Neuansaat **−85 %** [−197; −5] (86 Fenster, Soja, Wintergerste, Silomais gesichert schlechter) | Schnitt erfüllt die Fähigkeitsregel; Neuansaat verfehlt sie (Entscheidung in T16) |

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

## T7 — Ereignisse gegen die Handlabels

**Frage.** Wie gut finden die Regeln aus T4 (`forecast/events.py`) die von Hand
gelabelten Ereignisse aus T5, wie früh, wie viel davon kosten Wolkenlücken, und was
bringt der Neustart der Prognose nach einem Ereignis?

**Grundlage.** 332 Labels auf 300 Feld-Saisonen (`docs/results/event_labels.csv`):
36 Schnitte, 248 Ernten, 17 Neuansaaten/kahle Felder, 15 ungeklärte Einbrüche,
16 Feld-Saisonen ohne Ereignis. Viele Labels sind unsicher (Konfidenz hoch 52,
mittel 124, niedrig 156), alle stammen von einem Labeller, und die Stichprobe des
Nutzers (T6) steht noch aus; die Übereinstimmung wird nachgetragen. Die Regeln lesen
jede Feld-Saison bis zum Saisonende ihrer Kultur, mit den Kalendern von v2s
bewertetem Modell (Fit 2019–2023, `crop_season_extra/scored_model.json`).

**Festgelegt vor der ersten Bewertung** (`forecast/event_scoring.py`):

- Ein Label ist **gefunden**, wenn die Regeln ein Ereignis desselben Typs melden, dessen
  Datum innerhalb der **Datumstoleranz** des Labels liegt. Die Toleranz folgt der
  Konfidenz des Labels: hoch ±10 Tage (sauberer Sprung, zwei Rasterschritte), mittel
  ±20, niedrig ±30 (Ereignis in einer Wolkenlücke, in deren Mitte datiert). Eine
  Meldung findet höchstens ein Label, das nächste. Eine Meldung ohne Label ist eine
  **Fehlmeldung**, gezählt je Feld-Saison, auf der der Typ vorkommen kann (Schnitt nur
  auf Grünland, die übrigen nur auf Ackerkulturen).
- **Intervall** des Anteils: das weitere aus Wilson-Intervall über Labels und Bootstrap
  über Feld-Saisonen (2000 Ziehungen); die Schnitte einer Wiese sind nicht unabhängig,
  und bei wenigen Feld-Saisonen ist der Bootstrap allein zu eng. 80 % gilt als
  erreicht, wenn das Intervall ganz darüber liegt, als verfehlt, wenn ganz darunter,
  sonst als nicht entscheidbar.
- **Gehaltene Labels**: Die Regeln wurden in T4 ohne Labels gesetzt; für sie sind
  *beide* Hälften gehalten. Die Labels sind trotzdem je Kultur in zwei geseedete
  Hälften geteilt (Seed 20261213): `tuning` für alles, was künftig an Labels
  eingestellt wird, `held_out` für die 80-%-Prüfung. Berichtet wird über alle Labels
  und je Hälfte.
- **Verzug**: Die Feldprognose läuft je gefundenem Label Schritt für Schritt über die
  Saison, wie ein wöchentlicher Lauf; der erste Schritt, an dem sie das Ereignis meldet,
  ist die Erkennung. Verzug = Erkennung − Labeldatum, sein **Wolkenanteil** die
  Rasterschritte dazwischen ohne klare Szene. Der Anteil ist gepoolt (Wolkentage durch
  Verzugstage); eine Erkennung vor dem Labeldatum zählt als kein Verzug.

### Erkennung je Typ

| Typ | Labels | gefunden | Anteil [95 %] | gehaltene Hälfte | in der Saison | Fehlmeldungen je Feld-Saison [95 %] | Datumsfehler Median / MAE | 80 % |
|---|---:|---:|---|---|---:|---|---|---|
| Schnitt | 36 | 28 | 78 % [62; 90] | 13/17, 76 % [50; 100] | 92 % | 0,17 [0,04; 0,35] (4 auf 23 Wiesen) | +5 / 5,7 Tage | nicht entscheidbar |
| Ernte | 248 | 208 | 84 % [79; 88] | 108/127, 85 % [78; 91] | 95 % | 0,16 [0,12; 0,20] (44 auf 277) | +2 / 8,9 Tage | nicht entscheidbar |
| Neuansaat / kahl | 17 | 0 | 0 % [0; 18] | 0/12, 0 % [0; 24] | 0 % | 0,004 (1) | – | **verfehlt** |
| ungeklärter Einbruch | 15 | 2 | 13 % [0; 38] | 0/8, 0 % [0; 32] | 13 % | 0,004 (1) | +1 / 2 Tage | **verfehlt** |

Die Tuning-Hälfte liegt bei allen Typen im selben Bereich (Schnitt 79 %, Ernte 83 %,
Neuansaat 0/5, Einbruch 2/7). „In der Saison“: Anteil der Labels, deren Typ irgendwo in
der Feld-Saison gemeldet wurde, egal wann.

- **Schnitt.** Alle 20 Schnitte hoher Konfidenz gefunden, von den 16 unsicheren 8. Die
  Meldung kommt im Median 5 Tage nach dem Labeldatum: Die Regel datiert auf die erste
  klare Szene nach dem Schnitt. Mit 23 Wiesen ist 80 % weder bestätigt noch verfehlt.
- **Ernte.** Je Kultur gefunden: Winterweizen, Soja, Sommergetreide 100 %, Wintergerste,
  Raps, Roggen-Triticale, Hülsenfrüchte 95–96 %, Kartoffel 82 %, Körnermais 72 %,
  Sonnenblume-Kürbis 63 %, Zuckerrübe 56 %, Silomais 55 % (je 16–23 Labels); die drei
  Ernten auf Grünland (Futtermischungen) kann die Regel nicht melden. 95 % der Ernten
  werden in der Saison gemeldet, die Lücke zu 84 % ist meist das Datum: Die Regel
  datiert auf die erste Szene unter 35 % der Amplitude, das Label auf das Ende des
  Abfalls. Die Fehlmeldungen sitzen bei Silomais (10), Sonnenblume-Kürbis (9),
  Zuckerrübe (7) und Soja (5): Kulturen, deren Bestand vor der eigentlichen Ernte
  zusammenfällt oder zweimal abfällt.
- **Neuansaat / kahles Feld.** Keines der 17 Labels gefunden. Zwei Ursachen, beide in
  den Regeln: (1) Sieben Labels sind Winterkulturen, die über den Winter kahl blieben;
  die Regel prüft späte Emergenz nur bei Sommerkulturen (zwei weitere sind
  Grünland-Neuansaaten, für die es keine Regel gibt). (2) Bei Sommerkulturen liegt
  die Emergenzschwelle des Kalenders (12 % der Amplitude über dem Boden) bei LAI
  0,3–0,6, also im Rauschen des nackten Bodens; ein Feld ohne Bestand (Hülsenfrucht mit
  höchstens 0,8, Soja mit 1,1) kreuzt sie mit Unkraut oder Rauschen und gilt als
  aufgelaufen, und die Spät-Emergenz-Regel feuert nie. Späte Saaten, die noch vor der
  Schwelle `LATE_EMERGENCE_DAYS` (95-%-Schwanz der Fit-Saisonen) aufgehen, sind nach
  der Regel gar nicht spät.
- **Ungeklärter Einbruch.** 2 von 15 gefunden; 8 der 13 übrigen meldet die Regel als
  Ernte, weil der Einbruch schon im Erntefenster liegt (es öffnet 35–135 Tage vor dem
  Zusammenbruch des Kalenders). Das ist die vorsichtige Seite (T4: eine frühe Ernte als
  Einbruch zu melden kostet mehr), aber für die Erkennung von Einbrüchen heißt es: Sie
  wird im Erntefenster blind.

**Folge (Q4).** Neuansaat und ungeklärter Einbruch liegen auf den gehaltenen Labels
gesichert unter 80 %. Nach der Spec wird dafür ein **gelernter Detektor als Folgearbeit
vorgeschlagen**, hier nicht gebaut. Vorher lohnt die billigere Korrektur der Regeln,
nach dieser Analyse: eine Emergenzschwelle über dem Bodenrauschen und eine Kahl-Regel
für Winterkulturen. Beides darf nur an der Tuning-Hälfte eingestellt und muss an der
gehaltenen Hälfte bewertet werden; mit 12 bzw. 8 gehaltenen Labels bleibt das Ergebnis
grob. Schnitt und Ernte liegen nahe 80 % und sind mit diesen Zahlen nicht entscheidbar.

### Verzug und Wolkenlücken (Q16, entscheidet T14)

| Typ | Ereignisse | Verzug Median [95 %] | Mittel | Wolkenanteil [95 %] |
|---|---:|---|---:|---|
| Schnitt | 28 | 12 Tage [8; 16] | 14,2 | 49 % [36; 60] |
| Ernte | 208 | 10,5 Tage [8; 12] | 9,1 | 43 % [38; 48] |
| ungeklärter Einbruch | 2 | 8,5 Tage | 8,5 | 29 % |
| **alle** | 238 | **11 Tage** [8; 12] | 9,7 | **44 %** [39; 49] |

Die Erkennung braucht auch bei klarem Himmel zwei Szenen nach dem Ereignis (die erste,
die es zeigt, und eine bestätigende); von der ersten zur bestätigenden Szene vergehen im
Median 5 Tage. Ein Fünftel der Erkennungen kommt am oder vor dem Labeldatum (Ernten,
deren Abfall die Regel früher datiert als das Label).

**Entscheidung T14: Radar wird nicht gebraucht.** Q16 verlangt einen Median-Verzug über
10 Tagen **und** mehr als die Hälfte davon in Wolkenlücken. Der Median liegt mit 11
Tagen knapp darüber (Intervall [8; 12] schließt 10 ein), der Wolkenanteil mit 44 % aber
gesichert unter der Hälfte (Intervall [39; 49]). Das Kriterium ist nicht erfüllt; T14
wird als nicht nötig geschlossen. Allein für Schnitte (49 % [36; 60], 28 Ereignisse) ist
die Frage mit diesen Zahlen nicht entscheidbar; wenn Radar wieder aufkommt, dann für
Grünland.

### Gewinn nach einem Neustart

Jedes Rasterfenster der Testsaisonen 2024–2026 (alle sechs Datensätze, alle Kulturen,
25 065 Fenster wie T2), auf dem die Feldprognose bis zum Prognosetermin einen Schnitt
oder eine Neuansaat gelesen hat, zweimal durch die Feldprognose: mit Neustart und so
wie v2 (`OutlookSettings(act_on_events=False)`, dieselben Ereignisse, keine Reaktion),
beide mit v2s bewertetem Modell und TiRex-2. Der v2-Zweig reproduziert v2s Bewertung
aus T2 (MAE 0,9330 gegen 0,9328 auf denselben 1149 Fenstern). Nach einer Ernte endet
die Prognose und hat nichts zu bewerten. Gepaart, Bootstrap über Feld-Saisonen:

| Fenster | n | Feld-Saisonen | MAE-Gewinn [95 %] | CRPS-Gewinn [95 %] |
|---|---:|---:|---|---|
| alle Neustarts | 1149 | 60 | −2,9 % [−9,1; 1,7] | −2,6 % [−7,3; 1,4] |
| **nach Schnitt** (Grünland) | 1063 | 52 | **+1,6 %** [0,4; 2,9] | +1,1 % [0,2; 1,9] |
| **nach Neuansaat** | 86 | 8 | **−85 %** [−197; −5] | −66 % [−148; 4] |
| davon Soja / Wintergerste / Silomais | 27 / 21 / 5 | 2 / 2 / 1 | −203 / −103 / −67 %, gesichert | |
| von einem Label gedeckt (alles Schnitte) | 168 | 8 | +0,1 % [−4,2; 4,3] | −0,3 % |

Nach Schnitten: 2024 +0,9 % [−1,9; 4,0], 2025 +1,9 % [0,7; 3,3], 2026 +1,9 % [−7,4; 8,4].

**Urteil.** Der **Neustart nach einem Schnitt** ist gesichert besser als v2 (+1,6 %) und
erfüllt die Fähigkeitsregel (ADR-0014) auf seinen Fenstern. Der **Neustart nach einer
Neuansaat** ist gesichert schlechter, in drei Kulturen. Er trifft auf den Testsaisonen
86 Fenster aus 8 Feld-Saisonen, und auf den 300 gelabelten Feld-Saisonen meldete die
Regel eine einzige Neuansaat, und die war falsch: Was sie meldet, ist meist keine, und
die Kalenderverschiebung kostet dann. Die
Entscheidung über die Auslieferung fällt in T16; die Zahlen sprechen dafür, den
Neustart nach Schnitten zu behalten und eine Neuansaat nur zu melden, bis die Regel
(oben) repariert ist.

**Nachrechnen** (Daten aus `rscf-release/data`; leicht ~2 s, mit `--restart` ~15 min
auf MPS):

```bash
uv run python scripts/experiments/v3_event_scores.py
nice -n 10 uv run --extra forecast python scripts/experiments/v3_event_scores.py \
    --restart --device mps
```

Ergebnisse in `data/experiments/v3_event_scores/`: `labels_scored.csv` (je Label:
gefunden, Datum, Hälfte), `detections.csv`, `detection_scores.csv`, `delays.csv`,
`delay_scores.csv`, `restart_windows.csv` (je Fenster und Zweig), `restart_paired.csv`.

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
