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

## T9 — Abweichungswarnung

**Regel** (`forecast/departure.py`, in der Feldprognose `field_outlook`). Die Warnung
ist an, wenn die letzten zwei klaren Beobachtungen der Kultursaison unter dem
10-%-Rand der Prognose liegen, die vor ihnen gemacht wurde (Stand: der Rasterschritt
vor der ersten). Rand und Anzahl sind die der Spec; auf den Fit-Saisonen gewählt und
ausgeliefert sind 30 % und drei (Ergebnis unten). Sie bleibt an, solange jede weitere klare Beobachtung unter dem Rand
der Prognose von vor dem Beginn der Strecke bleibt; „seit wann“ ist die erste
Beobachtung dieser Strecke, „wie weit darunter“ der Abstand der letzten Beobachtung
zum Rand in LAI. Ohne dieses Halten würde die nächste Prognose am ersten niedrigen
Wert verankern und ein Feld, das niedrig bleibt, nach zwei Schritten wieder freigeben.
Wann die Warnung in einer Saison zum ersten Mal kommt, ändert das Halten nicht.
Dunstspitzen zählen nicht als klare Beobachtung (ADR-0005, wie bei den Ereignissen).

**Bewirtschaftung ist keine schlechte Saison.** Ein Schnitt, eine Neuansaat oder ein
gescheiterter Bestand (T4, Reaktion „Neustart“) liegt unter jeder Prognose von davor.
Deshalb zählt eine Prognose als Maßstab nur, wenn sie am oder nach dem Tag gemacht
wurde, an dem das letzte solche Ereignis erkannt war; die Beobachtungen bis dahin
werden nicht gelesen. Nach einer Ernte (Reaktion „Ende“) ist die Warnung aus. Ein
unerklärter Einbruch hält sie nicht auf: Für einen Einbruch, den niemand benennen
kann, ist sie da.

**Wahrheit.** Eine Feld-Saison ist schlecht, wenn ihre LAI-Summe vom ersten benannten
Termin der Kultur bis zum Saisonende (5-Tage-Raster, zwischen klaren Beobachtungen
linear gefüllt; mindestens 25 % der Schritte klar) höchstens das 10. Perzentil der
Fit-Saisonen ihrer Kultur erreicht (`evaluate.departure_truth`). Die Schwelle kommt
aus den Fit-Saisonen; ein schlechtes Testjahr darf mehr als ein Zehntel schlechte
Saisonen haben.

**Metriken** (`evaluate.alert_scores`, je Feld-Saison): Präzision = Anteil der
gewarnten Feld-Saisonen, die schlecht waren; Trefferquote = Anteil der schlechten,
die gewarnt wurden; Vorlauf = Median der Tage von der ersten Warnung bis zum
Saisonende über die gewarnten schlechten Saisonen. Je ein Perzentil-Bootstrap-95-%-
Intervall über Feld-Saisonen (2000 Ziehungen, Seed 0).

**Prognosen.** Der ausgelieferte v2-Fit (`crop_season_extra/scored_model.json`, gefittet
auf 2019–2023) auf allen Rasterterminen (T2), für Fit- und Testsaisonen gespeichert;
die Warnung wird darauf mit derselben Regel nachgespielt (`evaluate.first_alerts`).
Auf den Fit-Saisonen sind diese Prognosen in-sample (Kalender und Korrekturbäume haben
diese Saisonen gesehen); das Band ist dort eher etwas zu eng. Deshalb wird dort nur
aus einem kleinen Raster gewählt. Die Prognosen nach einem Schnitt sind im Nachspiel
die gespeicherten v2-Prognosen, nicht die neu gestarteten der Feldprognose.

### Kriterium (festgelegt vor der Rechnung, 2026-12-13)

- Rand ∈ {10 %, 20 %, 30 %} × Anzahl ∈ {1, 2, 3}, gewählt auf den Fit-Saisonen
  2019–2023, alle Kulturen gepoolt, nach dem höchsten F1 (harmonisches Mittel aus
  Präzision und Trefferquote). Bei Gleichstand gewinnt die Regel der Spec (10 %, 2).
- Die Testsaisonen 2024–2026 werden danach einmal bewertet, nur mit der gewählten
  Regel: Präzision, Trefferquote und Vorlauf mit Intervallen, gepoolt, je Saison und
  je Kultur.
- Es gibt keine Bestehensschwelle: Die Warnung ist ein Produkt, das mit seinen Zahlen
  ausgeliefert wird (ADR-0015). Die Zahlen werden nach der Rechnung nicht durch eine
  andere Regel ersetzt.

### Ergebnis (2026-12-14)

**Wahl auf den Fit-Saisonen** (2192 Feld-Saisonen, 224 schlecht = 10,2 %):

| Rand | Anzahl | gewarnt | Präzision [95 %] | Trefferquote [95 %] | Vorlauf (Tage) | F1 |
|---|---:|---:|---|---|---|---:|
| 10 % | 1 | 1181 | 0,074 [0,059; 0,088] | 0,388 [0,325; 0,455] | 93 | 0,124 |
| **10 %** | **2** (Spec) | 393 | 0,089 [0,062; 0,119] | 0,156 [0,110; 0,206] | 83 | 0,113 |
| 10 % | 3 | 171 | 0,140 [0,091; 0,194] | 0,107 [0,068; 0,149] | 78 | 0,122 |
| 20 % | 1 | 1522 | 0,081 | 0,549 | 87 | 0,141 |
| 20 % | 2 | 674 | 0,105 | 0,317 | 76 | 0,158 |
| 20 % | 3 | 341 | 0,155 [0,118; 0,195] | 0,237 [0,179; 0,293] | 71 | 0,188 |
| 30 % | 1 | 1861 | 0,091 | 0,754 | 92 | 0,162 |
| 30 % | 2 | 1149 | 0,103 | 0,527 | 81 | 0,172 |
| **30 %** | **3** (gewählt) | 698 | 0,136 [0,111; 0,162] | 0,424 [0,360; 0,489] | 71 [66; 76] | **0,206** |

Gewählt ist nach dem Kriterium der **30-%-Rand mit drei klaren Beobachtungen**; er ist
jetzt die Voreinstellung (`AlertRule()`, die Feldprognose nutzt sie). Die Regel der
Spec (10 %, 2) warnt selten und trifft dabei kaum besser als der Zufall (Präzision
0,089 bei 10,2 % schlechten Saisonen). Die Wahl liegt am Rand des Rasters; ein
weiterer Schritt (40 %, 4) wäre nur auf den Fit-Saisonen zu prüfen gewesen und ist
nach dem Blick auf die Testsaisonen nicht mehr frei.

**Testsaisonen 2024–2026, einmal bewertet** (1110 Feld-Saisonen, 164 schlecht = 14,8 %;
die Schwelle der Fit-Saisonen trifft 2024 15,7 %, 2025 6,1 %, 2026 29,4 %):

| | Feld-Saisonen | schlecht | gewarnt | Präzision [95 %] | Trefferquote [95 %] | Vorlauf, Tage [95 %] |
|---|---:|---:|---:|---|---|---|
| **alle** | 1110 | 164 | 398 | **0,183** [0,145; 0,223] | **0,445** [0,366; 0,523] | **79** [74; 83] |
| 2024 | 426 | 67 | 170 | 0,200 [0,141; 0,262] | 0,507 [0,385; 0,629] | 82 [72; 88] |
| 2025 | 446 | 27 | 141 | 0,064 [0,027; 0,109] | 0,333 [0,160; 0,520] | 92 [60; 107] |
| 2026 | 238 | 70 | 87 | 0,345 [0,248; 0,446] | 0,429 [0,319; 0,544] | 77 [68; 82] |
| Winterweizen | 351 | 66 | 91 | 0,198 [0,117; 0,281] | 0,273 [0,171; 0,386] | 77 |
| Körnermais | 213 | 33 | 113 | 0,212 [0,137; 0,288] | 0,727 [0,571; 0,865] | 82 |
| Silomais / Soja | 87 / 96 | 10 / 14 | 20 / 41 | 0,20 / 0,17 | 0,40 / 0,50 | 77 / 57 |
| Zuckerrübe / Grünland | 42 / 63 | 7 / 11 | 25 / 11 | 0,28 / 0,27 | 1,00 / 0,27 | 86 / 44 |
| Wintergerste / Roggen-Triticale / Raps | 72 / 47 / 27 | 4 / 6 / 2 | 22 / 22 / 21 | 0,09 / 0,05 / 0,05 | 0,50 / 0,17 / 0,50 | 65 / 20 / 97 |

Die kleinen Kulturen (Kartoffel 17, Hülsenfrüchte 7, Sonnenblume-Kürbis 49,
Sommergetreide 39 Feld-Saisonen) stehen in `test_scores.csv`; ihre Intervalle reichen
von 0 bis 1.

**Urteil.** Die Warnung findet **knapp die Hälfte der schlechten Saisonen (44,5 %), im
Median 79 Tage vor dem Saisonende**, aber **nur etwa jede fünfte Warnung (18 %) trifft
eine schlechte Saison**. Bei 14,8 % schlechten Saisonen ist das ein Lift von 1,24
[1,05; 1,43] gegen den Zufall: gesichert über null, aber klein. Ein Drittel der
Feld-Saisonen (36 %) wird gewarnt; unter den nicht gewarnten sind noch 12,8 % schlecht.
Die Präzision hängt stark am Jahr: 2025, mit wenigen schlechten Saisonen, ist sie
Zufall (0,064 bei 6,1 %), 2026, mit vielen, 0,345 bei 29 %. Für eine Institution
heißt das: Die Warnung taugt als Hinweis, wo man zuerst hinschaut, nicht als Befund;
eine Liste von Feldern, die man alle besucht, wäre zu vier Fünfteln umsonst. Am
besten trennt sie bei Körnermais (Trefferquote 0,73) und Zuckerrübe, kaum bei den
Wintergetreiden außer Weizen.

Warum nicht mehr: Die Wahrheit ist die LAI-Summe bis zum Saisonende, und die hängt an
Dingen, die das Band um die Prognose nicht sieht: einer frühen Ernte oder einem
frühen Zusammenbruch des Bestands, der Länge der Saison, einer späten Ansaat, die
der Kalender schon verschiebt. Eine Abweichung vom Band wiederum ist oft nur ein
Feld, das niedriger startet und sich fängt. Das in-sample-Band der Fit-Saisonen
(etwas zu eng) erklärt vermutlich auch, warum der breitere 30-%-Rand dort gewann.

**Nachrechnen** (Prognosen ~65 min auf MPS, Bewertung ~13 min auf der CPU):

```bash
nice -n 10 uv run --extra train --extra forecast python \
    scripts/experiments/v3_departure_alert.py predict --device mps
uv run python scripts/experiments/v3_departure_alert.py score
```

Ergebnisse in `data/experiments/v3_departure_alert/`: `fans/` (die Fächer des v2-Fits
auf allen Rasterterminen, 74 486 Fenster, je Kultur eine Datei, auch für T7/T8
nutzbar), `field_seasons.csv` (LAI-Summe und Wahrheit je Feld-Saison),
`fit_rules.csv`, `test_alerts.csv` (erste Warnung je Test-Feld-Saison),
`test_scores.csv`, `score.log`.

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
