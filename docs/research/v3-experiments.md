# v3: Alle Experimente des Praxispakets

Stand: 2026-12-13, Zweig `v3/practical`. Eine Zeile je Experiment seit v2 (Lauf
`crop_season_extra`, `release/v2`), auch die verworfenen. Spec und Tickets:
[`docs/specs/practical/`](../specs/practical/spec.md).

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
| 1 | Prognose von jedem Tag (`--all-origins`, T2) | Korrektur und Band auf allen Rasterterminen gefittet: nicht schlechter als v2? | alle Termine −0,1 % [−0,8; 0,5]; alte Termine **−0,7 %** [−1,3; −0,2]; Körnermais −2,1 %, Zuckerrübe −6,4 %, Kartoffel −7,7 % gesichert schlechter | **verfehlt** (Fähigkeitsregel); ausgeliefert bleibt v2s Fit. Neue Kopfzahl: v2 auf allen Terminen +14,4 % [12,7; 16,0] gegen den verankerten Kalender |

### 1. Prognose von jedem Tag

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
