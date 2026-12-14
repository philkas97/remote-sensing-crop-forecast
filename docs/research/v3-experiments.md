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
| 2 | Band je Kultur und Vorlauf, auf allen Rasterterminen gefittet ([T3](#t3--ein-band-das-hält)) | Hält das 80-%-Band je Kultur 75–85 % der Wahrheiten? | CRPS alle Termine +0,76 % [0,66; 0,86], alte Termine +0,60 % [0,51; 0,70]; **Silomais gesichert schlechter** (−0,34 %); 4 von 13 Kulturen im Bereich (v2: 4) | **verfehlt** (Methodenregel und Bandkriterium); ausgeliefert bleibt v2s Band |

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

## T3 — Ein Band, das hält

**Frage und Kriterium (Spec Q5, vor der Rechnung).** Hält das 80-%-Band auf den
Testsaisonen für jede Kultur mit mindestens 50 Testprognosen 75–85 % der Wahrheiten,
ohne dass der CRPS gepoolt gesichert schlechter wird als bei v2? Abdeckung zählt
Wahrheiten, nicht Fenster (`evaluate.band_coverage`, getestet mit der 50er-Schwelle):
ein Fenster mit 20 bewerteten Schritten wiegt doppelt so viel wie eines mit 10. Eine
neue Bandmethode ist eine Methode (ADR-0014): Sie braucht einen gesicherten
CRPS-Gewinn ohne gesichert schlechtere Kultur, oder bei gleichem CRPS das
Abdeckungskriterium, das v2 verfehlt.

**Basis.** v2s ausgelieferter Fit (`crop_season_extra/scored_model.json`) auf allen
Rasterterminen (T2). Nur das Band ändert sich; der Median und damit der MAE bleiben
v2s. Das Band skaliert den verankerten Fächer um den korrigierten Median.

**Kandidaten, gewählt nur auf den Fit-Saisonen 2019–2023.** Je Schritt der
Fit-Saisonen (alle Raster­termine, 49 429 Fenster, 625 425 Schritte) die Korrektur, die
v2 gegeben hätte: Bäume mit v2s Einstellungen auf den benannten Terminen der anderen
Fit-Saisonen, Klimatologien ohne die Saison selbst. Jeder Kandidat wird auf vier
Saisonen gefittet und auf der fünften bewertet, reihum:

- `v2_per_crop_named`: v2s Methode, eine Skala je Kultur, nur auf den benannten Terminen;
- `per_crop`: eine Skala je Kultur, auf allen Terminen;
- `per_crop_lead`: je Kultur und Vorlaufbereich (bis 30, 30–60, 60–90, ab 90 Tage);
- `per_crop_split`, `per_crop_lead_split`: wie oben, aber die beiden Seiten des Bands
  getrennt skaliert, so dass unter und über dem Band je höchstens 10 % liegen (neu in
  `correction.fit_band_scales(split=True)`; die Modelldatei kann sie halten).

Regel, vor der Rechnung festgelegt: die meisten beurteilten Kulturen im Bereich, bei
Gleichstand der kleinere CRPS.

| Kandidat | Kulturen im Bereich | Abdeckung gepoolt | größte Abweichung | CRPS |
|---|---:|---:|---:|---:|
| **`per_crop_lead`** | 13 / 13 | 0,808 | 1,5 Pp | **0,5259** |
| `per_crop` | 13 / 13 | 0,807 | 1,2 Pp | 0,5268 |
| `v2_per_crop_named` | 13 / 13 | 0,811 | 2,6 Pp | 0,5269 |
| `per_crop_lead_split` | 13 / 13 | 0,802 | 2,4 Pp | 0,5300 |
| `per_crop_split` | 13 / 13 | 0,805 | 2,5 Pp | 0,5301 |

Auf den Fit-Saisonen hält jede Methode, auch v2s eigene, alle 13 Kulturen im Bereich;
das geteilte Band verliert CRPS. Gewählt ist `per_crop_lead`. Die Abdeckung schwankt
aber von Saison zu Saison stark: mit `per_crop_lead` 0,775 (2019), 0,830 (2020),
0,799 (2021), 0,758 (2022), 0,859 (2023).

**Ergebnis auf den Testsaisonen 2024–2026 (einmal bewertet).** `per_crop_lead`, auf
allen Schritten der Fit-Saisonen gefittet, gegen v2s Band, gepaart je Fenster,
Bootstrap über 1139 Feld-Saisonen:

| | alle Termine (25 065) | alte Termine (3416) |
|---|---|---|
| CRPS-Gewinn gepoolt | **+0,76 %** [0,66; 0,86] | **+0,60 %** [0,51; 0,70] |
| 2024 / 2025 / 2026 | +0,41 / +0,93 / +1,25 %, alle gesichert | +0,23 / +0,80 / +1,00 %, alle gesichert |
| gesichert schlechter | **Silomais −0,34 %** [−0,43; −0,26] | **Silomais −0,27 %** [−0,36; −0,19] |
| Abdeckung gepoolt (Wahrheiten) | 0,872 → 0,859 | 0,870 → 0,862 |
| Kulturen im Bereich | 4 von 13 → 4 von 13 | 4 von 12 → 4 von 12 |

Abdeckung je Kultur, alle Termine (alle 13 Kulturen haben mindestens 50 Testprognosen):

| Kultur | Prognosen | v2 | `per_crop_lead` | CRPS-Gewinn [95 %] |
|---|---:|---:|---:|---|
| Körnermais | 5043 | **0,825** | **0,790** | +0,1 % [−0,1; 0,3] |
| Winterweizen | 7511 | 0,896 | 0,890 | +2,1 % [1,9; 2,4] |
| Soja | 2253 | 0,923 | 0,902 | +1,9 % [1,4; 2,4] |
| Grünland | 1895 | 0,863 | 0,857 | 0,0 % [−0,1; 0,1] |
| Silomais | 1775 | **0,849** | 0,851 | **−0,3 %** [−0,4; −0,3] |
| Wintergerste | 1291 | **0,837** | **0,843** | +0,6 % [0,4; 0,8] |
| Zuckerrübe | 1142 | 0,891 | 0,890 | +0,3 % [0,2; 0,4] |
| Sonnenblume-Kürbis | 1059 | 0,916 | 0,903 | +0,6 % [0,3; 1,0] |
| Roggen-Triticale | 1024 | 0,864 | 0,867 | +0,8 % [0,5; 1,1] |
| Sommergetreide | 850 | 0,864 | 0,867 | +0,2 % [0,1; 0,4] |
| Raps | 701 | 0,868 | **0,847** | +0,6 % [0,1; 1,2] |
| Kartoffel | 370 | 0,870 | **0,840** | +1,9 % [0,5; 3,7] |
| Hülsenfrüchte | 151 | **0,762** | 0,747 | +0,2 % [−0,5; 1,7] |

Fett: im Bereich 75–85 %.

**Urteil.** Das Bandkriterium ist verfehlt, mit v2s Band wie mit dem gewählten: Je
4 von 13 Kulturen halten. Für die Methode griff der erste Zweig der Regel, denn der
CRPS ist nicht gleich, sondern gepoolt gesichert besser, auf allen und auf den alten
Terminen und in jeder Testsaison. Silomais ist aber gesichert schlechter, auf allen
und auf den alten Terminen. Damit ist auch die Methodenregel (ADR-0014) verfehlt.
**Ausgeliefert bleibt v2s Band** (eine Skala je Kultur, auf den benannten Terminen
gefittet).

Woran es liegt: Das Band ist auf den Testsaisonen für fast jede Kultur zu weit
(Soja 0,90, Sonnenblume 0,90, Zuckerrübe 0,89, Winterweizen 0,89), Hülsenfrüchte
sind zu eng. Keine auf den Fit-Saisonen gewählte Methode behebt das, denn auf den
Fit-Saisonen halten alle. Die Abdeckung einer Saison streut dort zwischen 0,76 und
0,86, und 2024–2026 liegen gepoolt bei 0,86, am oberen Rand, wie 2023. Die
Testjahre waren für die Korrektur leichter vorherzusagen als der Durchschnitt der
Fit-Jahre. Ein Band, das in jedem Jahr 75–85 % hält, ließe sich so nur mit einer
Breite erreichen, die mit dem Jahr geht (etwa nach der Streuung der jüngsten
Beobachtungen um den Kalender). Das wäre ein neues Merkmal. Ein Band, das nur auf
2024–2026 enger gefittet wird, verletzt die Trennung von Fit und Test.

Für die Praxis heißt das: Das Band von v2 ist auf allen Rasterterminen eher
vorsichtig (gepoolt 87 % statt 80 %). „Unter dem Band“ ist damit eher seltener als
jede zehnte Beobachtung, was der Abweichungsalarm (T9) bei seiner Schwelle
berücksichtigen kann.

**Nachrechnen** (Daten aus `rscf-release/data`; `rows` ~2 h auf MPS, der Rest Minuten
auf der CPU):

```bash
nice -n 10 uv run --extra train --extra forecast python scripts/experiments/v3_band.py rows --device mps
uv run --extra train python scripts/experiments/v3_band.py choose   # nur Fit-Saisonen
uv run --extra train python scripts/experiments/v3_band.py score    # Testsaisonen, einmal
```

Ergebnisse in `data/experiments/v3_band/`: `choose_summary.csv`, `choose_per_crop.csv`
(Fit-Saisonen), `chosen.txt`, `scales.json`, `compare_all.csv` und
`compare_named.csv` (gepaart gegen v2), `coverage_all.csv` und `coverage_named.csv`
(je Kultur). Die Schritte der Testsaisonen mit v2s Skalen reproduzieren v2s Lauf
`crop_season_ref` (`v3_anyday`) in allen 25 065 Fenstern exakt (CRPS, MAE und
Abdeckung auf 1e-15).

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
