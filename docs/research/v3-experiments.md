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
- **Termine auf dem Raster**: Ein benannter Termin ist in der Sache auf den nächsten
  5-Tage-Schritt der Site aufgerundet (höchstens 4 Tage). Der letzte Kontextschritt
  mittelt die fünf Tage davor und kann Szenen bis 3 Tage nach dem benannten Datum
  enthalten; bewertet wird erst ab dem nächsten Schritt, kein bewerteter Schritt ist im
  Kontext.

## Saisonprognose (LAI bis Saisonende)

| # | Experiment | Frage | Ergebnis (MAE-Gewinn [95 %]) | Urteil |
|---|---|---|---|---|
| 1 | Prognose von jedem Tag (`--all-origins`, [T2](#t2--prognose-von-jedem-tag)) | Korrektur und Band auf allen Rasterterminen gefittet: nicht schlechter als v2? | alle Termine −0,1 % [−0,8; 0,5]; alte Termine **−0,7 %** [−1,3; −0,2]; Körnermais −2,1 %, Zuckerrübe −6,4 %, Kartoffel −7,7 % gesichert schlechter | **verfehlt** (Fähigkeitsregel); ausgeliefert bleibt v2s Fit. Neue Kopfzahl: v2 auf allen Terminen +14,4 % [12,7; 16,0] gegen den verankerten Kalender |
| 2 | Neustart nach Ereignissen ([T7](#t7--ereignisse-gegen-die-handlabels)) | Prognose nach Schnitt oder Neuansaat neu gestartet: besser als v2 auf den Fenstern danach? | nach Schnitt **+1,6 %** [0,4; 2,9] (1063 Fenster); nach Neuansaat **−85 %** [−197; −5] (86 Fenster, Soja, Wintergerste, Silomais gesichert schlechter) | Schnitt erfüllt die Fähigkeitsregel; Neuansaat verfehlt sie (Entscheidung in T16) |
| 3 | Band je Kultur und Vorlauf, auf allen Rasterterminen gefittet ([T3](#t3--ein-band-das-hält)) | Hält das 80-%-Band je Kultur 75–85 % der Wahrheiten? | CRPS alle Termine +0,76 % [0,66; 0,86], alte Termine +0,60 % [0,51; 0,70]; **Silomais gesichert schlechter** (−0,34 %); 4 von 13 Kulturen im Bereich (v2: 4) | **verfehlt** (Methodenregel und Bandkriterium); ausgeliefert bleibt v2s Band |
| 4 | TiRex-2-Adapter, über die Kulturen geteilt ([T15](#t15--tirex-2-adapter-über-die-kulturen-geteilt)) | Macht ein auf den Fit-Saisonen trainierter Adapter die Saisonprognose besser als v2? | alle Termine +0,2 % [−0,2; 0,6], alte Termine +0,1 % [−0,4; 0,5]; 2024 **+1,4 %**, 2025 **−0,9 %** gesichert schlechter; keine Kultur gesichert schlechter | **verfehlt** (Merkmalsregel: kein gesicherter Gewinn); ausgeliefert bleibt TiRex-2 ohne Adapter |
| 5 | Ackerbohnen und Erbsen unter den Codes ab 2023 ([T16](#endläufe-neue-codes-und-neue-felder)) | v2 neu gefittet auf der neuen Zuordnung (T17): wie v2? | alle Termine −0,00 % [−0,01; 0,00], alte Termine 0,00 % [−0,01; 0,01]; 12 Testprognosen der Hülsenfrüchte mehr | **erfüllt** (Datenregel); Basis für Zeile 6 |
| 6 | 203 neue Felder im Fit ([T16](#endläufe-neue-codes-und-neue-felder)) | Hülsenfrüchte, Kartoffel und Raps nachgesammelt: nicht schlechter auf den alten Feldern? | alle Termine **+0,7 %** [0,1; 1,2], alte Termine **+0,6 %** [0,0; 1,1]; 2025 −0,7 % [−1,5; 0,2] (alte Termine **−0,9 %** gesichert schlechter); **Sommergetreide −2,2 %** [−4,7; −0,3] gesichert schlechter | **erfüllt** (Datenregel); **ausgeliefert** |
| 7 | Zeile 6 ohne Wissen aus der Zukunft im Kontext ([T18](#t18--kontexte-nur-mit-dem-wissen-des-prognosetags-fehlerkorrektur)) | Fehlerkorrektur: Hält die Datenregel noch? | alle Termine +0,1 % [−0,4; 0,7], alte Termine **+0,7 %** [0,2; 1,2]; 2025 **−1,7 %** [−2,6; −0,9], Sommergetreide **−2,0 %** [−4,3; −0,2] | **erfüllt** (Datenregel); ersetzt Zeile 6 im Paket. Die Zeilen 1 bis 5 sind nicht neu gerechnet |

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

## T7 — Ereignisse gegen die Handlabels

**Frage.** Wie gut finden die Regeln aus T4 (`forecast/events.py`) die von Hand
gelabelten Ereignisse aus T5, wie früh, wie viel davon kosten Wolkenlücken, und was
bringt der Neustart der Prognose nach einem Ereignis?

**Grundlage.** 332 Labels auf 300 Feld-Saisonen (`docs/results/event_labels.csv`):
36 Schnitte, 248 Ernten, 17 Neuansaaten/kahle Felder, 15 ungeklärte Einbrüche,
16 Feld-Saisonen ohne Ereignis. Viele Labels sind unsicher (Konfidenz hoch 52,
mittel 124, niedrig 156), alle stammen von einem Labeller. Der Nutzer hat die
Stichprobe (T6) durchgesehen und die Labels im Ganzen bestätigt, aber kein Urteil je
Fall abgegeben; bei manchen Feldern ist aus der Kurve nicht zu erkennen, was passiert
ist. Eine Übereinstimmungsquote gibt es deshalb nicht; die Trefferquoten oben sind
gegen Labels eines einzelnen Labellers gemessen, eines KI-Agenten (nur auf sicheren
Labels: [T16](#erkennung-auf-sicheren-labels)). Die Regeln lesen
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
Test nicht gelesen; Commit 3072724 vor der Testrechnung):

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
out of fold, und ist ein offener Punkt für T3/T16. (Entschieden in
[T16](#erntespanne-ergebnis): 20/80-%-Kanten, Testsaisonen 0,84.)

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

## T9 — Abweichungswarnung

**Regel** (`forecast/departure.py`, in der Feldprognose `field_outlook`). Die Warnung
ist an, wenn die letzten zwei klaren Beobachtungen der Kultursaison unter dem
10-%-Rand der Prognose liegen, die vor ihnen gemacht wurde (Stand: der Rasterschritt
vor der ersten). Rand und Anzahl sind die der Spec; auf den Fit-Saisonen gewählt und
ausgeliefert sind 30 % und drei (Ergebnis unten). Sie bleibt an, solange jede weitere
klare Beobachtung unter dem Rand der Prognose von vor dem Beginn der Strecke bleibt;
„seit wann“ ist die erste
Beobachtung dieser Strecke, „wie weit darunter“ der Abstand der letzten Beobachtung
zum Rand in LAI. Ohne dieses Halten würde die nächste Prognose am ersten niedrigen
Wert verankern und ein Feld, das niedrig bleibt, nach zwei Schritten wieder freigeben.
Wann die Warnung in einer Saison zum ersten Mal kommt, ändert das Halten nicht.
Dunstspitzen zählen nicht als klare Beobachtung (ADR-0005, wie bei den Ereignissen).

**Bewirtschaftung ist keine schlechte Saison.** Ein Schnitt (T4, Reaktion „Neustart“)
liegt unter jeder Prognose von davor. Deshalb zählt eine Prognose als Maßstab nur,
wenn sie am oder nach dem Tag gemacht wurde, an dem der letzte Schnitt erkannt war;
die Beobachtungen bis dahin werden nicht gelesen. Nach einer Ernte (Reaktion „Ende“)
ist die Warnung aus. Ein unerklärter Einbruch hält sie nicht auf: Für einen Einbruch,
den niemand benennen kann, ist sie da. Eine Neuansaat oder ein kahles Feld wird seit
T17 nur gemeldet wie ein unerklärter Einbruch (die Regel fand keine der gelabelten
Neuansaaten, T7) und hält die Warnung deshalb ebenfalls nicht auf. Bewertet wurde
die Warnung noch mit dem Neustart nach einer Neuansaat; die Nachrechnung mit dem
Stand nach T17 steht unten.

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

**Nach T17 (Neuansaat nur gemeldet), nachgerechnet 2026-12-14 auf denselben Fächern**
(`after_t17/`): dieselbe Wahl (30 %, 3; F1 0,208), auf den Testsaisonen eine Warnung
mehr (399): **Präzision 0,185** [0,148; 0,225], **Trefferquote 0,451** [0,374; 0,528],
**Vorlauf 79 Tage** [74; 83], Lift 1,26 [1,06; 1,45]. Das ist der Stand der Regel mit v2s Fit (mit dem ausgelieferten: [T16](#produkte-mit-dem-ausgelieferten-fit)); die Tabellen
oben weichen davon um höchstens 0,6 Prozentpunkte ab.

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

## T15 — TiRex-2-Adapter, über die Kulturen geteilt

**Frage und Kriterium (Spec Q11, vor der Rechnung).** Macht ein kleiner, auf den
Fit-Saisonen trainierter Adapter auf TiRex-2 die Saisonprognose besser? Ein Fine-Tune
ist eine Methode (ADR-0014): Er braucht einen gesicherten Gewinn gepoolt gegen das
ausgelieferte v2 und keine gesichert schlechtere Kultur.

**Das öffnet ADR-0012 wieder.** ADR-0012 hatte den Fine-Tune auf die Testsaison 2027
verschoben, damit 2024–2026 nicht über eine weitere Runde von Modellideen entscheiden.
Die Spec hat ihn für diese eine Frage vorgezogen, weil sich die Aufgabe geändert hat:
alle Rastertermine statt drei, kurze Vorläufe, rund siebenmal so viele Trainingsfenster.
Das Risiko aus ADR-0012 bleibt: Es ist die zweite Modellentscheidung auf 2024–2026, und
2027 prüft sie nach.

**Der Adapter** (`forecast/adapter.py`). Rumpf und Kopf von TiRex-2 bleiben eingefroren
(ADR-0008). Daneben steht ein Residualkopf: ein MLP mit einer verdeckten Schicht, das aus
dem normierten Rumpf-Ausgang und der Kultur (One-hot, 13 Kulturen) eine Korrektur der
Kopf-Ausgabe rechnet. Seine Ausgabeschicht startet bei null; untrainiert ist er genau das
veröffentlichte Modell. 104 480 Parameter, ein Adapter für alle Kulturen. Er gilt nur für
TiRex-2s Prognose der Abweichung vom Kalender; die Prognose der Rohkurve bleibt, wie sie
war. Bäume und Band sind mit v2s Einstellungen auf den benannten Terminen neu gefittet.
Für die Bäume kommt jede Fit-Saison aus einem Adapter, der sie nicht gesehen hat. Die
Modelldatei hält den Adapter fest.

**Training und Wahl, nur auf 2019–2023.** 49 296 Fenster von allen Rasterterminen, je
Saison gegen einen Kalender ohne diese Saison; 133 Fenster mit Trend fehlen, weil TiRex-2
sie differenziert und der Adapterweg das nicht kann (sie bekommen immer die
veröffentlichte Prognose). Gewählt reihum auf der ausgelassenen Saison aus vier
Einstellungen und 0–12 Epochen, 0 ist das veröffentlichte Modell:

| verdeckt | Lernrate | Verlust bei 0 Epochen | bester Verlust | Epochen |
|---:|---:|---:|---:|---:|
| 32 | 3e-4 | 0,3217 | 0,2825 | 12 |
| 32 | 1e-3 | 0,3217 | 0,2798 | 11 |
| 128 | 3e-4 | 0,3217 | 0,2813 | 11 |
| **128** | **1e-3** | 0,3217 | **0,2772** | **9** |

Verlust ist der Pinball-Verlust der Abweichungsprognose je Fenster. Gewählt: 128, 1e-3,
9 Epochen, −14 % Verlust. Rumpf 31 min, Training samt Wahl 8 min, der ganze Lauf 2 h 36 min
(MPS).

**Ergebnis auf den Testsaisonen 2024–2026 (einmal bewertet),** gepaart gegen v2
(`crop_season_extra/scored_model.json`), Bootstrap über 1143 Feld-Saisonen:

| MAE-Gewinn [95 %] | alle Termine (25 151) | alte Termine (3428) |
|---|---|---|
| gepoolt | +0,22 % [−0,19; 0,62] | +0,07 % [−0,36; 0,51] |
| 2024 | **+1,41 %** [0,79; 2,07] | +0,39 % [−0,18; 1,02] |
| 2025 | **−0,92 %** [−1,48; −0,38] | −0,37 % [−1,03; 0,26] |
| 2026 | −0,03 % [−1,10; 1,08] | +0,27 % [−0,85; 1,41] |
| CRPS gepoolt | +0,19 % [−0,10; 0,51] | +0,11 % [−0,21; 0,42] |
| Abdeckung des 80-%-Bands | 0,861 → 0,869 | 0,869 → 0,872 |

Je Kultur, alle Termine:

| Kultur | Prognosen | Feld-Saisonen | MAE v2 → Adapter | Gewinn [95 %] |
|---|---:|---:|---|---|
| Zuckerrübe | 1142 | 44 | 0,887 → 0,861 | **+3,0 %** [0,6; 5,4] |
| Wintergerste | 1291 | 74 | 0,436 → 0,426 | **+2,4 %** [0,6; 4,2] |
| Winterroggen/Triticale | 1024 | 50 | 0,323 → 0,318 | +1,6 % [−0,3; 3,7] |
| Körnermais | 5043 | 217 | 0,691 → 0,688 | +0,4 % [−0,5; 1,2] |
| Sommergetreide | 850 | 40 | 0,394 → 0,393 | +0,4 % [−1,5; 2,6] |
| Winterweizen | 7511 | 359 | 0,382 → 0,382 | +0,1 % [−0,6; 0,8] |
| Kartoffel | 370 | 18 | 0,483 → 0,483 | −0,0 % [−3,1; 3,5] |
| Soja | 2253 | 97 | 0,638 → 0,640 | −0,2 % [−1,3; 0,8] |
| Grünland/Feldfutter | 1895 | 65 | 0,875 → 0,879 | −0,5 % [−1,8; 0,8] |
| Silomais | 1775 | 87 | 0,874 → 0,881 | −0,8 % [−2,2; 0,6] |
| Sonnenblume/Kürbis | 1059 | 52 | 0,471 → 0,476 | −1,0 % [−2,4; 0,5] |
| Winterraps | 701 | 29 | 0,595 → 0,603 | −1,3 % [−3,8; 1,0] |
| Körnerleguminosen | 237 | 11 | 0,598 → 0,607 | −1,5 % [−3,1; 0,3] |

Im MAE ist keine Kultur gesichert schlechter. Im CRPS, der hier nicht entscheidet, sind es
Soja auf allen Terminen (−0,8 % [−1,6; −0,1]) und auf den alten Terminen Silomais
(−1,5 % [−3,0; −0,1]) und Körnerleguminosen (−2,5 % [−4,1; −0,6]). Die Intervalle je
Kultur sind nicht auf 13 Vergleiche korrigiert.

**Kontrolle.** Im selben Lauf wurde dasselbe Modell ohne Adapter gefittet
(`crop_season_control`). Gegen die Kontrolle ist der Gewinn gleich: +0,22 % [−0,19; 0,63]
auf allen, +0,07 % [−0,36; 0,51] auf den alten Terminen. Der Neufit selbst und die seit v2
zugeordneten Leguminosen-Codes (T17) verschieben also nichts.

**Urteil.** Verfehlt: kein gesicherter Gewinn. Ausgeliefert bleibt TiRex-2 ohne Adapter.
Der Adapter lernt seine Aufgabe, die Abweichungsprognose wird auf ausgelassenen
Fit-Saisonen deutlich besser, aber in der Saisonprognose kommt davon fast nichts an. Eine
mögliche Erklärung, nicht geprüft: Die Korrekturbäume holen aus der rohen
Abweichungsprognose und ihren übrigen Merkmalen schon dasselbe heraus. Das Vorzeichen
wechselt wieder zwischen 2024 (besser) und 2025 (schlechter), wie bei Phänologie und EC46
in v2. Der Code bleibt ausgeschaltet im Repo (`crop_backtest.py --adapter`); weitere
Einstellungen werden auf 2024–2026 nicht mehr probiert, die nächste Entscheidung fällt auf
2027.

**Zum Ablauf.** Ein erster Lauf am 14.12. endete nach Training und Baum-Fits, bevor eine
Ergebnisdatei geschrieben war (`v3_adapter/aborted_2026-12-14/`). Seine Wahl war dieselbe;
Testergebnisse hat es nur aus dem Lauf vom 19.12. gegeben.

**Nachrechnen** (~2,6 h auf MPS):

```bash
nice -n 10 uv run --all-extras python scripts/crop_backtest.py \
    --device mps --fit-years 2019 2020 2021 2022 2023 \
    --sites data/sites data/wheat data/extra_legume data/extra_oilseed \
            data/extra_root_crop data/extra_spring_cereal \
    --adapter --adapter-control --score-all-origins \
    --reference-model data/experiments/crop_season_extra/scored_model.json \
    --out-dir data/experiments/v3_adapter --results-dir data/experiments/v3_adapter/results \
    --model-out ''
```

Ergebnisse: `data/experiments/v3_adapter/compare_{all,named}.csv` (gegen v2),
`compare_control_{all,named}.csv` (gegen die Kontrolle), `adapter_selection.json` (Wahl).

## T16 — Letzte Läufe und Auslieferung

### Endläufe: neue Codes und neue Felder

Zwei Läufe, beide mit v2s Methode: gefittet auf den drei benannten Terminen je Kultur
(T2 verfehlt), Band je Kultur (T3 verfehlt), ohne Adapter (T15 verfehlt), ohne
Produktivitätsindex (T10 verfehlt). Bewertet auf jedem Rastertermin
(`--score-all-origins`).

- **Basis**: v2s sechs Datensätze, Ackerbohnen und Erbsen auch unter SNAR 211, 213, 214
  (T17).
- **Neue Felder**: dasselbe, dazu die 203 Felder aus T11 und T17 **im Fit**
  (`--extra-sites`). Verglichen wird auf denselben Testfenstern der 479 alten Felder;
  die Testfenster der neuen Felder stehen getrennt. Alle 203 Felder sind vollständig, die
  Lücken in Wetter, Boden und Sentinel-2 wurden vor dem Lauf gefüllt.

**Basis gegen v2.** Auf allen Terminen (25 151 Prognosen, 1143 Feld-Saisonen) −0,004 %
[−0,010; 0,001], auf den alten (3428) +0,001 % [−0,008; 0,013]: dasselbe Modell.
Silomais und auf den alten Terminen 2024 liegen mit 0,01 % formal gesichert darunter,
ohne Bedeutung.

**Neue Felder gegen die Basis**, MAE-Gewinn auf den alten Feldern:

| | alle Termine (n) | Gewinn [95 %] | alte Termine (n) | Gewinn [95 %] |
|---|---:|---|---:|---|
| **alle** | 25 151 | **+0,7 %** [0,1; 1,2] | 3428 | **+0,6 %** [0,0; 1,1] |
| 2024 | 10 026 | **+1,5 %** [0,6; 2,3] | 1361 | **+1,2 %** [0,4; 2,1] |
| 2025 | 9952 | −0,7 % [−1,5; 0,2] | 1350 | **−0,9 %** [−1,8; −0,1] |
| 2026 | 5173 | **+1,9 %** [0,7; 3,1] | 717 | **+2,2 %** [0,9; 3,5] |
| Winterweizen | 7511 | +0,8 % [−0,2; 1,6] | 1077 | +0,7 % [−0,4; 1,7] |
| Wintergerste | 1291 | **+1,7 %** [0,0; 3,4] | 222 | +2,1 % [−0,3; 4,4] |
| Roggen-Triticale | 1024 | **+4,0 %** [1,2; 6,7] | 150 | +1,8 % [−1,6; 5,0] |
| Raps | 701 | +2,2 % [−0,3; 4,7] | 87 | +2,7 % [−0,6; 6,1] |
| **Sommergetreide** | 850 | **−2,2 %** [−4,7; −0,3] | 120 | −1,2 % [−3,8; 0,8] |
| Körnermais | 5043 | +0,8 % [−0,2; 1,8] | 651 | +0,5 % [−0,6; 1,6] |
| Silomais | 1775 | −0,3 % [−1,8; 1,2] | 261 | −0,5 % [−2,2; 1,2] |
| Soja | 2253 | +1,0 % [−0,9; 2,8] | 291 | −0,3 % [−2,3; 1,5] |
| Sonnenblume-Kürbis | 1059 | −0,2 % [−2,4; 1,6] | 156 | −0,2 % [−1,9; 1,2] |
| Zuckerrübe | 1142 | +2,8 % [−1,1; 6,4] | 132 | +3,5 % [−0,1; 6,7] |
| Kartoffel | 370 | −1,0 % [−5,1; 2,5] | 54 | −0,9 % [−6,3; 2,8] |
| Hülsenfrüchte | 237 | −1,2 % [−5,9; 1,7] | 33 | −1,5 % [−5,2; 1,8] |
| Grünland | 1895 | −0,6 % [−2,7; 1,7] | 194 | 0,0 % [−2,2; 2,4] |

CRPS +1,1 % [0,7; 1,6] auf allen, +1,1 % [0,7; 1,6] auf den alten Terminen; keine Kultur
gesichert schlechter. Abdeckung des 80-%-Bands 0,861 → 0,846 (alte Termine 0,869 →
0,848): Das Band wird schmaler und rückt an die gemeinten 80 %. Über die Wahrheiten
gezählt (T3) halten auf allen Terminen 6 von 13 Kulturen 75–85 % (v2: 4).

**Auf den neuen Feldern selbst** (12 041 Prognosen, 554 Feld-Saisonen, 197 Felder) ist
das Modell 1,9 % [1,0; 2,8] besser als die Basis, die diese Felder nie gesehen hat.
Winterweizen +4,0 %, Wintergerste +3,4 % und Körnermais +2,1 % gewinnen gesichert,
keine Kultur verliert gesichert. Gegen den verankerten Kalender +18,2 % [15,7; 20,7].

**Urteil.** Die Datenregel ist erfüllt: gepoolt nicht schlechter, sogar gesichert
besser. Wie bei 2022 in v2 (Soja −6,4 %, ADR-0012) zählt für Daten das gepoolte
Ergebnis; Sommergetreide und 2025 sind die Verlierer und stehen in der README. Der
Zweck der Sammlung, bessere Prognosen für die kleinen Kulturen, ist auf den alten
Feldern **nicht** belegt: Kartoffel hat statt 26 nun 86 Fit-Kurven, Hülsenfrüchte 150
statt 68, Raps 117 statt 68, und keine der drei gewinnt gesichert.

**Neue Kopfzahlen** gegen den verankerten Kalender: alle Termine **+14,0 %** [12,3;
15,5] (2024 +13,8, 2025 +10,2, 2026 +22,9), alte Termine **+15,0 %** [13,4; 16,6]. Die
Basis kommt auf +14,6 % [12,9; 16,1] und +15,8 % [14,1; 17,4]. Der Abstand schrumpft,
obwohl die Prognose genauer wird (MAE 0,576 → 0,572), weil der Kalender auf denselben
neuen Feldern gefittet wird und mehr gewinnt (0,674 → 0,665).

**Ein Fehler in der Auswertung, vor der Entscheidung behoben.** Der Lauf erkannte die
neuen Felder an ihren auf fünf Stellen gerundeten Koordinaten. `round` und pandas'
`.round` runden eine 5 an der sechsten Stelle nicht immer gleich, deshalb zählten 14
neue Felder als alte. `evaluate.at_sites` vergleicht jetzt Abstände. Die Tabellen hier
sind aus den gespeicherten Fenstern neu gerechnet, die alten Felder haben genau die
Fenster des Basislaufs. Mit dem Fehler lauteten die Gewinne +0,7 % und +0,6 %, die
Entscheidung hing nicht daran.

**Nachrechnen** (schwer, je ~2 h auf MPS):

```bash
OLD="data/sites data/wheat data/extra_legume data/extra_oilseed data/extra_root_crop data/extra_spring_cereal"
NEW="data/extra_v3_pulses data/extra_v3_pulses_topup data/extra_v3_potato data/extra_v3_rapeseed"
uv run --extra train --extra forecast python scripts/crop_backtest.py --device mps \
    --fit-years 2019 2020 2021 2022 2023 --score-all-origins --sites $OLD \
    --reference-model data/experiments/crop_season_extra/scored_model.json \
    --out-dir data/experiments/v3_final/base --results-dir data/experiments/v3_final/base/results
uv run --extra train --extra forecast python scripts/crop_backtest.py --device mps \
    --fit-years 2019 2020 2021 2022 2023 --score-all-origins --sites $OLD --extra-sites $NEW \
    --reference-model data/experiments/v3_final/base/scored_model.json \
    --out-dir data/experiments/v3_final/fields --results-dir docs/results
```

### Produkte mit dem ausgelieferten Fit

Alle Schwellen bleiben, wie sie auf den Fit-Saisonen gewählt wurden; neu ist nur das
Modell (Lauf „neue Felder“, gefittet auf 2019–2023). Nicht wiederholt ist der Gewinn nach
einem Schnitt (T7, +1,6 % mit v2s Fit).

| | v2s Fit | ausgelieferter Fit |
|---|---|---|
| Warnung: Präzision | 0,185 [0,148; 0,225] | 0,174 [0,140; 0,211] |
| Warnung: Trefferquote | 0,451 [0,374; 0,528] | 0,476 [0,402; 0,556] |
| Warnung: Vorlauf (Median) | 79 Tage [74; 83] | 81 Tage [77; 83] |
| **Warnung: Lift** | 1,26 [1,06; 1,45] | **1,19 [1,01; 1,36]** |
| Ernte: MAE, Gewinn gegen den Kalender | 8,0 Tage, +1,0 [0,8; 1,2] | 8,1 Tage, +0,9 [0,7; 1,2] |
| Ernte: Spanne hält | 0,84 | 0,82 |
| Reife: MAE, Gewinn | 8,5 Tage, +0,6 [0,3; 0,8] | 8,4 Tage, +0,6 [0,4; 0,9] |
| Höhepunkt: MAE, Gewinn | 14,3 Tage, +0,4 [0,0; 0,8] | 14,2 Tage, +0,6 [0,3; 1,0] |
| Schnitt gefunden | 28/36 | 28/36 |
| Ernte gefunden | 208/248 | 207/248 |
| Meldeverzug (Median), davon Wolken | 11 Tage, 44 % | 11 Tage, 45 % |

**Die Warnung wird schwächer.** Das Band ist enger, also fallen mehr Felder darunter:
447 statt 399 Warnungen auf 1114 Feld-Saisonen, 78 davon zu Recht (74 vorher). Der Lift
liegt noch über 1, aber nur knapp. Je Jahr: 2024 Präzision 0,22 bei 15,7 % schlechten
Saisonen, 2025 0,05 bei 6,0 %, 2026 0,30 bei 29,3 %; nur 2024 trifft sie deutlich öfter
als der Zufall. Auf den Fit-Saisonen wählt das Kriterium aus T9 wieder dieselbe Regel
(30 %, 3; F1 0,221). Der Nutzer hat über die Auslieferung anhand der Zahlen mit v2s Fit
entschieden.

Bei Körnermais hält die Erntespanne jetzt 0,78 der Daten (0,71 mit v2s Fit), bei einem
Bias von weiter elf Tagen. Wintergerste 0,77, alle anderen Kulturen mit mehr als fünf
Prognosen ab 0,82.

**Nachrechnen** (Fächer ~85 min auf MPS, Bewertung ~25 min auf der CPU):

```bash
M=data/experiments/v3_final/fields/scored_model.json
OUT=data/experiments/v3_final
uv run --extra train --extra forecast python scripts/experiments/v3_departure_alert.py \
    predict --model $M --device mps --out-dir $OUT/alert_fields
uv run python scripts/experiments/v3_departure_alert.py score --model $M --out-dir $OUT/alert_fields
uv run --extra train --extra forecast python scripts/experiments/v3_crop_dates.py \
    fans --seasons test --model $M --device mps --out-dir $OUT/crop_dates_fields
uv run python scripts/experiments/v3_crop_dates.py dates --seasons test --model $M \
    --out-dir $OUT/crop_dates_fields
uv run python scripts/experiments/v3_event_scores.py --model $M --out $OUT/event_scores_fields
```

### Abweichungswarnung: als Hinweis ausgeliefert

Entscheidung des Nutzers vom 2026-12-19: Die Warnung (T9) wird in v3 ausgeliefert,
überall als Hinweis benannt und mit ihren Zahlen daneben: Präzision 0,19 [0,15; 0,23],
Trefferquote 0,45 [0,37; 0,53], Vorlauf im Median 79 Tage, Lift gegen den Zufall 1,26
[1,06; 1,45] (Stand nach T17; vor T17 war der Lift 1,24). Mit dem ausgelieferten Fit ist
sie schwächer, siehe [Produkte mit dem ausgelieferten Fit](#produkte-mit-dem-ausgelieferten-fit). API und Feldansicht wurden
daran angepasst: Der Hinweistext beginnt mit „A hint, not a finding“ und nennt den Lift,
und die Ansicht zeichnet ihn grau statt in der Farbe für Kritisches.

Nachtrag, Entscheidung des Nutzers vom 2026-12-21: Die Warnung ist in v3 standardmäßig
ausgeschaltet (`RSCF_DEPARTURE_ALERT=true` schaltet sie ein; ADR-0016, Nachtrag).

### Erntespanne: Wahl (festgelegt vor der Rechnung, 2026-12-19)

T8 ließ offen, ob die Spanne des Erntedatums breiter werden soll: Auf den Testsaisonen
hält sie 0,68 statt der gemeinten 0,80. Gewählt wird nur auf den Fit-Saisonen 2019–2023,
und nur für die Ernte; Höhepunkt (0,85) und Reife (0,86) bleiben, wie sie sind.

- **Fächer out of fold.** T8 wählte auf Fächern, deren Bäume und Kalender die Saison
  schon kannten. Jetzt zählen die Fächer aus T3: jede Fit-Saison prognostiziert mit
  Kalendern und Bäumen der anderen vier, das Band mit v2s Skalen.
- **Kandidaten**: die drei Kantenpaare des Fächers ab dem ausgelieferten, 30/70 %,
  20/80 % und 10/90 %.
- **Regel**: das schmalste Paar, das über alle Kulturen gepoolt mindestens 80 % der
  wahren Erntedaten hält, die am Prognosetermin noch voraus liegen. Hält keines 80 %,
  gilt 10/90 %.
- Die Testsaisonen werden danach einmal mit dem gewählten Paar bewertet. Was dabei
  herauskommt, ändert die Wahl nicht.

### Erntespanne: Ergebnis

**Wahl auf den Fit-Saisonen, out of fold** (21 871 Ernteprognosen, 1310 Feld-Saisonen):

| Kanten | Abdeckung | mittlere Breite | 2019 | 2020 | 2021 | 2022 | 2023 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 30/70 % (T8) | 0,67 | 13 Tage | 0,64 | 0,70 | 0,66 | 0,51 | 0,83 |
| **20/80 %** (gewählt) | **0,81** | 21 Tage | 0,80 | 0,83 | 0,82 | 0,68 | 0,94 |
| 10/90 % | 0,92 | 30 Tage | 0,92 | 0,94 | 0,92 | 0,84 | 0,98 |

Out of fold hält das alte Paar auf den Fit-Saisonen so wenig wie auf den Testsaisonen
(0,67 gegen 0,68): Die zu enge Spanne kam von der Wahl auf Fächern, die ihre Saison
kannten, nicht nur von den frühen Testjahren. Dieselbe Rechnung zeigt die Reife mit
ihrem 20/80-%-Paar bei 0,78 und den Höhepunkt mit 30/70 % bei 0,80; beide waren vorab ausgenommen
und bleiben.

**Testsaisonen 2024–2026, einmal bewertet** (v2s Fit, 12 069 Ernteprognosen,
774 Feld-Saisonen): Abdeckung **0,68 → 0,84**, mittlere Breite 14,5 → 22,8 Tage. 2024
0,55 → 0,76, 2025 0,79 → 0,90, 2026 0,71 → 0,85. Der Fehler des erwarteten Datums ändert
sich nicht (8,0 Tage gegen 9,0 beim Kalender).

| Kultur | vorher | nachher | Breite nachher |
|---|---:|---:|---:|
| Körnermais | 0,50 | **0,71** | 23 Tage |
| Wintergerste | 0,62 | 0,75 | 15 Tage |
| Sonnenblume-Kürbis | 0,63 | 0,84 | 35 Tage |
| Winterweizen | 0,73 | 0,86 | 21 Tage |
| Roggen-Triticale | 0,67 | 0,87 | 21 Tage |
| Sommergetreide | 0,73 | 0,87 | 26 Tage |
| Hülsenfrüchte (5 Feld-Saisonen) | 0,86 | 0,88 | 48 Tage |
| Raps | 0,79 | 0,94 | 16 Tage |
| Soja | 0,84 | 0,96 | 30 Tage |

Körnermais bleibt zu eng: Er wurde 2024–2026 im Mittel elf Tage früher geerntet, als die
Prognose sagt, und eine breitere Spanne heilt keinen Versatz.

### Kulturdaten durch die Feldprognose

Seit T17 startet nur noch ein Schnitt die Prognose neu, und Grünland bekommt keine
Kulturdaten. Für jede Kultur mit Daten ist der Fächer der Feldprognose deshalb der
gebündelt gerechnete, und Ereignisse wirken nur über die Ernte (Prognose zu Ende, Datum
gesehen). Bewertet wird darum weiter gebündelt, mit demselben Leser
(`crop_dates_as_of`) und seiner Ereignisbehandlung nach T17. Geprüft an 300 mit festem
Seed gezogenen Testfenstern, die einzeln durch `field_outlook` liefen (217 s):

- Auf denselben Schritten geben 283 von 300 Fenstern exakt dieselben Daten und Spannen,
  287 dasselbe erwartete Datum; alle 49 Fenster mit einem Ereignis stimmen.
- Die übrigen haben einen anderen Fächer (höchstens 0,17 LAI). In den nachgesehenen
  Fällen fehlen am Anfang des sechsjährigen Kontexts ein paar klare Szenen: Der Backtest
  füllt diese Schritte mit der ersten Beobachtung, die Feldprognose lässt sie leer.
- Auf ihrem eigenen Horizont rechnet die Feldprognose meist einen Schritt weiter, weil
  sie auf das Saisonende aufrundet. Dann stimmen 247 von 300 ganz und 284 im
  erwarteten Datum; die Spanne endet oft einen Schritt später.

### Erkennung auf sicheren Labels

Alle 332 Labels stammen von **einem** Labeller, und der war ein KI-Agent
(`labeller: claude` in `event_labels.csv`). Der Nutzer hat sie im Ganzen angenommen und
kein Urteil je Fall abgegeben. Fast die Hälfte (156) hat niedrige Konfidenz. Deshalb
hier dieselbe Bewertung wie in T7 nur auf Labels hoher und mittlerer Konfidenz;
Fehlmeldungen zählen weiter gegen alle Labels, denn eine Meldung auf einem unsicheren
Label ist keine falsche:

| Typ | alle Labels | hohe und mittlere Konfidenz | davon gehaltene Hälfte | Datumsfehler Median / MAE |
|---|---|---|---|---|
| Schnitt | 28/36, 78 % [62; 90] | 24/29, **83 %** [65; 97] | 12/15, 80 % [50; 100] | +4 / 4,5 Tage |
| Ernte | 208/248, 84 % [79; 88] | 95/114, **83 %** [75; 90] | 58/68, 85 % [75; 93] | +5 / 6,3 Tage |
| Neuansaat / kahl | 0/17 | **0/16** [0; 19] | 0/11 | – |
| ungeklärter Einbruch | 2/15, 13 % [0; 38] | 2/9, **22 %** [0; 56] | 0/3 | +1 / 2 Tage |

Das Bild bleibt: Schnitt und Ernte liegen um 80 %, nicht entscheidbar; Neuansaat und
Einbruch findet die Regel nicht. Die unsicheren Labels verzerren die Ernte nicht nach
oben, obwohl ihre Toleranz weiter ist (±30 Tage).

**Nachrechnen** (leicht, bis auf `check`, ~4 min auf MPS):

```bash
uv run python scripts/experiments/v3_crop_dates.py choose --seasons fit
uv run python scripts/experiments/v3_crop_dates.py dates --seasons test
uv run --extra forecast python scripts/experiments/v3_crop_dates.py check --seasons test --device mps
uv run python scripts/experiments/v3_event_scores.py --out data/experiments/v3_final/event_scores
```

## T18 — Kontexte nur mit dem Wissen des Prognosetags (Fehlerkorrektur)

**Der Fehler.** `build_feature_frame` hat Ausreißer (ADR-0005) über die ganze Reihe
entfernt, bevor die Fenster geschnitten wurden. Ob eine Szene ein Ausreißer ist,
entscheiden ihre beiden Nachbarn; bei der letzten Szene vor dem Prognosetag liegt der
zweite Nachbar nach dem Prognosetag. Der Kontext enthielt damit eine Information aus der
Zukunft, in Fit und Bewertung, seit v1. Eine obere Schranke: Bei 1123 der 25 151
Testprognosen (4,5 %) hat der letzte Schritt vor dem Prognosetag Reflektanzen, aber
keinen LAI. Die App hat die laufende Saison nie bereinigt; Bewertung und App stimmten
also auch nicht überein.

**Die Regel ab jetzt** (`quality.as_of`, eine für Fit, Backtest und App): Ein Kontext ist
nur mit Szenen bis zum Prognosetag bereinigt; die letzte Szene hat noch keinen
Nachfolger und bleibt stehen. Wahrheiten und Kalenderkurven bleiben mit der ganzen Reihe
bereinigt, für jedes Modell gleich. Warnung, Kulturdaten und Ereignisse werden je
Stichtag auf der Reihe gelesen, wie sie an diesem Tag bekannt war.

**Die Daten.** `scripts/rebuild_series.py` baut jede gespeicherte Reihe aus dem
Pixel-Cache nach, nach `data/asof/`, ohne ein Pixel zu laden (nur die Metadaten der
27 378 Szenen über Österreich). Mit der alten Bereinigung stimmen alle neun bereinigten
Spalten der 691 Felder auf allen 394 487 Schritten mit den gespeicherten überein
(Toleranz 1e-6). Neu sind die Spalten `*_as_of`, der Wert eines Schritts, wie er an
seinem Ende bekannt war.

**Was neu gerechnet wird (festgelegt vor der Rechnung, 2026-12-20).** Mit den
Argumenten aus [T16](#t16--letzte-läufe-und-auslieferung), nach
`data/experiments/v3_final_asof/`: v2s Methode (`base`, dazu v2s ausgelieferter Fit als
`crop_season_ref`), der Fit mit 203 neuen Feldern (`fields`) gegen `base`; dann mit dem
Fit `fields` die Warnung mit ihrer ausgelieferten Regel (30-%-Rand, drei Szenen), die
Kulturdaten mit ihren ausgelieferten Spannen, die Ereignisse und der Neustart nach einem
Schnitt; zuletzt Warnung, Kulturdaten und Neustart mit v2s Methode. Das ist eine
Fehlerkorrektur: Keine Regel, keine Schwelle, kein Merkmal und keine Kultur wird auf
2024–2026 geändert oder neu gewählt. Fällt eine Auslieferungsregel jetzt anders aus,
wird das berichtet und vom Nutzer entschieden. Das ausgelieferte Modell und die
Zahlen werden nur ersetzt, wenn der Fit `fields` seine Datenregel (ADR-0014: gegen
`base` nicht gesichert schlechter) weiter erfüllt.

**Nachtrag, festgelegt vor der Rechnung (2026-12-20).** Auch v2s Vergleich mit v1
(+4,8 % auf den 2021 Fenstern der v1-Sites) hatte den Fehler. Deshalb läuft nach den
übrigen Läufen noch v2s Lauf A (v1-Einstellungen: Fit 2019, 2020, 2021 und 2023 auf
`data/asof/sites` und `data/asof/wheat`, nur die benannten Termine) nach
`data/experiments/v3_final_asof/v1`, und `base` wird auf dessen Fenstern mit ihm
gepaart. Entschieden wird damit nichts.

### Ergebnis (2026-12-20)

Das Leck war klein und half jedem Modell etwas. Alte Zahlen aus T16, neue aus
`data/experiments/v3_final_asof/`, gleiche Fenster, gleiche Bootstraps. v2s ausgelieferter
Fit auf den neuen Kontexten und v2s Methode neu gefittet unterscheiden sich nicht (alle
Termine +0,07 % [−0,16; 0,32], alte −0,21 % [−0,45; 0,04]).

| MAE-Gewinn | mit dem Fehler | ohne |
|---|---|---|
| ausgelieferter Fit gegen den verankerten Kalender, alle Termine (25 151) | 14,0 % [12,3; 15,5] | **13,4 %** [11,7; 15,0] |
| … alte Termine (3428) | 15,0 % [13,4; 16,6] | **14,9 %** [13,2; 16,4] |
| … 2024 / 2025 / 2026, alle Termine | 13,8 / 10,2 / 22,9 % | 13,1 / 9,8 / 22,3 % |
| … gegen TiRex-2 ohne Anpassung / Persistenz, alle Termine | 31,6 % / 60,7 % | 32,5 % / 60,7 % |
| … MAE / CRPS / Abdeckung, alle Termine | 0,572 / 0,461 / 0,846 | 0,576 / 0,465 / 0,847 |
| … neue Felder (12 041) | 18,2 % [15,7; 20,7] | 17,6 % [15,0; 20,1] |
| v2s Methode gegen den verankerten Kalender, alle Termine | 14,6 % [12,9; 16,1] | 14,4 % [12,8; 16,0] |
| … alte Termine | 15,8 % [14,1; 17,4] | 15,5 % [13,9; 17,0] |
| v2 gegen v1, 2021 Fenster der v1-Sites | 4,8 % [3,6; 5,9] | 4,4 % [3,4; 5,4] |
| … CRPS | 5,0 % [3,9; 6,0] | 5,2 % [4,2; 6,1] |
| **203 neue Felder gegen v2s Methode, alle Termine** | +0,7 % [0,1; 1,2] | **+0,1 %** [−0,4; 0,7] |
| **… alte Termine** | +0,6 % [0,0; 1,1] | **+0,7 %** [0,2; 1,2] |
| … 2025, alle Termine | −0,7 % [−1,5; 0,2] | **−1,7 %** [−2,6; −0,9] |
| … Sommergetreide, alle Termine | −2,2 % [−4,7; −0,3] | −2,0 % [−4,3; −0,2] |

| Produkte, ausgelieferter Fit | mit dem Fehler | ohne |
|---|---|---|
| Warnung: Präzision | 0,174 [0,140; 0,211] | 0,172 [0,139; 0,207] |
| Warnung: Trefferquote | 0,476 [0,402; 0,556] | 0,494 [0,418; 0,572] |
| Warnung: Vorlauf | 81 Tage [77; 83] | 81 Tage [77; 84] |
| Warnung: Lift (v2s Methode) | 1,19 [1,01; 1,36] (1,26) | 1,17 [1,00; 1,34] (1,24) |
| Ernte: MAE, Gewinn, Spanne hält | 8,1 Tage, +0,9 [0,7; 1,2], 0,82 | 8,1 Tage, +1,0 [0,7; 1,2], 0,82 |
| Reife | 8,4 Tage, +0,6 [0,4; 0,9], 0,85 | 8,5 Tage, +0,6 [0,4; 0,9], 0,84 |
| Höhepunkt | 14,2 Tage, +0,6 [0,3; 1,0], 0,85 | 14,2 Tage, +0,7 [0,4; 1,0], 0,85 |
| Schnitt / Ernte gefunden | 28/36, 207/248 | 28/36, 207/248 |
| Meldeverzug, davon Wolken | 11 Tage, 45 % | 11 Tage, 44 % |
| Neustart nach Schnitt (1063 Fenster) | +1,6 % [0,4; 2,9] (v2s Fit) | **+2,4 %** [1,5; 3,5]; v2s Methode +1,4 % [0,4; 2,5] |

Die Erkennung liest eine Saison einmal an ihrem Ende; dort fehlt keine spätere Szene,
deshalb sind die Treffer gleich. Der Verzug ist Schritt für Schritt gelesen. Auf den
benannten Terminen bringt der Neustart +0,7 % [−0,3; 1,8] (82 Fenster).

**Urteil.** Keine Auslieferungsregel fällt anders aus: Die Datenregel (gepoolt nicht
gesichert schlechter) hält auf allen und auf den alten Terminen, die Fähigkeitsregel für
den Neustart nach einem Schnitt auch. Modell und Zahlen sind ersetzt. Schwächer als bei
der Entscheidung: Der Gewinn der 203 Felder ist auf allen Terminen nicht mehr gesichert,
2025 ist jetzt auf allen Terminen gesichert schlechter, und der Lift der Warnung liegt nur noch knapp
über 1 (untere Grenze 1,004). Nicht neu gerechnet sind die Zeilen 1 bis 5 der Tabelle oben,
der Neustart nach Neuansaat und die Wahl der Schwellen auf den Fit-Saisonen; sie tragen
den Fehler noch.

**Nachrechnen:** `data/experiments/v3_final_asof/run.sh` und `run2.sh`, die Argumente aus
T16 mit `data/asof/…` statt `data/…`; v1: `crop_backtest.py --device mps --sites
data/asof/sites data/asof/wheat`, danach `v3_compare_backtests.py v1/windows.csv
base/windows.csv`.
