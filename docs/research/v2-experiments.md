# v2: Alle Experimente seit v1

Stand: 2026-12-12, Zweig `release/v2`. Eine Zeile je Experiment seit `main` a2e8971
(v1, 2026-12-01), auch die verworfenen. Die Details stehen in den verlinkten Dokumenten;
hier stehen Frage, Ergebnis, Urteil und wie man es nachrechnet.

## Spielregeln (Spec v2, ADR-0006)

- Fit 2019–2023, Test 2024–2026, gepaart je Prognosefenster gegen das ausgelieferte
  Modell, Bootstrap-95 %-Intervall über Site-Saisonen.
- **Merkmale und Methoden** kommen ins ausgelieferte Modell nur mit gesichertem Gewinn
  (Intervall über 0) und ohne Kultur, die gesichert schlechter wird.
- **Daten** (2022 im Fit, Zusatz-Sites) nur „nicht gesichert schlechter“.
- Was scheitert, bleibt als abschaltbare Merkmalsgruppe im Code (ADR-0010) und steht
  hier.

## Saisonprognose (LAI bis Saisonende)

| # | Experiment | Frage | Ergebnis (MAE-Gewinn [95 %]) | Urteil |
|---|---|---|---|---|
| 1 | Daten neu gelesen (Bugfix S2-Cache) | Ändert die Reparatur der 7465 verlorenen Szenen die v1-Zahlen? | v1 reproduziert, je Kultur meist leicht besser, siehe unten | übernommen |
| 2 | 2022 als Fit-Saison | Hilft eine fünfte Fit-Saison? | +3,7 % [2,5; 4,9] gegen Lauf A; Soja −6,4 % [−11,6; −1,0] | übernommen (Datenregel); Soja beobachten |
| 3 | Wetter-Orakel | Was wäre perfektes Wissen über das Horizontwetter wert? | +4,2 % [3,4; 5,2]; sechs Wochen +2,9 % | Obergrenze: realistisch < 1 % |
| 4 | `dev_anom` (Phänologie, Weizenkurve) | Hilft der Entwicklungsvorsprung der Saison? | −0,5 % [−1,0; −0,1] | verworfen |
| 5 | AlphaEarth-Satelliteneinbettungen | Hilft eine gelernte Feldbeschreibung? | Vorjahr −0,5 % [−0,9; −0,1], Mittel +0,1 % | verworfen |
| 6 | Gruppe `phenology` je Kultur | Wang-Engel mit Kardinaltemperaturen je Kultur, Vernalisation | +4,7 % [2,8; 6,4], aber nur 2024 (+11,8 %); 2025 −2,1 % gesichert; Soja −11,2 %, Sonnenblume −13,9 % gesichert | nicht ausgeliefert (Regel), abschaltbar |
| 6b | `phenology` je Kultur abwählbar (`--features phenology --per-crop`) | Können Soja und Sonnenblume die Phänologie abwählen? | +5,0 % [3,1; 6,7], aber Soja −11,2 %, Sonnenblume −13,9 % unverändert gesichert schlechter | nicht ausgeliefert |
| 7 | Korrektur je Kultur (`--per-crop`) | Eigene Bäume und Einstellungen je Kultur? | −0,2 % [−0,8; 0,3]; nur Mais und Grünland wählten eigene Bäume | verworfen |
| 8 | Gruppe `weather_outlook` (EC46) | Hilft die echte Wetteraussicht? | voller Lauf (alle Sites, Test 2024–26): +0,8 % [0,3; 1,3]; 2025 −1,3 % gesichert, 2026 −0,6 %; Soja −2,2 %, Hülsenfrüchte −2,1 % gesichert | verfehlt; abschaltbar |
| 9 | Gruppe `field_analog` | Analogjahre des eigenen Feldes, gleiche Kultur | auf Basis B +0,6 % [0,1; 1,2]; auf der neuen Basis (alle Sites) +0,4 % [−0,2; 0,9], 2024 −1,0 % gesichert | verfehlt auf der Auslieferungsbasis; abschaltbar |
| 10 | Band je Vorlaufzeit (`--band-by-lead`) | Bessere Abdeckung je Vorlaufzeit? | MAE unverändert; CRPS +0,5 % [0,4; 0,6], aber Mais, Silomais, Raps gesichert schlechter (−0,6 bis −0,8 %) | verworfen |
| 11 | TiRex-2-Fine-Tune je Kultur | Bessere Residuen-Fächer für die Korrektur? | nicht gelaufen | zurückgestellt: kein Merkmal hat über die Jahre getragen; zuerst 2027 |
| 12 | 168 Zusatz-Sites (Leguminosen, Ölsaaten, Hackfrüchte, Sommergetreide) | Helfen mehr Felder der seltenen Kulturen? | +1,1 % [0,3; 1,8] auf den v1-Sites; Soja +4,6 % gesichert; Hülsenfrüchte erstmals bewertbar | **übernommen** |
| 13 | Kandidat: alle Sites + `field_analog` (Lauf `final`) | Besteht `field_analog` auf der neuen Basis? | +0,4 % [−0,2; 0,9] gegen Lauf `extra`; 2024 −1,0 % gesichert | nicht ausgeliefert; **v2 = Lauf `extra`** |
| 14 | Bodenfeuchte am Prognosetermin (EC46-Landfelder) | Die eine Wettergröße, die das Orakel nicht abdeckt | nicht gelaufen: Landfelder bei 2017 von 2015–2025 | zurückgestellt |
| 15 | Gedächtnis der Prognosefehler je Feld | Lernt die Korrektur aus ihren eigenen Fehlern am Feld? | nicht gelaufen; die Abweichungen des Feldes von seinen Kalendern sind schon Merkmale (`memory`, `memory_n`), `field_analog` (9) kommt am nächsten | zurückgestellt |

### 1. Daten neu gelesen

Lesefehler im Netz wurden als „kein Pixel“ gecacht (`sources/sentinel2.py`, behoben mit
`TransientReadError`); 7465 Einträge in `data/sites` und `data/wheat` gingen so verloren.
Neu gelesen (2026-12-10/11) und 2022 aus `sentinel-2-l2a` aufgefüllt
(Harmonisierungs-Check: LAI-Medianabweichung 0,00002, MAE 0,02 auf 1217 Paaren,
`docs/results/harmonization.csv`):

| Datensatz | Beobachtungen 2022 vorher → nachher | andere Jahre | verloren |
|---|---|---|---|
| `data/sites` (200) | 407 → 7131 | +59 | 0 |
| `data/wheat` (120) | 246 → 4157 | +311 | 0 |

Backtest mit v1-Einstellungen auf den neuen Daten (Lauf A): MAE je Kultur und Termin
meist innerhalb von ±0,04 der v1-Tabellen und öfter darunter als darüber; am stärksten
Raps 15. April 0,820 → 0,733 (18 statt 17 Testfenster). Gewinn gegen den verankerten
Kalender bei Winterweizen 23,8 / 28,5 / 21,2 % (15.4. / 15.5. / 15.6.; v1 23,8 / 28,9 /
23,6 %).

### 2. 2022 als Fit-Saison

Lauf B gegen Lauf A, beide auf den neu gelesenen Daten, gepaart auf 2021 Testfenstern
2024–2026, Bootstrap über Site-Saisonen
(`scripts/experiments/v3_compare_backtests.py A/windows.csv B/windows.csv`):

| | n | Gewinn [95 %] | CRPS | Abdeckung 80 % (A → B) |
|---|---:|---|---|---|
| **alle** | 2021 | **+3,7 %** [2,5; 4,9] | +4,3 % | 0,854 → 0,874 |
| 2024 / 2025 / 2026 | 893 / 885 / 243 | +5,9 / +1,1 / +4,9 % | | |
| Körnermais | 429 | +8,7 % [6,3; 11,1] | +8,0 % | 0,75 → 0,85 |
| Zuckerrübe | 66 | +8,7 % [2,3; 14,6] | +9,0 % | |
| Roggen/Triticale | 72 | +6,5 % [1,1; 12,1] | | |
| Sommergetreide | 48 | +5,2 % [1,9; 8,1] | | |
| Silomais | 216 | +4,0 % [0,6; 7,4] | | |
| Winterweizen | 642 | +3,3 % [1,5; 4,9] | +6,3 % | |
| Raps / Kartoffel / Grünland | 54 / 30 / 119 | +3,8 / +4,3 / +1,1 %, nicht gesichert | | |
| Wintergerste | 129 | −1,6 % [−4,5; 1,2] | | |
| Sonnenblume/Kürbis | 57 | −5,3 % [−11,5; 0,8] | −9,2 % | |
| **Soja** | 159 | **−6,4 %** [−11,6; −1,0] | −7,2 % | |

2022 war ein Dürrejahr: Es verschiebt die Kalender der Sommerkulturen. Mais und
Zuckerrübe gewinnen, Soja verliert. Die Datenregel (nicht gesichert schlechter) erfüllt
B gepoolt klar; Soja ist die eine Kultur, die gesichert schlechter wird. Eine
Fit-Jahr-Auswahl je Kultur wäre auf den Testjahren gewählt und deshalb unzulässig. B ist
die Basis aller weiteren Läufe.

### 3–5. Wetter-Orakel, `dev_anom`, Einbettungen

Siehe [`v2-weather-outlook.md`](v2-weather-outlook.md). Kurz: Selbst perfektes Wetter
des Horizonts ist nur 4 % wert, weil der LAI-Verlauf mehr am Feld hängt als am Wetter
der kommenden Wochen; `dev_anom` gewann im großzügigen Experiment +3,4 %, im ehrlichen
Backtest −0,5 % (der Zusammenhang wird erst nach einem warmen Jahr im Training gelernt
und kippt im nächsten); die AlphaEarth-Einbettungen wissen nichts, was die eigene
Sentinel-2-Reihe und eBOD nicht schon sagen.

### 6. Phänologie je Kultur (`--features phenology`)

Gegen Lauf B, gepaart auf denselben 2021 Fenstern:

| | n | Gewinn [95 %] |
|---|---:|---|
| **alle** | 2021 | **+4,7 %** [2,8; 6,4] (CRPS +4,1 %) |
| 2024 | 893 | +11,8 % [8,6; 14,8] |
| 2025 | 885 | **−2,1 %** [−3,6; −0,7] |
| 2026 | 243 | −0,1 % [−1,8; 1,6] |
| Zuckerrübe / Körnermais | 66 / 429 | +22,5 % [8,9; 32,4] / +12,9 % [9,2; 16,7] |
| Wintergerste / Silomais | 129 / 216 | +5,9 % [0,9; 10,6] / +5,7 % [1,3; 9,8] |
| Winterweizen | 642 | +1,4 % [−0,4; 3,3] |
| **Soja** | 159 | **−11,2 %** [−15,8; −6,1] |
| **Sonnenblume/Kürbis** | 57 | **−13,9 %** [−23,5; −3,8] |

Dasselbe Muster wie `dev_anom` in v1 (Abschnitt 4), nur stärker: Der Gewinn kommt aus
einem einzigen Jahr. 2024 war warm und früh, und mit 2022 im Fit kennen die Bäume ein
solches Jahr; 2025 wird gesichert schlechter. Zwei Kulturen verlieren gesichert. Die
Regel (gepoolter Gewinn **und** keine Kultur gesichert schlechter) ist verfehlt; die
Gruppe bleibt abschaltbar im Code. Wieder ansehen mit 2027 als Testjahr.

### 6b. Phänologie, je Kultur abwählbar

Mit `--per-crop` darf jede Kultur ab 2000 Schritten eigene Bäume ohne die
Phänologie-Spalten wählen (Commit „Per-crop corrections may drop the feature groups“).
Gepoolt +5,0 % [3,1; 6,7], 2025 aber weiter −1,6 % [−3,2; −0,2]. Soja wählt nur in der
Auslieferungs-Refit die Bäume ohne Phänologie, im bewerteten Modell (Fit ohne das
Testjahr) die gemeinsamen, und bleibt bei −11,2 %; Sonnenblume hat zu wenige Schritte
für eigene Bäume (−13,9 %). Die Auswahl auf den Fit-Saisonen sieht nicht, dass der
Phänologie-Gewinn nicht ins nächste Jahr trägt. Nicht ausgeliefert.

### 7. Korrektur je Kultur (`--per-crop`)

Je Kultur mit mindestens 2000 bewerteten Schritten: die gemeinsamen Bäume oder eigene
mit einer von vier Einstellungen (v1, kleinere Bäume, feinere Blätter, stärkere
Schrumpfung), gewählt nach dem Leave-one-season-out-Fehler auf den Fit-Saisonen.
Gewählt haben im bewerteten Modell nur Körnermais (kleine, stark geschrumpfte Bäume) und
Grünland, in der Auslieferungs-Refit zusätzlich Soja und Winterweizen.

Gegen Lauf B: **−0,2 %** [−0,8; 0,3]; Körnermais −1,4 % [−3,3; 0,7], Grünland +1,3 %
[−2,3; 4,3]. Die gemeinsamen Bäume mit der Kultur als Merkmal sind so gut wie eigene:
Was sich je Kultur unterscheidet, lernen sie über die Kultur-Spalten und den Kalender
schon. Das bestätigt den v1-Befund „nicht ein Modell je Kultur“
(`forecasting.md`). Verworfen; `--per-crop` und `crop_corrections` im Modellformat
bleiben.

### 8. Wetteraussicht aus EC46 (`--features weather_outlook`)

Voller Lauf auf der Auslieferungsbasis: Lauf extra (alle Sites, 2022 im Fit), Test
2024–2026, 3416 Fenster, Tabelle aus 360 EC46-Läufen (26 aus 2026).

| | n | Gewinn [95 %] |
|---|---:|---|
| **alle** | 3416 | **+0,8 %** [0,3; 1,3] (CRPS +0,7 % [0,3; 1,1]) |
| 2024 / 2025 / 2026 | 1361 / 1341 / 714 | +3,2 % [2,5; 3,9] / **−1,3 %** [−2,0; −0,6] / −0,6 % [−1,5; 0,3] |
| Termin 1. August / 1. Juni | 579 / 562 | +4,5 % [3,3; 5,8] / +0,8 % [0,1; 1,5] |
| Körnermais / Zuckerrübe | 651 / 132 | +4,1 % [2,9; 5,2] / +4,2 % [1,5; 6,6] |
| **Soja / Hülsenfrüchte** | 291 / 21 | **−2,2 %** [−3,9; −0,4] / **−2,1 %** [−5,0; −0,5] |

Der vorläufige Lauf (Basis B, Test 2024–25, 1778 Fenster) hatte +1,3 % [0,7; 1,9]
gezeigt, 2025 −0,8 %, Soja −2,8 % und Sommergetreide −3,2 % gesichert schlechter.

2026 war die Saison, an der sich das entscheiden sollte: Sie bringt nichts (−0,6 %,
nicht gesichert). Der Gewinn sitzt wie vorläufig bei Körnermais und Zuckerrübe am
1. August, wo EC46 über den Spätsommer Skill hat, und 2024 trägt ihn allein. Verfehlt
die Regel (2025 und zwei Kulturen gesichert schlechter); bleibt im Code, abgeschaltet.

### 9. Analogjahre des eigenen Feldes (`--features field_analog`)

Abweichend vom Ticket (T9: die k Saisonen mit dem ähnlichsten Wetter bis zum Termin)
ohne Wetterauswahl: Bei einem Feld gibt es selten mehr als zwei, drei frühere Jahre mit
derselben Kultur, und das Wetter-Orakel hatte gezeigt, wie wenig das Wetter erklärt.
Je Horizontschritt der LAI, den dasselbe Feld in seinen früheren Jahren mit derselben
Kultur am selben Kalendertag hatte (`analog_lai`), wie weit diese Saison am
Prognosetermin über oder unter ihnen liegt (`analog_dep`), und wie viele es waren.
Gegen Lauf B:

| | n | Gewinn [95 %] |
|---|---:|---|
| **alle** | 2021 | **+0,6 %** [0,1; 1,2] (CRPS +0,5 %) |
| 2024 / 2025 / 2026 | 893 / 885 / 243 | +0,3 % [−0,5; 1,2] / +1,0 % [0,2; 1,8] / +0,8 % [−1,6; 3,2] |
| Termin 15. April / 15. Mai / 1. Juni | 299 / 299 / 335 | +1,4 / +1,5 / +1,1 %, gesichert |
| Silomais / Winterweizen | 216 / 642 | +1,5 % [0,0; 3,1] / +1,2 % [−0,1; 2,5] |
| schlechteste Kultur | Grünland 119 | −1,1 % [−2,6; 0,4] |

Klein, aber das erste neue Merkmal, das in jedem Jahr in dieselbe Richtung zeigt: Es
beschreibt das Feld, nicht das Jahr. Kein Jahr und keine Kultur wird gesichert
schlechter: **besteht die Regel.** Braucht nichts Neues zur Laufzeit (Fruchtfolge und
Kontext hat jedes Prognosefenster schon).

### 10. Band je Vorlaufzeit (`--band-by-lead`)

Statt eines Streckfaktors je Kultur einer je Kultur und Vorlaufzeit (bis 30, 60, 90
Tage, darüber), wieder auf 80 % Treffer der Out-of-Fold-Korrektur gewählt. Der Median
bleibt, also zählt der CRPS (`scripts/experiments/compare_crps.py`, Bootstrap über
Site-Saisonen): gepoolt **+0,5 %** [0,4; 0,6], Winterweizen +2,6 % [2,2; 2,9]; aber
Körnermais −0,6 %, Silomais −0,8 %, Raps −0,7 %, alle gesichert. Abdeckung 0,874 →
0,869, weiter über dem Ziel von 0,80. Verworfen, wie schon die Residuen-Quantile je
Vorlaufzeit in v1 (`forecasting.md`, „Kalibriertes Band“).

### 12. Zusatz-Sites (`--sites … data/extra_*`)

168 Felder aus `plan_collection.py` (2026-12-07), geschichtet nach den seltenen Kulturen:
50 Leguminosen, 40 Ölsaaten, 56 Hackfrüchte, 22 Sommergetreide, je 2019–2026 mit 2022.
Ein Feld trägt in jedem Jahr seine Kultur bei (Fruchtfolge), deshalb wachsen alle
Kulturen mit: 3416 statt 2021 Testfenster, Hülsenfrüchte erstmals mit Kalender
(7 Testfenster je Termin).

Gegen Lauf B, nur auf den 2021 Fenstern der v1-Sites gepaart:

| | n | Gewinn [95 %] |
|---|---:|---|
| **alle** | 2021 | **+1,1 %** [0,3; 1,8] (CRPS +0,8 %) |
| 2024 / 2025 / 2026 | 893 / 885 / 243 | +0,5 % [−0,6; 1,6] / +1,5 % [0,3; 2,7] / +2,3 % [0,1; 4,5] |
| **Soja** | 159 | **+4,6 %** [1,0; 7,6] |
| Sonnenblume/Kürbis | 57 | +4,9 % [−1,7; 10,6] |
| Zuckerrübe | 66 | −3,2 % [−7,4; 1,4] |
| Körnermais | 429 | −0,6 % [−1,9; 0,6] |

Die Datenregel (nicht gesichert schlechter) ist erfüllt, gepoolt sogar mit gesichertem
Gewinn. Soja holt zurück, was es durch 2022 im Fit verloren hatte (Abschnitt 2):
Mehr Sojafelder machen seinen Kalender robuster als ein Dürrejahr ihn verschiebt.
**Übernommen.**

### 13. Kandidat v2: alle Sites mit `field_analog` (Lauf `final`)

Mit den Zusatz-Sites als Basis (Lauf `extra`, Abschnitt 12) muss `field_analog` noch
einmal gegen diese Basis bestehen, auf allen 3416 Testfenstern:

| | n | Gewinn [95 %] |
|---|---:|---|
| **alle** | 3416 | **+0,4 %** [−0,2; 0,9] (CRPS +0,5 %) |
| 2024 / 2025 / 2026 | 1361 / 1341 / 714 | **−1,0 %** [−1,7; −0,3] / +1,8 % [0,9; 2,7] / +0,4 % [−1,1; 1,8] |
| Sonnenblume / Winterweizen | 156 / 1077 | +2,4 % [0,5; 4,6] / +1,4 % [0,1; 2,8] |
| schlechteste Kultur | Hülsenfrüchte 21 | −3,0 % [−6,3; 1,5] |

Der gepoolte Gewinn ist nicht mehr gesichert, und 2024 wird gesichert schlechter. Mit
mehr Feldern je Kultur lernt der Kalender schon einen Teil dessen, was die Analogjahre
beitragen. Nach der Regel nicht ausgeliefert; `field_analog` bleibt abschaltbar.

**v2 ist damit Lauf `extra`:** dieselbe Korrektur wie v1, mit 2022 im Fit und den 168
Zusatz-Sites. Gegen v1 (Lauf A, v1-Einstellungen auf den neu geholten Daten) auf den
2021 Fenstern der v1-Sites:

| | n | Gewinn [95 %] |
|---|---:|---|
| **alle** | 2021 | **+4,8 %** [3,6; 5,9], CRPS **+5,0 %** [3,9; 6,0] |
| 2024 / 2025 / 2026 | 893 / 885 / 243 | +6,3 % / +2,6 % / +7,1 %, alle gesichert |
| Roggen/Triticale, Körnermais, Kartoffel, Silomais, Zuckerrübe, Sommergetreide, Winterweizen | | +4,4 bis +9,0 %, gesichert |
| Soja / Wintergerste / Sonnenblume | 159 / 129 / 57 | −1,5 % / −1,1 % / −0,2 %, alle nicht gesichert |

Keine Kultur wird gesichert schlechter. Abdeckung des 80-%-Bands 0,854 → 0,868.

## Subsaisonaler Wochenausblick (Österreich, EC46)

Details: [`subseasonal-austria.md`](subseasonal-austria.md). Bewertet gegen SPARTACUS,
Echtzeitläufe 2015–2025, RPSS gegen Klimatologie und gegen den Trend.

| # | Experiment | Ergebnis | Urteil |
|---|---|---|---|
| S1 | EC46 roh, bias-korrigiert (`ec46_cal`) | Temperatur Woche 1 RPSS 0,50, Woche 3–4 0,08; Niederschlag ab Woche 3 ≈ 0 | Referenz |
| S2 | Gradient Boosting, Beobachtungs-Prädiktoren | kein Gewinn; Beobachtungen schaden (Vorzeichenwechsel Jahr/innerjährig) | verworfen |
| S3 | `blend40`: EC46 mit 40-jährigem Trend gemischt, ein Gewicht je Vorlaufzeit | Temperatur Woche 3–4 RPSS 0,085 gegen 0,068 | **bestes Verfahren** |
| S4 | EMOS (gepoolt, MLE oder RPS) | gesichert schlechter als `blend40` (−0,006 bis −0,015) | verworfen |
| S5 | Mehrmodell (NCEP, CNRM, ECCC) | gleichgewichtet gesichert schlechter; freie Gewichte geben den anderen 0 | verworfen |
| S6 | Rückvorhersagen (Modellklima, 20× Trainingsfälle) | alle Arme 0,01–0,03 unter `blend40`, im Winter gesichert | verworfen |
| S7 | Wirkungsgrößen | Hitzetage (TX ≥ 30) Woche 3–4 Sommer RPSS +0,126; Frost und Wasserbilanz ohne Skill ab Woche 3 | Hitzetage brauchbar |
| S8 | Zeitfenster der Vorhersagbarkeit | bei \|NAO\| ≥ 1 trägt EC46 in Woche 4–6 deutlich mehr | Hinweis |

## Reproduzieren

```bash
# Saisonprognose, je Experiment ein Lauf (data/experiments/crop_season_<name>/)
uv run --extra train --extra forecast python scripts/crop_backtest.py --device mps \
    --fit-years 2019 2020 2021 2022 2023 [--features phenology|weather_outlook|field_analog] \
    [--per-crop] [--band-by-lead]
uv run --extra s2s python scripts/ec46_outlook_table.py     # Tabelle für weather_outlook
# Lauf A (v1-Einstellungen): ohne --fit-years; Lauf B: --fit-years 2019 2020 2021 2022 2023
# Zusatz-Sites (Nr. 12, ausgeliefert als Lauf extra; Nr. 13 dazu --features field_analog):
#   --sites data/sites data/wheat data/extra_legume data/extra_oilseed \
#           data/extra_root_crop data/extra_spring_cereal
# Vergleich zweier Läufe, MAE (alle Zeilen) bzw. CRPS (Nr. 10):
uv run python scripts/experiments/v3_compare_backtests.py MAIN/windows.csv DEV/windows.csv
uv run python scripts/experiments/compare_crps.py MAIN/windows.csv DEV/windows.csv
# Orakel, dev_anom, Einbettungen
uv run --extra train --extra forecast python scripts/experiments/v2_weather_oracle.py rows --device mps
uv run python scripts/experiments/v2_weather_oracle.py score
uv run python scripts/experiments/v3_embeddings.py fetch && uv run python scripts/experiments/v3_embeddings.py score
# Wochenausblick: siehe subseasonal-austria.md, Abschnitt "Reproduzieren"
```
