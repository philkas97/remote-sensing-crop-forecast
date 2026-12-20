# Saisonprognose je Pixel: Läufe, Überanpassung, Entscheidung

Stand: 2026-12-19, Zweig `v3/pixel-p8` (Ticket P8). Spec:
[`docs/specs/pixel/spec.md`](../specs/pixel/spec.md), Entscheidung zur Einheit:
[ADR-0013](../adr/0013-pixels-are-the-unit.md).

## Zusammenfassung

- **Nach der vorab festgelegten Regel wird die Pixelprognose ausgeliefert.** Im Feld
  macht sie beim Muster 18,6 % [16,8; 20,3] weniger Fehler als das gleichförmige Feld und
  12,9 % [11,1; 14,7] weniger als die Zonenkarte der früheren Saisons. Beim Niveau ist
  sie nicht gesichert schlechter als v2 (−0,8 % [−2,1; 0,5]).
- **v2, auf jedem Pixel einzeln gerechnet, ist im Feld gesichert besser als die neue
  Prognose:** Muster-MAE −2,3 % [−4,5; −0,3] für die neue, Rangübereinstimmung 0,35 gegen
  0,40 (Unterschied −0,054 [−0,077; −0,031]).
- **Beim Winterweizen ist die neue Prognose auch beim Niveau gesichert schlechter als v2
  je Pixel:** −3,4 % [−5,8; −0,9], ab 15. Juni −13,6 % [−18,7; −8,8].
- Die Regel deckt beides nicht ab: Der Vergleich im Feld mit v2 je Pixel war keine
  Bedingung, und das Niveau zählt nur über alle Kulturen. Die Regel bleibt, wie sie war.
- **Nachtrag vom 2026-12-19:** Der Nutzer hat danach entschieden, dass v2 je Pixel die
  Karte rechnet ([ADR-0017](../adr/0017-v2-on-every-pixel-draws-the-map.md), Ticket P8b).
  Die Wahl fiel nach dem Blick auf 2024–2026; geprüft wird sie an 2027. Beim Umsetzen fiel
  auf, dass die Pixelkurven dieses Laufs Werte von nach dem Prognosetermin enthalten (siehe
  „Nachtrag: Werte von nach dem Prognosetermin“).
- Überanpassung an einzelne Felder ist nicht zu sehen: Auf Feldern, die das
  Abweichungsmodell nie sah, bleiben +12,7 % [10,9; 14,5] gegen die Zonenkarte.
- Gerechnet wurde nur auf 117 Weizen-Sites. Kulturen unter 10 Testfeldern sind
  berichtet, entscheiden aber nicht.

## Die Regel, vor den vollen Läufen festgelegt

Die Regel wurde am 2026-12-14 committet (da3a75c), vor den beiden vollen Läufen vom
2026-12-19, und danach nicht mehr geändert.

**Einschränkung:** Ganz blind war sie nicht. Vor dem Commit liefen Probeläufe auf vier
der 117 Felder, und die bewerteten auch deren Testsaisons 2024–2026. Dort lag
`v2_pixel` beim Niveau und beim Muster schon vor der neuen Prognose. Den Vergleich des
Musters mit `v2_pixel` habe ich erst danach in das Skript aufgenommen, und in der Regel
kam er nicht vor. Er steht deshalb unten ausdrücklich. Die Bedingungen selbst stammen
aus der Spec vom 2026-12-12; erst hier festgelegt wurden der Muster-MAE auf Pixelebene
als entscheidendes Maß und die Schwelle von 10 Testfeldern je Kultur. Beides ändert das
Ergebnis nicht: Auf Zonenebene gewinnt die Prognose auch, und keine Kultur ist gesichert
schlechter, egal wie viele Felder sie hat. Ohne die vier Felder kommt dasselbe heraus (unten).

**Daten und Split.** Die 117 Weizen-Sites des Pixelspeichers (`data/pixels/wheat`; von
120 fehlen drei: zwei Netzabbrüche, ein Schlag mit mehr als 8000 Zellen). Jede Site ist
ihr Schlag in jeder Saison 2019–2026 bei 10 m, ohne die Randpixel. Fit 2019–2023, Test
2024–2026 (ADR-0006); die Pixel eines Feldes liegen nie auf beiden Seiten. Getestet
wird an den festen Prognoseterminen der jeweiligen Kultur bis zu ihrem Saisonende.
Jedes Feld wiegt gleich; jedes Intervall ist ein 95-%-Bootstrap über Felder.

**Die Methoden.**

- `pixel`: Feldprognose × (1 + Abweichungsprognose). Die Feldprognose ist das
  v2-Modell, unverändert in Merkmalen und Einstellungen, gefittet auf 2019–2023 mit
  denselben Sites wie v2, nur dass die 117 Weizen-Sites als Feldmittelkurve statt als
  Einzelpixel eingehen (`build_field_means.py`, `crop_backtest.py`). Die Abweichung
  ist das Baummodell aus P5, gefittet auf höchstens 50 Pixel je Feld und Saison.
- `uniform`: die Feldprognose ohne Abweichung (das gleichförmige Feld).
- `zone_map`: die Feldprognose × (1 + Stellung des Pixels in den früheren Saisons),
  also die Zonenkarte des Betriebs, fortgeschrieben.
- `persistence`: die Abweichung der letzten 30 Tage, fortgeschrieben.
- `v2_pixel`: das ausgelieferte v2-Modell (Lauf `extra`, Fit 2019–2023, 488
  Einzelpixel-Sites) auf der eigenen Kurve jedes Pixels, für 50 Pixel je Feld und
  Saison; `pixel_sub` ist `pixel` auf genau diesen Pixeln.

**Auslieferungsregel** (Spec, ADR-0006, ADR-0012, ADR-0013). Die Pixelprognose wird
ausgeliefert, wenn alle drei Bedingungen erfüllt sind:

1. *Im Feld gegen das gleichförmige Feld:* Gewinn im Muster-MAE (`pattern_mae`, das
   Feldmittel je Schritt aus Wahrheit und Prognose entfernt, auf Pixelebene) von
   `pixel` gegen `uniform`, gepoolt über alle Testfelder, mit Intervall über 0.
2. *Im Feld gegen die Zonenkarte:* derselbe Gewinn gegen `zone_map`, Intervall über 0.
   Für 1 und 2 gilt die Merkmalsregel: keine Kultur gesichert schlechter (Intervall
   ganz unter 0). Eine Kultur zählt dafür ab 10 Testfeldern; darunter wird sie
   berichtet, entscheidet aber nicht, weil ein Bootstrap über wenige Felder kein
   Intervall ist.
3. *Beim Niveau:* `pixel_sub` ist im MAE nicht gesichert schlechter als `v2_pixel` auf
   denselben Pixeln (die Obergrenze des Gewinn-Intervalls liegt nicht unter 0).

Entscheidend ist der Muster-MAE auf Pixelebene. Die Zonenwerte (fünf Zonen aus den
früheren Saisons, `zone_anomaly_mae`) und die ungleichmäßige Hälfte der Felder (P7)
werden berichtet, entscheiden aber nicht.

**Prüfungen auf Überanpassung** (berichtet, keine zusätzliche Bedingung):

- *Leave-field-out* (`pixel_lfo`): fünf Gruppen von Feldern; die Testsaisons jedes
  Feldes prognostiziert ein Abweichungsmodell, das dieses Feld in keiner Saison sah.
- *1 gegen 50 Pixel je Feld* (`pixel_1`): dasselbe Modell, auf denselben Feldern mit
  einem Pixel je Feld und Saison gefittet.
- *Fit gegen Test*: der Fehler der Abweichung (`dev_mae`, relativ zum Feldmittel) auf
  den Zeilen, auf denen ein Modell gefittet wurde, gegen die Testsaisons, jeweils
  neben der Zonenkarte auf denselben Zeilen.

Gewinnt `pixel` die Regel, `pixel_lfo` aber nicht gegen die Zonenkarte, dann hat das
Modell seine Felder gelernt und nicht ein Muster; das wird dann so geschrieben.

## Ergebnisse

> **Vorläufig.** Alle Zahlen in diesem Abschnitt stammen aus P8, dessen Kurven Werte von
> nach dem Prognosetermin enthielten. Der Fehler ist behoben, die Läufe sind noch nicht
> wiederholt (Ticket P8c, siehe Nachtrag unten).

Läufe vom 2026-12-19: 117 Felder, 918 Testfälle (Feld × Saison × Prognosetermin), davon
447 mit Winterweizen. Das Abweichungsmodell sah 608 509 Zeilen aus 498 Feld-Saisons.
Gewinn = weniger Fehler als die Referenz, in Klammern das 95-%-Intervall über Felder.

### Entscheidung

**Die Pixelprognose erfüllt alle drei Bedingungen und wird nach der Regel
ausgeliefert.** Das gilt für den Vergleich, den die Regel verlangt: gegen das
gleichförmige Feld und die Zonenkarte. Es heißt nicht, dass sie die genaueste
Pixelprognose ist, die wir haben. v2 auf der eigenen Kurve jedes Pixels trifft das
Muster im Feld besser.

| Bedingung | Vergleich | Gewinn [95 %] | erfüllt |
|---|---|---|---|
| 1 | Muster-MAE gegen `uniform` | **+18,6 %** [16,8; 20,3] | ja |
| 2 | Muster-MAE gegen `zone_map` | **+12,9 %** [11,1; 14,7] | ja |
| 1, 2 | Kultur gesichert schlechter | keine, auch nicht unter 10 Feldern | ja |
| 3 | MAE gegen `v2_pixel`, gleiche Pixel | −0,8 % [−2,1; 0,5] | ja, nicht gesichert schlechter |

### Fehler je Methode

LAI-Einheiten, jedes Feld wiegt gleich.

| Methode | MAE | Muster-MAE | Rangübereinstimmung |
|---|---:|---:|---:|
| `pixel` | 0,649 | 0,269 | 0,35 |
| `zone_map` | 0,671 | 0,310 | 0,28 |
| `uniform` | 0,702 | 0,335 | – |
| `persistence` | 0,708 | 0,368 | 0,27 |
| *auf 50 Pixeln je Feld und Saison:* | | | |
| `pixel_sub` | 0,645 | 0,266 | 0,35 |
| `v2_pixel` | 0,642 | 0,260 | 0,40 |

Auf fünf Zonen gewinnt `pixel` 28,3 % [23,9; 32,1] gegen das gleichförmige Feld und
16,6 % [13,2; 19,9] gegen die Zonenkarte; in der ungleichmäßigen Hälfte der Fälle
(68 Felder) sind es beim Muster 17,1 % [14,4; 19,6] und 16,2 % [13,2; 19,3].

Die Zonenkarte wird ungedämpft fortgeschrieben. Ein Teil des MAE-Gewinns kann daher
kommen, dass das Modell seine Ausschläge dämpft. Die Rangübereinstimmung lässt sich so
nicht gewinnen, und auch dort liegt `pixel` vorn: +0,073 [0,059; 0,088].

### Je Kultur, ab 10 Testfeldern

| Kultur | Felder | Muster gegen `uniform` | Muster gegen `zone_map` | MAE gegen `v2_pixel` |
|---|---:|---|---|---|
| Winterweizen | 117 | +22,0 % [19,8; 24,2] | +14,8 % [12,4; 17,1] | **−3,4 %** [−5,8; −0,9] |
| Körnermais | 50 | +19,0 % [16,1; 21,5] | +7,6 % [4,8; 10,2] | +1,4 % [−0,5; 3,3] |
| Soja | 25 | +11,5 % [6,3; 16,2] | +8,7 % [4,8; 12,8] | +0,4 % [−2,6; 3,6] |
| Silomais | 18 | +8,4 % [−4,3; 18,4] | +13,7 % [6,4; 21,6] | +3,2 % [−1,1; 8,2] |
| Wintergerste | 17 | +15,4 % [8,4; 22,2] | +19,6 % [13,5; 25,4] | −3,1 % [−6,6; 0,4] |
| Winterraps | 11 | +14,9 % [5,3; 24,4] | +19,6 % [10,5; 29,9] | −3,5 % [−11,2; 3,9] |

Die übrigen Kulturen haben 2 bis 6 Testfelder und stehen in `summary.csv`.

### Wo v2 auf dem einzelnen Pixel besser ist

| Ausschnitt | Fälle | MAE von `pixel_sub` gegen `v2_pixel` | Muster-MAE |
|---|---:|---|---|
| alle | 918 | −0,8 % [−2,1; 0,5] | **−2,3 %** [−4,5; −0,3] |
| Winterweizen | 447 | **−3,4 %** [−5,8; −0,9] | **−7,6 %** [−11,1; −4,5] |
| – ab 15. April | 149 | −2,7 % [−5,5; 0,1] | **−8,2 %** [−12,6; −4,2] |
| – ab 15. Mai | 149 | −2,2 % [−6,1; 1,5] | **−5,9 %** [−10,2; −2,1] |
| – ab 15. Juni | 149 | **−13,6 %** [−18,7; −8,8] | **−13,3 %** [−18,9; −8,3] |
| andere Kulturen | 471 | +0,7 % [−0,7; 2,2] | +0,8 % [−1,7; 3,0] |

Fett: gesichert schlechter als v2. Auch die Rangfolge der Pixel trifft v2 besser
(Unterschied 0,054 [0,031; 0,077]). Die Zerlegung in Feldprognose und Abweichung bringt
also bei der Genauigkeit nichts gegenüber v2 je Pixel und kostet beim Weizen etwas,
vor allem im Juni. Warum, ist nicht untersucht. Bedingung 3 fragt nur nach dem Niveau
über alle Kulturen und fängt das nicht ab.

Ob die Karte mit der Abweichungsprognose rechnet oder mit v2 je Pixel, war damit offen;
entschieden ist es für v2 je Pixel (ADR-0017, gemessene Zeiten im Ticket P8b). v2 je Pixel braucht TiRex-2 für jeden Pixel statt einmal je Feld. Eine Obergrenze für
die Kosten steht im Log: Nach dem Fit brauchte der Lauf 49 Minuten für 45 828
v2-Prognosen einzelner Pixel samt allem anderen, also höchstens 64 ms je Pixel (MPS auf
diesem Rechner). Für ein mittleres Feld (Median 340 Pixel) sind das höchstens 22 s, für
das größte (1980 Pixel, rund 20 ha) höchstens gut 2 Minuten, zusätzlich zum Lesen des
Feldes. Für sich gemessen ist es nicht.

### Überanpassung

| Prüfung | Ergebnis |
|---|---|
| Leave-field-out gegen `zone_map` (Muster) | +12,7 % [10,9; 14,5], fast wie `pixel` (+12,9 %) |
| Leave-field-out gegen `pixel` (Muster) | −0,24 % [−0,41; −0,07] |
| 50 statt 1 Pixel je Feld (Muster) | +4,0 % [3,5; 4,6] |

Fit gegen Test, Fehler der relativen Abweichung und Gewinn gegen die Zonenkarte auf
denselben Zeilen:

| Modell | Fehler Fit | Fehler Test | Gewinn Fit | Gewinn Test |
|---|---:|---:|---|---|
| `pixel` (50 Pixel) | 0,135 | 0,147 | +16,4 % [14,7; 18,2] | +12,0 % [10,5; 13,7] |
| `pixel_lfo` (Feld nie gesehen) | 0,139 | 0,147 | +14,1 % [12,4; 15,8] | +11,8 % [10,2; 13,4] |
| `pixel_1` (1 Pixel) | 0,113 | 0,154 | +30,7 % [28,0; 33,6] | +7,7 % [5,8; 9,5] |

- Das Modell hat ein Muster gelernt und nicht seine Felder: Auf Feldern, die es nie
  sah, bleibt der Gewinn gegen die Zonenkarte praktisch gleich.
- Viele Pixel je Feld schaden nicht, sie helfen. Überangepasst ist das Modell mit einem
  Pixel je Feld: Sein Gewinn fällt vom Fit zum Test von 31 auf 8 %.
- Auch `pixel` verliert vom Fit zum Test, von 16 auf 12 %.

Leave-field-out betrifft nur das Abweichungsmodell. Die Feldprognose hat die früheren
Saisons dieser Felder im Fit gesehen, so wie v2 auch.

### Hält das Ergebnis je Saison?

| Ausschnitt | Felder | Muster gegen `uniform` | Muster gegen `zone_map` | MAE gegen `v2_pixel` |
|---|---:|---|---|---|
| 2024 | 113 | +11,3 % [8,9; 13,7] | +13,8 % [11,1; 16,7] | −0,1 % [−1,8; 1,7] |
| 2025 | 113 | +19,4 % [16,5; 22,0] | +10,6 % [7,9; 13,3] | **−2,9 %** [−5,4; −0,4] |
| 2026 | 80 | +21,7 % [18,3; 24,8] | +17,4 % [15,0; 19,6] | −1,7 % [−4,3; 1,1] |
| ohne die vier Probefelder | 113 | +18,5 % [16,7; 20,2] | +12,9 % [11,0; 14,7] | −0,8 % [−2,2; 0,6] |

Der Gewinn im Feld ist in jeder Testsaison gesichert. Beim Niveau ist 2025 gesichert
schlechter als v2.

### Was das Ergebnis nicht abdeckt

- Nur die 117 Weizen-Sites. Die übrigen Sites sind noch nicht als ganze Schläge
  gelesen (P2); die anderen Kulturen kommen hier nur aus der Fruchtfolge dieser Felder.

### Nachtrag: Werte von nach dem Prognosetermin

**Die Zahlen oben sind vorläufig.** Gefunden beim Umsetzen von P8b, nach den Läufen; die
Kurven sind korrigiert (P8c), die Wiederholung der beiden Läufe steht aus.

`pixel_series._on_point_grid` interpolierte jede Kurve über die ganze Aufzeichnung, bevor
sie am Prognosetermin abgeschnitten wird. Die Schritte zwischen der letzten klaren Szene
und dem Termin neigten sich dadurch zur nächsten Szene danach, und TiRex-2 las sie. Das
betrifft 393 der 918 Testfälle, außerdem den Fit der Feldprognose auf den 117
Weizen-Sites. Betroffen sind `v2_pixel` und die Feldprognose. Das Abweichungsmodell liest
nur Schritte, die am Termin abgeschlossen sind, und keine aufgefüllten Werte. In welche
Richtung sich die Vergleiche verschieben, ist nicht bekannt. Die Punktreihen, auf denen das
ausgelieferte v2 gefittet ist, sind nicht aufgefüllt; dessen Zahlen gelten weiter.

Reicht ein 5-Tage-Schritt über den Termin, ist das kein Leck: Gewertet wird erst ab dem
nächsten Schritt, der Termin ist also um 0 bis 4 Tage aufgerundet.

Nachgerechnet ist nur ein Feld (`9317c59e60bf`, 50 Pixel, 15. Mai 2026, ausgeliefertes
Modell, das 2026 im Fit gesehen hat):

| | MAE | Muster-MAE |
|---|---:|---:|
| wie im Backtest P8 | 0,534 | 0,302 |
| ohne Werte ab dem Termin | 0,520 | 0,306 |

Die Prognosen ändern sich dabei im Mittel um 0,078 LAI. Ein Feld entscheidet nichts.

### Was die Karte rechnet

Die Karte rechnet v2 auf der eigenen Kurve jedes Pixels (ADR-0017). Die Modelldatei im
Paket bekommt keinen Abweichungsteil. `scripts/fit_deviation.py` bleibt als Code des
Experiments; erprobt ist es auf vier Feldern, der volle Fit ist nicht gelaufen.

## Reproduzieren

Die Befehle von P8. Der Code lässt Lücken inzwischen leer (P8c), die Zahlen oben kommen
damit also nicht mehr heraus. Für die Wiederholung eigene Ausgabeordner angeben
(`data/pixel_fields_p8c/wheat`, `data/experiments/p8c_field_model`, `p8c_pixel`).

```bash
uv run python scripts/build_field_means.py --pixels data/pixels/wheat \
    --sites data/wheat --out data/pixel_fields/wheat
uv run --extra train --extra forecast python scripts/crop_backtest.py --device mps \
    --fit-years 2019 2020 2021 2022 2023 \
    --sites data/sites data/pixel_fields/wheat data/extra_legume data/extra_oilseed \
            data/extra_root_crop data/extra_spring_cereal \
    --out-dir data/experiments/p8_field_model \
    --results-dir data/experiments/p8_field_model/results --model-out ''
uv run --extra train --extra forecast python scripts/pixel_backtest.py --device mps \
    --pixels data/pixels/wheat --sites data/wheat \
    --field-model data/experiments/p8_field_model/scored_model.json \
    --v2-model data/experiments/crop_season_extra/scored_model.json \
    --out-dir data/experiments/p8_pixel
uv run python scripts/experiments/pixel_cuts.py data/experiments/p8_pixel/pixels.csv
```
