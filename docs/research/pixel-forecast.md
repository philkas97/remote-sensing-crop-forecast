# Saisonprognose je Pixel: Läufe, Überanpassung, Entscheidung

Stand: 2026-12-14, Zweig `v3/pixel-p8` (Ticket P8). Spec:
[`docs/specs/pixel/spec.md`](../specs/pixel/spec.md), Entscheidung zur Einheit:
[ADR-0013](../adr/0013-pixels-are-the-unit.md).

## Die Regel, vor den Läufen festgelegt

Diese Regeln standen fest und waren committet, bevor ein Lauf auf den Testsaisons
gerechnet wurde. Nichts davon wird nach den Ergebnissen geändert.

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

Ausstehend: die Läufe rechnen abends (Rechenregel: werktags 18:00–07:30, `nice`).

## Reproduzieren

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
```
