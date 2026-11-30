# Prognose von Wachstumsverläufen mit TiRex-2

Stand: 2026-11-28. Alle Zahlen aus `scripts/backtest.py` auf realen österreichischen
Schlägen. Reproduzierbar, alles gecacht. Die Ergebnisse unter "Ergebnisse" stammen
von 131 Fenstern über 12 verifizierte Ackerpunkte; "Stand der Umsetzung" weiter unten
misst dieselben Fragen auf 2638 Fenstern über 473 landesweit gesampelte Punkt-Saisons
und korrigiert zwei Zahlen von oben. "Winterweizen, feste Prognosetermine" scort
statt gleitender Fenster feste Prognosetermine bis zu einem festen Saisonende
(`scripts/season_backtest.py`). **"Alle Kulturen" (2026-11-28) ganz unten ist der
jüngste Stand.** Der "Review 2026-10-18" davor ersetzt die Kovariaten- und
Zonen-Schlüsse der beiden Abschnitte vor ihm:
dort fehlte die Klimatologie als Baseline, und drei Fehler im Fensterbau und im
Fine-Tuning haben die Zahlen verschoben.

## Setup

**TiRex-2 lokal**: `pip install tirex-2`, Checkpoint `NX-AI/TiRex-2`, Apache-2.0.
82.5 Mio. Parameter, läuft auf **CPU** — kein GPU nötig. Erster Load ~52 s
(Download), danach aus dem HF-Cache. Eine Fenstervorhersage: ~2 s kalt, <1 s warm.

Verifiziertes API-Verhalten:

```python
from tirex2 import TimeseriesType, load_model

model = load_model("NX-AI/TiRex-2", device="cpu")
ts = TimeseriesType(
    target=tgt,  # (n_targets, context_length)
    past_covariates=past,  # (n_past, context_length)          oder None
    future_covariates=fut,  # (n_future, context+horizon)       oder None
)
model.forecast([ts], prediction_length=H, output_type="numpy")  # -> (V, 9, H)
```

Output sind **9 Quantile** (0.1 … 0.9), Index 4 ist der Median.
**NaN im Kontext wird nativ verarbeitet** — verifiziert: Lücken erzeugen endliche
Vorhersagen. Das ist für uns zentral, weil wolkenbedingte Lücken der Normalfall sind.

## Ziel- und Eingangsvariablen

Konfiguriert über `FeatureSpec` — ein Experiment ändert ein Feld, keinen Code.

- **Targets**: `lai`, `cire`, `ndvi` (Begründung in
  [index-selection.md](index-selection.md))
- **Past covariates**: Beobachtungsmaske, NDMI/NDWI/GCVI/FAPAR, GeoSphere-Wetter,
  ET0, VPD, Bodenfeuchte
- **Future covariates**: nur echt vorab bekannte Größen — Kalenderterme
  (sin/cos des Tags im Jahr). Wetter gehört hier **nur** hinein, wenn es aus einer
  Vorhersage stammt (GeoSphere `nwp-v1`), nicht aus der Reanalyse. Sonst verrät man
  dem Modell das Wetter von morgen.

## Ergebnisse

**131 Fenster**, 12 verifizierte Ackerpunkte über 5 Regionen und 6 Kulturgruppen,
Saisons 2023 und 2024. Kontext 24 × 5 d (120 Tage), Horizont 6 × 5 d (30 Tage).

### Aggregat

| Target | Modell | MAE | MAE (Median) | CRPS | 80 %-Abdeckung |
|---|---|---|---|---|---|
| lai | last_value | **0.567** | 0.221 | 0.567 | 0.00 |
| lai | tirex2 | 0.640 | 0.285 | **0.539** | **0.81** |
| lai | linear_trend | 0.917 | 0.426 | 0.917 | 0.00 |
| lai | context_mean | 1.310 | 0.944 | 1.310 | 0.00 |
| cire | last_value | **0.612** | 0.215 | 0.612 | 0.00 |
| cire | tirex2 | 0.674 | 0.271 | **0.568** | **0.81** |
| ndvi | last_value | **0.131** | 0.064 | 0.131 | 0.00 |
| ndvi | tirex2 | 0.155 | 0.087 | **0.130** | **0.75** |
| ndvi | linear_trend | 0.200 | 0.140 | 0.200 | 0.00 |
| ndvi | context_mean | 0.295 | 0.282 | 0.295 | 0.00 |

Drei Beobachtungen:

1. **Zero-Shot-TiRex-2 schlägt Persistenz nicht auf Punktgenauigkeit** — 10–18 %
   schlechter auf MAE, konsistent über alle drei Targets.
2. **Es gewinnt auf CRPS bei allen drei Targets**, weil es kalibrierte Unsicherheit
   liefert. Die Baselines sind Punktprognosen; ihr 80 %-Intervall hat Breite null,
   daher Abdeckung 0.
3. **Die Kalibrierung ist gut**: 0.75–0.81 gegen ein Soll von 0.80. Auf der kleinen
   2-Punkte-Stichprobe lag sie noch bei 0.59 — die Kalibrierung war also ein
   Stichprobenartefakt, nicht ein Modellproblem.

Der Median liegt weit unter dem Mittel (LAI 0.285 vs. 0.640). Wenige harte Fenster —
Übergänge und Managementereignisse — dominieren das Mittel. Deshalb wird beides
berichtet.

### Nach Wachstumsphase

Das Aggregat verdeckt einen Faktor 8 (LAI):

| Phase | last_value | tirex2 | MASE (tirex2) | n |
|---|---|---|---|---|
| **stable** | **0.165** | 0.203 | **0.70** | 61 |
| senescence | 0.727 | 0.837 | 1.77 | 48 |
| green_up | 1.331 | 1.419 | 9.03 | 22 |

Die MASE-Spalte ist die aussagekräftigste Zahl der ganzen Auswertung: im stabilen
Bestand liegt sie **unter 1**, das Modell schlägt dort also die naive Referenz. Im
Green-up liegt sie bei 9 — die Änderung über den Horizont ist dort ein Vielfaches
der Änderung zwischen zwei Beobachtungen, und niemand trifft das zuverlässig.

Green-up ist mit n=22 auch die kleinste Klasse, weil unsere Fenster überwiegend nach
dem Bestandsschluss liegen. Für gezielte Verbesserung dort bräuchte man Fenster,
die bewusst auf die Auflaufphase gelegt werden.

### Ablation

131 Fenster, LAI und NDVI:

| Variante | LAI MAE | LAI CRPS | NDVI MAE | NDVI CRPS | 80 %-Abd. |
|---|---|---|---|---|---|
| **Kontext interpoliert + Kovariaten** | **0.580** | **0.503** | **0.131** | **0.115** | 0.65 |
| *last_value (Referenz)* | *0.567* | *0.567* | *0.131* | *0.131* | *0.00* |
| alle Kovariaten, nicht interpoliert | 0.640 | 0.539 | 0.155 | 0.130 | 0.81 |
| nur Target, nicht interpoliert | 0.675 | 0.556 | 0.161 | 0.135 | 0.81 |

Drei Schlüsse:

1. **Kontext-Interpolation ist der größte einzelne Hebel** — LAI-MAE −9.4 %,
   CRPS −6.7 %. Bei NDVI ist es die einzige Konfiguration, die Persistenz auf MAE
   **erreicht** (0.1306 vs. 0.1312) und auf CRPS klar schlägt. Deshalb ist der
   Default umgestellt.
   Der Preis ist die Kalibrierung: die 80 %-Abdeckung fällt von 0.81 auf 0.65, das
   Modell wird also schärfer als es darf. Der CRPS verbessert sich trotzdem, der
   Schärfegewinn überwiegt auf einem Proper Score. Wer ehrliche Intervalle braucht,
   schaltet es ab.
2. **Kovariaten helfen** — LAI −5.2 %, NDVI −3.9 % gegenüber „nur Target",
   konsistent auf beiden Targets. *Korrektur einer früheren Aussage:* auf der
   2-Punkte-Stichprobe hatte ich −0.7 % gemessen und daraus „bringen fast nichts"
   geschlossen. Das war Rauschen bei n=34.
3. **Normalisierung ist wirkungslos** — TiRex-2 skaliert intern. Deshalb Default aus.

## Ein Fehler, den ich unterwegs gemacht habe

Der erste Ablationslauf zeigte für „interpoliert" LAI-MAE **0.734** — scheinbar 38 %
besser als Persistenz. Das war ein Artefakt meines eigenen Codes: die Interpolation
lief über die **ganze** Reihe vor dem Windowing. Damit wurde

1. gegen geglättete, teils erfundene Wahrheit gescort, und
2. Lücken im Kontext mit Werten aus dem Horizont gefüllt (`limit_direction="both"`) —
   direkte Leakage.

Nach der Korrektur (Interpolation nur im geschnittenen Kontext, Horizont nie)
bleiben 1.062. Der echte Effekt ist also real, aber halb so groß wie er aussah.
`tests/test_forecast_dataset.py` pinnt das jetzt mit drei Regressionstests fest.

## Vergleich mit der Literatur

| Arbeit | Aufgabe | Setup | MAE | RMSE |
|---|---|---|---|---|
| [Crop growth from EO](https://arxiv.org/html/2608.14281v1) (2026) | **LAI**, Winterweizen, **Schweiz** | GRU, trainiert auf 20,6 Mio. Reihen, 90 d Kontext, ≤32 d Horizont | **0.508** | 0.731 |
| [Probabilistic NDVI](https://arxiv.org/html/2602.17683) (2026) | NDVI, Europa (GreenEarthNet) | Transformer, trainiert, 3 Beob. → 3 Beob. (~14 d) | **0.062** | 0.096 |
| dieselbe Arbeit, Chronos-2/PatchTST-Baselines | dito | zero-shot bzw. trainiert | 0.075–0.091 | 0.116–0.127 |
| **hier** | **LAI**, Mischkulturen, **Österreich** | TiRex-2 **zero-shot**, 120 d Kontext, 30 d Horizont | **0.580** | ~0.63 |
| **hier** | NDVI, dito | dito | **0.131** | ~0.15 |

Die Schweizer Arbeit ist der relevanteste Vergleich — alpines Mitteleuropa, LAI,
ähnlicher Horizont. Wir liegen in der besten Konfiguration bei MAE 0.580 gegen ihre
**0.508**, also etwa **14 % schlechter** — mit **null Training** gegen ein GRU, das
auf 20,6 Mio. Zeitreihen trainiert wurde, und über sechs Kulturgruppen statt nur
Winterweizen.

Für ein Zero-Shot-Modell ohne einen einzigen Trainingsschritt ist das ein
überraschend guter Ausgangspunkt. (Auf der ersten 2-Punkte-Stichprobe hatte ich
„etwa 2× schlechter" geschätzt. Mit 131 statt 34 Fenstern über mehr Regionen und mit
der interpolierten Konfiguration bleiben 14 %. Die kleine Stichprobe war deutlich
pessimistisch verzerrt — ein Grund, aus n=34 keine Schlüsse zu ziehen.)

Wichtige Einschränkungen des Vergleichs, damit die Zahlen nicht überinterpretiert
werden:

- Die Schweizer Arbeit nimmt **nur Winterweizen**. Wir mischen Mais, Weizen, Raps,
  Rüben, Soja — deutlich heterogener.
- Die NDVI-Arbeit rechnet auf GreenEarthNet, überwiegend **natürliche Vegetation**
  ohne Bewirtschaftungsereignisse, und mit ~14 Tagen Horizont statt 30.
- Wir scoren **nur gegen echte wolkenfreie Beobachtungen**. Arbeiten, die ihre
  Ground Truth interpolieren, scoren gegen eine glattere und damit leichtere Zielgröße.
- **MASE ist zwischen Arbeiten nicht direkt vergleichbar.** Der Zähler mittelt über
  den ganzen Horizont, der Nenner ist eine Ein-Schritt-Änderung — Werte über 1 sind
  bei Mehrschrittprognosen normal und wachsen mit dem Horizont. Unsere MASE ~2.5 bei
  30 Tagen und die 0.828 der NDVI-Arbeit bei ~14 Tagen messen nicht dasselbe.
  Innerhalb unseres Backtests, auf identischen Fenstern, ist MASE dagegen sauber
  vergleichbar — dafür ist es hier da.

## Warum das hier schwer ist

Die Reihen enthalten Managementereignisse, die aus Reflexionshistorie **prinzipiell
nicht vorhersagbar** sind. Ein realer Verlauf vom Machland-Punkt, 2024:

| Datum | LAI | was passiert ist |
|---|---|---|
| 28.03. | 3.51 | Zwischenfrucht steht |
| 27.04. | 0.26 | **umgebrochen** |
| 18.06. | 0.49 | Mais aufgelaufen |
| 16.07. | 6.44 | Bestand geschlossen |
| 04.09. | 0.29 | **Silomais geerntet** |

Kein Modell kann aus dem Spektralverlauf ableiten, dass der Landwirt am 20. April
pflügt. Zwei der fünf Sprünge sind Entscheidungen, keine Physik. Das ist die
Obergrenze für jedes Modell, das nur Fernerkundung sieht — und der Grund, warum
Kulturart, Aussaattermin und phänologische Modelle als Kovariaten der nächste
logische Schritt sind.

## Nächste Schritte, nach erwartetem Nutzen

*Diese Rangliste ist die Erwartung von 2026-08-22. Gemessen wurde sie inzwischen —
Punkt 1 zahlt sich aus, die Punkte 2 und 4 nicht. Siehe "Stand der Umsetzung" unten.*

1. **Fine-Tuning.** Zero-Shot ist der Boden, nicht die Decke. Die Schweizer Arbeit
   zeigt, was Training bringt.
2. **Kultur als Kovariate.** Der SNAR-Code ist bekannt und determiniert die
   Kurvenform stark. Mais und Winterweizen haben gegenläufige Phänologie.
3. **Echte Wetter-Forecasts als Future Covariates.** GeoSphere `nwp-v1` liefert
   AROME. Das ist die einzige ehrliche Quelle für Zukunftsinformation und der
   Mechanismus, für den TiRex-2 `future_covariates` überhaupt hat.
4. **Wachstumsgradtage statt Kalendertage.** Phänologie folgt akkumulierter Wärme,
   nicht dem Datum. `growing_degree_days()` ist implementiert, aber noch nicht als
   Zeitachse genutzt.
5. **Green-up gezielt adressieren.** Dort ist MASE 9 statt 0.7. Mehr Fenster in der
   Auflaufphase, plus Aussaattermin und Bodentemperatur als Kovariaten.

## Stand der Umsetzung (2026-08-30)

Alle fünf Punkte sind implementiert **und jetzt gemessen**: 473 Punkt-Saisons des
`history`-Stratums (2018–2025, sieben Kulturgruppen, ganz Österreich), **2638
scorbare Fenster** gegen die 131 der alten 12-Punkte-Stichprobe. Kontext 24 × 5 d,
Horizont 6 × 5 d, Stride 2, `scripts/backtest.py --points data/dataset/points.jsonl
--stratum history --by-phase`.

**Das Aggregat ist ein Negativergebnis für zwei der fünf Punkte.** Beide Kovariaten,
von denen dieses Dokument den größten Nutzen erwartet hat, bringen nichts oder
schaden — konsistent über alle drei Targets.

### Ablation: TiRex-2 mit und ohne die neuen Kovariaten

Alle vier Läufe auf denselben 2638 Fenstern, damit die Zahlen vergleichbar sind.

| Lauf | lai MAE | lai CRPS | cire MAE | ndvi MAE | Δ MAE vs. Referenz |
|---|---|---|---|---|---|
| A Referenz | **0.8489** | **0.6836** | **0.8714** | 0.1440 | — |
| B + Kultur-Kovariate | 0.8598 | 0.6871 | 0.8832 | 0.1466 | **+1.3 %** |
| C + GDD/Bodentemperatur | 0.8486 | 0.6832 | 0.8708 | **0.1439** | −0.04 % |
| D + beide | 0.8598 | 0.6870 | 0.8829 | 0.1465 | **+1.3 %** |

1. **Die Kultur als Kovariate schadet** (Punkt 2 der Rangliste, der mit der
   plausibelsten Begründung). Konstant +1.3 % MAE auf lai, +1.4 % auf cire, +1.9 %
   auf ndvi. Die Richtung ist über alle drei Targets und beide Metriken dieselbe,
   also kein Rauschen. Naheliegende Erklärung, ungeprüft: neun konstante
   One-Hot-Reihen über das ganze Fenster sind für ein Modell, das
   `future_covariates` als *Zeitreihen* liest, elf Kanäle Rauschen — die Kurvenform
   determiniert die Kultur ohnehin bereits, sichtbar im Kontext.
2. **GDD und Bodentemperatur ändern nichts** (Punkt 4). −0.04 % ist die vierte
   Nachkommastelle; als Effekt existiert er nicht. Die Vermutung, Phänologie folge
   akkumulierter Wärme, mag stimmen — additiv neben dem Kalender eingespeist trägt
   sie jedenfalls keine Information, die das Modell nicht schon hat.
3. **Die Kernaussage der 131-Fenster-Auswertung hält auf der 20-fachen Stichprobe.**
   TiRex-2 verliert auf MAE gegen Persistenz (lai −4.0 %, cire −5.4 %, ndvi −5.9 %)
   und gewinnt auf CRPS deutlich (lai 0.684 vs. 0.816, −16 %). Die Kalibrierung
   bleibt gut: 80 %-Abdeckung 0.787 / 0.791 / 0.769 gegen ein Soll von 0.80.

### Nach Wachstumsphase, auf 2638 Fenstern (lai, Lauf A)

| Phase | last_value | tirex2 | MASE (tirex2) | CRPS (tirex2) | n |
|---|---|---|---|---|---|
| **stable** | **0.293** | 0.333 | **0.78** | 0.291 | 985 |
| senescence | 0.990 | 0.996 | 2.00 | 0.783 | 891 |
| green_up | 1.293 | 1.349 | 4.86 | 1.080 | 754 |

**Der Faktor zwischen den Phasen war überschätzt.** Auf 22 Green-up-Fenstern stand
hier MASE 9.03 gegen 0.70 im stabilen Bestand, ein Faktor 13. Auf 754 Green-up-
Fenstern sind es 4.86 gegen 0.78, ein Faktor 6. Green-up bleibt mit Abstand die harte
Phase — aber die Zahl 9 war ein Stichprobenartefakt, so wie die Kalibrierung von 0.59
auf der 2-Punkte-Stichprobe eines war. Das Aggregat ist gleichzeitig **um rund ein
Drittel schlechter** als auf den 12 verifizierten Ackerpunkten (last_value lai 0.816
statt 0.567): die landesweite Stichprobe ist ehrlicher und härter.

### Green-up-Focus und die GDD-Baseline (Lauf E)

`--green-up-focus 60` tut, was es soll: 754 → **1314** Green-up-Fenster (+74 %), bei
4434 Fenstern insgesamt. An der Rangfolge der Modelle ändert es nichts, und weil es
den Fenstersatz ändert, sind seine Zahlen nicht mit A–D vergleichbar.

**`GDDLogisticGrowth` ist gescheitert, und das ist jetzt belastbar.** Die erste
Messung (n=28) fiel negativ aus und wurde hier bewusst nicht weiter verfeinert, bis
die Stichprobe steht. Auf 4434 Fenstern ist das Bild dasselbe, nur eindeutig: lai MAE
1.478 gegen 0.823 bei `last_value`, schlechter als jede andere Baseline, in
Senescence 2.457. Entscheidend ist der **Bias von +0.79** — die Kurve wächst
systematisch weiter, wo der reale Bestand längst stagniert oder abreift. Das ist
kein Tuning-Problem, sondern die Bauart: eine reine Wachstumsfunktion hat keinen
absteigenden Ast. Wer sie retten will, braucht eine Double-Sigmoid-/Beta-Richards-
Form mit Seneszenz-Halbwelle, nicht andere Parameter.

### Fine-Tuning (Punkt 1)

Das `tirex-2`-Paket hält Fine-Tuning laut eigenem README absichtlich als bezahlte
"Pro"-Funktion zurück — kein Trainingscode im Open-Source-Release, die Inferenzpfade
sind mehrfach `torch.no_grad`-gesperrt. Ein selbstgebauter Trainings-Loop
(`forecast/finetune.py`) umgeht das über öffentliche, aber nicht dokumentierte
Interna; die Technik ist gegen den offiziellen Pfad gepinnt
(`tests/test_forecast_finetune.py`, Differenz exakt 0). Details, Risiken und
Alternativen: `docs/adr/0008-homemade-tirex2-finetuning.md`.

**Ein voller Fine-Tune passt nicht auf diese Maschine.** Der erste Lauf wurde vom
Kernel bei 71.7 GB abgeschossen (48 GB RAM). Nachgemessen, ein Forward+Backward-
Schritt auf CPU:

| Variante | Batch | Peak-RSS | s/Fenster |
|---|---|---|---|
| voll (82.5M Parameter) | 1 | 10.6 GB | 8.6 |
| voll | 4 | 32.9 GB | 9.6 |
| voll | 8 | 35.2 GB | 21.6 |
| nur Output-Head (1.79M) | 4 | 1.5 GB | 0.88 |
| nur Output-Head | 16 | 3.2 GB | 0.69 |

Rund 7.4 GB Aktivierungsspeicher **pro Fenster im Batch**, und Batching beschleunigt
den vollen Fine-Tune überhaupt nicht. Auf dem echten Split (3590 Trainingsfenster,
punkt-disjunkt) sind das 9.6 h pro Epoche voll gegen 41 min mit eingefrorenem Stack.
Gelaufen ist daher die eingefrorene Variante (`--freeze-trunk`, nur
`output_patch_embedding` + `stack_out_norm`) — ohnehin der Hebel, den ADR-0008 gegen
die Überanpassungsgefahr einer 473-Punkte-Stichprobe vorgesehen hatte.

**Ergebnis: Fine-Tuning wirkt.** 5124 Fenster aus 473 Punkt-Saisons (Stride 1, Target
`lai`), punkt-disjunkt in 3590 Training / 831 Validierung / 703 Test geteilt. 1.79 von
82.5 Mio. Parametern trainiert, 5 Epochen, Batch 16, lr 1e-5, rund 41 min pro Epoche.
Auf den **703 zurückgehaltenen Testfenstern**, deren Punkte im Training nie vorkamen:

| Modell | MAE | CRPS | 80 %-Abdeckung | Bias |
|---|---|---|---|---|
| tirex2 fine-tuned | **0.686** | **0.565** | **0.717** | **−0.004** |
| tirex2 zero-shot | 0.721 | 0.597 | 0.656 | +0.219 |
| last_value | 0.748 | 0.748 | 0.007 | +0.227 |

**−4.8 % MAE und −5.3 % CRPS gegenüber Zero-Shot**, auf identischen Fenstern. Das ist
der erste Punkt dieser Rangliste, der tatsächlich etwas bringt — die beiden
Kovariaten-Punkte oben tun es nicht.

Der aufschlussreichste Wert ist der **Bias: +0.219 → −0.004**. Zero-Shot-TiRex-2
überschätzt LAI systematisch, ungefähr so stark wie die Persistenz-Baseline; das
Fine-Tuning räumt genau das weg. Ein Foundation-Model, das auf generischen Zeitreihen
vortrainiert ist, kennt den Pegel österreichischer Wachstumskurven nicht — und
genau diesen Offset lernt der Output-Head. Passend dazu wandert die Abdeckung von
0.656 auf 0.717 in Richtung des Solls von 0.80.

Die Trainingskurve zeigt **keine Überanpassung**: Train 0.3200 → 0.3005, Validierung
0.2766 → 0.2685, beide monoton fallend und ab Epoche 4 flach. Early Stopping griff
nicht; beste Epoche war die letzte. Bei nur 1.79M trainierten Parametern gegen rund 330
unabhängige Trainingspunkte (70 % von 473, punktweise gezogen) war das die
Erwartung, aber es ist gemessen und nicht angenommen.

**Zwei Einschränkungen, die man mitlesen muss.** Erstens ist dieser Testsplit nicht
repräsentativ für den Ablations-Fenstersatz oben: hier schlägt schon das Zero-Shot-
Modell die Persistenz um 3.6 % MAE, während es auf den 2638 Ablationsfenstern 4 %
*verliert*. Belastbar ist deshalb der Vergleich fine-tuned gegen zero-shot auf
denselben Fenstern (−4.8 %), nicht die absolute Skill-Zahl gegen `last_value`.
Zweitens bleibt **MASE praktisch unverändert** (3.332 vs. 3.323), obwohl MAE und CRPS
klar besser werden: MASE ist ein Mittel von Verhältnissen und wird von Fenstern mit
winzigem naivem Fehler dominiert, MAE ist es nicht. Der Gewinn liegt im Pegel, nicht
in den schwersten Fenstern.

Was damit **nicht** gezeigt ist: dass ein *voller* Fine-Tune nicht mehr brächte. Er
ist auf dieser Maschine nicht lauffähig (siehe Tabelle oben), also gibt es dazu keine
Messung, nur die Kostenrechnung von 9.6 h pro Epoche.

**Nachtrag (2026-08-31): −4.8 % ist zu einem großen Teil auf abgeernteten Flächen
verdient.** Siehe "Die Saison ist nicht der Kulturzyklus" unten — nach Regime
getrennt bleibt im stehenden Bestand **−1.5 %** übrig.

### Gegenprobe: war es nur ein Pegel?

Der Bias-Sprung von +0.219 auf −0.004 ist die Beschreibung einer Niveaukorrektur.
Ein Modell, das seine Vorhersage bloß re-zentriert, hat *eine Zahl* gelernt, egal wie
viele Parameter es dafür bewegt hat — also musste die naheliegende Erklärung geprüft
werden, bevor "Fine-Tuning wirkt" stehen bleiben darf. `forecast/calibration.py` fittet
einen konstanten Offset pro Target auf demselben Trainingssplit, den der Fine-Tune
gesehen hat, und zieht ihn von allen neun Quantilen des Zero-Shot-Modells ab. Alle
Zeilen um denselben Betrag zu verschieben lässt die Intervallbreiten unangetastet,
CRPS und Abdeckung bleiben also vergleichbar. Gescort auf denselben 703 Testfenstern:

| Modell | Offset | MAE | CRPS | Bias | Abdeckung |
|---|---|---|---|---|---|
| tirex2 fine-tuned | — | **0.6859** | **0.5652** | −0.004 | **0.717** |
| tirex2 + Median-Offset | 0.1234 | 0.7166 | 0.5937 | +0.096 | 0.652 |
| tirex2 zero-shot | — | 0.7208 | 0.5967 | +0.219 | 0.656 |
| tirex2 + Mittelwert-Offset | 0.1916 | 0.7254 | 0.6006 | +0.028 | 0.629 |

**Kein konstanter Offset erklärt den Gewinn.** Beide Schätzer wurden gerechnet, damit
der Vorwurf ausscheidet, es sei der genommen worden, der die Kontrolle schlecht
aussehen lässt — und sie zeigen zusammen mehr als jeder einzeln:

- Der **Median-Offset** minimiert die MAE unter allen konstanten Verschiebungen. Er
  holt 0.0042 von 0.0349 Verbesserung, also **12 %**, und lässt +0.096 Bias stehen.
- Der **Mittelwert-Offset** zieht den Bias fast auf null (+0.028) und macht die MAE
  dabei **schlechter als gar nichts zu tun** (0.7254 gegen 0.7208).

Bias und MAE sind mit einer einzigen Konstante also nicht gleichzeitig zu bekommen;
die Fehlerverteilung ist rechtsschief, Median und Mittelwert liegen 0.07 auseinander.
Der Fine-Tune erreicht beides zugleich — Bias −0.004 **und** MAE 0.686 —, was eine
globale Verschiebung strukturell nicht kann. Er korrigiert also fensterabhängig, nicht
pauschal. Dass die Abdeckung nur beim Fine-Tune steigt (0.717) und bei beiden
Offsets *fällt*, sagt dasselbe noch einmal: eine starre Verschiebung des ganzen
Quantilfächers trifft das Intervall schlechter, nicht besser.

Reproduzierbar ohne erneutes Training:
`scripts/finetune.py --skip-training --bias-control [--bias-statistic mean]`.

### Die Saison ist nicht der Kulturzyklus

Aufgeworfen aus der Praxis, dann an den 703 Testfenstern nachgerechnet und bestätigt.
Die Fenster laufen über eine **Kalendersaison** (1. März – 31. Oktober, für jede
Kultur dieselbe). Ein Kulturzyklus läuft aber von der Saat bis zur Ernte, und die
beiden decken sich bei fast keiner Kultur.

**1. Ein Drittel der Ackerfenster prognostiziert eine Fläche ohne die Kultur.**
Winterweizen ist im Juli gedroschen; was danach auf der Fläche passiert, ist
Stoppel, Schwarzbrache oder eine Begrünung — jedenfalls nicht mehr Winterweizen.
Trotzdem laufen die Fenster weiter bis Ende Oktober.

| Kulturgruppe | Fenster mit Horizont nach der Ernte |
|---|---|
| winter_cereal | 61 von 77 (79 %) |
| spring_cereal | 35 von 49 (71 %) |
| oilseed | 58 von 86 (67 %) |
| **alle Ackerkulturen** | **171 von 502 (34 %)** |

**2. Diese Fenster sind leichter, also schmeicheln sie jeder Zahl.** Stoppel und
Brache sind ein flaches, niedriges, gut vorhersagbares Signal. Nach Regime getrennt
(Erntemonate konservativ angesetzt, `tirex2_finetuned` / `tirex2` / `last_value`):

| Regime | n | fine-tuned | zero-shot | Persistenz | Gewinn des Fine-Tunes |
|---|---|---|---|---|---|
| nach der Ernte | 171 | 0.406 | 0.470 | 0.485 | **−13.6 %** |
| **im stehenden Bestand** | **331** | **0.746** | **0.757** | 0.783 | **−1.5 %** |
| Grünland | 201 | 0.826 | 0.874 | 0.913 | −5.5 % |
| alle zusammen | 703 | 0.686 | 0.721 | 0.748 | −4.8 % |

Der berichtete Fine-Tuning-Gewinn von −4.8 % stammt also überwiegend von Fenstern,
auf denen die Kultur nicht mehr steht. **Auf der Aufgabe, um die es geht — den
stehenden Bestand vorhersagen — bleiben −1.5 %.** Das entwertet die Bias-Korrektur
nicht (die gilt weiter), aber es ordnet die Größe des Effekts neu ein.

**3. Die frühe Saison fehlt vollständig, und die Phasenlabels sind teils falsch.**
Nur **13 von 703** Fenstern haben einen Horizont, der vor dem 1. Juli beginnt — der
früheste liegt im August 2018. Das ist kein Zufall, sondern Arithmetik: bei Kontext
24 × 5 d = 120 Tagen ab dem 1. März kann der erste prognostizierbare Horizont
frühestens Ende Juni anfangen. Auflaufen, Bestockung und Schossen sind im gesamten
Backtest nicht enthalten. Bei Winterungen noch schärfer: die Saat liegt im September
oder Oktober des Vorjahres, also *vor* dem Fensteranfang — die halbe Bestandes-
geschichte wird weggeworfen.

Und **21 Fenster tragen das Label `green_up`, obwohl sie nach der Ernte liegen**. Was
dort grün wird, ist eine Begrünung oder Ausfallgetreide, nicht das Auflaufen der
deklarierten Kultur. Die Phasenlabels leiten sich aus dem Kurvenverlauf ab und können
diesen Unterschied nicht kennen.

**Was daraus folgt.** Die Saison-Bounds müssen kulturspezifisch werden (Winterungen
ab der Herbstsaat des Vorjahres), das Ende der Reihe muss an der **tatsächlichen**
Ernte liegen statt an einem Kalenderdatum — die Ernte schwankt je nach Jahr und
Region um Wochen —, und die drei Regime dürfen nie wieder zu einer MAE verrechnet
werden. Der Erntezeitpunkt ist im Signal sichtbar: ein dauerhafter Absturz, der sich
innerhalb des Zyklus nicht erholt. `forecast/quality.py` unterscheidet solche
Managementstufen bereits bewusst von Wolkenartefakten, die Maschinerie dafür ist also
vorhanden.

### Das Zeitfenster: von der Winterruhe bis zum Zusammenbruch der Decke

Nachdem die Kalendersaison als falscher Rahmen feststand, musste der richtige
definiert *und geprüft* werden. Drei Konstruktionsfehler haben die Daten dabei
gefunden, keiner davon durch Nachdenken.

**Der Detektor darf nicht das höchste Maximum nehmen.** Er nimmt jetzt den *ersten
geschlossenen Bestand*. Grund: eine Begrünung nach der Ernte wächst regelmäßig höher
auf als die Kultur, der sie folgt. Auf 6 von 56 Winterungs-Zyklen datierte das globale
Maximum die Weizenernte in den September.

**Der Zyklus darf nicht im Vorjahres-August anfangen zu *messen*.** Ein Fenster, das
im August öffnet, öffnet auf dem Feld der Vorfrucht. Gemessen: auf 15 von 56
Winterungs-Zyklen lag das Maximum im *vorherigen* August. Eine Marchfelder Reihe
erreicht dort LAI 5.8 (die Vorfrucht), fällt bis Oktober auf 0.4, und erst danach läuft
der Winterweizen auf und geht im Mai auf 4.4. Die Winterruhe ist der einzige Punkt im
Signal, der verlässlich zu keiner der beiden Kulturen gehört — `winter_trough` schneidet
dort. Gesammelt wird der Herbst weiterhin, er ist als Kontext nützlich; nur gemessen
wird ab der Winterruhe.

**Herbstsaat ist eine Eigenschaft der Kultur, nicht der Gruppe.** `oilseed` enthält
WINTERRAPS neben SOJABOHNEN, SONNENBLUMEN und ÖLKÜRBIS. Nach Gruppe entschieden
bekamen 44 von 51 gesampelten Ölsaat-Punktsaisons einen Zyklus, der acht Monate vor
ihrer Saat beginnt. Sichtbar wurde es erst, als die Gruppenmediane nach Kulturnamen
aufgeschlüsselt wurden: Winterraps bricht am 2. Juli zusammen, Soja am 6. September —
der „Gruppenmedian" vom 27. August beschreibt keine von beiden.

**Stand nach den Korrekturen** (Zyklus-Collect, 2019–2025):

| Kultur | n | erkannt | Median | 10–90 % | Zykluslänge |
|---|---|---|---|---|---|
| Wintergetreide | 56 | 79 % | 28.06. | 08.06.–25.07. | 75 d |
| Winterraps | 11 | 64 % | 02.07. | 25.06.–15.09. | 85 d |

Die Erkennungsrate fiel dabei von 93 % auf 79 %, und das ist beabsichtigt: Fälle ohne
eindeutige Grenze werden jetzt als `unknown` ausgeschlossen statt falsch datiert. Ein
falsches Erntedatum verfälscht die Fenster still, ein fehlendes schließt sie sichtbar
aus.

**Die Grenzen sind stabil.** Eine Änderung der Schwelle von 0.35 auf 0.45 der Amplitude
verschiebt den Median über alle Gruppen um 1 bis 6 Tage. Die Zahl hängt also nicht am
Schwellwert.

**Was nicht geht: „vom Anbau weg".** Die Herbstbestellung ist optisch nicht zu sehen.
Von 56 Winterungs-Zyklen zeigen nur **11 %** eine getrennte Herbstentwicklung mit
Winterdelle (Raps 25 % — er baut vor dem Winter eine echte Rosette auf). Erste
verwertbare Beobachtung an drei geprüften Punkten: 13.12., 24.12., 07.01. Im November
null. Das ist Physik, nicht Pipeline: Nebel, tiefer Sonnenstand, und die Wolkenmaske
wirft das zu Recht weg. Was der Zyklus liefert, ist ein Reihenbeginn im
Dezember/Januar statt im März — also Bestockung und Vegetationsbeginn statt erst der
halben Schossphase. Das Saatdatum selbst bleibt unbekannt und wird nirgends
geschätzt.

### Der stehende Bestand, zum ersten Mal sauber gemessen

662 Fenster, deren Horizont vollständig im Zyklus der deklarierten Kultur liegt
(`scripts/backtest.py --standing-crop-only`). Grünland fällt hier ganz heraus — ein
Sägezahn aus Schnitten ist keine Wachstumskurve, und `classify_window` gibt ihm daher
kein Erntedatum. Aus 2638 Fenstern werden so 662.

**Aggregat, LAI:**

| Modell | MAE | CRPS | 80 %-Abdeckung |
|---|---|---|---|
| last_value | **1.346** | 1.346 | 0.00 |
| double_logistic | 1.415 | 1.415 | 0.00 |
| tirex2 zero-shot | 1.448 | **1.159** | 0.69 |
| context_mean | 1.817 | 1.817 | 0.00 |
| linear_trend | 1.867 | 1.867 | 0.00 |

**Die Fehler sind rund doppelt so groß wie bisher berichtet** (Persistenz 1.346 gegen
0.816 auf dem alten Fenstersatz). Das ist kein Rückschritt, sondern das Ende einer
Schmeichelei: die alte Auswertung wurde von Fenstern getragen, auf denen keine Kultur
mehr stand.

**Und der Phasenmix hat sich umgedreht.** Green-up ist jetzt 304 von 662 (46 %),
vorher 150 von 703 (21 %); `stable` schrumpft von 328 auf 86. Der stehende Bestand
*ist* überwiegend Auflaufen und Abreife — die vielen ruhigen Fenster von früher waren
großteils die Flachlinie nach der Ernte.

**Nach Phase, LAI:**

| Phase | n | last_value | tirex2 | double_logistic |
|---|---|---|---|---|
| green_up | 304 | **1.421** | 1.679 | 1.947 |
| senescence | 268 | 1.517 | 1.475 | **0.923** |
| stable | 86 | 0.547 | **0.547** | 1.072 |

**Die Phänologie-Baseline gewinnt die Abreife, und zwar deutlich.** MAE 0.923 gegen
1.517 bei Persistenz — **39 % besser**, und 37 % besser als TiRex-2. Das ist das erste
Mal in diesem Projekt, dass irgendein Modell die Persistenz auf MAE in einer Phase
klar schlägt. Es ist auch genau das, wofür die zweite Sigmoid gebaut wurde: wo
`GDDLogisticGrowth` mit Bias +0.79 weiterwuchs, während der Bestand abreifte, biegt
diese Kurve nach unten ab. Bei CIre dasselbe Bild (1.171 gegen 1.712).

**Im Green-up gewinnt die Persistenz**, und alle Modelle sind dort schlecht (MASE 6.9
bis 8.8). Ein Bestand, der gerade aufläuft, hat im Kontext kaum Signal, aus dem sich
die Steigung ableiten ließe — und die Phänologie-Kurve ist dort am schlechtesten, weil
sie aus wenigen aufsteigenden Punkten einen ganzen Kurvenverlauf schätzen soll.

**Zusammen heißt das: nicht ein Modell, sondern eins je Phase.** Nicht je Kultur — das
haben die Kultur-Kovariaten und die kulturweise Aufschlüsselung oben widerlegt —
sondern je Abschnitt des Zyklus, weil dort die Bestenliste tatsächlich wechselt:
Persistenz im Auflaufen, Phänologie-Kurve in der Abreife, TiRex-2 überall dort, wo die
Unsicherheit zählt statt der Punktprognose.

### Fine-Tuning auf Zyklusfenstern, zwei Ziele — und was das Aggregat verdeckt

`scripts/finetune.py --standing-crop-only --targets lai cire --freeze-trunk
--bias-control`. 1232 Zyklusfenster, punkt-disjunkt in 801 / 248 / **183** geteilt, mit
festem Punkt-Universum (siehe `split_by_point`). Trainingskurve gesund: Train 0.5576 →
0.5299, Validierung 0.5788 → 0.5556, monoton und parallel — trotz eines Viertels der
Trainingsdaten von vorher keine sichtbare Überanpassung.

**Der Fine-Tune überträgt sich auf CIre.** Das war die offene Frage.

| Modell | lai MAE | Skill | cire MAE | Skill |
|---|---|---|---|---|
| tirex2 fine-tuned | **1.231** | **+11.3 %** | **1.420** | **+9.1 %** |
| tirex2 + Offset | 1.304 | +6.1 % | 1.520 | +2.7 % |
| tirex2 zero-shot | 1.350 | +2.7 % | 1.588 | −1.6 % |
| last_value | 1.388 | — | 1.562 | — |
| double_logistic | 1.500 | −8.1 % | 1.704 | −9.1 % |

Zum ersten Mal schlägt der Fine-Tune die Persistenz auch auf **MAE** im stehenden
Bestand, nicht nur auf CRPS. Die Bias-Kontrolle erklärt hier allerdings **40 %** des
Gewinns (gegen 12 % auf dem alten Fenstersatz) — auf den schwereren Fenstern ist mehr
davon ein Pegel.

**Und jetzt das Aggregat gegen die Phasen**, LAI, n = 70 / 75 / 38:

| Modell | green_up | senescence | stable |
|---|---|---|---|
| last_value | **1.395** | 1.779 | **0.601** |
| tirex2 fine-tuned | 1.440 | 1.314 | 0.681 |
| tirex2 zero-shot | 1.481 | 1.534 | 0.747 |
| tirex2 + Offset | 1.700 | 1.204 | 0.769 |
| double_logistic | 1.957 | **1.074** | 1.496 |

**Der Sieger des Aggregats gewinnt keine einzige Phase.** Der Fine-Tune ist überall
Zweiter oder Dritter und nirgends Erster — er ist der beste Allrounder, nicht der beste
Spezialist. Persistenz gewinnt Auflaufen und stabilen Bestand, die Phänologie-Kurve
gewinnt die Abreife deutlich (1.074 gegen 1.779 bei Persistenz, **40 % besser**).

Rechnet man die Phasen mit dem jeweils besten Modell zusammen:

| | lai | cire |
|---|---|---|
| phasengeroutet | **1.099** | **1.323** |
| bestes Einzelmodell | 1.231 | 1.420 |
| Persistenz | 1.388 | 1.562 |
| Gewinn gegen bestes Einzelmodell | +10.7 % | +6.8 % |
| Gewinn gegen Persistenz | +20.8 % | +15.3 % |

**Diese Zahl ist eine Obergrenze, kein Ergebnis.** Das Phasenlabel wird unter anderem
aus der Horizont-Wahrheit abgeleitet (`ForecastWindow.phase`), das Routing kennt also
die Antwort.

### Der Router: gemessen, und er scheitert

`ForecastWindow.context_phase` klassifiziert dieselbe Phase nur aus dem Kontext — also
aus dem, was ein Prognostiker zum Zeitpunkt der Vorhersage sieht. Auf denselben 183
Fenstern:

| | lai | cire |
|---|---|---|
| Orakel-Routing (kennt die Wahrheit) | 1.099 | 1.323 |
| **Kontext-Routing (einsetzbar)** | **1.376** | **1.551** |
| bestes Einzelmodell (fine-tuned) | 1.231 | 1.420 |
| Persistenz | 1.388 | 1.562 |

**Der Gewinn verschwindet vollständig.** Das einsetzbare Routing ist 11.8 % *schlechter*
als das beste Einzelmodell und liegt nur noch haarscharf vor der Persistenz.

Die Trefferquote des Kontext-Klassifikators liegt bei **57 %**, und die Verwechslungen
sind nicht zufällig verteilt:

| Kontext sagt ↓ / wahr → | green_up | senescence | stable |
|---|---|---|---|
| green_up | 59 | 0 | 0 |
| senescence | 2 | 7 | 0 |
| stable | 9 | **68** | 38 |

**68 von 75 Abreife-Fenstern werden als `stable` gelesen.** Das ist kein
Schwellwertproblem, sondern Physik: ein Bestand am Maximum, der in den nächsten dreißig
Tagen abreift, sieht im Kontext flach aus. Die Seneszenz *beginnt im Horizont*. Und
ausgerechnet die Abreife ist die Phase, in der das Routing seinen ganzen Gewinn holt —
dort gewinnt die Phänologie-Kurve mit 40 % Abstand, und dorthin schickt der Router
seine Fenster nicht.

**Was daraus folgt, ist kein Sackgassen-Ergebnis, sondern eine präzisere Frage.** Der
Kontextverlauf allein kann Abreife nicht ankündigen — die Zyklusposition schon: wie weit
ist der Bestand über sein Maximum hinaus, wieviel Wärmesumme fehlt noch bis zum
typischen Zusammenbruchstermin dieser Kultur. Beides liegt bereits vor
(`detect_cycle` liefert Maximum und Zusammenbruch, `gdd_cumulative` die Wärmesumme).
Ein Router auf dieser Basis ist die nächste Messung — nicht der Kontextverlauf, an dem
dieser hier gescheitert ist.

### Radar füllt die Lücken — und ändert nichts

`--radar-covariates` (Commit `a985bb6`) stellte die Frage, ob die zusätzliche Dichte
aus Sentinel-1 eine Prognose verbessert oder nur eine Tabelle füllt. Gemessen auf
**662 Fenstern des stehenden Bestands** aus 473 Punkt-Saisons, zwei Läufe, die sich
in genau einem Flag unterscheiden — 17 statt 13 `past_covariates`:

| Ziel | Modell | MAE ohne Radar | MAE mit Radar | Δ |
|---|---|---|---|---|
| lai | tirex2 | 1.4481 | 1.4480 | −0.01 % |
| cire | tirex2 | 1.6512 | 1.6519 | +0.04 % |
| ndvi | tirex2 | 0.1539 | 0.1539 | −0.03 % |
| alle | last_value, double_logistic, linear_trend, context_mean | — | — | bitidentisch |

Die Baselines sind auf die vierte Nachkommastelle gleich. Das ist die Kontrolle: sie
lesen keine Kovariaten, also darf sich zwischen den Läufen nichts an ihnen bewegen —
und es bewegt sich nichts. Bei TiRex-2 bleibt eine Änderung in der vierten Stelle, in
beide Richtungen. Das ist Rauschen, kein Effekt.

**Ein Nullergebnis dieser Größe hat zwei mögliche Ursachen**, und im Ergebnis sehen sie
identisch aus: das Radar trägt nichts bei, oder es kam nie beim Modell an. Deshalb der
Füllgrad der Kovariaten selbst, an Fenstern aus 2023–2025:

| Kovariate | endlich | ≠ 0 | Mittel | Std |
|---|---|---|---|---|
| `s1_vv_db` | 94.1 % | 94.1 % | −9.36 dB | 2.47 |
| `s1_vh_db` | 94.1 % | 94.1 % | −16.73 dB | 2.79 |
| `s1_ratio_db` | 94.1 % | 94.1 % | −7.18 dB | 2.09 |
| `s1_observed` | 100 % | 94.1 % | 0.94 | 0.24 |

94 % der Kontext-Gitterschritte tragen echte Rückstreuung, die dB-Werte liegen im
plausiblen Bereich für Ackerflächen, und 2–2.8 dB Streuung zeigen variierendes Signal
statt eines konstant gefüllten Platzhalters.

**Damit ist das Ergebnis eine Aussage über die Sache, nicht über einen Datenausfall:
Sentinel-1 füllt die Gitterschritte, die die optische Reihe offen lässt, und die
Prognose wird davon nicht besser.** Die Dichte ist echt, die Information ist es nicht.
Für einen 30-Tage-Horizont auf LAI trägt Backscatter nichts, was der optische Verlauf
nicht schon sagt.

Eine Einschränkung gehört ins Protokoll: der Füllgrad ist an acht Fenstern aus den
dichten Jahren gemessen, nicht an allen 662. Für die 2018er Punkte ist er schlechter —
die stellen aber nur 6 der 662 Fenster.

**Und eine Asymmetrie, die dabei aufgefallen ist:** `finetune.py` filtert die Jahre
(`--min-year 2019`, `--drop-years 2022`), `backtest.py` kann das nicht — mit einer
`points.jsonl` bringt jeder Record sein eigenes Jahr mit und `--years` wird ignoriert.
Die Ablation läuft deshalb entgegen der in `b0f6fc1` festgelegten 2019+-Regel auf
sechs 2018er Fenstern mit. Folgenlos für diesen Vergleich, weil beide Arme dieselben
662 Fenster haben, aber der Filter fehlt.

### Was davon im Code steht

- **Kultur als Kovariate:** One-Hot über die neun gesampelten Kulturgruppen, additiv
  als `future_covariates` (`features.CROP_GROUP_COVARIATES`).
  `scripts/backtest.py --crop-covariate`.
- **Wachstumsgradtage + Bodentemperatur:** additive `past_covariates` (`gdd`,
  `gdd_cumulative`, Bodentemperatur), **nicht** als Ersatz der Kalender-Zeitachse —
  eine volle Umstellung des Resampling-Rasters hätte mehrere gepinnte
  Leakage-Regressionstests (`tests/test_forecast_dataset.py`) neu beweisen müssen,
  für einen Nutzen, der additiv genauso messbar ist. Crop-spezifische Basistemperatur
  (5 °C Standard, 10 °C Mais). `scripts/backtest.py --green-up-covariates`.
- **Green-up gezielt verstärken:** `build_windows(..., green_up_focus_days=N)`
  schiebt zusätzliche `stride=1`-Fensterstarts in die ersten N Tage der Saison,
  dedupliziert gegen den regulären Stride-Sweep. `scripts/backtest.py
  --green-up-focus DAYS`. **Aussaattermin entfällt ersatzlos** — in keiner
  angebundenen Quelle vorhanden; INVEKOS ist eine Förderdeklaration, kein Anbau-Log
  (live gegen den Endpunkt geprüft).
- **Physikalische GDD-Wachstumskurve** (`baselines.GDDLogisticGrowth`): logistische
  Kurve über kumulierter GDD statt Kalenderzeit, linearisiert gefittet
  (`np.polyfit`), Ceiling aus dem Context-Maximum. Opt-in via
  `scripts/backtest.py --gdd-baseline --green-up-covariates`.
- **Sentinel-1 als Kovariate:** `s1_vv_db`, `s1_vh_db`, `s1_ratio_db`, `s1_observed`
  additiv als `past_covariates` (`features.RADAR_COVARIATES`), gesammelt über
  `collect(..., include_radar=True)`. `scripts/backtest.py --radar-covariates`.
  **Gemessen wirkungslos** (siehe oben) — das Flag bleibt, weil die Messung ohne es
  nicht wiederholbar wäre, nicht weil sie etwas ergeben hätte.
- **Echte Wetter-Forecasts:** `GeoSphereSource.fetch_forecast()` (AROME `nwp-v1`),
  live verifiziert (siehe `docs/research/data-sources.md` §2.1). **Nur in der
  Live-API** (`/api/forecast`), nicht im Offline-Backtest: der Forecast deckt ~60 h
  ab, nicht die 30 Tage dieses Horizonts, und GeoSphere führt kein Archiv vergangener
  Vorhersage-Ausgaben — ein Backtest ist damit grundsätzlich unmöglich, nicht nur
  unpraktisch.

### Eine Falle, die dabei aufgeflogen ist

Der erste Ablations-Lauf zog jede Punkt-Saison **live** nach, obwohl alles gecacht
war, und lief in 429er beider Wetter-APIs. Ursache: `build_dataset.py` sammelte
1. März – 31. Oktober, der Fensterbau fragte 1. März – 28. Oktober. Die angefragten
Daten sind Teil des Cache-Keys, also war das kein Beinahe-Treffer, sondern ein
garantierter Miss auf jeder Saison — und ein 429 lässt das Bundle sein Wetter
verlieren, **ohne zu scheitern**. Eine Ablation über Wetter-Kovariaten hätte auf
Fenstern gerechnet, die keine enthalten, und plausible Zahlen ausgegeben.
`forecast.dataset.season_bounds` ist jetzt die einzige Definition, mit
Regressionstest auf die exakten Daten.

## Winterweizen, feste Prognosetermine (2026-09-11)

Alle bisherigen Zahlen dieses Dokuments stammen aus **gleitenden Fenstern**: ein
Fenster wird über die Saison geschoben und der Fehler gemittelt. Das beantwortet
"wie gut sind wir auf einem beliebigen Zeitabschnitt" — eine Frage, die niemand
stellt, und die den Großteil ihrer Fenster außerhalb der Vegetationsperiode
verbringt. Dieser Lauf stellt stattdessen die Frage, die im Feld gestellt wird:

> Ich stehe am 15. April auf dem Schlag. Was macht der Bestand bis Ende Juli?

und wiederholt sie am 15. Mai und am 15. Juni. Der Termin ist also durch den
Kalender fixiert und der **Horizont wird kürzer**, je später im Jahr — genau das ist
der Vergleich: er misst, was sechs weitere Wochen Beobachtung wert sind.

### Datensatz (v4, `data/wheat`)

Eine Kulturart statt einer Kulturgruppe: **SNAR 138, WINTERWEICHWEIZEN**. Die
Gruppe `winter_cereal` enthält auch Gerste, Roggen und Triticale, die Wochen früher
oder später abreifen — für eine Aussage über *Weizen* ist das Rauschen, kein Signal.
`ParcelSampler.draw(..., snar_codes=...)` zieht deshalb unterhalb der Gruppe.

| | |
|---|---|
| Sites gezogen | 120, in 22 NUTS-3-Regionen und 6 Bundesländern |
| Weizen-Schlagjahre | 125 (61 in 2025, 64 in 2026, 5 Sites in beiden) |
| Serien gesammelt | 118 von 120 (2 Sentinel-2-Ausfälle) |
| Zeitraum je Site | 2019-08-01 bis 2026-08-31, 5-Tage-Raster, ~517 Schritte |
| Beobachtungsanteil | Median 0.415 (min 0.188, max 0.539) |
| gescorte Schlagjahre | 123 von 125, **369 Fenster** |

Verteilung wie der österreichische Weizenanbau: Niederösterreich 43, Oberösterreich
34, Burgenland 16, Steiermark 14, Kärnten 8, Salzburg 5. Kein Tirol, kein
Vorarlberg — dort wächst kein Weizen, und das ist eine Aussage über Österreich, kein
Stichprobenfehler.

**Ein Datenloch, das offen bleibt:** SoilGrids antwortete bei 22 der 118 Sites mit
503. Die österreichischen eBOD-Werte und die Wasserbilanz liegen bei allen 118 vor,
die SoilGrids-Texturspalten bei 96. Der `soil`-Arm ist also etwas dünner als er
aussieht.

### Ergebnis: Kovariaten sind 1-8 % wert, und zwar die falschen

*Überholt am 2026-10-18 (siehe "Review" unten): Die Gewinne der Blöcke sind hier gegen
den univariaten Arm gerechnet, aber jeder Block-Arm trägt die Kalenderterme mit. Gegen
den Kalender-Arm gelesen bringt Wetter nichts, und keiner der Arme schlägt die
Klimatologie. Die Zahlen stammen außerdem aus dem Lauf vor dem Tail- und dem
Padding-Fix.*

LAI, 123 Schlagjahre je Termin, identische Fenster in allen Armen.

| Termin | nur LAI | bester Arm | Gewinn | Persistenz | context_mean |
|---|---|---|---|---|---|
| 15. Apr → 31. Jul | 1.5562 | 1.5310 (`all`) | **+1.6 %** | 1.7320 | 1.7534 |
| 15. Mai → 31. Jul | 0.9753 | 0.9432 (`indices`) | **+3.3 %** | 1.7416 | 1.7221 |
| 15. Jun → 31. Jul | 1.4248 | 1.3105 (`indices`) | **+8.0 %** | 2.5038 | **0.9739** |

MAE in LAI-Einheiten. Gewinn je Kovariatenblock, gegen den univariaten Arm:

| Arm | 15. Apr | 15. Mai | 15. Jun |
|---|---|---|---|
| `indices` (NDMI, NDWI, GCVI, FAPAR) | +1.6 % | **+3.3 %** | **+8.0 %** |
| `weather` (SPARTACUS, ET0, VPD, Bodenfeuchte) | +1.6 % | +0.6 % | +5.6 % |
| `calendar` (doy_sin/cos) | +1.1 % | +1.7 % | +5.9 % |
| `soil` (eBOD, SoilGrids, Wasserbilanz) | +1.2 % | +0.9 % | **−0.4 %** |
| `all` | **+1.6 %** | +3.1 % | +2.7 % |

1. **Der einzige Block, der konsistent etwas bringt, ist mehr Sentinel-2.** NDMI,
   NDWI, GCVI und FAPAR sind dasselbe Instrument wie das Target. Die Antwort auf
   "bringen Wetter und Boden etwas" lautet damit: praktisch nichts, was die
   Kanopie nicht schon selbst sagt.
2. **Boden und Wasserbilanz sind neutral bis schädlich** — am Junitermin −0.4 %.
   Das ist dieselbe Richtung wie die Kultur-Kovariate auf 2638 Fenstern weiter oben.
3. **`all` ist nicht die Summe seiner Teile.** Am Junitermin bringt `indices`
   allein +8.0 %, alles zusammen nur +2.7 %: die schwachen Blöcke verdünnen den
   starken. Additiv mehr Kanäle zu stapeln ist hier messbar die schlechtere Wahl.
4. **Dem Apriltermin fehlt die Substanz.** MAE 1.55 auf einer Kanopie, die bei
   LAI ~6 gipfelt, gegen 1.73 für Persistenz. Dreieinhalb Monate im Voraus sagt
   nichts davon die Saison vorher, mit oder ohne Kovariaten.

### Der Junitermin ist der eigentliche Befund

Am 15. Juni steht der Weizen in Vollbestand und geht bis Ende Juli in Abreife und
Ernte. **Ein flacher Kontextmittelwert schlägt jeden Modellarm** (0.974 gegen 1.311).
`last_value` ist mit 2.504 katastrophal, weil es den Bestand einfach stehen lässt.
Heißt: kein Verfahren hier sagt den Erntezeitpunkt vorher — der Gewinner ist das
Verfahren, das zufällig in der Mitte zwischen "steht" und "abgeerntet" landet.

Nach Regime getrennt (Fenster, deren Horizont im stehenden Bestand beginnt):

| Termin | Regime | n | nur LAI | `indices` |
|---|---|---|---|---|
| 15. Apr | standing | 118 | 1.5734 | 1.5467 |
| 15. Mai | standing | 118 | 0.9862 | 0.9536 |
| 15. Jun | standing | 110 | 1.5172 | 1.3918 |
| 15. Jun | post_harvest | 10 | 0.5686 | 0.5351 |

Die zehn Junifenster auf bereits abgeernteten Schlägen sind dreimal so genau wie die
stehenden — der Grund, warum das Aggregat ohne diese Spalte nicht lesbar ist.

**Gegenüber den Baselines gewinnt TiRex-2 hier deutlich**, anders als im gleitenden
Backtest weiter oben: −10 % gegen Persistenz im April, −46 % im Mai, −48 % im Juni.
Der Unterschied ist der Horizont. Auf 6 × 5 d ist Persistenz stark; auf 15 bis 21
Schritten ist sie es nicht mehr.

### Was davon im Code steht

- **Kalenderfeste Fenster:** `dataset.windows_at_origins(...)` — ein Fenster je
  benanntem Termin, Horizont bis zu einem festen Saisonende, Horizontlänge daher
  variabel. Fenster, deren Aufzeichnung das Saisonende nicht erreicht, fallen weg,
  statt auf einem Teilhorizont gescort zu werden.
- **`ForecastWindow.label`** trägt den Termin bis in die Score-Zeilen, zusammen mit
  `origin` und `horizon_steps`. Ohne diese Spalten fallen April- und Juniprognose in
  einen Mittelwert zweier verschiedener Fragen zusammen.
- **`evaluate.load_origin_windows(...)`** schneidet die Site-Serien je Erntejahr und
  filtert über `snar_codes`, weil eine Rotationssite in anderen Jahren Mais trägt.
- **`scripts/season_backtest.py`** fährt alle Arme über **identische** Fenster und
  scort die Baselines einmal, weil eine Kovariate, die Persistenz nicht sieht, ihren
  Score nicht ändern kann.
- **Ein Batch ist eine `prediction_length`.** `TiRexForecaster.predict_batch` wirft
  jetzt, statt einen gemischten Batch stillschweigend auf die Länge des ersten
  Fensters zu prognostizieren, und schneidet die Patch-Überlänge ab (10 Schritte für
  einen 9-Schritt-Horizont). Kalenderfeste Fenster haben genau diese Form: dasselbe
  Datum trifft je Site ein anderes Rasterraster.

### Zwei Fallen, die dabei aufgeflogen sind

**Der Zyklus gehörte der Vorfrucht.** Die Zyklusgrenzen wurden zunächst auf einem
Schnitt über ganze Kalenderjahre gemessen — und ein Zwei-Jahres-Schnitt enthält zwei
Kanopie-Zusammenbrüche. `detect_canopy_collapse` lieferte den früheren, also die
Ernte des Vorjahres, und damit war die Hälfte aller Aprilfenster als
`post_harvest` etikettiert: ein stehender Bestand, gelabelt als Stoppel. Der
Schnitt läuft jetzt vom 1. August des Vorjahres, wie in `load_site_windows`.
Auf die Metriken wirkt das nicht, auf jede nach Regime getrennte Aussage schon.

**Der Durchsatz hängt nicht an `--workers`.** Gemessen auf dieser Sammlung: die
Sentinel-2-COG-Reads plateauen bei ~8.5/s — 2.7/s bei 2 Workern, 7.3/s bei 5,
8.4/s bei 10 und dieselben 8.4/s bei 16. Jenseits von fünf Workern wird dieselbe
Bandbreite nur feiner aufgeteilt. B01 und B09 werden seit diesem Lauf nicht mehr
gelesen: kein Index und kein S2ToolBox-Netz verwendet sie, sie kosteten zwei von
zwölf Reads je wolkenfreier Szene.

## Zonen im Schlag: die relative Frage (2026-09-14)

Alle bisherigen Zahlen messen den **Betrag**: wie weit liegt die Prognose vom
beobachteten LAI entfernt. Für eine Entscheidung auf einem einzelnen Schlag ist das
die falsche Frage. Eine Prognose, die überall einen halben LAI zu hoch liegt oder
deren Abreife zu flach ausfällt, beantwortet trotzdem "welcher Teil des Schlags geht
zuerst und wie viel früher" — und darauf wird eine teilflächenspezifische Maßnahme
oder eine Druschreihenfolge entschieden.

### Aufbau

Sechs Winterweizenschläge, ganzflächig gelesen (`field.FieldExtractor`, ein
Fensterread je Band und Szene), 20-m-Zellen, 2019-08 bis 2026-08. Jeder Schlag wird
in **fünf Zonen** geteilt, Zone 1 das schwächste Fünftel, Zone 5 das stärkste.

**Die Zonen kommen aus 2020, 2021, 2023 und 2024** — nie aus der Saison, die
prognostiziert wird. Die Zellen nach dem Kanopieverlauf des Prognosejahres zu
ranken und dann dieses Jahr je Zone vorherzusagen, würde die Einteilung gegen die
Antwort scoren.

Gescort wird mit `forecast/relational.py`, das auf beiden Seiten das Niveau
herausrechnet: Musteranomalie gegen das **Nullmodell "uniformer Schlag"**,
Rangkorrelation und Zonenpaare für die Reihenfolge, Spreizungsverhältnis für den
Betrag, und der interpolierte Zeitpunkt, an dem eine Zone unter die Hälfte ihres
eigenen Maximums fällt.

Ausgewählt wurden die Schläge über einen Screen auf Kontrast (10. gegen 90.
Perzentil des Mehrjahres-LAI), gemessen in 2024. Der Unterschied ist erheblich: von
24 großen Weizenschlägen reichten die Werte von 0.22 bis 3.99 LAI. Auf einem
homogenen Schlag ist eine perfekte relative Prognose nicht von einer kaputten zu
unterscheiden.

### Ergebnis: nur der Apriltermin schlägt den uniformen Schlag

*Überholt am 2026-10-18 (siehe "Review" unten): n = 6 Feldjahre, Zonen aus Jahren mit
anderen Kulturen geschnitten, und ein Lesepolygon des letzten Weizenjahres über alle
Jahre gelegt. Die Schlüsse unten halten der Wiederholung nicht stand.*

6 Feldjahre je Termin, LAI, Median der neun Quantile.

| Termin | Verfahren | Musterschärfe | Rang | Zonenpaare | Spreizung |
|---|---|---|---|---|---|
| 15. Apr | zero-shot | +13.1 % | 0.47 | 0.70 | 1.65 |
| 15. Apr | **fine-getunt** | **+23.0 %** | 0.46 | 0.70 | 1.43 |
| 15. Apr | Zonenkarte Vorjahre | +7.8 % | 0.45 | 0.69 | 3.21 |
| 15. Mai | zero-shot | −84.8 % | 0.16 | 0.58 | 5.87 |
| 15. Mai | fine-getunt | −44.4 % | 0.07 | 0.54 | 3.39 |
| 15. Mai | **Zonenkarte Vorjahre** | **−17.7 %** | 0.35 | 0.65 | 3.72 |
| 15. Jun | zero-shot | −214.2 % | 0.24 | 0.62 | 11.07 |
| 15. Jun | fine-getunt | −156.7 % | 0.20 | 0.61 | 8.22 |
| 15. Jun | **Zonenkarte Vorjahre** | **−150.0 %** | 0.15 | 0.56 | 6.09 |

1. **Nur im April trägt das Feldinnere.** Der fein getunte Kopf senkt den
   Musterfehler um 23 % gegenüber "alle Zonen gleich". Ab Mai ist *jedes* Verfahren
   schlechter als diese Nullaussage.
2. **Die Ursache ist die Spreizung, nicht die Reihenfolge.** Am Junitermin
   prognostiziert zero-shot Zonenunterschiede vom 11-fachen der beobachteten. Die
   Reihenfolge bleibt dabei über dem Zufall (Zonenpaare 0.62 gegen 0.50). Jede Zone
   wird einzeln prognostiziert, und ein kleiner Versatz im Abreifezeitpunkt wird in
   der steilen Abreife zu einem großen Wertunterschied.
3. **Ab Mai ist die alte Zonenkarte die bessere Wahl.** Feldmittel aus dem Modell
   plus Zonenmuster aus den Vorjahren verliert im April gegen das Modell, ist aber
   im Mai und Juni deutlich weniger falsch.
4. **Die Abreife kommt zu spät, aber in der richtigen Reihenfolge.** In 54 von 74
   Zonen liegt der prognostizierte Abreifebeginn nach dem beobachteten. Die
   Punktwolke läuft parallel zur Diagonale.

### Was davon im Code steht

- **`zones.py`** — `seasonal_mean`, `assign_zones` (Quantile der feldeigenen
  Verteilung, keine festen LAI-Schwellen), `zone_series` (Zonenmittel statt einer
  repräsentativen Zelle, weil ein 10-m-Pixel das Rauschen der Netzinversion trägt).
- **`forecast/relational.py`** — die Metriken, jede gegen ihr Nullmodell. 13 Tests,
  darunter: ein Offset von 1.7 LAI kostet null, eine invertierte Prognose ist
  schlechter als keine Aussage, und eine auf ein Viertel gestauchte Spreizung hat
  Rangkorrelation 1.0 bei Spreizung 0.25.
- **`scripts/build_zones.py`** — `screen` rankt Kandidaten nach Kontrast, `collect`
  liest die gewählten ganzflächig.
- **`scripts/zone_backtest.py`** — dieselben Prognosetermine wie
  `season_backtest.py`, plus die Zonenkarten-Baseline.

**Eine Falle, die dabei aufgeflogen ist:** `resample` verankert seine Bins am ersten
Zeitstempel, den es bekommt. Jede Zone erst auf ihre eigenen beobachteten Termine zu
filtern und dann zu resamplen, verschiebt die 5-Tage-Raster der Zonen gegeneinander —
und jede Metrik hier vergleicht die Zonen Schritt für Schritt. Das Resampling läuft
jetzt über *alle* Szenentermine, mit einem Regressionstest darauf.

## Review 2026-10-18: drei Fehler, eine fehlende Baseline, sieben Modelle

Ein Review des unkommittierten Stands vom 14.09., danach dieselbe Aufgabe wie in
"Winterweizen, feste Prognosetermine" neu gemessen: 123 Weizen-Schlagjahre (SNAR 138,
2025 und 2026), Prognose am 15. April, 15. Mai und 15. Juni bis 31. Juli, LAI, Kontext
460 × 5 d. Wo "Test" steht, sind es die 30 Standorte aus `data/wheat/split.json`, die
kein Fine-Tune je gesehen hat. Jede Differenz trägt ein gepaartes 95-%-Bootstrap-
Intervall über Schlagjahre (`evaluate.paired_bootstrap`, `paired.csv`).

### Drei Fehler, die Zahlen verschoben haben

1. **Dropout im eingefrorenen Stamm.** `finetune()` rief `model.train()` auf das ganze
   Modell. TiRex-2 hat 26 Dropout-Schichten mit p = 0.1 in Embedding und Stack — der
   Kopf lernte auf zufällig gestörten Merkmalen, die die Inferenz nie liefert. Alle
   Saison-Checkpoints bis v2 sind davon betroffen. `finetune.set_train_mode` hält
   eingefrorene Module jetzt im Eval-Modus.
2. **Padding wurde aufgefüllt.** Ein Kontext von 460 Schritten reicht für 2020 sechs
   Jahre vor den Reihenbeginn. `_interpolate_rows` füllte diese Lücke mit dem ersten
   Messwert: rund 375 von 460 Schritten erfunden, während 2026er Testfenster fast keine
   Polsterung haben. Training und Test sahen verschiedene Eingaben. Polsterung bleibt
   jetzt NaN.
3. **Kleinere:** die gescorten Termine fehlten im Trainingsraster (14.04. statt 15.04.);
   der Epochenverlust war ein Mittel über Batches statt über Fenster; `backtest.py`
   konnte Jahre aus einer `points.jsonl` nicht filtern. Zwei Zahlen im Code waren
   falsch: der Tail-Fix kostete im Juni 0.19 LAI, nicht 0.51, und hilft an allen drei
   Terminen, nicht nur im Juni.

### Die fehlende Baseline: die Klimatologie

Persistenz und Kontextmittel sind Referenzen für kurze Horizonte. Für dreieinhalb
Monate ist die Referenz, was Weizen an diesen Tagen üblicherweise tut.
`baselines.SeasonalClimatology` legt dafür die beobachteten LAI-Werte aller
Weizen-Schlagjahre 2020, 2021, 2023 und 2024 nach Tag im Jahr zusammen (±10 Tage) und
speichert neun Quantile je Tag. `AnchoredClimatology` startet an der letzten klaren
Szene des Feldes und lässt die Abweichung mit 20 Tagen e-Faltungszeit abklingen
(Ornstein-Uhlenbeck; die 20 Tage auf Fenstern von 2020-2024 gewählt, nie auf
gescorten).

| MAE, 123 Schlagjahre | 15. Apr | 15. Mai | 15. Jun |
|---|---|---|---|
| **Klimatologie, verankert** | **0.943** | 0.774 | **0.385** |
| Klimatologie | 1.000 | 0.948 | 0.612 |
| TiRex-2 zero-shot, bester Kovariaten-Arm (`indices`) | 1.446 | 0.893 | 1.117 |
| TiRex-2 zero-shot, univariat | 1.497 | 0.920 | 1.204 |
| Kontextmittel | 1.764 | 1.728 | 0.969 |
| Persistenz | 1.732 | 1.742 | 2.504 |

**Die Klimatologie schlägt jedes TiRex-2-Setup an jedem Termin.** TiRex-2 unterschätzt
den Frühjahrsanstieg (Bias −1.26 LAI ab 15. April) und lässt den Bestand nach der Ernte
stehen (+1.13 ab 15. Juni). Ein allgemeines Zeitreihenmodell weiß nicht, dass Weizen
Ende Mai bei LAI 5-6 steht und Ende Juli vom Feld ist; ein Sechs-Jahres-Kontext einer
Fruchtfolgefläche (Mais, Rübe, Weizen) sagt es ihm auch nicht. Das ist der
Kulturkalender, kein Gedächtnis des Feldes: ohne den jeweiligen Standort gefittet
ändert sich die verankerte Klimatologie um unter 0.01 (0.950 / 0.780 / 0.387). Sie
gewinnt in beiden Jahren einzeln und ist kalibriert (80-%-Abdeckung 0.82-0.84).

### Kovariaten, neu gelesen

Jeder Block-Arm trägt `observed` und die Kalenderterme mit; ein Block ist daher gegen
`calendar` zu lesen, nicht gegen `univariate`. Gewinn in % MAE, gepaart über dieselben
123 Schlagjahre:

| | 15. Apr | 15. Mai | 15. Jun |
|---|---|---|---|
| `observed` gegen univariat | +2.0 [0.8, 3.3] | +2.2 [−1.0, 5.6] | **+8.7 [6.0, 11.4]** |
| Kalenderterme zusätzlich (`calendar` gegen `observed`) | +0.7 [−0.9, 2.2] | −0.5 [−3.7, 2.5] | −3.5 [−6.0, −1.1] |
| `indices` gegen `calendar` | +0.8 [0.2, 1.5] | +1.3 [−0.1, 3.0] | +1.9 [0.9, 2.9] |
| `weather` gegen `calendar` | +0.3 [−0.4, 1.0] | −1.0 [−2.4, 0.5] | −0.2 [−1.4, 1.2] |
| `soil` gegen `calendar` | −1.5 [−3.0, 0.0] | −1.5 [−4.4, 1.6] | **−6.1 [−9.0, −3.2]** |
| `all` gegen `calendar` | −0.5 [−2.0, 0.9] | +0.4 [−2.6, 3.5] | −3.0 [−5.7, −0.3] |

Was früher als "Kalender-Gewinn" und als "Wetter-Gewinn" gezählt wurde, ist
überwiegend die **Beobachtungsmaske**: dem Modell zu sagen, welche Schritte echt und
welche interpoliert sind. Die Tag-im-Jahr-Terme bringen darüber hinaus nichts, Wetter
nichts, Boden und Wasserbilanz schaden. Die anderen Sentinel-2-Indizes bleiben der
einzige Block mit einem kleinen, belastbaren Plus.

### Den Kalender mitgeben: Residuum statt Kovariate

Zwei Wege, dem Modell den Kulturkalender zu geben (`forecast/climatology.py`):
als bekannte Zukunfts-Kovariate (`with_climatology_covariate`) oder als Residuum —
das Modell sagt nur die Abweichung des Feldes vom Kalender vorher, der Kalender wird
danach wieder addiert (`ClimatologyResidual`).

| MAE, 123 Schlagjahre | 15. Apr | 15. Mai | 15. Jun |
|---|---|---|---|
| Klimatologie, verankert | **0.943** | 0.774 | **0.385** |
| TiRex-2 auf dem Residuum | 1.065 | **0.666** | 0.737 |
| TiRex-2 + Kalender-Kovariate | 1.419 | 0.904 | 1.087 |
| TiRex-2 univariat | 1.497 | 0.920 | 1.204 |

**Das Residuum ist der größte einzelne Hebel, der in diesem Projekt je gemessen wurde:**
+29 % [22, 36] / +28 % [18, 37] / +39 % [28, 49] gegenüber TiRex-2 univariat. Als
Kovariate kommt dieselbe Information kaum an (+5 / +2 / +10 %). Im Mai schlägt
TiRex-2 auf dem Residuum die Klimatologie (+14 % [4, 25]); im April liegt es gleichauf,
im Juni deutlich dahinter. Kovariaten bringen auf dem Residuum nichts mehr.

Ein festes 50/50-Ensemble (Quantile gemittelt, Gewicht nicht getunt) aus TiRex-2-Residuum
und verankerter Klimatologie: 0.919 / **0.649** / 0.499 — im Mai +16 % [11, 22]
gegenüber der Klimatologie, im Juni −30 % schlechter als sie.

### Sieben Foundation-Modelle auf denselben Fenstern

Zero-shot, identische Fenster, Scoring mit `metrics.evaluate_forecast`, jedes Modell
in eigener Umgebung (`scratchpad/zoo`, nicht im Repo). Toto 2.0 ließ sich nicht mit
einem Kontext von 460 Schritten betreiben (Patchgröße 32), Moirai 2 nur in der
kleinen Variante.

| MAE, 123 Schlagjahre | Lizenz | roh 15. Apr | roh 15. Mai | roh 15. Jun | Residuum 15. Apr | Residuum 15. Mai | Residuum 15. Jun |
|---|---|---|---|---|---|---|---|
| Timestral-209M (Mistral, Okt. 2026) | Modified MIT | 1.279 | 0.948 | 1.371 | **1.004** | 0.778 | **0.666** |
| TiRex-2 (NX-AI) | Apache-2.0 | 1.497 | 0.920 | 1.204 | 1.065 | **0.666** | 0.737 |
| Moirai-2 small (Salesforce) | nicht geprüft | 1.918 | 1.474 | 1.419 | 1.082 | 0.939 | 0.831 |
| Chronos-2 (Amazon, Okt. 2025) | Apache-2.0 | 1.581 | 1.084 | 1.290 | 1.245 | 0.858 | 0.784 |
| TimesFM-3 (Google, Aug. 2026) | **nur nicht-kommerziell** | 1.378 | 0.946 | 1.411 | 1.144 | 0.865 | 0.933 |
| TimesFM-2.5 (Google) | Apache-2.0 | 1.411 | 0.866 | 1.315 | 1.180 | 0.979 | 0.955 |
| *Klimatologie, verankert* | | *0.943* | *0.774* | *0.385* | | | |

Kein Modell schlägt die Klimatologie roh. Auf dem Residuum wird jedes Modell im Mittel
der drei Termine besser, um 13 % (TimesFM-2.5) bis 41 % (Moirai-2); die einzige
Verschlechterung an einem einzelnen Termin ist TimesFM-2.5 im Mai. Timestral und
TiRex-2 liegen vorn und unterscheiden sich im Mittel kaum (0.816 gegen 0.823).
"Chronos von Google" gibt es nicht: Chronos ist von Amazon, Googles aktuelles Modell
ist TimesFM-3, dessen Gewichte nur nicht-kommerziell genutzt werden dürfen.

### Fine-Tuning, auf 30 Test-Standorten

| MAE, Test (n = 30 je Termin) | 15. Apr | 15. Mai | 15. Jun | Mittel |
|---|---|---|---|---|
| **Chronos-2, LoRA auf dem Residuum** (offizielles `fit`), 3 Seeds | 0.93-0.96 | 0.63 | 0.38-0.40 | **0.65** |
| Ensemble TiRex-2-Residuum + Klimatologie | 0.882 | 0.606 | 0.515 | 0.668 |
| Chronos-2, voller Fine-Tune, roh | 0.898 | 0.766 | 0.476 | 0.713 |
| Klimatologie, verankert | 0.983 | 0.812 | **0.378** | 0.724 |
| TiRex-2-Kopf auf dem Residuum, 3 Seeds | 0.95-1.09 | 0.60-0.74 | 0.54-0.59 | 0.73-0.77 |
| TiRex-2 auf dem Residuum, zero-shot | 1.015 | **0.552** | 0.792 | 0.786 |
| TiRex-2-Kopf v3, roh, 3 Seeds | 1.15-1.20 | 1.04-1.13 | 0.65-0.71 | 0.96-1.01 |
| TiRex-2 zero-shot | 1.377 | 0.758 | 1.024 | 1.053 |

- **Der TiRex-Kopf auf Rohwerten (v3, mit allen Fixes) lernt eine Durchschnittskorrektur.**
  In allen drei Seeds: April +13-16 %, Juni +31-37 % besser, Mai 37-49 % *schlechter*
  als zero-shot. Der univariate Kopf kennt das Datum nicht; er hebt den April an (Bias
  −1.16 → −0.42), senkt den Juni (+0.94 → +0.41) und drückt damit auch den Mai, der
  zero-shot unverzerrt war (−0.02 → −0.45).
- **Auf dem Residuum trainiert hilft der TiRex-Kopf nur im Juni** (+26-32 % gegen das
  Residuum zero-shot), im April und Mai nicht, mit großer Seed-Streuung.
- **Chronos-2 mit LoRA auf dem Residuum ist das beste gemessene Verfahren**, und es ist
  über drei Seeds stabil (Mittel 0.65 in allen drei). Im Mai besser als die
  Klimatologie in jedem Seed (Differenz −0.18 LAI, Intervall knapp unter null, z. B.
  [−0.35, −0.01]), im April und Juni gleichauf. Training: 600 Schritte, ~4 min auf MPS.
  Zwei Einschränkungen: die Intervalle sind zu schmal (80-%-Abdeckung 0.44-0.68), und
  n = 30.
- Der Dropout-Fix lässt sich nicht allein beziffern: zwischen v2 und v3 haben sich auch
  Padding, Trainingstermine und Lernrate geändert.

### Zonen im Schlag, wiederholt

23 Weizenschläge statt 6 (`scripts/build_zones.py`, Sammlung brach bei Feld 24 von 28
an einem STAC-Verbindungsabbruch ab), je ein gescortes Feldjahr in 2025 oder 2026,
fünf Zonen je Schlag. Drei Fehler der ersten Fassung sind behoben
(`zones.crop_robust_level`, `zones.stable_cells`):

- **Die Zonen kamen aus Jahren mit anderen Kulturen.** April-Juni-Mittel über 2020-2024
  heißt auf einer Fruchtfolgefläche im Maisjahr nackter Boden — die Zonen rankten zum
  Teil Saattermine. Jetzt wird jedes frühere Jahr in seiner eigenen Saison gemessen,
  innerhalb des Jahres normiert und dann gemittelt (`v2`).
- **Ein Polygon für alle Jahre.** Das Lesepolygon stammte aus dem letzten Weizenjahr;
  in früheren Jahren deckte es bei einem Schlag nur ein Drittel der damaligen Parzelle
  (IoU 0.31). Jetzt zählen nur Zellen, die in jedem verwendeten Jahr in der Parzelle
  lagen.
- **n = 6.** Die Schlüsse von September ("nur im April trägt das Feldinnere", "der
  Fine-Tune bringt +23 %") standen auf sechs Feldjahren.

Musterschärfe gegen den uniformen Schlag, gepoolt, mit Feld-Bootstrap (23 Feldjahre):

| `v2`-Zonierung | 15. Apr | 15. Mai | 15. Jun |
|---|---|---|---|
| **Zonenkarte der Vorjahre** | **+17 % [10, 24]** | **+26 % [12, 36]** | −45 % [−83, −17] |
| Muster der letzten Wochen fortgeschrieben | +1 % [−6, 9] | +22 % [7, 34] | −45 % [−91, −13] |
| TiRex-2 zero-shot, je Zone | +7 % [−2, 16] | +6 % [−7, 19] | −61 % [−116, −24] |
| TiRex-2-Kopf v3 (roh), je Zone | −7 % [−26, 10] | +8 % [−5, 18] | −16 % [−64, 16] |

**Die Zonenkarte, die ein Betrieb schon hat, ist der beste Prädiktor des Musters im
Feld** — besser als jedes Modell, im April und Mai mit Intervallen deutlich über null.
TiRex-2 je Zone liefert darüber hinaus nichts Belastbares. Im Juni schlägt kein
Verfahren den uniformen Schlag: die vorhergesagten Zonenunterschiede sind 4-5-mal so
groß wie die beobachteten, weil sich dort der Erntezeitpunkt in den Wert übersetzt. Die
Reihenfolge der Zonen bleibt überall über dem Zufall (Zonenpaare 0.60-0.76 gegen 0.50).
Die kulturrobuste Zonierung macht die Zonenkarte im Mai deutlich besser (+5 % → +26 %).
Daten: `data/experiments/zones_v2/`.

### Was daraus folgt

1. **Jedes Modell auf dem Kalender-Residuum betreiben.** Das ist der Standard ab jetzt,
   nicht ein Arm unter vielen; Rohwert-Prognosen auf Saisonhorizont sind gegen die
   Klimatologie chancenlos.
2. **Chronos-2-LoRA auf dem Residuum weiterverfolgen:** mehr Seeds, Kalibrierung der
   Intervalle (Konformal auf den Validierungs-Standorten), und als Adapter ins Repo
   (`forecast/chronos.py`, optionales Extra), weil Fine-Tuning dort offiziell
   unterstützt ist — der selbstgebaute TiRex-Weg (ADR-0008) ist es nicht.
3. **Kombination je Termin**, auf den Trainingsjahren gewählt: im Juni ist die
   verankerte Klimatologie kaum zu schlagen.
4. **Im Feld: Zonenkarte der Vorjahre plus Feldmittel aus dem Modell.** Ein Modell je
   Zone lohnt sich nach 23 Feldjahren nicht.
5. **Nicht weiter:** Wetter und Boden als Kovariaten, double_logistic als Saison-
   Baseline, TiRex-Kopf auf Rohwerten.

### Was davon im Code steht

- `baselines.SeasonalClimatology`, `AnchoredClimatology` (mit `fit_timescale`);
  `evaluate.load_crop_curves`, `evaluate.paired_bootstrap`.
- `forecast/climatology.py`: `ClimatologyResidual`, `with_climatology_covariate`.
- `scripts/season_backtest.py`: Klimatologie standardmäßig, `--residual`,
  `--climatology-covariate`, `--checkpoint-resid`, `paired.csv`.
- `scripts/season_finetune.py --residual` (Klimatologie je Trainingsjahr ohne dieses
  Jahr, nur Train- und Val-Standorte), `--seed`; Rumpf-Cache im Fine-Tune
  (`FinetuneConfig.cache_trunk`, ~9x schneller je Epoche, gegen den vollen Pfad
  gepinnt).
- `season.ARMS["observed"]`.

## Alle Kulturen: Saisonprognose im Kulturkalender (2026-11-28)

Die Folgerungen aus dem Review vom 18.10. ("jedes Modell auf dem Kalender-Residuum",
"Kombination je Termin, auf den Trainingsjahren gewählt") auf alle Kulturen
übertragen: `forecast/crops.py`, `forecast/season_model.py`,
`scripts/crop_backtest.py`.

### Aufbau

- **12 Kulturkalender, nach Zeitpunkt gruppiert, nicht nach `CROP_GROUPS`.**
  `oilseed` mischt Winterraps (Ernte Juli) mit Soja, Sonnenblume und Ölkürbis (Saat
  Mai); `maize` mischt Körnermais mit dem vier bis sechs Wochen früher geernteten
  Silomais; Wintergerste reift drei Wochen vor Winterweizen. Jeder Kalender legt drei
  Prognosetermine und ein Saisonende fest (Winterungen 15.4./15.5./15.6., Sommerungen
  1.6./1.7./1.8.). Körnererbse/Ackerbohne hat mit 10 Schlagjahren keinen Kalender.
- **Daten:** `data/sites` (200 Standorte, Mais/Getreide-Fruchtfolgen) und
  `data/wheat` (118 Standorte) — jedes Schlagjahr der Fruchtfolge zählt für seine
  Kultur. Klimatologie und Ankerzeitskala auf 2019-2021 und 2023, gescort 2024-2026:
  1994 Prognosen.
- **Prognose:** verankerte Klimatologie, gemischt mit TiRex-2 auf dem Residuum.
  Das Mischgewicht (0 / 0.25 / 0.5 / 0.75 / 1) je Kultur und Termin wird auf den
  Fit-Jahren gewählt, jedes Fit-Jahr mit einer Klimatologie ohne dieses Jahr
  prognostiziert. LAI-Quantile werden bei 0 abgeschnitten.

### Ergebnis

| MAE LAI, 1994 Prognosen | MAE | CRPS | 80-%-Abdeckung |
|---|---|---|---|
| **Saisonprognose (Kalender + TiRex-2)** | **0.83** | **0.65** | 0.76 |
| Klimatologie, verankert | 0.85 | 0.66 | 0.74 |
| Klimatologie | 0.94 | 0.72 | 0.76 |
| TiRex-2 auf dem Residuum | 0.97 | 0.78 | 0.73 |
| TiRex-2 zero-shot, roh | 1.26 | 1.01 | 0.67 |
| Persistenz | 1.87 | 1.87 | — |

Gepaart, 95-%-Bootstrap über Prognosen: +34 % [31, 37] gegenüber TiRex-2 roh, +55 %
[53, 58] gegenüber Persistenz, +11 % [9, 13] gegenüber der unverankerten
Klimatologie, **+1.6 % [0.4, 2.7] gegenüber der verankerten Klimatologie**.

1. **Der Befund vom Weizen trägt auf alle Kulturen.** Die verankerte Klimatologie
   schlägt TiRex-2 roh bei elf von zwölf Kulturen, meist um 30-50 %.
2. **TiRex-2 bringt über dem Kalender wenig, aber messbar.** Gewicht > 0 wählen die
   Fit-Jahre vor allem früh in der Saison und bei Mais, Soja und Grünland; im Juni
   (Winterungen) bzw. August gewinnt der Kalender. Rein auf dem Residuum ist TiRex-2
   mit 0.97 schlechter als der verankerte Kalender — erst die Mischung hilft.
3. **Zuckerrübe ist die Ausnahme.** Ab Juli ist TiRex-2 roh besser (1. Juli / 1.
   August: 1.16 / 0.84 gegen 1.58 / 1.30, je 21 Schlagjahre); am 1. Juni gewinnt die
   Saisonprognose (1.35 gegen 1.89). Der Bestand bleibt bis zu einer Rodung zwischen
   September und November geschlossen, der Kalender mittelt über diese Termine. Auf
   28 Fit-Kurven wählte der Gewichtstest für Juli 0 — zu wenig Daten, um das in den
   Fit-Jahren zu sehen.
4. **Die Intervalle sind zu schmal**: 76 % statt 80 % gepoolt, bei Zuckerrübe
   47-60 %, bei den meisten kleinen Kulturen 60-72 %. Nächster Schritt: konforme
   Kalibrierung je Kultur auf den Fit-Jahren.
5. **Löcher im Kalender verfälschen das Scoring.** Eine erste Fassung ließ Tage mit
   weniger als 20 gepoolten Szenen (±10 Tage) leer. Bei Kartoffel (8 Fit-Kurven) fehlte
   die Prognose so für 49 % der beobachteten Schritte, bei Raps für 4 %: MAE ließ diese
   Schritte aus (Kartoffel sah mit 0.75 zu gut aus), die Abdeckung zählte sie als
   Treffer daneben (36 %). Jetzt weitet `SeasonalClimatology.fit` das Fenster in
   5-Tage-Schritten bis ±30 Tage; Kartoffel liegt danach bei 1.10 / 0.91 / 0.51 und
   63-83 % Abdeckung, und an Tagen, die schon bei ±10 Tagen voll waren, ändert sich
   nichts. Die Residuum-Zahlen der Weizen-Abschnitte oben (vor 2026-11-28) wurden
   noch mit Löchern im Spätsommer gerechnet; sie liegen im Kontext, nicht im
   Horizont, und verschieben sich beim Nachrechnen nur in der zweiten Nachkommastelle.
6. **Getrennt nach Saison, nicht nach Standort.** Ein Testfeld steuert seine früheren
   Saisons zum Kalender bei, mit dem es gescort wird. Gegenprobe mit 5 Standort-Folds
   (Kalender ohne die Standorte des Folds, verankerte Klimatologie): MAE +0.4 %
   [0.1, 0.8] gepoolt über 1994 Prognosen, je Kultur −1.8 bis +2.2 % — außer
   Kartoffel (+19 %, 30 Prognosen), deren 8 Fit-Kurven kein Fünftel abgeben können.

Diese Fassung (feste Mischgewichte je Kultur und Termin) ist seit 2026-11-30 durch
die gelernte Korrektur ersetzt, siehe den nächsten Abschnitt.

## Korrektur statt Mischung: signifikant besser als der Kalender (2026-11-30)

+1.6 % gegenüber der verankerten Klimatologie sind statistisch echt, praktisch aber
0.015 LAI. Ziel dieses Abschnitts: ein Verfahren, das den Kalender deutlich schlägt —
mit demselben Protokoll. **Jede Designentscheidung fiel auf den Fit-Jahren
2019-2021/2023**, verschachtelt: ein Jahr heraus, auf den drei anderen gewählt und
gefittet, auf dem vierten gemessen (Out-of-Fold-Fächer, jedes Jahr mit Klimatologien
ohne sich selbst). Die Testjahre 2024-2026 wurden je Kandidat einmal gerechnet. Offen
gesagt: Nach dem ersten Testlauf waren die Testjahre bekannt; jeder spätere Kandidat
ist nicht mehr völlig blind, auch wenn er auf den Fit-Jahren gewählt wurde. Alle
TiRex-2-Fächer wurden dafür einmal je Variante vorgerechnet (5277 Fenster, MPS).

| Gewinn MAE gegen verankerte Klimatologie | Fit-Jahre, verschachtelt | Testjahre, n = 1994 |
|---|---|---|
| Mischgewicht je Kultur × Termin (bisher) | +0.2 % | +1.6 % [0.5, 2.7] |
| ein Gewicht für alle | +0.6 % | — |
| Gewicht je Vorlaufzeit, TiRex-2 mit Beobachtungsmaske | +1.0 % | +2.2 % [1.6, 2.8] |
| … plus Feld-Historie als additive Korrektur | +2.4 % | +1.9 % [1.1, 2.8] |
| Kalender zeitlich verschoben (Phänologie-Shift) | −0.5 bis −25 % | — |
| TiRex-2 auf fruchtfolgebewusstem Residuum, gemischt | +0.5 bis +2.0 % | — |
| **Baum-Korrektur (Gradient Boosting, 32 Merkmale)** | **+3.6 %** | **+11.1 % [9.7, 12.6]** |

1. **TiRex-2 hilft nur in den ersten zwei, drei Wochen.** Auf den Fit-Jahren: erste
   10 Tage 0.54 gegen 0.58 (verankert), ab 20 Tagen schlechter als der Kalender, ab
   40 Tagen um 15 %. Das Mischgewicht je Vorlaufzeit landet deshalb bei 0.62 für die
   ersten 10 Tage und ~0 ab 30 Tagen. Die Beobachtungsmaske als Past-Kovariate hilft
   leicht (Residuum allein 0.894 statt 0.902) — bisher stand sie nur im
   Weizen-Experiment. Nur die aktuelle Saison als Kontext, ein Jahr Kontext, Lücken
   statt Interpolation und Ensembles der Varianten brachten nichts.
2. **Den Kalender zeitlich zu verschieben schadet.** Den Versatz aus dem Kontext zu
   schätzen (bis ±40 Tage) verwechselt ein schwächeres Feld mit einem späteren; auch
   halb angewandt verliert es 6 %.
3. **Die Abweichung eines Feldes in früheren Saisons trägt.** Je frühere Saison die
   mittlere Abweichung der Beobachtungen vom Kalender *ihrer* Kultur (ein Maisjahr
   gegen Mais): Korrelation mit dem Fehler der verankerten Klimatologie 0.19-0.31 auf
   den Fit-Jahren, 0.10-0.26 auf den Testjahren, über alle Vorlaufzeiten. Das ist
   Information, die weder der Kalender noch TiRex-2 bisher nutzten. Ein Orakel, das
   den gemeinsamen Jahres-Bias je Kultur und Termin kennt, brächte dagegen nur 3.6 %.
4. **Die Baum-Korrektur kombiniert, was einzeln wenig bringt.**
   `HistGradientBoostingRegressor` (absolute error, 300 Bäume, 15 Blätter,
   min. 200 Schritte je Blatt, kein Early Stopping) sagt je Horizontschritt den
   Fehler des verankerten Medians vorher, aus: Vorlaufzeit, Tag im Jahr, Kalender-
   Quantilen, Anker-Abweichung, letzten Szenen (Lag, Anzahl, Steigung über 30 Tage,
   Maximum über 120 Tage), Feld-Historie (Mittel und Anzahl der Saisons), TiRex-2 auf
   dem Residuum mit Maske und roh (je Abweichung vom Kalender und Bandbreite), Kultur
   one-hot. Der Fächer der verankerten Klimatologie wird um die Korrektur verschoben.
   Permutation auf den Testjahren (Anstieg der MAE): Kalender-Merkmale 0.065,
   Anker-Abweichung 0.043, Feld-Historie 0.039, TiRex-2 roh 0.030, letzte Szenen
   0.028, TiRex-2 Residuum 0.019, Kultur 0.008 — kein Merkmal trägt allein, keines
   sieht nach einem Leck aus.
5. **Ergebnis, `scripts/crop_backtest.py`, 1994 Prognosen 2024-2026:** MAE 0.751 gegen
   0.845, CRPS 0.597 gegen 0.662, 80-%-Abdeckung 81 % (verankert 74 %). Gepaart
   +11.1 % [9.7, 12.6], mit Bootstrap über die 309 Felder [9.0, 13.3]. Je Testjahr:
   2024 +10.3 % [8.3, 12.3] (n = 878), 2025 +9.0 % [6.6, 11.3] (n = 879), 2026
   +25.1 % [19.3, 30.8] (n = 237, nur Winterungen). 15 von 36 Kultur-Termin-Paaren
   signifikant besser, keines signifikant schlechter (bisher 5 besser, 1 schlechter).
   Gegen TiRex-2 roh +40.6 %, gegen Persistenz +59.8 %.
6. **Warum die Testjahre mehr gewinnen als die Fit-Jahre (11 % gegen 3.6 %).** Erstens
   Historie: Fit-Fenster haben in 28 % der Fälle keine frühere Saison im Kontext
   (Reihen beginnen 2018/19), Testfenster fast immer drei bis vier — ohne Historie
   gewinnt die Korrektur auf den Fit-Jahren nichts, mit Historie 4-5 %. Zweitens
   Verschiebung: 2024-2026 reiften früher, als der Kalender aus 2019-2023 erwartet
   (Bias der verankerten Klimatologie +0.17 LAI, wachsend mit der Vorlaufzeit bis
   +0.35); die Korrektur liest das aus den letzten Szenen und halbiert den Bias. Das
   ist zum Prognosezeitpunkt bekannte Information, aber ein Kalender auf mehr Jahren
   würde einen Teil davon selbst aufnehmen.
7. **Ohne Feld-Historie** (Merkmale auf NaN gesetzt, explorativer Lauf, gleiche
   Testjahre): +7.0 % [5.6, 8.3]. Das ist der Fall der Web-App, deren Bereich höchstens
   eine Saison umfasst; `rscf season` lädt standardmäßig 1500 Tage und die
   Kulturhistorie aus INVEKOS.
8. **Schwach bleibt:** Zuckerrübe ab Juli (TiRex-2 roh besser, Abdeckung 47-60 %),
   Wintergerste 15.4. (−8 % [−24, +8]), Winterroggen 15.5. (−5 % [−24, +15]) — nicht
   signifikant, aber ohne Nutzen.

Das ausgelieferte Modell (`forecast/crop_season_model.json`, LAI, CIre und NDVI) ist
auf allen Jahren 2019-2026 neu gefittet, Klimatologien wie Korrektur; die Korrektur
wieder Out-of-Fold über alle sieben Jahre. Sie gilt nur für LAI — CIre und NDVI laufen
als verankerte Klimatologie. Die Bäume liegen als Arrays im JSON
(`correction.TreeEnsemble`), Prognosen brauchen also nur numpy; scikit-learn ist nur
fürs Training nötig (`--extra train`). Ohne TiRex-2 läuft die verankerte Klimatologie
allein. Tabellen: `docs/results/`.

## Wetter, Boden, Band, Historie in der Web-App (2026-11-30, später)

Drei Folgeschritte zur Korrektur, wieder auf den Fit-Jahren gewählt (verschachtelt),
dann einmal auf 2024-2026 gerechnet.

**Wetter und Boden als Merkmale der Korrektur.** Als TiRex-2-Kovariaten hatten sie
nichts gebracht (Wetter −1 bis +0.3 %, Boden schädlich). Die Bäume bekommen stattdessen
Aggregate zum Prognosetermin aus den Site-Reihen: Wärmesumme und Niederschlag seit
Saisonbeginn, Niederschlag der letzten 30 Tage, Wasserdefizit und relativer
Bodenwasservorrat, nutzbare Feldkapazität, Acker-, Humus- und Feldkapazitätsklasse
(eBod), Breite und Länge.

| Gewinn gegen verankerten Kalender, Fit-Jahre | Saison heraus | Saison und Standorte heraus (5 Folds) |
|---|---|---|
| bisherige Merkmale | +3.6 % | +3.1 % |
| + Wetter | +4.3 % | +3.7 % |
| + Wetter + Boden | +4.3 % | +3.8 % |
| + Wetter + Boden + Region (0.5°) | — | +3.8 % |
| **+ Wetter + Boden + Lage** | **+5.3 %** | **+4.0 %** |

Der Standort-Holdout prüft, ob die Bäume über Koordinaten und Bodenwerte nur Felder
wiedererkennen: der Vorteil bleibt, kleiner. Anomalien gegen die anderen Jahre des
Standorts brachten nichts dazu (+5.33 gegen +5.30 %) und wurden weggelassen — im Betrieb
gäbe es nur vergangene Jahre. Die Merkmale stehen als Past-Kovariaten im Fenster
(`correction.SITE_COVARIATES`) und gehen nur an die Bäume, nie an TiRex-2.

**Kalibriertes Band.** Auf den Fit-Jahren (Out-of-Fold-Korrektur) traf das verschobene
Kalender-Band gepoolt schon 78 %, je Kultur aber 60-83 % (Sommergetreide 60 %,
Zuckerrübe 68 %). Residuen-Quantile je Vorlaufzeit oder je Kultur verbesserten den CRPS
nicht; ein Streckfaktor je Kultur, gewählt auf 80 % Treffer, brachte 77-82 % je Kultur
für 0.7 % CRPS (`correction.fit_band_scales`).

**Ergebnis, `scripts/crop_backtest.py`, 1994 Prognosen:** MAE 0.738 (vorher 0.751),
CRPS 0.593, gepaart **+12.7 % [11.1, 14.3]** gegen die verankerte Klimatologie, über
309 Felder [10.2, 15.2]; 2024 +11.9 %, 2025 +10.3 %, 2026 +27.7 %. 15 von 36
Kultur-Termin-Paaren signifikant besser, keines schlechter. Abdeckung je Kultur
75-94 % (vorher 47-94 %; Zuckerrübe 82-84 % statt 47-60 %), gepoolt 85 % — auf den
Testjahren also eher zu breit, am stärksten bei Winterweizen (94 %). Mit gelöschter
Feld-Historie (explorativ): +11.2 % [9.8, 12.6] — die Historie ist mit Wetter, Boden
und Lage nur noch 1.5 Punkte wert.

**Historie in der Web-App.** `/api/history` lädt im Hintergrund Sentinel-2 am
Feldmittelpunkt für vier ganze Jahre vor dem Bereich und die INVEKOS-Fruchtfolge; die
Prognose (`history_years`) hängt sie vor den Bereich, holt Wetter und Boden für dasselbe
Raster (`dataset.site_covariates`, derselbe Code wie im Training) und reicht das Raster
mindestens bis zum Saisonbeginn zurück, mit leeren Schritten vor der ersten Szene statt
eines flach gehaltenen ersten Werts.

**Rauschboden** (`scripts/noise_floor.py`, 13 633 lokal gerade Tripel klarer Szenen
auf 318 Standorten): σ ≈ 0.07 LAI gepoolt, MAE-Boden 0.06; bei LAI 1-3 0.14, ab 3 0.26.
Gegen 0.74 MAE der Prognose ist das meiste noch Prognosefehler.

**2022 nachfüllen, vorbereitet.** Collection 1 hat kein 2022 (und wie `sentinel-2-l2a`
nichts vor 2018). `sentinel-2-l2a` hat 2022, mit `earthsearch:boa_offset_applied` je
Item, aber ohne Blickwinkel — die LAI-Netze brauchen sie. Die Blickgeometrie eines
Pixels hängt nur an Satellit, relativem Orbit und Kachel (Produktname, z. B.
`S2A … R122 … T33UXP`) und wiederholt sich auf Hundertstel Grad; sie wird von
Collection-1-Items desselben Schlüssels an anderen Tagen übernommen. Gegenprobe auf 27
in beiden Sammlungen klaren Aufnahmen (2 Standorte, Juni/Juli 2021 und 2023):
Reflektanz im Median identisch (mittlere Abweichung 0.0002-0.002), LAI mittlere
Abweichung 0.03. Der volle Check (`scripts/check_harmonization.py --sites 20`) und die
Sammlung (`scripts/plan_collection.py` druckt die Befehle) stehen aus.

## Quellen

- [TiRex-2 (GitHub)](https://github.com/NX-AI/tirex-2) · [Hugging Face](https://huggingface.co/NX-AI/TiRex-2) · [Doku](https://nx-ai.github.io/tirex-2/)
- [Learning to Forecast Crop Growth from Earth Observation Data (2026)](https://arxiv.org/html/2608.14281v1)
- [Probabilistic NDVI Forecasting from Sparse Satellite Time Series and Weather Covariates (2026)](https://arxiv.org/html/2602.17683)
- [Multi-modal Learning for Geospatial Vegetation Forecasting, CVPR 2024 (GreenEarthNet)](https://openaccess.thecvf.com/content/CVPR2024/papers/Benson_Multi-modal_Learning_for_Geospatial_Vegetation_Forecasting_CVPR_2024_paper.pdf) · [Code](https://github.com/vitusbenson/greenearthnet)
- [Benchmarking Foundation Models for Time-Series Forecasting](https://www.mdpi.com/2813-0324/11/1/32)
- [TimesFM-3 (Google Research)](https://research.google/blog/timesfm-3-a-zero-shot-foundation-model-for-multivariate-forecasting/) · [Code](https://github.com/google-research/timesfm)
- [Timestral (Mistral)](https://mistral.ai/news/timestral/) · [Code](https://github.com/mistralai/timestral)
- [Chronos-2 (Amazon)](https://github.com/amazon-science/chronos-forecasting)
