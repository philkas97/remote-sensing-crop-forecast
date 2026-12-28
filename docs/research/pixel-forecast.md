# Saisonprognose je Pixel: Läufe, Überanpassung, Entscheidung

Stand: 2026-12-20 (Tickets P8 und P8c). Spec:
[`docs/specs/pixel/spec.md`](../specs/pixel/spec.md), Entscheidung zur Einheit:
[ADR-0013](../adr/0013-pixels-are-the-unit.md), zur Karte:
[ADR-0017](../adr/0017-v2-on-every-pixel-draws-the-map.md).

Es gibt zwei Läufe mit derselben Regel: P8 vom 2026-12-19, dessen Kurven fehlerhaft
waren, und die korrigierte Wiederholung vom 2026-12-20 (P8c, Ordner `p8d_*`). **Es gelten
die Zahlen der Wiederholung.** Die alten stehen daneben.

## Zusammenfassung

- **Die Aufteilung in Feldprognose × (1 + Abweichung) erfüllt die vorab festgelegte Regel
  wieder.** Beim Muster im Feld macht sie 21,3 % [19,6; 23,0] weniger Fehler als das
  gleichförmige Feld und 14,6 % [13,0; 16,2] weniger als die Zonenkarte der früheren
  Saisons. Keine Kultur ist gesichert schlechter. Beim Niveau ist sie nicht gesichert
  schlechter als v2 je Pixel (−0,7 % [−1,8; 0,4]).
- **v2, auf jedem Pixel einzeln gerechnet, ist im Feld nicht mehr besser als die
  Aufteilung.** Muster-MAE +2,1 % [−0,0; 4,2] für die Aufteilung; im fehlerhaften Lauf
  waren es −2,3 % [−4,5; −0,3]. Auch bei der Rangfolge ist der Unterschied nicht mehr
  gesichert (−0,011 [−0,032; 0,011]; vorher −0,054 [−0,077; −0,031]).
- **Je Kultur geht es auseinander.** Beim Muster ist die Aufteilung gesichert besser bei
  Körnermais (+6,5 % [3,1; 10,0]) und Wintergerste (+10,5 % [5,0; 16,1]). Beim
  Winterweizen ist über alle Termine kein Unterschied gesichert, weder beim Muster
  (−0,9 % [−4,0; 1,8]) noch beim Niveau (−0,6 % [−2,5; 1,2]). **Am 15. Juni bleibt v2 je
  Pixel beim Weizen gesichert besser**, beim Niveau um 7,4 % und beim Muster um 8,8 %.
- **Wer die Karte rechnet: weiter v2 je Pixel.** Am 2026-12-19 fiel die Wahl auf v2 je
  Pixel, weil es das Muster besser traf. Dieser Grund hält über alle Fälle nicht mehr. Am
  2026-12-21 wurde neu entschieden: v2 je Pixel bleibt für v3, weil keine Methode gesichert
  besser ist und v2 je Pixel eingebaut und geprüft ist (ADR-0017).
- Überanpassung an einzelne Felder ist nicht zu sehen: Auf Feldern, die das
  Abweichungsmodell nie sah, bleiben +14,2 % [12,6; 15,8] gegen die Zonenkarte.
- Gerechnet wurde nur auf 117 Weizen-Sites. Kulturen unter 10 Testfeldern sind
  berichtet, entscheiden aber nicht.

## Die Regel, vor den vollen Läufen festgelegt

Die Regel wurde am 2026-12-14 committet (95795f3), vor den beiden vollen Läufen vom
2026-12-19, und danach nicht mehr geändert. Sie gilt unverändert auch für die
Wiederholung vom 2026-12-20.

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
- `v2_pixel`: v2 (Fit 2019–2023, 488 Einzelpixel-Sites) auf der eigenen Kurve jedes
  Pixels, für 50 Pixel je Feld und Saison; `pixel_sub` ist `pixel` auf genau diesen
  Pixeln. Im Lauf vom 2026-12-19 war das der ausgelieferte Fit von v2 (Lauf `extra`), in
  der Wiederholung v2s Methode, neu gefittet auf Kontexten mit dem Wissen des
  Prognosetags (`v3_final_asof/base`). Die 203 neuen Felder von v3 sind in keinem der
  beiden.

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

## Was an P8 falsch war und was sich geändert hat

Regel, Sites, Fit- und Testsaisons, Einstellungen und Seeds sind gleich geblieben, und die
918 Testfälle sind dieselben. Geändert haben sich die Kurven und die Referenz:

1. **Aufgefüllte Schritte.** P8 interpolierte jede Pixel- und Feldmittelkurve über die
   ganze Aufzeichnung, bevor sie am Prognosetermin abgeschnitten wurde. Die Schritte
   zwischen der letzten klaren Szene und dem Termin neigten sich dadurch zur nächsten
   Szene danach, und TiRex-2 las sie. Das betraf 393 der 918 Testfälle und den Fit der
   Feldprognose auf den 117 Weizen-Sites. Jetzt bleibt ein Schritt ohne Szene leer.
2. **August.** Szenen ab dem 1. August zählten zur nächsten Saison. Die Wahrheiten von
   Mais, Soja, Rübe, Kartoffel und Grünland kamen im August und September deshalb von den
   falschen Pixeln oder fehlten. Jetzt entscheidet der Kalender der Kultur.
3. **Ausreißer.** Pixel- und Feldmittelkurven waren nicht bereinigt, anders als die
   Punktreihen, auf denen v2 gefittet ist. Jetzt sind sie es je Kurve: der Kontext mit den
   Szenen bis zum Prognosetermin, die Wahrheit mit der ganzen Reihe (ADR-0005).
4. **Ende des Kontexts.** Die Merkmale der Abweichung endeten einen 5-Tage-Schritt vor dem
   Kontext der Feldprognose, wenn der Termin nicht auf dem Raster lag. Jetzt enden beide
   gleich.
5. **Referenz und Feldprognose.** `v2_pixel` ist v2s Methode, neu gefittet auf Kontexten
   mit dem Wissen des Prognosetags. Auch die Feldprognose ist auf solchen Reihen neu
   gefittet. Beide kennen die Codes für Erbse und Ackerbohne, die seit 2023 gelten.

**Welche Korrektur welche Zahl bewegt hat, ist nicht bekannt.** Sie wurden nur zusammen
gerechnet. Auch die Wahrheiten sind andere, die Fehler in LAI sind zwischen den Läufen
also nur ungefähr vergleichbar. Die Testsaisons 2024–2026 wurden wegen dieser Fehler ein
zweites Mal bewertet.

## Ergebnisse

Läufe vom 2026-12-20 auf 112e855: 117 Felder, 918 Testfälle (Feld × Saison ×
Prognosetermin), davon 447 mit Winterweizen. Das Abweichungsmodell sah 601 067 Zeilen aus
501 Feld-Saisons. Gewinn = weniger Fehler als die Referenz, in Klammern das
95-%-Intervall über Felder. „Alt“ ist P8 vom 2026-12-19.

### Die Regel

**Die Aufteilung erfüllt alle drei Bedingungen, wie schon in P8.** Das gilt für den
Vergleich, den die Regel verlangt: gegen das gleichförmige Feld und die Zonenkarte. Ob sie
oder v2 je Pixel die Karte rechnet, entscheidet die Regel nicht.

| Bedingung | Vergleich | Gewinn [95 %] | alt | erfüllt |
|---|---|---|---|---|
| 1 | Muster-MAE gegen `uniform` | **+21,3 %** [19,6; 23,0] | +18,6 % [16,8; 20,3] | ja |
| 2 | Muster-MAE gegen `zone_map` | **+14,6 %** [13,0; 16,2] | +12,9 % [11,1; 14,7] | ja |
| 1, 2 | Kultur gesichert schlechter | keine, auch nicht unter 10 Feldern | keine | ja |
| 3 | MAE gegen `v2_pixel`, gleiche Pixel | −0,7 % [−1,8; 0,4] | −0,8 % [−2,1; 0,5] | ja, nicht gesichert schlechter |

### Fehler je Methode

LAI-Einheiten, jedes Feld wiegt gleich.

| Methode | MAE | alt | Muster-MAE | alt | Rangübereinstimmung | alt |
|---|---:|---:|---:|---:|---:|---:|
| `pixel` | 0,655 | 0,649 | 0,255 | 0,269 | 0,38 | 0,35 |
| `zone_map` | 0,676 | 0,671 | 0,298 | 0,310 | 0,28 | 0,28 |
| `uniform` | 0,711 | 0,702 | 0,330 | 0,335 | – | – |
| `persistence` | 0,709 | 0,708 | 0,352 | 0,368 | 0,30 | 0,27 |
| *auf 50 Pixeln je Feld und Saison:* | | | | | | |
| `pixel_sub` | 0,652 | 0,645 | 0,253 | 0,266 | 0,38 | 0,35 |
| `v2_pixel` | 0,646 | 0,642 | 0,259 | 0,260 | 0,39 | 0,40 |

Auf fünf Zonen gewinnt `pixel` 31,7 % [28,3; 35,0] gegen das gleichförmige Feld und
17,2 % [14,0; 20,3] gegen die Zonenkarte (alt 28,3 und 16,6 %). In der ungleichmäßigen
Hälfte der Fälle (69 Felder) sind es beim Muster 19,1 % [16,5; 21,8] und 15,6 %
[12,9; 18,1] (alt 17,1 und 16,2 %).

Die Zonenkarte wird ungedämpft fortgeschrieben. Ein Teil des MAE-Gewinns kann daher
kommen, dass das Modell seine Ausschläge dämpft. Die Rangübereinstimmung lässt sich so
nicht gewinnen, und auch dort liegt `pixel` vorn: +0,094 [0,079; 0,109] (alt +0,073
[0,059; 0,088]).

`v2_pixel` ist nur auf 50 Pixeln je Feld und Saison gerechnet und nicht direkt gegen
`uniform` und `zone_map` gepaart. Für die Methode, mit der die Karte heute rechnet, gibt es
die Gewinne aus Bedingung 1 und 2 also nicht, nur den Vergleich mit `pixel_sub`.

### Je Kultur, ab 10 Testfeldern

Neu, darunter kursiv der alte Lauf. Die Bedingungen 1 und 2 stehen in den ersten beiden
Wertespalten: Keine Kultur ist dort gesichert schlechter.

| Kultur | Felder | Muster gegen `uniform` | Muster gegen `zone_map` | MAE gegen `v2_pixel` | Muster gegen `v2_pixel` |
|---|---:|---|---|---|---|
| Winterweizen | 117 | +25,2 % [23,0; 27,4] | +17,1 % [15,2; 19,1] | −0,6 % [−2,5; 1,2] | −0,9 % [−4,0; 1,8] |
| *alt* | | *+22,0 % [19,8; 24,2]* | *+14,8 % [12,4; 17,1]* | ***−3,4 %** [−5,8; −0,9]* | ***−7,6 %** [−11,1; −4,5]* |
| Körnermais | 50 | +20,6 % [17,6; 23,4] | +9,4 % [6,4; 12,4] | +0,2 % [−2,3; 2,5] | **+6,5 %** [3,1; 10,0] |
| *alt* | | *+19,0 % [16,1; 21,5]* | *+7,5 % [4,8; 10,2]* | *+1,4 % [−0,5; 3,3]* | *+3,5 % [−0,2; 6,8]* |
| Soja | 25 | +13,4 % [7,6; 18,7] | +10,0 % [6,4; 13,9] | +1,1 % [−0,8; 3,3] | +1,9 % [−3,2; 6,4] |
| *alt* | | *+11,5 % [6,3; 16,2]* | *+8,7 % [4,8; 12,8]* | *+0,4 % [−2,6; 3,6]* | *−1,4 % [−5,7; 2,7]* |
| Silomais | 18 | +12,8 % [3,5; 20,9] | +12,8 % [6,0; 20,2] | −2,4 % [−5,6; 0,7] | +3,8 % [−2,2; 10,0] |
| *alt* | | *+8,4 % [−4,3; 18,4]* | *+13,7 % [6,3; 21,6]* | *+3,2 % [−1,1; 8,2]* | *+1,4 % [−5,0; 7,4]* |
| Wintergerste | 17 | +18,3 % [10,2; 26,1] | +21,1 % [15,3; 26,8] | −3,1 % [−6,6; 0,2] | **+10,5 %** [5,0; 16,1] |
| *alt* | | *+15,4 % [8,4; 22,2]* | *+19,6 % [13,5; 25,4]* | *−3,1 % [−6,6; 0,3]* | *+3,4 % [−1,8; 8,4]* |
| Winterraps | 11 | +16,7 % [4,6; 28,1] | +19,2 % [12,1; 28,1] | −4,5 % [−11,6; 3,9] | −2,7 % [−30,7; 15,9] |
| *alt* | | *+14,9 % [5,3; 24,4]* | *+19,5 % [10,5; 29,9]* | *−3,5 % [−11,2; 3,9]* | *+0,7 % [−11,1; 12,7]* |

Fett in den letzten beiden Spalten: gesicherter Unterschied zu v2 je Pixel. Die übrigen
Kulturen haben 2 bis 6 Testfelder und stehen in `summary.csv`. Auch dort ist keine
gesichert schlechter als das gleichförmige Feld oder die Zonenkarte. Gegen das gleichförmige
Feld ist bei vier von ihnen aber auch kein Gewinn gesichert: Grünland, Sommergetreide, Erbse
und Ackerbohne, Sonnenblume und Ölkürbis.

### Aufteilung gegen v2 je Pixel

| Ausschnitt | Fälle | MAE von `pixel_sub` gegen `v2_pixel` | alt | Muster-MAE | alt |
|---|---:|---|---|---|---|
| alle | 918 | −0,7 % [−1,8; 0,4] | −0,8 % [−2,1; 0,5] | +2,1 % [−0,0; 4,2] | **−2,3 %** [−4,5; −0,3] |
| Winterweizen | 447 | −0,6 % [−2,5; 1,2] | **−3,4 %** [−5,8; −0,9] | −0,9 % [−4,0; 1,8] | **−7,6 %** [−11,1; −4,5] |
| – ab 15. April | 149 | −1,1 % [−3,7; 1,2] | −2,7 % [−5,5; 0,1] | −0,3 % [−3,8; 3,1] | **−8,2 %** [−12,6; −4,2] |
| – ab 15. Mai | 149 | +1,1 % [−2,0; 4,1] | −2,2 % [−6,1; 1,5] | +1,4 % [−2,1; 4,3] | **−5,8 %** [−10,2; −2,0] |
| – ab 15. Juni | 149 | **−7,4 %** [−11,7; −3,4] | **−13,6 %** [−18,7; −8,8] | **−8,8 %** [−14,3; −4,0] | **−13,3 %** [−18,9; −8,3] |
| andere Kulturen | 471 | **−1,4 %** [−2,8; −0,0] | +0,7 % [−0,7; 2,2] | +2,9 % [−0,8; 6,0] | +0,8 % [−1,7; 3,0] |

Plus heißt: die Aufteilung ist besser. Fett: gesicherter Unterschied. Bei den anderen
Kulturen liegt die Obergrenze beim Niveau nur knapp unter null (−0,0005 Prozentpunkte).

- Gepoolt ist beim Muster keine der beiden Methoden gesichert besser; die Untergrenze für
  die Aufteilung liegt knapp unter null.
- Für v2 je Pixel sprechen der Weizen am 15. Juni und das Niveau bei den anderen Kulturen,
  für die Aufteilung das Muster bei Körnermais und Wintergerste. Warum, ist nicht
  untersucht.
- Aufwand: v2 je Pixel braucht TiRex-2 für jeden Pixel statt einmal je Feld, auf einem
  22-ha-Feld 103 s für 1946 Pixel (Tickets P8b und P8c). Die Aufteilung braucht ein
  zweites Modell, dessen Fit auf allen Saisons nicht gelaufen ist.

### Überanpassung

| Prüfung | Ergebnis | alt |
|---|---|---|
| Leave-field-out gegen `zone_map` (Muster) | +14,2 % [12,6; 15,8], fast wie `pixel` (+14,6 %) | +12,7 % [10,9; 14,5] |
| Leave-field-out gegen `pixel` (Muster) | −0,46 % [−0,64; −0,29] | −0,24 % [−0,41; −0,07] |
| 50 statt 1 Pixel je Feld (Muster) | +4,6 % [4,2; 5,1] | +4,0 % [3,5; 4,6] |

Fit gegen Test, Fehler der relativen Abweichung und Gewinn gegen die Zonenkarte auf
denselben Zeilen:

| Modell | Fehler Fit | Fehler Test | Gewinn Fit | Gewinn Test | Gewinn Test, alt |
|---|---:|---:|---|---|---|
| `pixel` (50 Pixel) | 0,133 | 0,142 | +16,7 % [15,1; 18,2] | +13,4 % [12,1; 14,8] | +12,0 % [10,5; 13,7] |
| `pixel_lfo` (Feld nie gesehen) | 0,136 | 0,143 | +14,4 % [12,7; 15,9] | +13,0 % [11,7; 14,5] | +11,8 % [10,2; 13,4] |
| `pixel_1` (1 Pixel) | 0,113 | 0,150 | +30,0 % [27,5; 32,6] | +9,1 % [7,7; 10,5] | +7,7 % [5,8; 9,5] |

- Das Modell hat ein Muster gelernt und nicht seine Felder: Auf Feldern, die es nie
  sah, bleibt der Gewinn gegen die Zonenkarte praktisch gleich.
- Viele Pixel je Feld schaden nicht, sie helfen. Überangepasst ist das Modell mit einem
  Pixel je Feld: Sein Gewinn fällt vom Fit zum Test von 30 auf 9 %.
- Auch `pixel` verliert vom Fit zum Test, von 17 auf 13 %.

Leave-field-out betrifft nur das Abweichungsmodell. Die Feldprognose hat die früheren
Saisons dieser Felder im Fit gesehen, so wie v2 auch.

### Hält das Ergebnis je Saison?

Neu, darunter kursiv der alte Lauf.

| Ausschnitt | Felder | Muster gegen `uniform` | Muster gegen `zone_map` | MAE gegen `v2_pixel` | Muster gegen `v2_pixel` |
|---|---:|---|---|---|---|
| 2024 | 113 | +12,4 % [9,6; 15,0] | +14,8 % [12,3; 17,2] | −1,5 % [−3,1; 0,1] | +1,4 % [−2,3; 4,6] |
| *alt* | | *+11,3 % [8,9; 13,7]* | *+13,8 % [11,1; 16,7]* | *−0,1 % [−1,8; 1,7]* | *−2,5 % [−6,7; 1,2]* |
| 2025 | 113 | +23,1 % [20,8; 25,5] | +13,0 % [10,7; 15,4] | −1,4 % [−3,6; 0,5] | −0,6 % [−4,5; 2,9] |
| *alt* | | *+19,4 % [16,5; 22,0]* | *+10,6 % [7,9; 13,2]* | ***−2,9 %** [−5,4; −0,4]* | ***−4,9 %** [−8,1; −1,7]* |
| 2026 | 80 | +24,5 % [20,9; 27,6] | +18,7 % [16,4; 20,8] | +0,6 % [−1,7; 3,0] | **+6,4 %** [3,1; 9,7] |
| *alt* | | *+21,7 % [18,3; 24,8]* | *+17,4 % [15,0; 19,6]* | *−1,7 % [−4,3; 1,1]* | *−0,3 % [−3,6; 3,3]* |
| ohne die vier Probefelder | 113 | +21,1 % [19,3; 22,9] | +14,5 % [12,9; 16,0] | −0,7 % [−1,9; 0,5] | +2,0 % [−0,1; 4,0] |
| *alt* | | *+18,5 % [16,7; 20,2]* | *+12,9 % [11,0; 14,7]* | *−0,8 % [−2,2; 0,6]* | ***−2,3 %** [−4,3; −0,3]* |

Der Gewinn im Feld gegen das gleichförmige Feld und die Zonenkarte ist in jeder
Testsaison gesichert. Gegen v2 je Pixel ist die Aufteilung beim Muster nur 2026 gesichert
besser, in keiner Saison gesichert schlechter.

### Was das Ergebnis nicht abdeckt

- Nur die 117 Weizen-Sites. Die übrigen Sites sind noch nicht als ganze Schläge
  gelesen (P2); die anderen Kulturen kommen hier nur aus der Fruchtfolge dieser Felder.
- Das ausgelieferte Modell ist auf 203 Feldern mehr gefittet als `v2_pixel` hier. Auf
  Pixeln ist es nicht bewertet.
- Nur die festen Prognosetermine, nicht jeder Tag. Nach einem erkannten Schnitt oder einer
  Ernte zeichnet die App keine Karte; der Backtest rechnet dort weiter.

## Was die Karte rechnet

Die Karte rechnet das ausgelieferte Saisonmodell auf der eigenen Kurve jedes Pixels
(ADR-0017). So hat es der Nutzer am 2026-12-19 nach den Zahlen von P8 entschieden. P8c hielt
vor dem Lauf fest: Ist v2 je Pixel im Feld nicht mehr besser, wird neu entschieden. Das ist
eingetreten, und am 2026-12-21 blieb es bei v2 je Pixel. Auch diese Wahl fiel nach dem Blick
auf 2024–2026; geprüft wird sie an 2027. Die Aufteilung bleibt Kandidat für ein späteres
Release, vor allem für Körnermais und Wintergerste.

Die Modelldatei im Paket hat keinen Abweichungsteil. `scripts/fit_deviation.py` bleibt als
Code des Experiments; erprobt ist es auf vier Feldern, der volle Fit ist nicht gelaufen.

## Reproduzieren

Die Befehle der Wiederholung, aus `data/experiments/p8d/p8d_driver.sh`, Stand 112e855. Die
Reihen unter `data/asof/` schreibt `scripts/rebuild_series.py`; `v3_final_asof/base` ist
v2s Methode auf diesen Reihen (T18 in [v3-experiments.md](v3-experiments.md)). Gerechnet
wurde in zwei Datenordnern: Pixelspeicher und Ausgaben in `rscf-pixel/data`, `asof/` und
`v3_final_asof/` in `rscf-release/data`.

```bash
uv run --extra train --extra forecast python scripts/build_field_means.py \
    --pixels data/pixels/wheat --sites data/asof/wheat --out data/pixel_fields_asof/wheat
uv run --extra train --extra forecast python scripts/crop_backtest.py --device mps \
    --fit-years 2019 2020 2021 2022 2023 \
    --sites data/asof/sites data/pixel_fields_asof/wheat data/asof/extra_legume \
            data/asof/extra_oilseed data/asof/extra_root_crop data/asof/extra_spring_cereal \
    --out-dir data/experiments/p8d_field_model \
    --results-dir data/experiments/p8d_field_model/results --model-out ''
uv run --extra train --extra forecast python scripts/pixel_backtest.py --device mps \
    --pixels data/pixels/wheat --sites data/asof/wheat \
    --field-model data/experiments/p8d_field_model/scored_model.json \
    --v2-model data/experiments/v3_final_asof/base/scored_model.json \
    --out-dir data/experiments/p8d_pixel
uv run python scripts/experiments/pixel_cuts.py data/experiments/p8d_pixel/pixels.csv
```

Der zweite Schritt dauerte 15 Minuten, der dritte 53 (MPS, nacheinander). Die alten Zahlen
stehen in `data/experiments/p8_pixel`. Mit dem heutigen Code kommen sie nicht mehr heraus;
gerechnet wurden sie mit dem Code vor P8c, mit `data/pixel_fields/wheat`, den Reihen ohne `asof/` und
v2s ausgeliefertem Fit (`crop_season_extra/scored_model.json`).
