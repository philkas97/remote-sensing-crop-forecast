# PoC: Subsaisonale Wochenausblicke für österreichische Ackerbauregionen

Stand: 2026-12-02. Branch `poc/austria-s2s`. Hintergrund und Literatur:
[seasonal-weather.md](seasonal-weather.md). Schwesterprojekt für
die AI Weather Quest: Branch `poc/aiwq`.

## Frage

Wie gut lässt sich für eine österreichische Ackerbauregion vorhersagen, ob die Woche
in 1–6 Wochen wärmer, nasser oder trockener als üblich wird? Und was weiß man darüber
ohne ein Wettermodell? Bewertet wird **genau wie in der AI Weather Quest**: fünf
klimatologische Quintile der 20 Vorjahre (100 Stichproben, ±4 Tage), Wochen Mo–So,
RPSS gegen die Gleichverteilung 0,2. Nur die Wahrheit ist eine andere: **SPARTACUS am
Punkt (1 km)** statt ERA5 auf 1,5°. Das ist die Skala, auf der ein Betrieb entscheidet
und aus der das Wetter des Crop-Prognostikers stammt.

## Was gebaut ist

| Datei | Inhalt |
|---|---|
| `sources/subseasonal.py` | EC46 über Open-Meteo: 51 Member täglich, Wochenanomalien; Cache-Schlüssel mit Abrufdatum |
| `subseasonal.py` | Regionen, Quest-Regeln für Punktreihen, RPS, Baselines, Anomalie-Transfer — rein, ohne I/O |
| `scripts/subseasonal_backtest.py` | Baselines auf SPARTACUS, 9 Regionen, Vorlaufwoche 1–6, 2015–2025 |
| `scripts/subseasonal_outlook.py` | Heutiger EC46-Ausblick als Quintil-Wahrscheinlichkeiten; `--archive` speichert den Lauf |
| `tests/test_subseasonal.py` | 9 Tests, ohne Netz |
| `docs/research/data-sources.md` §2.4 | EC46-Endpoint, live verifiziert, mit Fallen |

Regionen (je ein SPARTACUS-Punkt): Marchfeld, Weinviertel, Nordburgenland,
Südoststeiermark, Traun-Enns-Platte, Mostviertel, Waldviertel, Innviertel,
Klagenfurter Becken.

## Ergebnis 1: Ohne Wettermodell weiß man fast nichts

Paired über dieselben Initialisierungen, 95-%-Bootstrap über Donnerstage. Fit
2005–2014, Test 2015–2025, n ≈ 5150 Region-Wochen je Zeile (≈ 570 Donnerstage × 9
Regionen). Volle Tabelle: [subseasonal/baselines.csv](subseasonal/baselines.csv).

Trend = Steigung der Jahresmittel der 20 Klimatologie-Jahre (`annual_slope`).

| Ziel | Woche | Trend | Persistenz + Trend | Persistenz ohne Trend |
|---|---|---|---|---|
| Temperatur (Wochenmittel) | 1 | +0.028 [0.002, 0.058] | **+0.046 [0.016, 0.079]** | +0.024 [0.004, 0.043] |
| | 2 | +0.028 [−0.000, 0.056] | +0.029 | +0.005 [0.001, 0.011] |
| | 3–6 | +0.027 [−0.003, 0.055] | +0.024 … +0.025 | ≈ 0 |
| … nur Sommer (JJA) | 1–6 | **+0.087 [0.02, 0.14]** | +0.087 | +0.001 |
| Niederschlag (Wochensumme) | 1–6 | −0.010 [−0.017, −0.004] | −0.015 … −0.034 | −0.009 … −0.025 |
| Klimat. Wasserbilanz (RR − ET0) | 1–6 | −0.005 [−0.015, 0.004] | −0.005 … −0.020 | −0.002 … −0.017 |

Daraus folgt:

- **Die Erwärmung ist der größte bekannte Teil.** Die 20-Jahres-Klimatologie ist im
  Mittel rund zehn Jahre alt. Wer sie um den Trend der Jahresmittel nach vorne
  schiebt, gewinnt bei der Temperatur in jeder Vorlaufwoche +2,8 %, im Sommer
  +8,7 %. Ein guter Teil von „der Sommer wird heiß“ ist genau das.
- **Persistenz trägt eine Woche, kaum zwei.** Die Temperaturanomalie der letzten
  Woche bringt in Vorlaufwoche 1 (Tag 5–11) +2,4 %, danach nichts. Beim Niederschlag
  und bei der Wasserbilanz schadet sie leicht: Das geschätzte α ist Rauschen.
- **Ein Trend pro Woche ist Rauschen, einer aus Jahresmitteln nicht.** Die erste
  Fassung schätzte die Steigung aus den 100 Stichproben der jeweiligen Woche. Das
  kostete beim Niederschlag 10 % RPSS (und schob Regen unter null) und brachte bei
  der Temperatur nichts. Aus Jahresmitteln geschätzt wird daraus +2,8 %.
- **Niederschlag:** Ohne Wettermodell weiß man nichts. Jeder Skill, den EC46 hier
  zeigt, ist echter Modell-Skill.
- **Die Messlatte für EC46** ist bei der Temperatur „Klimatologie + Trend“
  (+0,028, Sommer +0,087), beim Niederschlag die Klimatologie.

## Ergebnis 2: EC46 live, biasfrei ohne Reforecasts

EC46s Rohwerte sind das Klima eines 36-km-Modells. Ohne Reforecasts lässt sich der
Bias nicht je Vorlaufzeit schätzen, und Open-Meteo hält keine alten Läufe vor (§2.4).
Nutzbar ist die **wöchentliche Ensemble-Mittel-Anomalie gegen das Modellklima**:

- **Temperatur:** SPARTACUS-Klimamittel + Modellanomalie, mit der Streuung der 51
  Member um ihr Mittel. Kein Trend obendrauf: Die Anomalie ist gegen die Reforecasts
  ungefähr derselben 20 Jahre gerechnet und enthält die Erwärmung also schon, soweit
  das Modell sie kennt. Die Referenzperiode bei Open-Meteo ist nicht verifiziert.
- **Niederschlag:** die SPARTACUS-Klimatologie, skaliert um die Anomalie. Die Form
  der Member passt nicht zum Punkt: Additives Verschieben gab bei einer Anomalie von
  −0,1 mm im Marchfeld 0,37/0,37 in den äußeren Quintilen, multiplikatives
  0,04/0,35. Die skalierte Klimatologie gibt bei Anomalie 0 genau 0,2.

Ausblick vom 2.12.2026, Marchfeld (Auszug):

| Woche ab | Vorlauf | Temp.-Anomalie | P(kältestes 20 %) | P(wärmstes 20 %) |
|---|---|---|---|---|
| 7.12. | 5 d | −2,5 °C | 0,67 | 0,02 |
| 14.12. | 12 d | −0,1 °C | 0,12 | 0,18 |
| 21.12. | 19 d | +1,4 °C | 0,08 | 0,43 |
| 28.12. | 26 d | +1,5 °C | 0,10 | 0,39 |

Ob diese Wahrscheinlichkeiten stimmen, weiß noch niemand. Das klärt erst das Archiv.

## Grenzen

- **Kein schlüsselfreier Backtest von EC46.** Open-Meteo hält keine alten Läufe vor.
  Der Backtest läuft deshalb über das S2S-Archiv mit kostenlosem Account (unten,
  ADR-0009) — auf 1,5°, nicht auf den 36 km des Live-Ausblicks.
- Wasserbilanz nur im Backtest: Die API liefert keine ET0-Anomalie.
- Eine Region ist ein Punkt. Für Aussagen über eine Region bräuchte es ein Mittel
  über ihre Ackerflächen (INVEKOS × SPARTACUS-Raster).
- Der Niederschlag ist bei kurzem Vorlauf überdispers, weil die Member-Streuung
  ungenutzt bleibt. Das muss die Kalibrierung am Archiv beheben.

## EC46 bewerten: S2S-Archiv (ADR-0009)

Statt drei Monate eigenes Archiv: ECMWFs S2S-Datenbank hat EC46 so, wie es ausgegeben
wurde, ab 2015. Gebaut, wartet auf den Token:

| Datei | Inhalt |
|---|---|
| `docs/adr/0009-s2s-archive-behind-a-free-account.md` | Die Ausnahme von ADR-0001: nur zur Auswertung |
| `sources/s2s.py` | Request-Schema (ohne Schlüssel verifiziert), Download je Monat und Variablengruppe, GRIB → Tageswerte mit Einheitenprüfung |
| `scripts/s2s_fetch.py` | Alle 574 Donnerstage 2015–2025, Österreich-Ausschnitt, 2 × 132 Requests, setzt fort |
| `scripts/subseasonal_ec46_backtest.py` | EC46 roh, biaskorrigiert und spreizungskalibriert gegen Klimatologie und Trend — gepaart auf denselben Wochen |

Die Biaskorrektur nimmt Modell- und Beobachtungsklima aus den Läufen der **anderen**
Jahre (±21 Tage um dasselbe Datum). Eine Saison korrigiert sich nie selbst, und die
Reforecasts sind nicht nötig. Die Kennzahl, die zählt: `ec46_cal_vs_trend`, der
Gewinn über das, was die Beobachtungen allein schon wissen.

## Ergebnis: EC46 gegen SPARTACUS, 2015–2025 (`subseasonal/ec46.csv`)

570 Donnerstagsläufe × 9 Regionen, RPSS auf Quintilen; Intervalle: 95 %-Bootstrap über
Läufe (alle Regionen eines Laufs zusammen gezogen). Vorlaufwoche 1 = Tage 4–10.
**Gewinn über Trend** = `ec46_cal` gepaart gegen die Trend-Klimatologie, also was
EC46 über die Beobachtungen allein hinaus weiß.

| Woche | tm ganzjährig | tm Sommer (JJA) | rr ganzjährig | rr Sommer |
|---|---|---|---|---|
| 1 | **+0,49** [0,44; 0,53] | **+0,46** [0,38; 0,53] | **+0,15** [0,12; 0,18] | **+0,11** [0,05; 0,17] |
| 2 | **+0,11** [0,06; 0,16] | +0,06 [−0,04; 0,14] | **+0,03** [0,02; 0,05] | +0,04 [0,00; 0,08] |
| 3 | +0,03 [0,00; 0,07] | −0,02 [−0,10; 0,05] | **+0,03** [0,01; 0,04] | +0,02 [−0,02; 0,05] |
| 4 | +0,02 [−0,01; 0,06] | −0,01 [−0,07; 0,05] | +0,01 [0,00; 0,03] | 0,00 [−0,03; 0,03] |
| 5 | +0,02 [−0,02; 0,05] | −0,02 [−0,09; 0,04] | +0,01 [0,00; 0,03] | +0,01 [−0,02; 0,04] |
| 6 | +0,03 [−0,01; 0,06] | +0,01 [−0,05; 0,07] | 0,00 [−0,01; 0,02] | −0,01 [−0,04; 0,02] |

- **Roh ist EC46 schlechter als Klimatologie** ab Woche 2 (tm −0,11 bis −0,27): Bias
  und zu enge Streuung einer 1,5°-Zelle gegenüber einem 1-km-Punkt. Die
  Biaskorrektur (andere Jahre, ±21 Tage) ist Pflicht; die Spreizungskalibrierung
  bringt darüber nichts (`ec46_cal` ≈ `ec46`).
- **Temperatur:** echte Information bis Woche 2, ganzjährig schwach bis Woche 3.
  Im Frühjahr am stärksten (Woche 2 +0,18, Woche 3 +0,08), im **Sommer ab Woche 3
  nichts über den Trend hinaus**: Der Trend allein schafft dort +0,08 bis +0,09, und
  die biaskorrigierten EC46-Läufe nur ungefähr dasselbe.
- **Niederschlag:** Woche 1 deutlich, Wochen 2–3 klein, aber signifikant (+0,03).
- Bis Mai 2015 lief EC46 nur 32 Tage; die Wochen 5–6 fehlen für Januar bis April 2015.
- Viele Zellen getestet: einzelne knapp signifikante Werte nicht überbewerten.

**Was daraus folgt:** Die naheliegende Verbesserung ist, die EC46-Anomalie auf die
Trend-Klimatologie zu setzen, statt auf das Klima der anderen Jahre. Derzeit wird
die Erwärmung in der Biaskorrektur zum Teil herausgemittelt. Das ist die erste
Nachbearbeitung, die gegen genau diese Tabelle antreten muss.

## Ergebnis: Nachbearbeitung, Schritte 1 und 3 (`subseasonal/postprocess.csv`)

Fall-Tabelle `scripts/subseasonal_cases.py` (60 876 Fälle: 570 Läufe × 9 Regionen ×
6 Wochen × 2 Größen), alle Prädiktoren als Normal-Scores in der Klimatologie der
Woche (`subseasonal_calibration.py`). Fitten und Bewerten in
`scripts/subseasonal_postprocess.py`: Leave-one-year-out, Regionen gepoolt, je
Saison. RPSS gepaart gegen `ec46_cal`, Sommer (JJA), Temperatur:

| Woche | Trend allein | EC46 als N(μ,σ) | **Mischung EC46/Trend** | Anker (Trend + EC46, Regression) | Linear (+ Beobachtung) | Nur Beobachtung |
|---|---|---|---|---|---|---|
| 2 | −0,06 | +0,01 | **+0,02** [−0,01; 0,05] | −0,01 | −0,05 | −0,10 |
| 3 | +0,02 | +0,02 | **+0,03** [−0,02; 0,07] | +0,01 | −0,03 | −0,02 |
| 4 | +0,01 | 0,00 | +0,01 [−0,04; 0,05] | 0,00 | −0,05 | −0,03 |
| 5 | +0,02 | +0,01 | **+0,02** [−0,03; 0,06] | +0,01 | −0,03 | −0,01 |

Ganzjährig liegen alle Varianten innerhalb ±0,01 von `ec46_cal` oder darunter;
einziger gesicherter Gewinn: Niederschlag Woche 1, Mischung +0,02 [0,003; 0,04].
Gradient Boosting (erster Lauf, alle Saisonen gepoolt) verliert 0,03–0,05 ab Woche 2.

- **Schritt 1 (EC46-Anomalie auf den Trend) bringt nichts Messbares.** Die
  Biaskorrektur mit dem Beobachtungsklima 2015–2025 enthält die Erwärmung schon.
- **Der robuste Gewinn ist klein und nur im Sommer:** eine Mischung aus EC46 und
  Trend mit *einem* Gewicht je Woche und Saison. Gelerntes Gewicht im Sommer ab
  Woche 3: 0,35–0,45 auf EC46 (Winter 0,8): EC46 ist im Sommer zu selbstsicher.
  +0,02 bis +0,03, aber kein Intervall schließt 0 aus — elf Jahre reichen nicht.
- **Beobachtete Prädiktoren schaden** (letzte Woche, 30 Tage Temperatur und Regen,
  60 Tage Wasserbilanz als Bodenfeuchte-Ersatz), je mehr, desto mehr — bis −0,08
  bei Temperatur Woche 5–6. Keine Überanpassung im üblichen Sinn (7 Koeffizienten,
  ~1 100 Fälle je Saison), sondern Jahressignal: Über Jahre korreliert ein warmer
  Vormonat positiv mit der Zielwoche (warme Jahre), innerhalb eines Jahres negativ
  (r ≈ −0,09, Rückkehr zum Mittel). Ein Fit auf zehn Jahren lernt das Erste und
  scheitert am elften. Stärkere Schrumpfung (Ridge 30–3000) hilft nicht.
- **Bodenfeuchte-Hypothese:** Nach trockenen 60 Tagen (Wasserbilanz < −1 σ) sind die
  Sommerwochen 1–2 wärmer (z +0,56 statt +0,40) — EC46 hat das aber schon
  (Rest ≈ 0). In Woche 4–6 ist EC46 nach Trockenheit eher *zu warm* (Rest −0,14 bis
  −0,19, ~250 Fälle aus ~28 Läufen): ein Hinweis, kein Befund.
- Fazit für Schritt 3: Was die Beobachtungen beim Start wissen, steckt im
  Anfangszustand von EC46. ML auf diesen Prädiktoren hat mit elf Jahren nichts zu holen;
  mehr Trainingsjahre (Reforecasts, Schritt 2) und unabhängige Modelle (Schritt 4)
  sind die verbleibenden Hebel.

### 14-Tagesmittel, Österreich-Mittel (`subseasonal/postprocess_fortnights.csv`)

`subseasonal_cases.py --fortnights --austria-mean`, bewertet nur auf den neun Punkten
(`subseasonal_postprocess.py --regions …`). **Mischung EC46/Trend gepaart gegen den
Trend** — also was EC46, robust eingemischt, über die Beobachtungen hinaus weiß:

| Periode | tm ganzjährig | tm Sommer | rr ganzjährig |
|---|---|---|---|
| Woche 2 | **+0,12** [0,09; 0,16] | **+0,08** [0,01; 0,15] | **+0,03** [0,01; 0,05] |
| Woche 3 | **+0,04** [0,01; 0,06] | +0,01 [−0,02; 0,04] | **+0,02** [0,00; 0,03] |
| **Wochen 3–4** | **+0,04** [0,01; 0,07] | +0,02 [−0,01; 0,06] | **+0,01** [0,00; 0,02] |
| Woche 4 | +0,02 [−0,01; 0,04] | 0,00 | +0,01 |
| Wochen 5–6 | +0,02 [−0,01; 0,05] | +0,02 [−0,01; 0,06] | 0,00 |

- **Erster gesicherter Gewinn über den Trend ab Woche 3:** Temperatur, ganzjährig,
  Woche 3 und das Mittel der Wochen 3–4 (RPSS gegen Klimatologie 0,074 statt 0,061
  bzw. 0,042 für die Einzelwochen). `ec46_cal` allein schafft das nicht
  (`ec46_cal_vs_trend` Woche 3: +0,033 [−0,004; 0,072]); die Mischung nimmt EC46 im
  Sommer zurück, wo es zu selbstsicher ist, und verliert dadurch nichts.
- Im Sommer bleibt ab Woche 3 nichts Gesichertes über den Trend.
- **Räumlich mitteln hilft nicht:** Jeder Punkt mit der Vorhersage aller neun
  Zellen statt seiner eigenen: gleich gut. Das Österreich-Mittel als eigenes Ziel ist
  gegen seine eigene Klimatologie nicht besser vorhersagbar als ein Punkt.

### Weniger Parameter, bessere Referenz: `blend40` (2026-12-04)

Gleiche Fälle und Bewertung wie oben, nur die neun Punkte
(`subseasonal/postprocess_fortnights.csv`). Drei Änderungen, jede für sich geprüft:

1. **Ein Mischgewicht pro Vorlaufzeit statt eines pro Saison** (`blend_one`). Mit nur
   elf Jahren ist das Saisongewicht Rauschen; das gemeinsame Gewicht ist in jeder Woche
   besser als das saisonale.
2. **Trend aus 40 statt 20 Jahren Jahresmitteln** (`f_trend40`,
   `annual_slope(..., window=40)`). Die Trend-Referenz selbst gewinnt gegen die alte
   +0,008 bis +0,014 (Temperatur, jede Woche gesichert). 30 Jahre liegen dazwischen.
   Ein saisonaler Trend (±45 Tage um das Zieldatum) ist schlechter: wieder Rauschen.
3. **Niederschlag gegen Klimatologie ohne Trend mischen.** Jeder Trend ist beim Regen
   schlechter als keiner (RPSS −0,004 bis −0,011 gegen die Klimatologie).

`blend40` = 1 + 2 + 3. RPSS gegen Klimatologie, Temperatur:

| Periode | `trend` | `ec46_cal` | `blend` (alt) | **`blend40`** | `blend40` − `ec46_cal` | `blend40` − `ec46_cal` Sommer |
|---|---|---|---|---|---|---|
| Woche 2 | 0,027 | 0,138 | 0,146 | **0,148** | +0,013 [0,000; 0,025] | +0,022 [−0,001; 0,043] |
| Woche 3 | 0,024 | 0,056 | 0,061 | **0,069** | +0,014 [−0,002; 0,030] | **+0,038** [0,009; 0,064] |
| Wochen 3–4 | 0,035 | 0,068 | 0,074 | **0,085** | +0,018 [0,000; 0,037] | **+0,036** [0,004; 0,067] |
| Woche 4 | 0,023 | 0,043 | 0,042 | **0,055** | +0,012 [−0,004; 0,028] | +0,022 [−0,011; 0,051] |
| Woche 5 | 0,025 | 0,043 | 0,043 | **0,051** | +0,009 [−0,008; 0,026] | **+0,033** [0,001; 0,060] |
| Wochen 5–6 | 0,038 | 0,069 | 0,060 | **0,072** | +0,003 | +0,025 |
| Woche 6 | 0,027 | 0,053 | 0,041 | **0,052** | 0,000 | +0,016 |

- Gegen den (alten) Trend ist `blend40` jetzt in **jeder** Woche 3–6 gesichert besser
  (Woche 3 +0,046 [0,024; 0,069], Wochen 3–4 +0,052 [0,027; 0,075], Woche 6 +0,026
  [0,002; 0,049]).
- Gegen `ec46_cal` gewinnt es vor allem im Sommer: EC46 ist dort zu selbstsicher, die
  Mischung nimmt das zurück.
- Niederschlag: `blend40` ist die einzige Variante ohne negativen RPSS in irgendeiner
  Woche (Wochen 3–6: +0,001 bis +0,010 gegen Klimatologie) — wenig, aber ehrlich.

Ebenfalls geprüft, **ohne Gewinn**:

- Gewicht abhängig vom Signal-Rausch-Verhältnis des Ensembles, von der MJO-Amplitude
  (BoM-RMM) oder von der Stärke der NAO/AO beim Start.
- Breitere EC46-Streuung (×1,25, ×1,5): schlechter.
- Ein „Lagged Ensemble“ mit dem Lauf der Vorwoche: das Vorwochen-Ensemble bekommt ab
  Woche 4 das gleiche Gewicht wie das aktuelle, aber der Gewinn bleibt bei +0,005
  (nicht gesichert). 50 Mitglieder sind schon genug.
- Trend über die globale Mitteltemperatur (GISTEMP, kausal quadratisch geglättet, lokale
  Jahres- oder Saisonmittel seit 1961 darauf regressiert) oder quadratisch in der Zeit:
  als Referenz allein ±0,005 gegen `trend40`, in der Mischung ±0,003. Die 40-Jahres-Gerade
  ist so gut wie jede dieser Varianten.
- EC46-Signal vom Österreich-Mittel statt vom Punkt (oder beides gemittelt): ±0,002,
  beim Niederschlag ab Woche 4 leicht schlechter. Das Ensemblemittel aus 51 Mitgliedern
  ist am Punkt nicht verrauscht genug, dass räumliches Mitteln hilft.
- EMOS N(a + b·EC46 + c·Trend, exp(g₀ + g₁ log Streuung)) mit **einem** Parametersatz
  je Vorlaufzeit (Saisonen gepoolt), über Likelihood oder direkt über den RPS angepasst:
  Temperatur in jeder Woche **gesichert schlechter** als `blend40` (−0,006 bis −0,015,
  Sommer bis −0,015), Niederschlag ±0,004. Die Mischung zweier Verteilungen ist hier die
  bessere Form als eine verschobene, verengte Normalverteilung. Der Trend-Koeffizient
  wird neben EC46 negativ (−0,3): EC46 hat die Erwärmung schon im eigenen Lauf
  (Anfangszustand, Antrieb), ein voller Trend obendrauf zählte sie doppelt. In der
  Mischung stört das nicht, weil dort die Komponenten nicht addiert werden.

**Gelegenheitsfenster.** Die Mischung nützt nicht überall gleich viel. Steht die
NAO (7-Tage-Mittel der CPC-Tageswerte vor dem Start) bei |NAO| ≥ 1, bringt sie in den
Wochen 5–6 +0,079 [0,025; 0,137] über den Trend, sonst +0,018 [−0,011; 0,050]. Mit AO
ist es genauso (Woche 4: +0,052 gegen +0,014). Eine eigene Gewichtung lohnt sich dafür
nicht, wohl aber eine **Vertrauensanzeige** im Ausblick. Mit den 20 Reforecast-Jahren
lässt sich das belastbar prüfen. Erste Probe an den Rückvorhersagen der Modelljahre
2015–2016 (20 × 2 Jahre Starts, 11 Mitglieder): Bei |NAO| ≥ 1 ist das beste
Temperatur-Mischgewicht etwa doppelt so hoch (0,40–0,55 statt 0,10–0,25, Wochen 3, 3–4,
5–6); AO uneinheitlich, beim Niederschlag nichts. Vorläufig, bis alle Monate da sind.

### Schritt 5: Hitzetage, Frosttage, Wasserbilanz (`subseasonal/impacts.csv`)

Kein neues Modell, keine neuen Daten: jede der 100 Klimatologie-Wochen, aus denen die
Quintile stammen, hat auch ihre Zahl der Tage mit TX ≥ 30 °C, mit TN < 0 °C und ihre
klimatische Wasserbilanz (RR − Hargreaves-ET0). Die Wochenvorhersage ist eine Dichte
p(z) auf der Normal-Score-Skala; jede Klimawoche wird mit p(zᵢ)/φ(zᵢ) gewichtet, die
gewichtete Verteilung der Zählungen ist die Vorhersage
(`scripts/subseasonal_impacts.py`). Für die Wasserbilanz werden Temperatur- und
Regenvorhersage als unabhängig multipliziert. Bewertet: RPS über 0 / 1–2 / 3–4 / 5–7
Tage pro Woche (0 / 1–3 / 4–7 / 8–14 pro 14 Tage), nur wo mindestens 10 % der
Klimawochen einen solchen Tag haben; die Wasserbilanz über Quintile.

**Hitzetage, Sommer** — RPSS:

| Periode | `trend40` / Klima | `blend40` / Klima | `blend40` / `trend40` |
|---|---|---|---|
| Woche 3 | +0,047 | **+0,081** [0,019; 0,132] | +0,036 [−0,004; 0,072] |
| Wochen 3–4 | +0,081 | **+0,126** [0,060; 0,186] | **+0,049** [0,009; 0,088] |
| Woche 4 | +0,049 | +0,064 [0,009; 0,113] | +0,016 |
| Woche 5 | +0,048 | +0,068 [0,011; 0,113] | +0,021 |
| Wochen 5–6 | +0,084 | **+0,116** [0,051; 0,172] | +0,034 [−0,002; 0,067] |
| Woche 6 | +0,052 | +0,079 [0,018; 0,130] | +0,028 |

- Hitzetage sind **die am besten vorhersagbare Wirkungsgröße**: in jeder Woche gesichert
  über der Klimatologie, schon der Trend allein bringt +0,05 bis +0,08. Für 14-Tagesmittel
  ist `blend40` auch gegen den Trend gesichert besser (Wochen 3–4).
- `blend40` und das unkalibrierte `ec46` liegen hier gleichauf (Differenz ±0,01);
  `blend40` hat die engeren Intervalle.
- **Spätfrost** (TN < 0 °C, Frühling): nur Wochen 1–2 (+0,27, +0,11), ab Woche 3 nichts.
- **Wasserbilanz:** ab Woche 3 kein Gewinn gegen die Klimatologie (±0,005). `blend40`
  ist aber in jeder Woche gesichert besser als `ec46` allein (+0,02 bis +0,03), das ab
  Woche 3 negativ ist. Die Temperatur trägt zur Wasserbilanz nichts bei
  (`blend40` gegen nur Regen: 0).

Für einen Ausblick heißt das: Hitzetage für die Wochen 3–6 als Wahrscheinlichkeit zeigen,
Wasserbilanz und Frost ab Woche 3 als Klimatologie.

### Schritt 2, vorläufig: Probe an 20 Jahren Rückvorhersagen (2026-12-05)

24 von 132 Monaten Rückvorhersagen (Modellstarts 2015-01 bis 2016-12, je 20 Jahre
zurück, 5 bzw. 11 Mitglieder; `subseasonal_reforecast_cases.py`). Dasselbe Rezept wie
`blend40`, Gewicht je Vorlaufzeit aus den anderen Rückvorhersagejahren, auf den
Rückvorhersagen selbst bewertet (1995–2015):

| Temperatur, `blend` / Trend | ganzjährig | Winter | Frühling | Sommer | Herbst |
|---|---|---|---|---|---|
| Woche 3 | +0,013 [0,006; 0,020] | **+0,047** [0,033; 0,061] | +0,007 | +0,001 | +0,001 |
| Wochen 3–4 | +0,012 [0,005; 0,019] | **+0,047** [0,031; 0,062] | +0,005 | −0,002 | −0,001 |
| Wochen 5–6 | +0,009 [0,002; 0,015] | **+0,026** [0,013; 0,038] | +0,025 [0,008; 0,042] | −0,005 | +0,001 |

- **Über 20 Jahre trägt EC46 ab Woche 3 vor allem im Winter.** Im Sommer ist die
  Temperatur ab Woche 3 Trend plus Rauschen. Dass `blend40` auf den Echtzeitläufen im
  Sommer gegen `ec46_cal` gewinnt, passt dazu: Es gewinnt, weil es EC46 zum Trend hin
  zurücknimmt.
- Niederschlag: ab Woche 3 nichts (±0,001), das beste Gewicht ist 0.
- Die Rückvorhersagen verlangen nur halb so viel Gewicht wie die Echtzeitläufe (0,3
  statt 0,6 ab Woche 3), bei gleicher Saisonform: hoch im Winter, niedrig im Sommer
  (11 statt 51 Mitglieder, ältere Anfangszustände). Diese Saisonform als Faktor auf das
  Echtzeit-Gewicht zu legen, bringt nichts (±0,01, teils schlechter).
- Auf den Rückvorhersagen trainierte Arme (`subseasonal_reforecast_eval.py`) liegen auf
  den Echtzeitläufen 2015–2016 noch unter `blend40`; 2015–2016 waren für EC46 im Sommer
  ungewöhnlich gute Jahre (Korrelation Woche 3 0,40 gegen 0,10–0,16 in den
  Rückvorhersagen). Urteil, wenn alle 132 Monate da sind.
- **Stand 48 Monate (Modelljahre 2015–2018), fairer Vergleich:** dasselbe
  `blend40`-Gewicht (aus allen anderen Echtzeitjahren), nur die EC46-Komponente einmal
  über die Bias-Korrektur der anderen Jahre, einmal über das Modellklima der
  Rückvorhersagen (±7 Tage, 20 Jahre) kalibriert. Temperatur: +0,002 bis +0,025
  (Wochen 3–4 +0,019 [−0,012; 0,047]), Niederschlag −0,004 bis −0,013, nichts gesichert.
  Das Modellklima ist damit mindestens gleichwertig und dabei streng operationell: Es
  braucht keine anderen Echtzeitjahre. Die auf den Rückvorhersagen trainierten
  Regressionen (`rf_emos_hc`, mit Beobachtungen `rf_emos_obs_hc`) und die
  Gradient-Boosting-Variante (`rf_gbm_hc`, −0,04 bis −0,10) bleiben darunter.

### Schritt 2, vollständig: alle 132 Monate (2026-12-11, `subseasonal/reforecast.csv`)

Alle Rückvorhersagen (Modellstarts 2015–2025, je 20 Jahre zurück; 1,54 Mio.
Hindcast-Zeilen), bewertet auf allen Echtzeitläufen 2015–2025 (neun Punkte, ohne GBM).
Temperatur, jeweils gegen `blend40`:

| Arm | Woche 3, ganzjährig | Wochen 3–4, ganzjährig | Wochen 3–4, Winter | Wochen 3–4, Sommer |
|---|---|---|---|---|
| `rf_gauss` (Modellklima, ungefittet) | −0,024 [−0,044; −0,003] | −0,024 [−0,045; −0,003] | −0,042 [−0,086; 0,002] | −0,009 |
| `rf_blend_rt` (wie `blend40`, Modellklima statt Bias-Korrektur) | −0,019 [−0,037; −0,001] | −0,018 [−0,037; 0,001] | **−0,037** [−0,069; −0,008] | −0,001 |
| `rf_blend_hc` (Gewicht aus Hindcasts) | −0,024 [−0,047; −0,004] | −0,022 [−0,043; −0,001] | −0,040 [−0,079; −0,005] | −0,007 |
| `rf_emos_hc` (Regression auf Hindcasts) | −0,018 [−0,037; −0,002] | −0,014 [−0,033; 0,005] | −0,006 | +0,003 |

- **Die Reforecasts schlagen `blend40` nicht.** Ganzjährig verlieren alle Arme
  0,01–0,03, der Verlust liegt im Winter. Im Sommer liegen alle in Woche 3 und
  Wochen 3–4 innerhalb von ±0,01 um `blend40`, ohne gesicherten Unterschied.
- Der Kern ist die Kalibrierung: Das Modellklima der Rückvorhersagen (11 Mitglieder,
  ±1 Modelldatum, 20 Vorjahre) kalibriert EC46 schlechter als die Bias-Korrektur aus
  den anderen Echtzeitjahren (`rf_gauss` gegen `ec46_cal`, Wochen 3–4: ganzjährig
  −0,010, Winter −0,029, Sommer +0,025, nichts gesichert). Mit 20-mal mehr
  Trainingsfällen holen die Regressionen auf (`rf_emos_hc` ist der beste Arm), aber
  nicht über `blend40` hinaus.
- **Der vorläufige Vorteil aus 48 Monaten (+0,02 bis +0,05) war Glück der Jahre
  2015–2018** und kehrt sich mit allen elf Jahren um.
- Niederschlag: ab Woche 2 liegen alle Arme unter `blend40` (bis zu −0,02), keiner darüber.
- Was bleibt: `rf_*` ist streng operationell (braucht keine anderen Echtzeitjahre),
  `blend40` ist es nur, weil der Trend in der Differenz Modell minus Beobachtung
  herausfällt. Für einen Live-Betrieb ohne Archiv ist `rf_emos_hc` die Rückfalloption,
  bei etwa 0,014 weniger Skill.

### Schritt 4: Mehrmodell (2026-12-06)

NCEP CFSv2 (Donnerstag 00 UTC, alle 132 Monate 2015–2025; 44 Tage, also ohne Woche 6),
gleich bias-korrigiert wie EC46. Auf den Zeilen, wo beide Läufe da sind
(`subseasonal/postprocess_ncep.csv`, Arme `mme_blend40` und `mme_mix`, Referenz
`blend40`):

| Temperatur | `blend40` / Klima | Multi-Modell gleichgewichtet / `blend40` | freie Mischung / `blend40` |
|---|---|---|---|
| Woche 3 | 0,069 | 0,000 [−0,012; 0,011] | 0,000 [−0,006; 0,005] |
| Wochen 3–4 | 0,085 | −0,001 [−0,011; 0,009] | −0,002 [−0,006; 0,003] |
| Wochen 3–4, Sommer | 0,163 | −0,018 [−0,039; 0,001] | **−0,011** [−0,020; −0,003] |
| Woche 2, Sommer | 0,161 | **−0,033** [−0,065; −0,004] | **−0,014** [−0,026; −0,001] |

- Gleichgewichtet: Mittel der korrigierten Mittel, Streuung gepoolt (innerhalb plus
  zwischen den Modellen), dann gemischt wie `blend40`.
- Frei: w₁·EC46 + w₂·NCEP + (1 − w₁ − w₂)·Referenz, Gewichte je Vorlaufzeit aus den
  anderen Jahren. NCEP bekommt 0–0,2, EC46 0,4–0,8.
- Niederschlag: ±0,003, nirgends gesichert.

NCEP trägt für Österreich nichts bei, was EC46 nicht schon hat; im Sommer schadet es.

**Alle vier Modelle** (dazu CNRM ab Oktober 2015, 514 Läufe, und ECCC ab 2016, 521 Läufe,
bis Woche 4; `s2s_fetch.py --origins cnrm eccc --combined --per-year`: ein Auftrag pro
Jahr, weil die ECDS-Warteschlange pro Auftrag Stunden kostet;
`subseasonal/postprocess_mm.csv`), Temperatur gegen `blend40`:

| | gleichgewichtet, 4 Modelle | freie Mischung, 4 Modelle |
|---|---|---|
| Woche 3 | **−0,015** [−0,028; −0,002] | −0,002 [−0,009; 0,005] |
| Wochen 3–4 | **−0,016** [−0,028; −0,004] | −0,004 [−0,011; 0,001] |
| Wochen 3–4, Sommer | **−0,047** [−0,079; −0,016] | **−0,018** [−0,030; −0,004] |

Paarweise mit EC46 (Gewichte auf 0,1 genau) bekommen CNRM und ECCC bei der Temperatur in
jedem Testjahr das Gewicht **0**. Beim Niederschlag ist eine Zelle gesichert positiv
(EC46 + ECCC gleichgewichtet, Winter, Wochen 3–4: +0,013 [0,005; 0,022]); bei rund
hundert geprüften Zellen ist das zu erwarten und kein Befund.

**Schritt 4 ist damit abgeschlossen: Für Österreich ist EC46 allein das beste Modell;
jede Mischung mit NCEP, CNRM oder ECCC ist gleich gut oder schlechter.** Das deckt sich
damit, dass ECMWF in den S2S-Vergleichen für Europa vorn liegt; die Modelle sind sich
ähnlich genug, dass das schwächere Mitglied mehr Rauschen als Information bringt.

## Nächste Schritte

1. ~~EC46 bewerten~~ — erledigt 2026-12-03, Tabelle oben.
2. ~~Schritte 1 und 3~~ — erledigt 2026-12-03, kein gesicherter Gewinn (oben).
3. ~~Schritt 4, Mehrmodell~~ — erledigt 2026-12-06: kein Gewinn, EC46 allein ist am
   besten (oben).
4. ~~Schritt 2, Reforecasts~~ — erledigt 2026-12-11: kein Gewinn über `blend40`, im
   Winter gesichert schlechter (oben).
5. ~~Schritt 5, Wirkungsgrößen~~ — erledigt 2026-12-04: Hitzetage vorhersagbar, Frost
   und Wasserbilanz ab Woche 3 nicht (oben).
6. Prüfen, ob die am Archiv (1,5°) gefittete Korrektur auf den Live-Ausblick
   (Open-Meteo, 36 km) übertragbar ist — Live-Läufe archivieren und gegenrechnen.
7. Verbindung zum Crop-Projekt: EC46-Wochen als bekannte Zukunfts-Kovariate für die
   späten Prognosetermine (Weizen 15.6. → 31.7. = 46 Tage). Erst das Oracle-Experiment
   aus `seasonal-weather.md` §6.

## Reproduzieren

```bash
uv run pytest tests/test_subseasonal.py
uv run python scripts/subseasonal_backtest.py        # ~3 min, SPARTACUS gecacht
uv run python scripts/subseasonal_outlook.py --archive
uv run --extra s2s python scripts/s2s_fetch.py                  # Token nötig, ~8 h Warteschlange
uv run --extra s2s python scripts/subseasonal_ec46_backtest.py   # erster Lauf ~10 min (GRIB)
uv run --extra s2s python scripts/subseasonal_cases.py           # ~4 min
uv run --extra train python scripts/subseasonal_postprocess.py  # ~3 min, alle Kerne (GBM)
# blend40 und Wirkungsgrößen (neun Punkte, 14-Tagesmittel)
P="Marchfeld Weinviertel Nordburgenland Südoststeiermark Traun-Enns-Platte Mostviertel Waldviertel Innviertel"
uv run --extra s2s python scripts/subseasonal_cases.py --fortnights --austria-mean --out data/subseasonal/cases_ext.pkl
uv run --extra train python scripts/subseasonal_postprocess.py --cases data/subseasonal/cases_ext.pkl --no-gbm \
    --regions $P "Klagenfurter Becken" --out docs/research/subseasonal/postprocess_fortnights.csv
uv run python scripts/subseasonal_impacts.py                     # Hitze, Frost, Wasserbilanz
# Mehrmodell (NCEP, CNRM, ECCC)
uv run --extra s2s python scripts/s2s_fetch.py --origins ncep --combined
uv run --extra s2s python scripts/s2s_fetch.py --origins cnrm eccc --combined --per-year
uv run --extra s2s python scripts/subseasonal_cases.py --origins ecmwf ncep cnrm eccc --fortnights \
    --austria-mean --out data/subseasonal/cases_mm.pkl                      # ~40 min erstes Dekodieren
uv run --extra train python scripts/subseasonal_postprocess.py --cases data/subseasonal/cases_mm.pkl \
    --no-gbm --regions $P "Klagenfurter Becken" --out docs/research/subseasonal/postprocess_mm.csv
# Reforecasts (Schritt 2)
uv run --extra s2s python scripts/s2s_fetch.py --reforecasts --combined
uv run --extra s2s python scripts/subseasonal_reforecast_cases.py
uv run --extra train python scripts/subseasonal_reforecast_eval.py
```
