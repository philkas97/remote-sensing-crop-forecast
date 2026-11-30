# Zielvariable Ertrag: was es öffentlich gibt und was nicht

Recherchiert und live verifiziert am 2026-08-23. Ergänzt
[data-sources.md](data-sources.md), das die vier Datendomänen der Eingangsseite
beschreibt — hier geht es um die *Ausgangs*seite.

## Kurzfassung

**Punktgenaue Ertragsdaten gibt es öffentlich nicht.** Es gibt sie überhaupt nur in
zwei Formen, und beide sind verschlossen:

- **Mähdrescher-Ertragskarten** (10–30 m Auflösung, genau das, was wir bräuchten)
  liegen bei den Betrieben und in den Plattformen der Landtechnikhersteller
  (John Deere Operations Center, Claas Telematics, 365FarmNet). Kein offener Zugang,
  und selbst mit Betriebszustimmung sind es Einzelbetriebe, keine Stichprobe.
- **AMA-Ertragserhebung / Erntereferenten**: die Rohdaten, aus denen Statistik
  Austria die Hektarerträge rechnet. Nicht veröffentlicht, nur aggregiert.

Was es öffentlich gibt, ist **regional aggregiert**: Ertrag pro Kultur, pro Jahr, pro
Bundesland. Das ist eine echte, maschinenlesbare Zielvariable — nur eben auf NUTS-2
statt auf 10 m. Der ganze Ansatz hängt daran, diese Auflösungslücke als Methode zu
behandeln statt als Hindernis.

## Verifizierte Quellen

### 1. Eurostat `apro_cpshr` — NUTS-2, maschinenlesbar (gewählt)

Crop production in EU standard humidity by NUTS 2 region.

```
GET https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/apro_cpshr
    ?format=JSON&lang=EN&geo=AT12&time=2023
```

Antwort ist JSON-stat 2.0. **Falle:** die Dimension `strucpro` enthält zwar
`YLD_HUMD_EU_T_HA` (Ertrag t/ha), aber für Österreich ist diese Zelle *leer*.
Vorhanden sind `AR_THS_HA` (Fläche, 1000 ha) und `HPRD_HUMD_EU_THS_T` (Ernte,
1000 t). Der Ertrag ist daraus zu rechnen:

```
ertrag_t_ha = HPRD_HUMD_EU_THS_T / AR_THS_HA
```

Verifiziert für AT12 (Niederösterreich), 2023: 28 Kulturen mit Fläche *und* Ernte,
darunter alle für uns relevanten.

| Eurostat-Code | Kultur | AT12 2023 |
|---|---|---|
| `C1111` | Winterweichweizen inkl. Dinkel | 6,09 t/ha |
| `C1310` | Wintergerste | 6,05 t/ha |
| `C1500` | Körnermais / CCM | 8,40 t/ha |
| `C1200` | Roggen und Wintermenggetreide | 4,48 t/ha |
| `C1600` | Triticale | 5,44 t/ha |
| `I1111` | Winterraps | 3,28 t/ha |
| `I1120` | Sonnenblume | 2,83 t/ha |
| `I1130` | Soja | 3,00 t/ha |
| `R1000` | Kartoffel | 28,37 t/ha |
| `R2000` | Zuckerrübe | 69,48 t/ha |
| `G3000` | Silomais (grün geerntet) | 36,40 t/ha |
| `G0000` | Feldfutter gesamt (grün) | 24,10 t/ha |

`geo` = NUTS-2 = Bundesland (AT11 Burgenland … AT34 Vorarlberg, siehe
`sources/nuts.py`). Das ist genau die Ebene, auf die wir unsere Punkte über
`RegionLabel.nuts2` aggregieren können.

Grenzen: 9 Regionen × ~10 Jahre × ~12 Kulturen ist eine Stichprobe in der
Größenordnung **hundert bis tausend Zeilen**. Genug, um einen Punkt-Index zu
*validieren* und zu *kalibrieren*, viel zu wenig, um darauf ein Modell zu trainieren.

### 2. Statistik Austria Feldfruchternte — Bundesland, kg/ha

Dieselbe Ebene, aber die Primärquelle und feiner untergliedert (mehr Kulturen,
zusätzlich Anbaufläche und Erntemenge, teilweise Zeitreihen ab 1970).
Publikation „Feldfruchternte, endgültige Ergebnisse" als PDF plus ODS-Tabellen unter
<https://www.statistik.at/statistiken/land-und-forstwirtschaft/pflanzenbau/ackerbau-dauergruenland>.

Kein JSON-API gefunden; die ODS-Dateien müssten manuell geholt und geparst werden.
Deshalb Eurostat als Standardweg und Statistik Austria als Referenz, wenn eine
Kultur bei Eurostat fehlt oder wenn Bezirksebene nötig wird.

### 3. Nicht gewählt

- **Eurostat `apro_cpsh1`** — dasselbe auf NUTS-0. Nur als Plausibilitätscheck.
- **JRC MARS / EU-Ertragsprognosen** — modellierte, nicht gemessene Erträge.
  Als Zielvariable zirkulär.
- **EuroCrops / EUCROPMAP** — Kulturart, kein Ertrag.
- **Globale Ertragsraster (SPAM, GDHY)** — 5–10 km, aus denselben regionalen
  Statistiken heruntergerechnet. Bringt gegenüber Punkt 1 keine Information dazu,
  nur den Anschein von Auflösung.

## Konsequenz für die Modellierung

Ein direkt überwachtes Punkt-Modell `Zeitreihe → t/ha` ist nicht möglich. Der Weg,
der methodisch trägt, ist zweistufig:

**Stufe 1 — Produktivitätskennzahl am Punkt, unüberwacht.** Physiologisch begründet
statt angelernt: nach Monteith ist die Biomasse proportional zur über die Saison
absorbierten photosynthetisch aktiven Strahlung. Aus unseren Daten heißt das das
Integral von FAPAR × Einstrahlung über die Vegetationsperiode, ggf. mit einem
Wasserstress-Faktor. Diese Kennzahl braucht keine Zielvariable, weil sie keine
Regression ist — sie ist eine Definition. Genau deshalb muss sie validiert werden.

**Stufe 2 — Validierung durch Aggregation.** Punktkennzahl über Kultur × Bundesland ×
Jahr mitteln und gegen die Eurostat-Erträge korrelieren. Das ist die Standardmethode
der Literatur zur regionalen Ertragsschätzung aus Fernerkundung, und sie beantwortet
genau die Frage „welche Kennzahl korreliert am besten mit dem Ertrag": man vergleicht
mehrere Kandidaten (Peak-LAI, FAPAR-Integral, NDVI-Integral, Integral über Tage über
Schwelle, wasserstress-gewichtete Varianten) daran, welche über Jahre und Regionen
hinweg die höchste Korrelation zur Statistik hat.

Zwei Fallstricke, die dabei entscheiden, ob das Ergebnis etwas wert ist:

- **Zwischen-Jahres-Variation ist die eigentliche Prüfung, nicht die räumliche.**
  Dass Marchfeld mehr erntet als das Mühlviertel, sagt jede Bodenkarte auch. Eine
  Kennzahl ist erst dann brauchbar, wenn sie *innerhalb* einer Region das gute vom
  schlechten Jahr trennt. Korrelationen deshalb immer auch nach Abzug des
  Regionsmittels rechnen (within-Region / Anomalie), nicht nur roh.
- **Die Aggregation braucht genug Punkte pro Zelle.** Eine Kultur-Region-Jahr-Zelle
  mit drei Punkten ist Rauschen. Das ist der Grund, warum `scripts/build_dataset.py`
  stratifiziert zieht und Fehlmengen protokolliert statt sie aufzufüllen.

Erst wenn eine Kennzahl diesen Test besteht, ist es sinnvoll, sie mit TiRex-2
vorherzusagen — sonst prognostizieren wir eine Zahl, von der niemand weiß, ob sie
Ertrag bedeutet.

## Dürre-Auswertung: dieselbe Datenlage, andere Frage

Für „welche Region ist 2026 am stärksten betroffen" braucht es **gar keine
Ertragsdaten**, weil die Frage relativ ist: 2026 gegen die Referenzjahre am selben
Punkt. Zielgröße ist die Anomalie — Vegetationsindex, FAPAR-Integral und
Bodenwasser gegen die eigene Klimatologie, nach Kultur getrennt, auf Region
aggregiert. Deshalb enthält der Datensatz eine eigene Dürre-Stichprobe, die *pro
Region* balanciert ist und Grünland einschließt: eine nach Kulturen balancierte
Stichprobe würde die Frage mit der Kulturverteilung statt mit der Trockenheit
beantworten.
