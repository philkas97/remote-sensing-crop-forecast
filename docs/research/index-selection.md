# Welche Variablen prognostizieren wir? Index-Auswahl

Stand: 2026-08-22. Alle Zahlen aus `scripts/evaluate_indices.py`, gerechnet auf
54 wolkenfreien Sentinel-2-Beobachtungen an zwei verifizierten Ackerpunkten
(Marchfeld: Mais/Winterweizen, Machland: Silomais/Kleegras/Wintergerste),
Saison 2024.

## Kernergebnis

Die eigentliche Trennlinie ist nicht "welcher Index ist besser", sondern
**beschränkt vs. unbeschränkt**.

| Variable | r²(LAI) | sens@dicht | beschränkt |
|---|---|---|---|
| **gcvi** | 0.932 | **0.732** | nein |
| **cire** | 0.960 | **0.711** | nein |
| **lai** | 1.000 | **0.691** | nein |
| **ireci** | **0.974** | **0.661** | nein |
| **mtci** | 0.819 | **0.642** | nein |
| ndre | 0.843 | 0.394 | ja |
| nirv | 0.875 | 0.378 | nein* |
| evi | 0.838 | 0.349 | ja |
| msavi2 | 0.861 | 0.307 | ja |
| kndvi | 0.826 | 0.295 | ja |
| ndmi | 0.816 | 0.289 | ja |
| evi2 | 0.848 | 0.283 | ja |
| fapar | 0.840 | 0.266 | ja |
| fcover | 0.854 | 0.263 | ja |
| savi | 0.825 | 0.247 | ja |
| **ndvi** | 0.777 | **0.234** | ja |

`sens@dicht` = Anteil der 5–95-Perzentil-Spannweite, den die Variable bei LAI > 2
noch nutzt. Niedrig = gesättigt genau in der Phase, die wir vorhersagen wollen.

\* NIRv ist formal unbeschränkt, enthält aber NDVI als Faktor und erbt dessen Sättigung.

Lesart: **jede** unbeschränkte Ratio (0.64–0.73) schlägt **jede** normalisierte
Differenz (0.23–0.39). Innerhalb der Gruppen sind die Unterschiede klein. NDVI ist
Letzter — es ist die schlechteste Wahl im gesamten Feld, nicht bloß eine mittelmäßige.

Konkret an einem Maisbestand, 23.06. → 23.07.2024:

| | 23.06. | 23.07. | Änderung |
|---|---|---|---|
| NDVI | 0.728 | 0.843 | +16 % |
| LAI | 1.577 | 3.166 | **+101 %** |

Der Bestand verdoppelt seine Blattfläche, NDVI bewegt sich um ein Sechstel. Wer NDVI
prognostiziert, prognostiziert eine Größe, die in der Hauptwachstumsphase kaum noch
auf das reagiert, was tatsächlich passiert.

## Empfehlung

**Zielvariablen (Targets), in dieser Reihenfolge:**

1. **LAI** — physikalische Größe (m² Blatt / m² Boden), definierte Einheit,
   sättigt am wenigsten. Aus dem ESA-S2ToolBox-Netz (siehe unten).
2. **CIre** — bester billiger LAI-Stellvertreter: r² = 0.96, braucht nur B05 + B08,
   keine Geometrie, keine Domänenprüfung. Wenn nur *ein* Index, dann dieser.
3. **FAPAR** — sättigt (0.266), ist aber die physikalisch saubere Brücke zum Ertrag:
   FAPAR × Einstrahlung × Lichtnutzungseffizienz = Biomasse. Für Ertragsarbeit
   unverzichtbar, für Kurvenform allein untauglich.

**NDVI bleibt trotzdem drin** — nicht als Target, sondern weil praktisch die gesamte
Literatur und jeder Benchmark darauf rechnet. Ohne NDVI können wir uns mit niemandem
vergleichen.

**Kovariaten (Inputs, nicht vorhergesagt):** NDMI und NDWI (Pflanzenwasser →
Trockenstress), GCVI und IRECI (Chlorophyll), plus die acht Rohbänder.

## Alle Kanäle statt Indices?

Deine Frage war, ob man nicht einfach alle Bänder normalisiert trackt. Antwort: **ja,
als Kovariaten — nein, als Target.**

Dafür: Indices sind verlustbehaftete Projektionen von 8 Bändern auf eine Zahl; TiRex-2
ist multivariat und kann sich seine eigene Kombination lernen. Der Informationsgehalt
der Rohbänder ist eine Obermenge.

Dagegen, als Target:

- **Nicht interpretierbar.** Eine Prognose von B08 = 0.38 sagt niemandem etwas. Eine
  Prognose von LAI = 3.2 ist eine agronomische Aussage.
- **Nicht vergleichbar.** Kein Benchmark der Literatur prognostiziert Rohbänder.
- **Störanfällig.** Einzelbänder tragen Restatmosphäre, BRDF-Effekte und
  Aerosolfehler, die sich in Ratios weitgehend herauskürzen. Wir würden das Modell
  darauf trainieren, Sensorrauschen vorherzusagen.
- **Zielkonflikt.** Bei 8 Targets teilt sich die Modellkapazität auf; die
  Bandkorrelation ist hoch, der Zugewinn also klein.

Der Kompromiss, den wir implementieren: **Targets sind wenige interpretierbare
Größen, Kovariaten sind alles.** Weil die Zielvariablen konfigurierbar sind, ist
"alle Bänder als Target" ein Experiment von einer Zeile — falls du es messen willst.

## LAI, FAPAR, FCOVER: Herkunft und Grenzen

Implementiert in [biophysical.py](../../src/remote_sensing_crop_forecast/biophysical.py), mit
den **offiziellen ESA-S2ToolBox-v2.1-Koeffizienten** (SNAP-Auxdata `biophysical/2_1`),
maschinell in [snap_coefficients.py](../../src/remote_sensing_crop_forecast/snap_coefficients.py)
übertragen, um Abschreibfehler auszuschließen.

Das ist eine Inversion des PROSAIL-Strahlungstransfermodells durch ein neuronales
Netz — klein genug, um inline zu laufen: 11 Inputs → 5 tanh-Neuronen → 1 linearer
Output, pro Variable.

- Inputs: B03, B04, B05, B06, B07, B8A, B11, B12 (20 m) + cos(Beobachtungszenit),
  cos(Sonnenzenit), cos(Relativazimut)
- Die Winkel liefert Earth Search direkt im STAC-Item (`view:sun_elevation`,
  `view:sun_azimuth`, `view:incidence_angle`, `view:azimuth`) — verifiziert.
- Normalisierung auf [-1, 1], Denormalisierung in physikalische Einheiten
- Definitionsbereich und Toleranzgrenzen werden geprüft; außerhalb gibt es `None`
  statt einer extrapolierten Zahl

**Grenzen, ehrlich benannt:** Die Netze sind auf generische Kulturbestände trainiert,
nicht pro Kultur kalibriert. Validierungsstudien berichten für Ackerland LAI-RMSE von
etwa 0.5–1.0. **Absolutwerte sind indikativ, die Dynamik ist verlässlich.** Für
Zeitreihenprognose zählt die Dynamik — deshalb ist das für unseren Zweck brauchbar,
für eine absolute Ertragsaussage in t/ha nicht ohne lokale Kalibrierung.

## Was wir bewusst nicht nehmen

- **SIF** (Sonnen-induzierte Fluoreszenz) korreliert in der Literatur am stärksten mit
  Ertrag (r² = 0.34–0.75), ist aber nur aus TROPOMI/OCO-2 verfügbar — Auflösung in
  Kilometern, für Schlagebene unbrauchbar.
- **NIRv** ist theoretisch attraktiv als GPP-Proxy, erbt aber messbar die
  NDVI-Sättigung (0.378). Bleibt als Kovariate drin.
- **kNDVI** verspricht Sättigungsresistenz durch die Kernelisierung, liefert aber
  0.295 — `tanh(NDVI²)` ist selbst beschränkt. Als Kovariate drin.
- **Absolute Ertragszahlen als Target**: Wir haben keine Ertragsdaten. INVEKOS liefert
  Kulturart und Fläche, keinen Ertrag. Ohne Ertragslabels ist Ertragsprognose nicht
  supervidiert lösbar — deshalb prognostizieren wir Wachstumsverläufe und behandeln
  Ertrag als späteren, separaten Schritt.

## Quellen

- [A unified vegetation index for quantifying the terrestrial biosphere (NIRv)](https://www.science.org/doi/10.1126/sciadv.abc7447)
- [Estimation of vegetation traits with kernel NDVI](https://www.sciencedirect.com/science/article/pii/S0924271622003343)
- [NDVI as an analytic tool for wheat yield prediction: review and meta-analysis](https://link.springer.com/article/10.1007/s11119-025-10247-z)
- [Evaluation of Sentinel-2 vegetation indices for prediction of LAI, fAPAR and fCover of winter wheat](https://www.tandfonline.com/doi/full/10.1080/22797254.2020.1839359)
- [S2ToolBox Level 2 products ATBD: LAI, FAPAR, FCOVER](https://step.esa.int/docs/extra/ATBD_S2ToolBox_L2B_V1.1.pdf)
- [Validation of Sentinel-2 LAI/FAPAR from SNAP over Barrax cropland](https://www.researchgate.net/publication/322939089_Validation_of_Sentinel-2_LAI_and_FAPAR_products_derived_from_SNAP_toolbox_over_the_Barrax_cropland_site_Spain)
- [satellitetools — Python-Port des SNAP Biophysical Processor](https://github.com/ollinevalainen/satellitetools) (Quelle der Auxdata-Dateien)
