# Spike: Lässt sich das Wetter der Saison vorhersagen — und hilft das der Prognose?

Stand: 2026-12-02. Literatur-Spike, kein eigenes Experiment. Quellen unten; wo nur
Abstracts gelesen wurden, steht es dabei.

## Die Frage

Der Saisonprognostiker kennt das Wetter bis zum Prognosetermin, aber nicht danach.
Von Mitte April bis 31. Juli entscheidet das Wetter von Mai bis Juli, wie früh der
Weizen abreift. Wenn man im Frühjahr sagen könnte "das wird ein heißer, trockener
Sommer", müsste das die Prognose verbessern. Kann man das, und machen neue ML/KI-Methoden
es möglich?

## Kurzantwort

1. **Saisonvorhersage gibt es operativ, aber Mitteleuropa im Sommer ist der schwerste
   Fall.** Temperatur hat bescheidenen Skill (vor allem Erwärmungstrend und
   Bodenfeuchte-Gedächtnis), Niederschlag praktisch keinen. Die atmosphärische
   Zirkulation im Sommer (Sommer-NAO, Blocking) ist das Nadelöhr.
2. **KI-Modelle verschieben das Limit nicht, sie erreichen es billiger.** GenCast,
   AIFS und andere Ansätze liegen auf Saisonskala ungefähr auf SEAS5-Niveau, in den
   Tropen darunter. Den einzigen klaren Gewinn bringt ML auf der **subsaisonalen
   Skala (2–6 Wochen)**, als Nachkorrektur dynamischer Modelle. Die Grenze ist
   physikalisch (Chaos), keine Frage der Methode.
3. **Für Ertragsprognosen in Europa** bringen Saisonvorhersagen wenig über die
   Klimatologie hinaus: am ehesten spät in der Saison, in Osteuropa und für
   Dürreindikatoren. In Westeuropa fehlt der Skill weitgehend.
4. **Für uns:** Die Quelle, aus der Saisonvorhersagen ihren Sommer-Skill ziehen
   (Bodenfeuchte im Frühjahr), haben wir schon als Merkmal: Wasserbilanz am
   Prognosetermin. Gemessen bringt das Wetter bis zum Termin +0,3 / −1,0 / −0,2 %
   (innerhalb des Rauschens, `forecasting.md`). Der Rest des Saisonsignals ist
   größtenteils der Erwärmungstrend.
5. **Das plausibelste Potenzial ist nicht "der Sommer", sondern die nächsten vier
   Wochen:** EC46 (46 Tage, täglich, 100 Member) deckt bei späten Prognoseterminen
   (Weizen ab 15. Juni bis 31. Juli = 46 Tage) fast den ganzen Horizont ab, mit
   echtem Temperatur-Skill in Woche 1–3.

**Empfehlung:** Kein neues Projekt auf Verdacht. Erst ein **Oracle-Experiment** im
bestehenden Backtest (siehe unten, ca. 1–2 Tage plus Datensammlung): Wie viel gewinnt
die Korrektur, wenn sie das *tatsächlich eingetretene* Wetter des Horizonts kennt?
Das ist die Obergrenze für jede Wettervorhersage. Liegt sie unter ~5 %, ist das Thema
für diese Zielgröße erledigt; liegt sie hoch, lohnt sich EC46/SEAS5 als nächster
Schritt.

## 1. Was die Physik hergibt

Saisonvorhersage funktioniert über langsame Komponenten, die die Atmosphäre
"anschieben": Meeresoberflächentemperatur (ENSO, Nordatlantik), Bodenfeuchte,
Schnee, Meereis, Stratosphäre. Das Wetter selbst ist nach etwa zwei Wochen chaotisch.
Was bleibt, ist eine Verschiebung der Wahrscheinlichkeiten, keine Wetterabfolge.

**Europäischer Sommer konkret:**

- ECMWF zum Sommer 2023: SEAS5 hatte die Erwärmung im tropischen Pazifik und warme
  Landtemperaturen richtig, verfehlte aber die Zirkulation, die den nassen Juli und
  August in Mitteleuropa brachte. Den meisten anderen Modellen fehlte das
  Niederschlagssignal ebenfalls (ECMWF Newsletter 178).
- Skill für Sommertemperatur und -niederschlag ist in Europa insgesamt niedrig.
  Niederschlag hat ein ähnliches Muster wie Temperatur, aber weniger signifikanten
  Skill (JRC-Studie zu SEAS5 und anderen Systemen; Preprint 2026 zur Sommer-NAO).
- Hitzewellen in Nordeuropa inklusive Deutschland: schwacher Skill in SEAS5, mit
  Anfang Mai initialisierte Läufe geben eine Tendenz.
- Dürre (C3S-Multimodell): im Süden besser als im Norden, weil die Sommerdürre im
  Norden vom Niederschlag getrieben ist, und den sagt niemand vorher.
- GeoSphere Austria formuliert ihre Saisonprognose selbst als "grobe Abschätzung der
  mittleren Temperaturverhältnisse im Ostalpenraum", z. B. 70 % für einen
  überdurchschnittlich warmen Sommer 2023. Eine veröffentlichte Verifikation haben
  wir nicht gefunden.

**Bodenfeuchte als Vorhersagequelle:** Ein trockenes Frühjahr erhöht die
Wahrscheinlichkeit eines heißen Sommers (Quesada et al. 2012). Das Signal ist
**asymmetrisch**: trockene Frühjahre sagen viel, nasse wenig. Ein Abstract der EGU 2025
berichtet, dass der Beitrag der Bodenfeuchte seit den 1990ern zunimmt. Statistische
Modelle mit Frühjahrs-Bodenfeuchte erreichen r ≥ 0,5 für die Sommertemperatur in
Mittel- und Osteuropa (laut Suchergebnis; Volltext nicht geprüft).

## 2. Was ML und KI ändern (Stand 2025/26)

| Ansatz | Skala | Ergebnis | Status |
|---|---|---|---|
| GenCast saisonal (DeepMind), SST persistiert oder erzwungen | Monate | SEAS5 klar besser in den Tropen; in mittleren Breiten etwa gleich, stellenweise GenCast besser (Gebirge, NAO); persistierte Variante überkonfident | arXiv 2509.06457, Clim. Dyn. 2026 |
| Functional Graph Transformer, frei laufend | Monate | ≥ 80 % des SEAS5-Skills in drei Vierteln der Fälle, Größenordnungen schneller; SEAS5 bleibt meist besser | Preprint |
| DUNE (variational inference + Transformer) | Monate | vergleichbar mit oder besser als SEAS5/NMME bei Temperatur; Niederschlag kaum besser | arXiv 2503.20466 |
| Wetterlagen-Rekonstruktion (NWP + KI) | Saison | leicht besser als SEAS5 bei 2-m-Temperatur, *wenn* die Wetterlagenindizes gut vorhergesagt sind | Int. J. Climatol. 2026 |
| Probabilistic Bias Correction auf ECMWF + AIFS | 2–6 Wochen | verdoppelt den (kleinen) AIFS-Skill; verbessert das entzerrte dynamische Modell bei 91 % / 92 % / 98 % der Druck- / Temperatur- / Niederschlagsziele; Platz 1 im ECMWF-Wettbewerb 2025 | Nature 2026 (nur Abstract gelesen) |
| Gradient Boosting (LightGBM/CatBoost) auf SST, Schnee, Bodenfeuchte | Saison | schlägt lineare Regression bei der eurasischen Hitzewellenhäufigkeit; kein Vergleich mit SEAS5 | Environ. Res. Commun. 2022 |

Das Muster: KI-Wettermodelle werden auf Saisonskala gerade *konkurrenzfähig* mit
den physikalischen Systemen, schlagen sie aber nicht systematisch. Am ehesten gelingt
das bei Temperatur über Land, nicht bei Niederschlag. Der robusteste Fortschritt
ist ML als **Nachkorrektur** subsaisonaler Ensembles. Kein Paper behauptet, den
Sommer in Mitteleuropa im April vorhersagen zu können.

## 3. Saisonvorhersagen in Ertragsprognosen

- Weizen und Gerste in Spanien: Ertragsanomalien gewinnen erst ab etwa April Skill.
  SEAS5 ist dabei kaum besser als Persistenz der Bedingungen (Sci. Rep. 2022).
- Europäische Winterweizen-Agroklimaindikatoren: in den meisten Teilen Westeuropas
  kein Skill, signifikant in Osteuropa und der Türkei. SPEI zwischen Aussaat und
  Blattentwicklung weitgehend skillful (Ceglar & Toreti, npj 2021).
- Standortspezifisch mit Wettergenerator: keine Verbesserung gegenüber
  historischer Klimatologie (Semenov & Doblas-Reyes 2007).
- MARS (JRC) plus ECMWF-Vierwochenvorhersage: Skill über Europa verschwindet meist
  nach einem Monat (Zachow et al.).

Österreich liegt im Übergang zwischen West und Ost. Der pannonische Osten, wo der
meiste Weizen steht, ist eher auf der günstigen Seite.

## 4. Was das für dieses Projekt heißt

**Was wir schon haben.** Die Korrektur liest Wärmesumme, Niederschlag und
Wasserbilanz der Saison bis zum Termin (`correction.site_features`). Damit kennt sie
die Bodenfeuchte am Termin, also genau den Prädiktor, aus dem statistische
Sommervorhersagen in Mitteleuropa ihren Skill ziehen. Gemessen bringt dieses Wetter
nichts außerhalb des Rauschens. Das kann zwei Gründe haben: Die Bäume nutzen es nicht
gut, oder Mai- bis Juliwetter erklärt den Kalenderfehler gar nicht stark. Welcher
Grund stimmt, entscheidet, ob eine Wettervorhersage etwas bringen *kann*.

**Der Klimatrend ist kein Vorhersageskill, den wir bräuchten.** Ein guter Teil des
Saisonskills für Temperatur ist "es wird wärmer als im Mittel 1993–2016". Unsere
Kalender sind auf 2019–2023 gefittet und enthalten den Trend schon zum großen Teil.

**Wo es plausibel hilft:**

- *Späte Termine mit EC46.* Weizen ab 15. Juni bis 31. Juli sind 46 Tage, genau
  die EC46-Reichweite. Temperatur hat in Woche 1–3 echten Skill, und Hitze im Juni
  beschleunigt die Abreife. Für Gerste (15.6. → 15.7.) ist es noch kürzer.
- *Bänder statt Mittelwert.* Auch ohne Skill im Mittelwert kann ein Ensemble die
  Unsicherheit konditionieren: In einem trockenen Frühjahr ist das Abreiferisiko
  einseitig (Asymmetrie oben). Das kann die 80-%-Bänder schärfen, ohne den MAE zu bewegen.
- *Szenarien als Produkt.* "Wenn der Juni so wird wie 2022, sieht das Feld so aus":
  das Wetter als Was-wäre-wenn-Eingabe statt als Vorhersage. Für die Web-App
  wertvoll, auch wenn der Backtest keinen Gewinn zeigt.

**Wo es wahrscheinlich nicht hilft:** April-Termine bis Ende Juli über Monate. Hier
müsste die Saisonvorhersage den Niederschlag in Mai bis Juli treffen, und den trifft
für Mitteleuropa kein System.

## 5. Daten: was wir bekommen und was ADR-0001 dazu sagt

| Quelle | Inhalt | Archiv für Backtest | Schlüssel |
|---|---|---|---|
| Open-Meteo Seasonal API (`seasonal-api.open-meteo.com/v1/seasonal`) | SEAS5 (7 Monate) und EC46 (46 Tage), 51 Member, 36 km, inkl. ET0, Bodenfeuchte 4 Schichten; nicht biaskorrigiert | Member nur **ein Monat**, Ensemble-Mittel "länger"; **nicht** 2019–2026 | keiner für nicht-kommerzielle Nutzung (live verifizieren) |
| ECMWF Open Data | IFS/AIFS 15 Tage, CC BY 4.0 | nur die letzten 12 Läufe (2–3 Tage) | keiner |
| Copernicus CDS `seasonal-original-single-levels` | C3S-Multimodell inkl. ECMWF, 1°, täglich; T2m, Tmax/Tmin, Niederschlag, Verdunstung, Bodenfeuchte | **Vorhersagen ab 2017, Hindcasts 1993–2016** | **Account + API-Token** |

SEAS5 und EC46 sind laut Open-Meteo seit 1. Oktober 2025 offene Daten; die ECMWF-
Open-Data-Seite listet sie (Stand der Abfrage) noch nicht. Für den Live-Betrieb reicht
Open-Meteo, ADR-konform. **Für einen ehrlichen Backtest brauchen wir die damals
ausgegebenen Vorhersagen, und die gibt es frei nur im CDS, mit Account.** Das wäre die
erste Abweichung von ADR-0001 und bräuchte einen ADR. EC46-Reforecasts sind über den
CDS nicht im selben Paket; das wäre eigens zu prüfen.

## 6. Das Experiment, das entscheidet

**Oracle.** Die Korrektur bekommt zusätzlich Merkmale des *tatsächlich eingetretenen*
Wetters im Horizont: Wärmesumme, Niederschlag, Tage über 30 °C, Wasserdefizit am
Horizontende, je pro Schritt bis zu diesem Schritt kumuliert. Alles stammt aus
GeoSphere/Open-Meteo, die der Collector schon für die ganze Spanne holt. Gefittet und
gescort wird wie in `crop_backtest.py`, gepaart gegen das ausgelieferte Modell, pro
Kultur und Termin.

- Gewinn < 5 % → Wetter erklärt den Kalenderfehler kaum. Thema schließen, für
  Kultur und Termin dokumentieren.
- Gewinn ≥ 10 %, vor allem an späten Terminen → zweiter Schritt: dieselben
  Merkmale aus **verrauschtem Oracle** (Rauschen in der Größe des bekannten
  Vorhersagefehlers) und dann aus echten Hindcasts (CDS, ADR nötig). Faustregel: Eine
  Vorhersage mit Korrelation r holt grob r² des Oracle-Gewinns. Bei r ≈ 0,5 für die
  Temperatur also ein Viertel, beim Niederschlag fast nichts.

Fallen: Der Oracle-Merkmalsblock darf TiRex-2 nicht erreichen (wie
`SITE_COVARIATES`, nur für die Bäume). Der Horizont wird per Merkmal "bis Schritt k"
gebaut, nie als Summe über den ganzen Horizont, sonst sieht Schritt 1 das Wetter von
Schritt 40. Die Testsaisons sind angeschaut: Das Design entsteht auf den Fit-Saisons.

**Voraussetzung:** Die Sites-Daten liegen lokal nicht vor (`data/` fehlt). Vor dem
Experiment `build_sites.py collect` laufen lassen (Stunden).

## Quellen

Physik und Skill in Europa:
- [ECMWF Newsletter #178 — Sommer 2023](https://www.ecmwf.int/node/28954)
- [Preprint 2026: Sommer-NAO in SEAS5, UTCI/WBGT](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-6640/egusphere-2026-6640.pdf)
- [GCFS2.1, Warmphasen in Deutschland (Clim. Dyn. 2025)](https://link.springer.com/article/10.1007/s00382-025-07695-8)
- [Quesada et al. 2012, Nature Climate Change](https://www.nature.com/articles/nclimate1536)
- [Bodenfeuchte und Hitzewellen Süd-/Nordeuropa (npj 2023)](https://www.nature.com/articles/s41612-023-00330-5.pdf)
- [EGU25-20837, Bodenfeuchte-Beitrag seit den 1990ern](https://meetingorganizer.copernicus.org/EGU25/EGU25-20837.html)
- [Der Standard: GeoSphere-Saisonprognose](https://www.derstandard.at/story/3000000267629/steht-uns-der-naechste-hitzesommer-bevor)

ML und KI:
- [GenCast saisonal (arXiv 2509.06457)](https://arxiv.org/pdf/2509.06457)
- [Functional Graph Transformer, frei laufend (Research Square)](https://www.researchsquare.com/article/rs-10406658/v1) — Inhalt nur aus Suchergebnis
- [DUNE (arXiv 2503.20466)](https://arxiv.org/pdf/2503.20466)
- [KI-Rekonstruktion aus Euro-Atlantik-Wetterlagen (arXiv 2506.13758)](https://arxiv.org/html/2506.13758)
- [Advancing subseasonal forecasting with ML (Nature 2026)](https://www.nature.com/articles/s41586-026-11126-x), [arXiv 2604.16238](https://arxiv.org/abs/2604.16238)
- [AIFS-CRPS (arXiv 2412.15832)](https://arxiv.org/pdf/2412.15832)
- [Eurasische Hitzewellenhäufigkeit mit LightGBM/CatBoost (ERC 2022)](https://iopscience.iop.org/article/10.1088/2515-7620/ac5364)

Ertrag:
- [Ceglar & Toreti 2021, npj Climate and Atmospheric Science](https://link.springer.com/article/10.1038/s41612-021-00198-3)
- [Persistenz vs. dynamische Saisonvorhersage für Getreideerträge (Sci. Rep. 2022)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9076871/)
- [Semenov & Doblas-Reyes 2007 (Rothamsted)](https://repository.rothamsted.ac.uk/id/eprint/15352)
- [MARS plus subsaisonale Vorhersagen (KIT)](https://publikationen.bibliothek.kit.edu/1000192066/178744549)

Daten:
- [Open-Meteo: Seasonal weather forecasts](https://openmeteo.substack.com/p/seasonal-weather-forecasts)
- [Open-Meteo Seasonal API](https://open-meteo.com/en/docs/seasonal-forecast-api)
- [ECMWF Open Data](https://www.ecmwf.int/en/forecasts/datasets/open-data)
- [CDS: Seasonal forecast daily data on single levels](https://cds.climate.copernicus.eu/datasets/seasonal-original-single-levels)
