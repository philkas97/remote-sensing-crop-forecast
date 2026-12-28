# Datenquellen-Recherche: Remote Sensing & Agrar-Prediction Österreich

Stand: 2026-08-21. Alle als **verifiziert** markierten Endpunkte wurden mit einem
Live-Request gegen einen Testpunkt im Marchfeld (16.70 E, 48.22 N) geprüft.

## Entscheidungsübersicht

| Domäne | Gewählte Quelle | Auth | Kosten | Status |
|---|---|---|---|---|
| Optische Satellitendaten | Earth Search STAC (AWS, Element 84) → Sentinel-2 C1 L2A COGs | keine | kostenlos | ✅ verifiziert |
| Wetter (AT, hochauflösend) | GeoSphere Austria DataHub (SPARTACUS v3, INCA v1) | keine | kostenlos | ✅ verifiziert |
| Wetter (global, Forecast) | Open-Meteo (ERA5 Archiv + Forecast) | keine | kostenlos (non-commercial) | ✅ verifiziert |
| Boden (global) | ISRIC SoilGrids v2.0 REST | keine | kostenlos | ✅ verifiziert |
| Boden (AT, hochwertig) | BFW eBOD Vector Tiles (bodenkarte.at) | keine | kostenlos (CC BY 3.0) | ✅ verifiziert |
| Kulturart pro Punkt/Jahr | AMA INVEKOS via LFRZ OGC API Features | keine | kostenlos (CC BY 4.0) | ✅ verifiziert |
| Forecasting-Modell | NX-AI TiRex-2 | HF | Apache-2.0 | recherchiert |

Kernaussage: **die komplette Pipeline ist mit kostenlosen, auth-freien Quellen
umsetzbar.** Bezahlte Dienste (Sentinel Hub, Planet) sind erst dann nötig, wenn wir
harmonisierte Analysis-Ready-Cubes oder sub-10m-Auflösung brauchen.

---

## 1. Satelliten- / Spektraldaten

### 1.1 Gewählt: Earth Search STAC (AWS Open Data) — Sentinel-2

- STAC API: `https://earth-search.aws.element84.com/v1`
- Collections (verifiziert): `sentinel-2-c1-l2a`, `sentinel-2-l2a`, `sentinel-2-l1c`,
  `sentinel-2-pre-c1-l2a`, `sentinel-1-grd`, `landsat-c2-l2`, `cop-dem-glo-30`, `naip`
- **Wir nutzen `sentinel-2-c1-l2a`** — Collection-1, einheitlich reprozessiert, damit
  über die Jahre radiometrisch konsistent (wichtig für Zeitreihen!). `sentinel-2-l2a`
  ist die ältere, inkonsistent prozessierte Variante.
- Assets sind Cloud-Optimized GeoTIFFs auf S3 (`us-west-2`, anonymer HTTP-Zugriff).
  Ein Punktabruf liest via HTTP-Range-Request nur ein 1×1-Pixel-Window — kein
  Volldownload der Szene.
- Asset-Namen (verifiziert): `coastal` (B01), `blue` (B02), `green` (B03), `red` (B04),
  `rededge1` (B05), `rededge2` (B06), `rededge3` (B07), `nir` (B08), `nir08` (B8A),
  `nir09` (B09), `swir16` (B11), `swir22` (B12), `scl`, `cloud`, `snow`, `aot`, `wvp`,
  `visual`, `preview`.
- Metadaten pro Item: `datetime`, `eo:cloud_cover`, `proj:epsg` (UTM-Zone, z.B. 32633).
- Revisit: ~5 Tage (S2A+S2B+S2C), in AT effektiv 2–3 wolkenfreie Szenen/Monat im Sommer.
- Auflösung: 10 m (B02,B03,B04,B08), 20 m (B05,B06,B07,B8A,B11,B12,SCL), 60 m (B01,B09).

**Wolkenmaskierung:** über das `scl`-Band (Scene Classification Layer). Verwertbare
Klassen: 4 (Vegetation), 5 (nicht-vegetiert), 6 (Wasser), 7 (unclassified).
Zu verwerfen: 0 (no data), 1 (saturated), 2 (cast shadow), 3 (cloud shadow),
8 (cloud medium prob), 9 (cloud high prob), 10 (thin cirrus), 11 (snow).
Wichtig: `eo:cloud_cover` gilt für die **gesamte 110×110 km Tile** — für einen
einzelnen Punkt ist ausschließlich das SCL-Pixel relevant. Deshalb filtern wir
szenenweise großzügig (z.B. < 90 %) und entscheiden pro Pixel über SCL.

#### Verifizierte Kostenfallen (gemessen 2026-08)

Beide Punkte entscheiden über Stunden vs. Minuten und waren nicht offensichtlich:

- **Kacheln überlappen, an der UTM-Zonengrenze vierfach.** Ein Punkt in Salzburg
  liegt in `33UUP`, `32UQU`, `33TUN` *und* `32TQT`: eine Saison März–Oktober liefert
  **208 STAC-Items auf 61 Aufnahmetagen**, dieselbe Messung also bis zu viermal.
  `Sentinel2Source.fetch(one_per_date=True)` (Default) liest einen Tag einmal und
  fällt nur bei Nodata am Kachelrand auf die nächste Kachel zurück.
  Gemessen an einem Punkt-Saison: **490 s → 10 s** (12 Bänder ohne Dedup gegen
  3 Bänder mit Dedup).
- **2022 fehlt in `sentinel-2-c1-l2a`.** An einem Marchfeld-Punkt: **1 Szene** im
  ganzen Jahr, gegen **73** in `sentinel-2-l2a`. Die Collection-1-Reprozessierung hat
  dort eine Lücke. Wer Mehrjahres-Baselines baut, muss 2022 überspringen oder für
  dieses Jahr die alte Collection nehmen — mit dem dokumentierten Bruch in der
  radiometrischen Konsistenz. Szenenzahlen der übrigen Jahre am selben Punkt
  (März–Oktober): 2018: 37, 2019: 64, 2020: 68, 2021: 77, 2023: 69, 2024: 61,
  2025: 104, 2026: 82; 2017: 0 (Collection beginnt später).

#### Suche nur nach Metadaten — verifiziert 2026-12-20

`POST /search` nimmt die STAC-Erweiterung `fields`
(`{"include": ["id", "properties.s2:product_uri", …], "exclude": ["assets", "links"]}`):
10 Items kamen mit 8 kB statt 182 kB. `scripts/rebuild_series.py metadata` liest damit
die Szenen über Österreich ohne ihre Assets, über den Cache (`scene_metadata`).

#### Spiegel in Europa: Planetary Computer `sentinel-2-l2a` — verifiziert 2026-12-20

`sources/mirror.py` liest eine Collection-1-Szene von Azure West Europe statt von AWS
us-west-2, aber nur, wenn dort **dasselbe Produkt** liegt.

- STAC: `https://planetarycomputer.microsoft.com/api/stac/v1`, Collection
  `sentinel-2-l2a`; Assets heißen nach dem Band (`B04`, `SCL`), auf
  `sentinel2l2a01.blob.core.windows.net`.
- **Schlüssel ist `s2:product_uri`**, der ESA-Produktname mit Prozessierungs-Baseline
  (`N0511`) und Erzeugungszeit. Beide Kataloge tragen ihn; an einem Marchfeld-Punkt
  stimmten im Juni 2025 alle 5 Szenen überein. Die Item-`id` taugt nicht: Earth Search
  schreibt `S2A_T33UXP_20250610T100041_L2A`, der Planetary Computer
  `S2A_MSIL2A_20250610T100041_R122_T33UXP_20250610T122140`.
- **SAS-Token:** `GET https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-2-l2a`,
  anonym. Antwort: `{"msft:expiry": "2026-12-20T08:08:20Z", "token": "st=…&se=…&sp=rl&…"}`;
  der Token wird als Query-String an die Asset-URL gehängt und galt 45 Minuten.
- **Der Token geht bewusst nicht durch den Cache**, die einzige Ausnahme von „jeder
  externe Aufruf geht durch den Cache“ (ebenso der von `sentinel-1-rtc`). Er ist ein
  Schlüssel auf Zeit und keine Messung: auf der Platte wäre er beim nächsten Lauf
  abgelaufen. Im Prozess wird er gehalten und erst kurz vor Ablauf erneuert; nach einem
  Fehler wird 60 s nicht neu gefragt. Er steht in keinem Cache-Schlüssel, die damit
  gelesenen Pixel und Suchen liegen im Cache wie alle anderen.

### 1.2 Alternativen (bewertet, nicht gewählt für Schritt 1)

| Quelle | Vorteil | Nachteil |
|---|---|---|
| **Copernicus Data Space Ecosystem (CDSE)** — openEO + Sentinel Hub Statistical API | Serverseitige Aggregation, Statistical API liefert direkt Zeitreihen-Statistiken pro Geometrie; volles S2-Archiv; EU-gehostet | Account + OAuth2-Credentials nötig; Free-Tier mit Processing-Unit-Quota |
| **Microsoft Planetary Computer** | STAC + gute Doku, Azure West Europe | Nur der *Hub* wurde 2024 abgeschaltet, Daten/APIs laufen weiter; für S2 aber SAS-Token-Signierung nötig |
| **Sentinel Hub (kommerziell)** | Statistical/Process API, on-the-fly Harmonisierung & Indices | kostenpflichtig |
| **Google Earth Engine** | mächtigste Aggregation | Lizenz für kommerzielle Nutzung; kein reines REST |
| **HR-VPP / Copernicus Land (VPP, PPI, LAI)** | fertige Vegetations-Phänologie-Produkte für Europa, 10 m | jährlich verzögert, weniger flexibel |
| **Sentinel-1 GRD** (auf Earth Search vorhanden) | wolkenunabhängig, VV/VH-Backscatter korreliert mit Biomasse | Preprocessing (Speckle, Terrain-Korrektur) aufwendig |

**Empfehlung:** Earth Search jetzt (null Reibung, sofort lauffähig). CDSE als zweiter
Provider hinter dasselbe Interface, sobald wir Massen-Backfill für Training fahren —
dort ist die Statistical API deutlich effizienter als Millionen COG-Range-Requests.

### 1.3 Vegetationsindices

Aus den L2A-Reflektanzen (Skalierung: `DN / 10000`, ab Baseline 04.00 zusätzlich
Offset `-1000`; Collection-1 ist hier konsistent) berechnen wir:

| Index | Formel | Nutzen |
|---|---|---|
| NDVI | (NIR−RED)/(NIR+RED) | Standard-Biomasseproxy, sättigt bei hohem LAI |
| EVI | 2.5·(NIR−RED)/(NIR+6·RED−7.5·BLUE+1) | atmosphären-/bodenrobuster, sättigt später |
| EVI2 | 2.5·(NIR−RED)/(NIR+2.4·RED+1) | EVI ohne Blau-Band |
| SAVI | 1.5·(NIR−RED)/(NIR+RED+0.5) | bodenkorrigiert, gut bei geringer Bedeckung |
| NDRE | (NIR−RE1)/(NIR+RE1) | Stickstoff/Chlorophyll, sättigt kaum |
| CIre | (NIR/RE1)−1 | Chlorophyll-Index Red-Edge |
| NDMI | (NIR−SWIR16)/(NIR+SWIR16) | Pflanzenwassergehalt |
| NDWI | (GREEN−NIR)/(GREEN+NIR) | Wasser/Feuchte |
| NBR | (NIR−SWIR22)/(NIR+SWIR22) | Trockenstress/Störung |
| MSAVI2 | Standardformel | Bodenanpassung ohne externen L-Parameter |
| kNDVI | tanh(NDVI²) | kernelisiert, linearer zu Biomasse |

Für Wachstumsverläufe sind **NDRE/CIre** und **NDMI** die interessanten Ergänzungen
zu NDVI, weil NDVI bei dichtem Bestand (LAI > 3) sättigt und dann keine Dynamik mehr
zeigt — genau in der Phase, die wir prognostizieren wollen.

---

## 2. Wetterdaten

### 2.1 Gewählt (Österreich): GeoSphere Austria DataHub — verifiziert

- Basis: `https://dataset.api.hub.geosphere.at/v1`
- Kein API-Key, kein Account. Rate-Limit lt. Doku vorhanden → wir cachen.
- Dataset-Discovery: `GET /datasets?type=timeseries`
- Punkt-Zeitreihe:
  `GET /timeseries/historical/{resource_id}?parameters=TN,TX,RR&start=…&end=…&lat_lon=48.22,16.70`
  (Antwort: GeoJSON mit `timestamps[]` + `properties.parameters.{param}.data[]`)

Relevante Ressourcen:

| resource_id | Auflösung | Zeitraum | Parameter |
|---|---|---|---|
| `spartacus-v3-1d-1km` | täglich, 1 km | 1961-01-01 → gestern (verifiziert) | `TN`, `TX`, `TM`, `TM24`, `RR`, `SA` + Anomalien |
| `inca-v1-1h-1km` | stündlich, 1 km | ab 2011 | T, RH, Wind, Niederschlag, Globalstrahlung |
| `snowgrid_cl-v2-1d-1km` | täglich, 1 km | lang | Schneehöhe/-wasserwert |
| `apolis-v2-1d-100m` | täglich, **100 m** | lang | Globalstrahlung u.a. |
| `nwp-v2-1h-1km` | stündlich, 1 km | Forecast, ~60 h | `2t`, `tp`, `ssrd` u.a. — **✅ verifiziert** (löst `nwp-v1-1h-2500m` ab, seit 2026-11-04 ohne neue Läufe) |
| `nowcast-v1-15min-1km` | 15 min, 1 km | Forecast | INCA-Nowcast |

**Verifiziert 2026-09-05/07 und im Datensatz v3 im Einsatz:**

| Ressource | Was daraus geholt wird | Kosten je Punkt, 7 Jahre |
|---|---|---|
| `spartacus-v3-1d-1km` | `TN TX TM RR SA` täglich | ~2 s |
| `apolis-v2-1d-100m` | `DIF + DIR_hori` → Globalstrahlung in MJ m⁻² | ~5 s |
| `inca-v1-1h-1km` | `RH2M UU VV` stündlich → Tagesmittel für VPD und Wind | ~52 s |

`apolis` ersetzt Open-Meteos `shortwave_radiation_sum` bei **100 m statt ~25 km** und
ohne Tageskontingent — das Limit, an dem die v2-Sammlung nach 501 Punkt-Saisons
scheiterte. Globalstrahlung wird **nicht** direkt publiziert, sondern ist die Summe
aus diffusem und direktem Horizontalanteil; die kWh→MJ-Umrechnung passiert an der
Quellgrenze (`KWH_TO_MJ`).

`inca` liefert die Feuchte und den Wind, die SPARTACUS fehlen — damit ist volles
FAO-56 Penman-Monteith möglich statt der Hargreaves-Näherung. **Achtung:** die
Windhöhe steht *nicht* in den Metadaten (`T2M`/`RH2M` tragen sie im Namen, `UU`/`VV`
nicht); 10 m ist WMO-Standard und die dokumentierte Annahme in
`drought.wind_at_2m`, nicht eine Messung.

Das ist die beste frei verfügbare Wetterquelle für Österreich — 1 km statt ERA5's
~25 km, und mit `nwp-v2` haben wir für die Prediction auch **echte Zukunfts-Kovariaten**
(TiRex-2 kann `future_covariates` nutzen!).

Achtung Einheiten: `RR` kommt als `kg m-2` (= mm), Temperaturen als `degC`.
Die Werte haben Float-Rauschen (`14.200000211596487`) → runden.

#### `nwp-v2-1h-1km` (AROME-Vorhersage) — verifiziert 2026-12-20

```
GET /timeseries/forecast/nwp-v2-1h-1km/metadata
GET /timeseries/forecast/nwp-v2-1h-1km?parameters=2t,tp,ssrd&lat_lon=48.2,16.6&output_format=geojson
```

- **Warum v2:** GeoSphere rechnet `nwp-v1-1h-2500m` seit 2026-11-04 03 UTC nicht mehr
  (`last_forecast_reftime` in dessen Metadaten). Die Ressource antwortet weiter mit HTTP
  200, aber mit leerem `timestamps` und leeren `data`. `fetch_forecast()` behandelt eine
  Antwort ohne Stunden deshalb als Fehler; vorher fiel der Ausfall nicht auf.
- **Kein `start`/`end`** — anders als `historical`, liefert `forecast` immer die
  aktuelle Vorhersage ab jetzt (Abruf 06 UTC, Reftime 00 UTC: 55 Stunden ab 06 UTC).
  `GeoSphereSource.fetch_forecast()` ruft deshalb mit `with_dates=False` auf.
- **Horizont: 61 Stundenschritte (~60 h)**, Reftime alle 3 h neu (00/03/06/…/21 UTC).
  Kein Forecast-Archiv — ein Offline-Backtest über vergangene Vorhersagen ist damit
  nicht möglich, nur ein Live-Einsatz.
- Coverage-Bbox: ca. 43.00–51.50° N, 5.03–22.57° E (weiteres Alpenvorland, nicht nur AT).
- Alle Parameter der Metadata-Antwort: `10fg, 10u, 10v, 2r, 2t, cape, msl, pt, rain, sf,
  snowlmt, ssrd, sund, sy, tcc, tp`.
- **Nicht nur umbenannt — die Summen laufen nicht mehr ab Vorhersagestart:**

  | v1 | v2 | Bedeutung in v2 |
  |---|---|---|
  | `t2m`, `degree Celsius` | `2t`, `degree Celsius` | Momentanwert, unverändert |
  | `rr_acc`, `kg m-2`, ab Vorhersagestart aufsummiert | `tp`, `kg m-2` | Niederschlag (flüssig und fest) **des letzten Intervalls**, also der Stunde bis zum Zeitstempel |
  | `grad`, `Ws m-2`, aufsummiert | `ssrd`, `W m-2` | Globalstrahlung als Fluss; die Metadaten sagen nicht, ob Momentanwert oder Stundenmittel |

  An den Werten geprüft (47.0° N, 13.0° E, Reftime 2026-12-20 00 UTC): `tp` steigt und
  fällt (… 10.355, 5.984, 1.578, 0.453 …), eine laufende Summe könnte nicht fallen; `ssrd` ist
  nachts 0 und mittags am größten.
- **Aggregation:** Regen je Schritt ist die Summe der Stundenwerte, nicht mehr die
  Differenz einer laufenden Summe; die Stunde mit Stempel 00:00 zählt zum Vortag
  (`api/app.py::forecast_per_bin`). Die API nennt die Kovariaten weiter `forecast_t2m`
  und `forecast_rr_acc`: Bedeutung und Einheit je Schritt (Mittel in °C, Summe in mm)
  sind gleich geblieben. `ssrd` steht in der Standardliste von `fetch_forecast()`; die App
  fragt nur `2t` und `tp` ab.
- **Einheiten weichen von SPARTACUS/INCA ab:** `2t` kommt als `"degree Celsius"`
  (nicht `"degC"`); `_normalise_unit()` bildet beides auf `degC` ab.
- **Cache-Falle:** `fetch_forecast()` hat mangels `start`/`end` sonst denselben
  Cache-Key über den ganzen 3h-Reissue-Zyklus hinweg — bei der Standard-TTL von
  30 Tagen würde eine Stunden alte Vorhersage beliebig lange weiterserviert. Der
  Cache-Key bucketet die Reftime deshalb explizit auf das 3h-Fenster.
- **Nur in die Live-API eingebunden** (`/api/forecast`), kein Offline-Backtest — siehe
  `docs/research/forecasting.md`.

### 2.2 Gewählt (Fallback/global): Open-Meteo

- Archiv (ERA5/ERA5-Land, ab 1940): `https://archive-api.open-meteo.com/v1/archive`
- Forecast: `https://api.open-meteo.com/v1/forecast`
- Historical Forecast API (reanalysiertes Modell-Archiv, feiner als ERA5):
  `https://historical-forecast-api.open-meteo.com/v1/forecast`
- Kein Key, ~10 000 Calls/Tag gratis, non-commercial. Kommerziell: bezahlter Plan.
- Nützlich weil es abgeleitete Agrar-Variablen direkt liefert:
  `et0_fao_evapotranspiration`, `vapour_pressure_deficit`,
  `soil_moisture_0_to_7cm` … `soil_moisture_100_to_255cm`, `soil_temperature_*`,
  `shortwave_radiation_sum`, `growing_degree_days` (aus tmin/tmax ableitbar).

Rollenteilung: GeoSphere = primär (AT, 1 km), Open-Meteo = Bodenfeuchte/ET0/VPD
und Forecast-Horizont außerhalb AT.

#### Ratenlimits von Open-Meteo (verifiziert 2026-08, hart getroffen)

Die Archiv-API kostet nach **Variablen × Tagen**, nicht nach Requests. Ein
Zehnjahres-Tagesabruf mit zwölf Variablen ist teuer genug, dass:

- bei 6 parallelen Workern nach ~20 Punkten `429 Minutely API request limit exceeded`
  kommt, bei 3 Workern nach ~50,
- und danach `429 Hourly API request limit exceeded` — dann ist eine Stunde Pause
  fällig, unabhängig von der Parallelität.

Gegenmaßnahmen, in Wirkungsreihenfolge: nur die gebrauchten Variablen anfordern
(`fetch_daily(query, variables=[...])`), `http_retries` auf 8 hochsetzen (der
Backoff überspannt dann das Minutenfenster; bei 4 Versuchen sind es ~7 s und das
Limit kostet den Punkt statt Zeit), Worker auf ≤ 3.

Für Massenabrufe über ganz Österreich ist Open-Meteo damit **kein** tragfähiger
Primärweg. GeoSphere SPARTACUS hat kein Limit dieser Art, dafür kein ET0 — deshalb
`remote_sensing_crop_forecast.drought.hargreaves_et0` (FAO-56, temperaturbasiert).

Nebenbefund: SPARTACUS `SA` ist **Sonnenscheindauer in Sekunden**, nicht
Globalstrahlung. Wer daraus Strahlung will, braucht Ångström-Prescott.

### 2.3 Nicht gewählt
- **ECMWF CDS (ERA5 direkt)**: Account + `cdsapi`, Queue-Wartezeiten, GRIB — Open-Meteo
  serviert dasselbe ohne Reibung.
- **Copernicus Climate/Agriculture Data Store (AgERA5)**: gut für Klimaläufe, zu grob (9 km).
- **ZAMG/GeoSphere Stationsdaten (TAWES/klima-v2)**: Punktmessungen statt Raster —
  als Validierung interessant, nicht als Feature (Stationsabstand zu groß).

---

### 2.4 Subsaisonal: ECMWF EC46 über Open-Meteo — verifiziert 2026-12-02 (PoC)

SEAS5 und EC46 sind seit Oktober 2025 offene Daten; Open-Meteo liefert beide ohne
Schlüssel. Endpoint `https://seasonal-api.open-meteo.com/v1/seasonal`.

| Abruf | Ergebnis |
|---|---|
| `models=ecmwf_ec46&daily=temperature_2m_mean,temperature_2m_max,temperature_2m_min,precipitation_sum,et0_fao_evapotranspiration&forecast_days=46` | 46 Tage ab heute; je Variable der Name ohne Suffix **plus** `_member01`..`_member50`. °C, mm |
| `weekly=temperature_2m_anomaly,precipitation_anomaly` | Ensemble-Mittel-Anomalie gegen das Modellklima, Wochen Mo–So, °C bzw. mm/Woche; 6 Wochen gefüllt |
| `weekly=temperature_2m_efi,precipitation_efi` | Extreme Forecast Index, dimensionslos |
| `weekly=precipitation_sum`, `..._sum_anomaly`, `temperature_2m_max_anomaly`, `et0_..._anomaly` | **ungültig** (400) |
| `past_days=92&forecast_days=0` | nur die letzten ~32 Tage gefüllt, davor `null` |
| `start_date=2025-05-01` | 400: erlaubt erst ab 2025-09-01 |

Fallen:

- **Der Name ohne Suffix ist der Kontrolllauf, nicht das Ensemble-Mittel.** Am
  15.1.2027 im Marchfeld: ohne Suffix −5,6 °C, Mittel der 50 Member +1,6 °C. Es sind
  51 gleichwertige Member.
- Die Antwort nennt **keinen Laufzeitpunkt**. Der Cache-Schlüssel trägt deshalb das
  UTC-Abrufdatum (`sources/subseasonal.py`).
- **Kein Archiv früherer Läufe.** Für einen Backtest mit Vorlaufzeit muss jeder Lauf
  selbst archiviert werden (`scripts/subseasonal_outlook.py --archive`). Der Cache
  ist dafür nicht da: Er hat eine TTL.
- Die Rohwerte sind nicht biaskorrigiert (36 km, Modellklima). Die Wochenanomalie ist
  es implizit, weil sie gegen das Modellklima gerechnet ist; sie wird auf die
  SPARTACUS-Klimatologie gesetzt.

### 2.5 EC46-Archiv: ECMWF S2S über den ECMWF Data Store — Schema verifiziert 2026-12-02 (ADR-0009)

Nur zur **Auswertung**, hinter einem kostenlosen Account (ADR-0009). Was geliefert
wird, ohne Schlüssel gelesen aus `https://ecds.ecmwf.int/api/retrieve/v1/processes/s2s-forecasts`
(Request-Schema) und dem `constraints`-Link der Collection
`https://ecds.ecmwf.int/api/catalogue/v1/collections/s2s-forecasts`:

| Schlüssel | Werte (Auszug) |
|---|---|
| Dataset | `s2s-forecasts` (Echtzeit), `s2s-reforecasts` (zusätzlich `hyear`, `hmonth`, `hday`) |
| `origin` | `ecmwf` (nicht `ecmf`) |
| `forecast_type` | `control_forecast`, `perturbed_forecast` |
| `level_type` | `single_level` |
| `variable` | `2_m_temperature` (**`2_m`**), `total_precipitation`, `maximum_2_m_temperature_in_the_last_6_hours`, `minimum_…`, `soil_moisture_top_20_cm`, `surface_solar_radiation_downwards`, … |
| `leadtime_hour` | `2_m_temperature`, Bodenfeuchte: Tagesmittel `0_24` … `1080_1104`; `total_precipitation`: ab Schritt 0 aufsummiert, `0`, `6`, … `1104`; Tmax/Tmin: `6` … `1104` |
| `year`/`month`/`day` | Strings; `time` `00:00` |
| `area` | `[N, W, S, E]` — unterstützt |
| `data_format` | nur `grib` |

ECMWF (laut Constraints und S2S-Wiki): 00 UTC, Mo + Do ab 2015-01-01 (je ~417 Läufe
bis 2022), täglich ab 2023-06-28; **574 Donnerstage 2015–2025**. 46 Tage, 1,5°-Raster,
50 gestörte Member vor 2023-06-28, 100 danach (Kontrolle separat). Verzögerung 48 h.
CC BY 4.0 (ECMWF). Einheiten laut Wiki: `2t` K, `tp` kg m-2.

Zugang: `cdsapi>=0.7.7`, URL `https://ecds.ecmwf.int/api`, Token aus `RSCF_ECDS_KEY`
oder `~/.ecdsapirc` (**nicht** `~/.cdsapirc` — die gehört dem Copernicus CDS). Die
Lizenz muss einmal von Hand auf der Datensatzseite akzeptiert werden. GRIB lesen:
`cfgrib` + `eccodes` **plus `eccodeslib`** (die C-Bibliothek als Wheel; ohne sie:
„Cannot find the ecCodes library“). Alles im Extra `s2s`.

Mit Token verifiziert am 2026-12-03: alle 574 Läufe in 264 Monats-Requests (mehrere
Tage pro Request gehen), 800 MB, 3–4 min Warteschlange je Request, gut 8 h insgesamt.
`2t` kommt in K, `tp` in kg m**-2. **Bis Mai 2015 hat EC46 nur 32 Tage**
(`leadtime_hour` bis `744_768` bzw. `768`); `load_daily` füllt auf 46 mit NaN.

Zusatzfelder (`s2s.EXTRA_GROUPS`), verifiziert am 2026-12-11 an den geladenen Dateien
`ecmwf/tmax/2015.grib` und `ecmwf/land/2015.grib` (Kurzname, Einheit):

| `variable` | GRIB | Einheit | `leadtime_hour` |
|---|---|---|---|
| `maximum_2_m_temperature_in_the_last_6_hours` | `mx2t6` | K | `6` … `1104` |
| `minimum_2_m_temperature_in_the_last_6_hours` | `mn2t6` | K | `6` … `1104` |
| `soil_moisture_top_20_cm` | `sm20` | **kg m-3** (nicht m³/m³: ÷ 1000) | Tagesmittel `0_24` … |
| `soil_moisture_top_100_cm` | `sm100` | kg m-3 | Tagesmittel |
| `2_m_dewpoint_temperature` | `2d` | K | Tagesmittel |
| `surface_solar_radiation_downwards` | `ssrd` | J m-2, ab Schritt 0 aufsummiert | `0`, `24`, … |
| `surface_latent_heat_flux` | `slhf` | J m-2, aufsummiert | `0`, `24`, … |

`load_daily` liest diese Gruppen noch nicht; ein Lesepfad (mit der Einheitenumrechnung)
gehört zum ersten Experiment, das sie braucht (Bodenfeuchte, `v2-experiments.md` Nr. 14).

## 3. Bodendaten

### 3.1 Gewählt: ISRIC SoilGrids v2.0 (global, REST) — verifiziert

- `GET https://rest.isric.org/soilgrids/v2.0/properties/query?lon=…&lat=…&property=clay&depth=0-5cm&value=mean`
- 250 m Auflösung, weltweit, kein Key.
- Properties: `bdod` (Lagerungsdichte), `cec`, `cfvo` (Grobanteil), `clay`, `sand`,
  `silt`, `nitrogen`, `phh2o`, `soc`, `ocd`, `ocs`, `wv0010`/`wv0033`/`wv1500`
  (Wassergehalt bei pF — daraus nutzbare Feldkapazität ableitbar).
- Tiefen: `0-5cm`, `5-15cm`, `15-30cm`, `30-60cm`, `60-100cm`, `100-200cm`.
- **Einheiten-Falle:** Antworten sind ganzzahlig skaliert. `unit_measure.d_factor`
  im Response nennt den Divisor (z.B. clay: `252` / `d_factor 10` = **25.2 %**).
  Der Code muss `d_factor` auswerten, nicht hart durch 10 teilen.
- Der Dienst war zwischenzeitlich pausiert → Retry/Cache und ein sauberer
  Fallback auf eBOD sind Pflicht.

### 3.2 Gewählt (Österreich, höherwertig): BFW eBOD / bodenkarte.at — verifiziert

- TileJSON: `https://bodenkarte.at/data/bodenkarte-tiles.json`
- Vector Tiles (MVT/pbf): `https://bodenkarte.at/data/bodenkarte-tiles/{z}/{x}/{y}.pbf`,
  Zoom 6–15, Bounds AT.
- Layer `bodenform_mpoly` mit u.a. `ackerwert`, `bodenart`, `bodentyp`,
  `ausgangsmaterial`, `gruendigkeit`, `durchlaessigkeit`, `bodenreaktion`, `bofo_id`.
- **Achtung, Fehlerquelle:** Die Attribute sind **ordinale Klassencodes, keine
  Messwerte**. `ackerwert = 5` heißt „hochwertig" (oberste von fünf Klassen), *nicht*
  fünf von hundert Punkten. Wer den Code als Punktwert liest, dreht die Bedeutung am
  unteren Ende um. Die Legenden stehen nicht in den Tiles, sondern in den publizierten
  Kartenstilen (`bodenkarte.at/styles/<feld>.json`, ein Layer je Klasse, benannt nach
  ihr) — daraus generiert `scripts/generate_ebod_legends.py` das Modul
  `ebod_legends.py`.
- Der **Ackerwert** (5 Klassen, geringwertig → hochwertig) ist trotzdem ein stark
  verdichtetes Standortpotenzial-Merkmal. Ergänzend liefern die Tiles Gründigkeit,
  nutzbare Feldkapazität (in mm-Klassen), Wasserverhältnisse, Durchlässigkeit,
  Bodenreaktion, Humus- und Kalkgehalt.
- Abfrage für einen Punkt: Tile bei z=15 bestimmen (mercantile), pbf laden,
  dekodieren (mapbox-vector-tile), Polygon suchen, das den Punkt enthält.
- Lizenz CC BY 3.0 für das 1×1-km-Raster; hochauflösende Shapefiles mit allen
  Attributen sind beim BFW **kostenpflichtig** erhältlich (Abt. Landwirtschaftliche
  Böden) — Option, falls die Tiles zu grob werden.

### 3.3 Ergänzend, nicht implementiert
- **eBOD Fachkarten**: Nitratrückhaltevermögen, nutzbare Feldkapazität (13 Themenkarten).
- **ESDAC / LUCAS Topsoil**: EU-Punktmessungen, gut zum Kalibrieren.
- **AGES BORIS/ABODAT**: Bodenzustandsinventur, kein offenes API.
- **Copernicus DEM GLO-30** (auf Earth Search!): Höhe, daraus Slope/Aspect/TWI —
  hoher Erklärwert für Wachstum, billig zu holen, da gleicher STAC-Katalog.

---

## 4. Kulturdaten (welche Kultur steht wann auf dem Punkt?)

### 4.1 Gewählt: AMA INVEKOS über LFRZ OGC API Features — verifiziert, der wichtigste Fund

Statt jährliche Österreich-GeoPackages (~mehrere GB) herunterzuladen, gibt es einen
**OGC API Features Dienst mit Punkt-/BBox-Abfrage**:

- Landing: `https://gis.lfrz.gv.at/api/geodata/i009501/ogc/features/v1/`
- Collections: `GET /collections?f=json` → **96 Collections** (verifiziert)
- Feldstücke: `i009501:invekos_feldstuecke_{2015…2021}` und
  `…_{2022_1,2022_2,…,2025_1,2025_2,2026_1}` (Frühjahr-/Winter-Stand)
- Schläge: `i009501:invekos_schlaege_{jahr}_polygon` und `…_point`
- Hofstellen: `i009501:invekos_hofstellen_{jahr}`
- Abfrage:
  `GET /collections/{id}/items?bbox={minlon},{minlat},{maxlon},{maxlat}&f=application/geo%2Bjson`
  (BBox in CRS84/WGS84 — Default, kein `bbox-crs` nötig; mit `bbox-crs`-Parameter
  lieferte der Dienst im Test 0 Features, also weglassen.)

Verifizierte Antwort-Attribute eines Schlags:

```json
{
  "fs_kennung": 115529469.0,
  "snar_bezeichnung": "WINTERWEICHWEIZEN",
  "snar_code": "138",
  "sl_flaeche_brutto_ha": 9.87725438,
  "kz_bio_oepul_jn": "N",
  "geo_id": 114097382,
  "geom_date_created": "2023-11-16T10:35:03+01:00",
  "inspire_id": "https://data.inspire.gv.at/0095/…/MFA-2025"
}
```

Damit ist die Kernfrage gelöst: **`snar_code` / `snar_bezeichnung` = Kulturart,
pro Schlag, pro Jahr, 2015–2026, für ganz Österreich, gratis, ohne Auth.**
Zusätzlich: `kz_bio_oepul_jn` = Bio-Kennzeichen, `sl_flaeche_brutto_ha` = Fläche.

Wichtig für Zeitreihen: Ein Punkt kann pro Jahr in mehreren Schlägen liegen (Grenzen
verschieben sich, Punkt exakt auf Kante). Wir fragen mit einer kleinen BBox um den
Punkt ab und filtern anschließend geometrisch mit `shapely.contains`.

Feldstück vs. Schlag: **Feldstück** = Bewirtschaftungseinheit mit einer Nutzungsart;
**Schlag** = zusammenhängende Fläche eines Feldstücks mit *einer* Kulturart in *einer*
Vegetationsperiode. Für uns ist der Schlag die richtige Einheit.

Verifizierte Dienst-Limits (relevant für Stichprobenziehung, getestet 2026-08):

- `limit` ist **hart auf 100** gedeckelt, egal was angefragt wird.
- Der OGC-Parameter `offset` wird **ignoriert**; Paging läuft über `startIndex`
  aus dem `next`-Link.
- Attributfilter (`?snar_code=105`) werden **ignoriert** — der Dienst liefert
  trotzdem alle Kulturen. Kulturspezifisch abfragen geht also nicht, es muss
  clientseitig gefiltert werden.

**Fehlende Releases und Ausfälle (verifiziert 2026-12-28).** Eine Collection, die es
nicht gibt, antwortet mit **HTTP 404** (HTML-Seite): geprüft an
`…_schlaege_2027_1_polygon` und `…_2027_2_polygon` (noch nicht veröffentlicht) und an
2014 und 2010 (vor Beginn der Reihe); `…_2025_2_polygon` antwortet 200.
`/collections?f=json` führt 2026 bisher nur als `2026_1`. Für den Code heißt das: 404 =
noch nicht veröffentlicht, also „kein Schlag"; jeder andere Fehler ist ein Ausfall und
wird ausgelöst, wenn kein Release des Jahres geantwortet hat (`sources/crop.py`).

### 4.2 Bulk-Download (für Training)

Für einen Massen-Backfill (Millionen Punkte) ist die Feature-API zu langsam.
Direkte Datei-Downloads (verifiziert aus den INSPIRE-Metadaten):

- `https://inspire.lfrz.gv.at/009501/ds/inspire_schlaege_{jahr}_polygon.gpkg.zip`
- `https://inspire.lfrz.gv.at/009501/ds/inspire_schlaege_{jahr}_polygon.gml.zip`
- dito `_point.*`
- GeoPackage-CRS: **EPSG:31287** (MGI / Austria Lambert) → Reprojektion nötig.
- Metadatensuche: `https://geometadatensuche.inspire.gv.at/`, Downloaddienst-UUID
  `bda17d44-e4d8-47bb-bc76-8ed8d1728223`.
- Lizenz: CC BY 4.0, Namensnennung „Agrarmarkt Austria" verpflichtend.

Hinweis: Der CKAN-API-Pfad auf `data.gv.at` war im Test nicht maschinell erreichbar
(HTML statt JSON) — die INSPIRE-Metadatensuche ist der zuverlässigere Weg zu URLs.

### 4.3 Alternativen
- **Eurostat/JRC EuroCrops**: harmonisierte Kulturarten-Taxonomie über EU-Länder,
  inkl. Österreich — wertvoll, wenn wir das Modell über AT hinaus generalisieren wollen.
- **Copernicus HRL Crop Types / EUCROPMAP**: 10 m Raster, EU-weit, aber grobe
  Klassen und nur ausgewählte Jahre.

---

## 4b. Verwaltungsgrenzen (Region eines Punktes)

### Gewählt: Eurostat GISCO NUTS — verifiziert

INVEKOS liefert **keine** Verwaltungszuordnung (kein Bezirk, keine Gemeinde), siehe
die Attributliste oben. Für Stratifizierung und regionale Auswertungen holen wir die
Grenzen separat:

- `https://gisco-services.ec.europa.eu/distribution/v2/nuts/geojson/NUTS_RG_{01M}_{2024}_4326_LEVL_{3}.geojson`
- Ganz Europa in einer Datei (LEVL_3, 01M: ~28 MB), davon **35 AT-Features**.
  Wir filtern auf `CNTR_CODE == "AT"` und cachen die schlanke Datei —
  `sources/nuts.py`.
- **NUTS-2 ist für Österreich exakt das Bundesland** (AT11 Burgenland … AT34
  Vorarlberg). Deshalb sind die neun Namen in `BUNDESLAND_BY_NUTS2` fest hinterlegt
  statt ein zweiter Download.
- Lizenz: © EuroGeographics für die administrativen Grenzen, Namensnennung nötig.

## 4c. Ertrag (Zielvariable) — verifiziert, implementiert

Eigenes Dokument, weil die Antwort nuanciert ist: punktgenaue Erträge sind
öffentlich nicht verfügbar, regional aggregierte schon. Siehe
[yield-target.md](yield-target.md) für die Begründung und die Alternativen;
hier steht nur der Endpunkt, wie ihn `sources/yield_stats.py` aufruft.

```
GET https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/apro_cpshr
    ?format=JSON&lang=EN&geo=AT12&time=2022&time=2023
```

`time` ist wiederholbar — ein Request pro Bundesland deckt alle Jahre ab.
Antwort ist JSON-stat 2.0 mit den Dimensionen `freq / crops / strucpro / geo / time`
(79 Kulturcodes, 5 `strucpro`-Kennzahlen). Erneut live geprüft **2026-09-04** für
AT12, 2021–2023.

**Zwei Fallen, beide bestätigt:**

1. **`YLD_HUMD_EU_T_HA` ist für Österreich leer.** Für jede geprüfte Kultur kommt
   `None` zurück. Der Ertrag muss aus `HPRD_HUMD_EU_THS_T / AR_THS_HA` gerechnet
   werden. Wer die veröffentlichte Zelle liest, bekommt eine leere Tabelle und hält
   sie für „keine Daten für diese Region".
2. **`value` ist eine dünn besetzte Map auf einen flachen Row-Major-Index** über
   `size`, nicht eine Liste von Datensätzen. Eine fehlende Zelle ist ein *fehlender
   Schlüssel*, kein `null`. Nicht gemeldet ist nicht null und erst recht nicht 0.

Gegenprobe AT12 2023 gegen [yield-target.md](yield-target.md), auf den Cent gleich:
`C1111` 6,09 · `C1310` 6,05 · `C1500` 8,40 · `I1111` 3,28 · `R2000` 69,48 t/ha.

`C2000` (Leguminosen) steht im Katalog, hat für AT12 aber weder Fläche noch Ernte —
solche Zellen werden übersprungen, nicht als Null gezählt.

---

## 5. Prognosemodell: TiRex-2

- Repo: `https://github.com/NX-AI/tirex-2`, Weights: `NX-AI/TiRex-2` (Hugging Face)
- Lizenz **Apache-2.0**, Install `pip install tirex-2` (Linux/macOS; Docker sonst)
- 38.4 M aktive Parameter univariat, +44.1 M für multivariat
- **Entscheidend für uns:** unterstützt `past_covariates` *und* `future_covariates`.
  Damit können wir NDVI-Historie als Target und Wetter (inkl. AROME-Forecast aus
  GeoSphere `nwp-v2`) als bekannte Zukunfts-Kovariate füttern.
- Zero-Shot brauchbar, Finetuning möglich → deckt beide Projektphasen.

Minimalbeispiel:

```python
import torch
from tirex2 import TimeseriesType, load_model

model = load_model("NX-AI/TiRex-2", device="cpu")
ts = TimeseriesType(target=context.unsqueeze(0), past_covariates=None, future_covariates=None)
forecast = model.forecast([ts], prediction_length=32, output_type="numpy")[0]
```

Konsequenz für das Datenmodell: TiRex-2 will **regelmäßig gesampelte** Zeitreihen.
Sentinel-2 liefert irreguläre, wolkenlückige Beobachtungen. Deshalb muss die
Pipeline auf ein festes Raster (Vorschlag: **5-Tage-Dekaden oder 10-tägig**)
resamplen und Lücken interpolieren — mit einer Beobachtungs-Maske als Kovariate,
damit das Modell echte von interpolierten Werten unterscheiden kann.

---

## Offene Punkte / Risiken

1. **Rate-Limits** sind bei GeoSphere und Open-Meteo dokumentiert, aber unbeziffert.
   Persistentes Caching ist keine Optimierung, sondern Voraussetzung.
2. **COG-Punktabruf skaliert schlecht** für Trainingsmengen: ein Punkt × 12 Bänder ×
   ~70 Szenen/Jahr = ~840 Range-Requests. Für Backfill auf CDSE Statistical API
   oder lokale Tile-Extraktion wechseln.
3. **SoilGrids-Verfügbarkeit** war zeitweise abgeschaltet → eBOD als AT-Fallback.
4. **S2-Baseline-Bruch** (Offset −1000 ab PB 04.00) betrifft `sentinel-2-l2a`;
   `sentinel-2-c1-l2a` wählen wir genau deshalb.
5. **Kulturart-Zuordnung an Schlaggrenzen**: 10-m-Pixel mischen Nachbarkulturen.
   Für Trainingsdaten Punkte mit Mindestabstand zur Schlaggrenze (z.B. 20 m) erzwingen.
6. **Lizenz-Compliance**: AMA (CC BY 4.0) und BFW (CC BY 3.0) verlangen Namensnennung —
   muss im späteren Frontend erscheinen.

## Quellen

- [Copernicus Data Space Ecosystem – APIs](https://dataspace.copernicus.eu/analyse/apis)
- [Copernicus Data Space Ecosystem – openEO API](https://dataspace.copernicus.eu/analyse/apis/openeo-api)
- [Earth Search by Element 84](https://element84.com/earth-search/)
- [Element84 – Earth Search v1 datasets](https://element84.com/geospatial/introducing-earth-search-v1-new-datasets-now-available/)
- [Microsoft Planetary Computer – Sentinel-2 L2A](https://planetarycomputer.microsoft.com/dataset/sentinel-2-l2a)
- [Planetary Computer Hub retirement (Data/APIs unaffected)](https://github.com/microsoft/PlanetaryComputer/discussions/347)
- [GeoSphere Austria Data Hub](https://data.hub.geosphere.at/group/raeumliche-daten)
- [GeoSphere Dataset API Doku](https://dataset.api.hub.geosphere.at/v1/docs/) · [Repo](https://github.com/Geosphere-Austria/dataset-api-docs/)
- [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) · [Historical Forecast API](https://open-meteo.com/en/docs/historical-forecast-api)
- [ISRIC SoilGrids REST API](https://rest.soilgrids.org/query.html) · [SoilGrids Doku](https://docs.isric.org/globaldata/soilgrids/)
- [BFW – Digitale Bodenkarte (eBOD)](https://www.bfw.gv.at/digitale-bodenkarte-landwirtschaftlicher-boeden/) · [Datenzugang bodenkarte.at](https://bodenkarte.at/data/content/bfw/datenzugang.html)
- [AMA – Open Government Data](https://www.ama.at/allgemein/ueber-die-ama/ogd-open-government-data/)
- [INVEKOS Schläge Österreich 2024-1 (INSPIRE Metadaten)](https://geometadatensuche.inspire.gv.at/metadatensuche/FhHKXRQ9/api/records/bbd8ee1b-76a1-451f-88ef-84e9c7a1faaf)
- [Downloaddienst INVEKOS Österreich](https://geoportal.inspire.gv.at/metadatensuche/inspire/api/records/bda17d44-e4d8-47bb-bc76-8ed8d1728223)
- [NX-AI TiRex-2 (GitHub)](https://github.com/NX-AI/tirex-2) · [Hugging Face](https://huggingface.co/NX-AI/TiRex-2) · [Projektseite](https://nx-ai.github.io/tirex-2/)

## Sentinel-1: Radar, wo optisch nichts geht

**Quelle:** Microsoft Planetary Computer, Collection `sentinel-1-rtc` — radiometrisch
terrainkorrigiertes Gamma0, `float32`, projiziert. Zugriff über ein kurzlebiges
SAS-Token von einem **öffentlichen Endpunkt per GET, anonym verifiziert**; ADR-0001
(„frei und ohne Schlüssel") bleibt damit erfüllt.

**Warum nicht der naheliegende Katalog.** `sentinel-1-grd` liegt im selben STAC wie
unsere Sentinel-2-Daten und ist anonym herunterladbar — aber unbrauchbar: die Assets
sind ESAs Level-1-Messdateien, `uint16`, in Radargeometrie **ohne CRS**. Ein
Lat/Lon-Zugriff liefert dort nichts. Nutzbar würden sie erst nach Orbitdatei,
Kalibrierungs-LUT, Terrainkorrektur gegen ein DEM und Speckle-Filterung — die volle
SNAP-Kette.

**Warum überhaupt.** Gemessen an unseren eigenen Daten, nicht angenommen:

| | Sentinel-2 | Sentinel-1 |
|---|---|---|
| Sommer 2022, Marchfeld | **0 Szenen** (Katalog-Lücke) | 31 |
| November, Winterungen | 0 verwertbar | jede Aufnahme verwertbar |
| erste verwertbare Beobachtung im Kulturjahr | 13.12. / 24.12. / 07.01. | laufend |
| Rasterschritte belegt (Marchfeld 2024) | 30 von 44 | **41 von 44** |

**Die Falle: Einfallswinkel sieht aus wie Wachstum.** Rückstreuung hängt von der
Aufnahmegeometrie ab. An einem Marchfelder Punkt im Mai 2024 lag VV bei −9.35 dB aus
Orbit 124 und −15.55 dB aus demselben Orbit zwölf Tage früher, dazwischen −12.79 dB
aus Orbit 73 — sechs Dezibel Unterschied, ohne dass auf dem Feld etwas geschehen wäre.
Deshalb führt **`s1_ratio_db` (VH/VV)** die Kovariatenliste an: beide Polarisationen
verschieben sich gemeinsam, das Verhältnis teilt die Geometrie weitgehend heraus
(Spanne 2.0 dB statt 6.2 dB). Die Rohbänder bleiben erhalten, weil VV auf
Oberflächenrauigkeit und Bodenfeuchte reagiert — also auf das, was ein frisch
bestelltes Feld überwiegend ist —, und `s1_orbit` wird mitgeführt, damit ein Modell
die Geometrie abbilden kann, statt sie nur unterdrückt zu bekommen.

**Keine Orbit-Normalisierung**, bewusst: ein Offset je Orbit aus der Saison zu
schätzen benutzt Beobachtungen von *nach* dem Prognosezeitpunkt. Genau das Leck, das
diese Pipeline vermeiden soll.

Gemittelt wird in linearer Leistung und erst danach logarithmiert — das Dezibel eines
Mittels ist nicht das Mittel der Dezibel.
