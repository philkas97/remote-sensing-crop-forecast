#!/usr/bin/env bash
# Füllt die Open-Meteo-Lücke der v3-Standorte, im Takt der Quote statt so schnell wie möglich.
#
# Der Sammellauf vom 8.9. holte alle drei Pflichtquellen sauber, aber 103 von 200
# Standorten haben keine Open-Meteo-Spalten: das Archiv rechnet nach Variablen x Tagen
# ab, und sieben Jahre x dreizehn Variablen je Standort reißen nacheinander drei
# verschiedene Deckel — pro Minute, pro Stunde, pro Tag.
#
# Deshalb ist dieser Loop bewusst langsam:
#
# * **Ein Worker.** Vier Worker lösen den Minutendeckel schon nach ein paar Standorten
#   aus. Der teure Teil eines Nachlaufs ist ohnehin nicht die Zeit — Sentinel-2 kommt
#   aus dem Cache, ein Standort kostet Sekunden statt Minuten.
# * **Ein kleiner Schub, dann eine Stunde Pause.** Der Stundendeckel ist der bindende;
#   ihn zu überrennen kostet nur Fehlversuche, die den Standort unverändert lassen.
#
# Sicher ist das, weil `_completed` einen Standort erst als fertig anerkennt, wenn
# open_meteo in keinem Versuch gescheitert ist — ein Fehlversuch schreibt die Serie
# zwar neu, aber der Standort bleibt für den nächsten Schub in der Liste.
set -u
OUT="${1:-data/sites}"
BATCH="${2:-25}"
PAUSE="${3:-3600}"
LOG="data/logs/openmeteo_loop_$(date +%Y%m%d_%H%M).log"

remaining() {
  uv run python - "$OUT" <<'PY'
import glob, os, sys
import pandas as pd
series = os.path.join(sys.argv[1], "series", "*.csv.gz")
missing = 0
for path in glob.glob(series):
    if not any(c.startswith("open_meteo_") for c in pd.read_csv(path, nrows=0).columns):
        missing += 1
print(missing)
PY
}

echo "Schübe à $BATCH Standorte, 1 Worker, $PAUSE s Pause -> $LOG" | tee -a "$LOG"
for round in $(seq 1 40); do
  before=$(remaining)
  echo "[$(date +%H:%M)] Runde $round: $before Standorte ohne Open-Meteo" | tee -a "$LOG"
  [ "$before" -eq 0 ] && { echo "FERTIG" | tee -a "$LOG"; break; }

  ( ulimit -n 8192
    uv run python scripts/build_sites.py --out-dir "$OUT" collect \
      --workers 1 --limit "$BATCH" \
      --require open_meteo geosphere sentinel2 apolis >> "$LOG" 2>&1 )

  after=$(remaining)
  echo "[$(date +%H:%M)] Runde $round: $((before - after)) gefüllt, $after offen" | tee -a "$LOG"
  [ "$after" -eq 0 ] && { echo "FERTIG" | tee -a "$LOG"; break; }
  echo "[$(date +%H:%M)] warte $PAUSE s auf das nächste Stundenfenster" | tee -a "$LOG"
  sleep "$PAUSE"
done
