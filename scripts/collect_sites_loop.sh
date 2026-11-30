#!/usr/bin/env bash
# Sammelt in kurzen Schüben und hält an, wenn das Netz weg ist.
#
# Zwei getrennte Probleme, zwei Vorkehrungen:
#
# 1. **Netzausfall.** Ohne Leitung liefert jeder Abruf einen leeren Bundle, der
#    Sammler schreibt keine Serie und arbeitet die Liste trotzdem ab. Bei einem
#    Ausfall über Nacht kostete das 75 Standorte in fünf Stunden — nichts verloren
#    (der Resume holt sie), aber fünf Stunden umsonst. Deshalb wird vor jedem Schub
#    die Erreichbarkeit geprüft und bei Ausfall gewartet, statt zu arbeiten.
#
# 2. **Alterung des Prozesses.** Ein Langläufer degradiert nach Stunden auch ohne
#    Netzausfall. Jeder Schub bekommt deshalb einen frischen Prozess.
#
# Sicher ist beides nur, weil der Resume ehrlich ist: `_completed` erkennt einen
# Standort erst als fertig an, wenn keine Pflichtquelle gescheitert ist.
set -u
OUT="${1:-data/sites}"
BATCH="${2:-20}"
WORKERS="${3:-4}"
LOG="data/logs/sites_loop_$(date +%Y%m%d_%H%M).log"

probe() {
  curl -sf -o /dev/null --max-time 12 "https://earth-search.aws.element84.com/v1/" &&
  curl -sf -o /dev/null --max-time 12 "https://dataset.api.hub.geosphere.at/v1/datasets"
}

wait_for_network() {
  local waited=0
  until probe; do
    echo "[$(date +%H:%M)] Netz nicht erreichbar, warte 5 min (bisher ${waited} min)" | tee -a "$LOG"
    sleep 300
    waited=$((waited + 5))
  done
  [ "$waited" -gt 0 ] && echo "[$(date +%H:%M)] Netz zurück nach ${waited} min" | tee -a "$LOG"
  return 0
}

remaining_count() {
  uv run python - "$OUT" <<'PY'
import csv, json, pathlib, sys
out = pathlib.Path(sys.argv[1])
sites = [json.loads(l)["site_id"] for l in (out / "sites.jsonl").open()]
sd = out / "series"
required = ("geosphere", "sentinel2", "apolis")
done = set()
manifest = out / "manifest.csv"
if manifest.exists():
    for row in csv.DictReader(manifest.open()):
        if not any(s in (row.get("errors") or "") for s in required):
            done.add(row["site_id"])
print(sum(1 for s in sites if s not in done or not (sd / f"{s}.csv.gz").exists()))
PY
}

echo "Schübe à $BATCH Standorte, $WORKERS Worker -> $LOG"
for round in $(seq 1 200); do
  wait_for_network
  before=$(remaining_count)
  echo "[$(date +%H:%M)] Runde $round: $before offen" | tee -a "$LOG"
  [ "$before" -eq 0 ] && { echo "FERTIG" | tee -a "$LOG"; break; }

  ( ulimit -n 8192
    uv run python scripts/build_sites.py --out-dir "$OUT" collect \
      --workers "$WORKERS" --limit "$BATCH" \
      --require geosphere sentinel2 apolis >> "$LOG" 2>&1 )

  after=$(remaining_count)
  progress=$((before - after))
  echo "[$(date +%H:%M)] Runde $round: $progress geschafft, $after offen" | tee -a "$LOG"

  # Ein Schub ohne jeden Fortschritt heißt: die Quellen antworten nicht, obwohl die
  # Probe durchkam. Weiterlaufen würde die Liste leer durcharbeiten — also warten und
  # den nächsten Schub die Probe erneut machen lassen.
  if [ "$progress" -eq 0 ]; then
    echo "[$(date +%H:%M)] kein Fortschritt — 10 min Pause" | tee -a "$LOG"
    sleep 600
  fi
done
