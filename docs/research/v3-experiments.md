# v3: Experimente des Praxispakets

Zweig `v3/practical`, Spec `docs/specs/practical/spec.md`. Je Ticket ein eigener
Abschnitt mit Frage, Kriterium, Ergebnis und Urteil.

## T10 — Produktivitätsindex gegen die amtlichen Erträge

### Kriterium (festgelegt vor der Rechnung, 2026-12-13)

Frage: Trennt die über die Saison absorbierte Strahlung (FAPAR × Einstrahlung nach
Monteith, `apar_mj` aus `productivity.py`) innerhalb eines Bundeslandes das gute vom
schlechten Jahr so, wie es die amtliche Statistik sieht?

- Index je Feld-Saison aus `productivity.py`, gemittelt je Kultur × Bundesland × Jahr.
- Vergleich mit den amtlichen Erträgen (Eurostat `apro_cpshr`, NUTS-2, Ertrag =
  Erntemenge / Fläche) für 2019–2025, gerechnet mit `scripts/validate_yield.py`.
- Zellen (Kultur × Bundesland × Jahr) mit weniger als 5 Feldern bleiben draußen.
- **Bestanden**, wenn für **Winterweizen und Körnermais**, jede Kultur für sich, die
  Anomalie-Korrelation innerhalb des Bundeslandes (`r_within`: Index und Ertrag je
  nach Abzug des Mittels von Kultur × Bundesland) **r ≥ 0,5** beträgt **und** ihr
  95-%-Intervall **über 0** liegt.
- Verfehlt eine der beiden Kulturen das Kriterium, ist der Test nicht bestanden: Der
  Index wird nicht ausgeliefert, das Ergebnis wird hier beschrieben. Besteht er, kann
  die Feldprognose den Index liefern (eingeschaltet in T16).

Das Kriterium wird nach der Rechnung nicht geändert.

### Ergebnis (2026-12-13): nicht bestanden

| Kultur | Zellen (Bundesländer) | Jahre | r_within `apar_mj` | 95 %-Intervall | r ≥ 0,5 | Intervall > 0 | Urteil |
|---|---|---|---|---|---|---|---|
| Winterweizen | 22 (4: AT11, AT12, AT22, AT31) | 2019–2024 | 0,35 | [0,02; 0,67] | nein | ja | verfehlt |
| Körnermais | 34 (5: AT11, AT12, AT21, AT22, AT31) | 2019–2025 | 0,45 | [0,21; 0,65] | nein | ja | verfehlt |

Beide Kulturen liegen unter r = 0,5. **Der Produktivitätsindex wird nicht
ausgeliefert**; die Feldprognose liefert ihn nicht (T16 schaltet ihn nicht ein).

Wie gerechnet:

- 488 Sites aus `data/sites`, `data/wheat`, `data/extra_*` (jede Site einmal).
  Winterweizen = SNAR 138, 145 (Eurostat C1111, Weichweizen und Dinkel), Körnermais =
  SNAR 105, 106 (C1500, Körnermais und CCM). Hartweizen, Wintermenggetreide und
  Saatmais bleiben draußen, weil Eurostat sie anders zählt.
- Je Feld-Saison integriert von der Emergenz bis zum Zusammenbruch des Bestands
  (`yield_validation.season_metrics`); beim Winterweizen erst ab dem Wintertief, damit
  die Vorfrucht im August nicht als Weizen zählt. 1201 Feld-Saisonen nutzbar (635
  Weizen, 566 Mais); 73 ohne lesbaren Zyklus und 99 mit weniger als 30 % beobachteten
  Schritten fielen heraus.
- 77 Zellen, davon 62 mit mindestens 5 Feldern (5 bis 59 Felder je Zelle), 57 mit einem
  amtlichen Ertrag. **Winterweizen 2025 ist bei Eurostat auf NUTS-2 noch nicht
  veröffentlicht** (Stand der Daten 2026-12-01), daher fehlen die fünf
  Weizenzellen 2025. Für Weizen bleibt AT21 mit nur einer Zelle draußen (eine Anomalie
  aus einer Zelle ist auf beiden Seiten null).
- Intervall: Perzentil-Bootstrap über die Zellen (2000 Ziehungen, Seed 0). Zellen eines
  Jahres teilen das Wetter über die Bundesländer hinweg; das Intervall ist daher eher
  zu eng als zu weit.

Zur Einordnung, nicht zur Entscheidung: Die anderen Kandidaten liegen beim Weizen alle
darunter (r_within 0,15–0,27, alle Intervalle schließen 0 ein). Beim Mais erreichen
`lai_integral` (0,60 [0,38; 0,77]) und `fapar_days` (0,58 [0,37; 0,76]) die Schwelle.
Das ist ein Befund über zwölf Kennzahl-Kultur-Paare, nach der Rechnung gesehen, und kein
bestandener Test; ein Maisindex aus dem LAI-Integral bräuchte ein eigenes, vorher
festgelegtes Kriterium auf neuen Jahren.

Nachrechnen (leicht, ohne Netz bis auf den gecachten Eurostat-Abruf):

```
uv run python scripts/validate_yield.py \
    --sites data/sites data/wheat data/extra_legume data/extra_oilseed \
            data/extra_root_crop data/extra_spring_cereal \
    --out data/experiments/v3_yield_validation/cells.csv
```
