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
