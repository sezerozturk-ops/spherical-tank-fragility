# Dataset corrections (revision 1)
1. Damage states recomputed for all tanks from Max_Plastic_Strain using one threshold set (1/2/3/5 %). 33 rows changed (31 in Model 2, DS2 -> DS1).
2. Duplicate ground-motion records removed (same record run twice under two categories; FE responses identical): positions 79 (RSN 721), 110 (RSN 821), 109 (RSN 1605), 104 (RSN 1509); first occurrence kept. 120 -> 116 records, 720 -> 696 analyses.
3. PGA entry corrected: record 57 (TCU071, RSN 1507) 0.25397 -> 0.65129 g; record 2 (TCU101, RSN 1528) 0.21192 -> 0.25849 g (larger horizontal component).
4. Known input issue (kept, sensitivity tested): record 56 (TCU070, RSN 1506) was run with the N component as vertical (0.1605 g instead of 0.0779 g). Removing it changes fragility theta by <=1.7 %, beta by <=6.4 %; grouped-CV scores change within CV std.
5. Acceleration boundary condition uses 10.0 m/s2 per g (not 9.81); state in the paper.

## Kahramanmaraş PGA labels (Nov 11)
PGA recomputed as the larger of the two applied horizontal components (peak / 981 cm/s²) from the supplied Excel/AFAD files for stations 2708, 2718, 3126, 3129, 3123, 3139, 4615 and 2712. Previous labels did not match any applied component for 2708, 3126, 3129, 3123 (and were the E component for 2718, 3139, 4615).
- 2712: full-record peak used (0.6038 g, E). Excel sheet carries the note "Analize 35 saniye alındı?" — if only the first 35 s were applied, PGA would be 0.195 g. UNRESOLVED.
- 3137 (label 0.6831) and NAR (label 0.6916): not matching supplied files (3137 E 0.762/N 0.434; NAR E 0.590/N 0.659); applied versions unrecoverable (hard drives lost in 2023) -> labels kept. Sensitivity test done (RF, main input set, record-grouped 5-fold CV, 10 repetitions, PGA of both records replaced by file values): all metrics changed by <=0.001 (acc 0.7731 -> 0.7728, bal. acc 0.6416 -> 0.6407, macro-F1 0.6150 -> 0.6142, MCC 0.6802 -> 0.6798).

## Intensity measures (Nov 12) — see ../IM/
All 116 records now have time histories processed: Sa,gm / Sa,max at each tank's liquid-filled T1 (5 % damping, Nigam-Jennings), average Sa (0.2T–1.5T, 8 periods), Arias intensity, PGV.
- Records 1–75, 99–106 (PEER NGA-West2, AT2 unscaled): RSN matched to dataset PGA within 0.01 %.
- 76–96: PEER Far-Fault set; 97 Barstow, 98 Fun Valley (Landers 1992): CESMD (Barstow processed V2; Fun Valley raw SMC, detrended + 0.1–25 Hz band-pass by authors; PGA 0.2153 g vs label 0.2159 g).
- 107–116 Kahramanmaraş: AFAD files / Excel supplied by the author. 108 (2712): window from 30 s as applied. 112 (3137) and 115 (NAR): applied version unverifiable (label PGA does not match supplied files) — label kept, Sa from supplied files.
- PGV bug (cm/s² integrated with extra ×981) fixed on Nov 12; PGV-based CV rerun.
