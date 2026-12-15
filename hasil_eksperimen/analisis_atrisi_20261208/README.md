# Analisis atrisi emiten (8 Desember 2026)

Jalankan: `python3 -I analisis_atrisi.py`. Hanya membaca data tersimpan.

**Mekanisme.** `relative_volume_20 = V_t / rata-rata V 20 sesi` (`pilot/src/uma_pilot.py`, `make_features`).
Bila saham tidak diperdagangkan 20 sesi beruntun, penyebutnya nol, fitur tak terdefinisi, dan anchor dibuang.

**Tujuh emiten** (`emiten.csv`):
- MKNT, POLL, dan TOPS: volume terakhir 1 Juli 2024, lalu nol sampai 30 Sep 2026 (tidak ada di validasi maupun uji).
- PLIN (30 Jan 2025), BEBS (14 Feb 2025), dan HITS (25 Mar 2025): berhenti, jadi tidak ada di uji.
- WMPP: volume nol 13 Mei 2024 – 3 Mar 2026, lalu aktif lagi (tidak ada di validasi, ada di uji).
- Ketujuhnya hanya punya 1 pengumuman UMA (HITS). TOPS saat ini ada di papan Pemantauan Khusus.

**Dampak lebih luas** (`sesi_volume_nol_per_partisi.csv`): sesi emiten yang terbuang karena jendela volume nol
20 sesi sebanyak 2,1% (latih, 13 emiten), 3,5% (validasi, 13 emiten), dan 7,2% (uji, 30 emiten).

**Batas.** Volume nol berkepanjangan konsisten dengan suspensi, tetapi data suspensi BEI tidak dikumpulkan.
Status papan pencatatan diambil dari profil BEI saat ini, bukan status historis.
