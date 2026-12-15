# Baseline heuristik satu-fitur (8 Desember 2026)

Analisis tambahan atas run beku `penelitian_revisi_giga_v1`. Tidak ada model yang dilatih ulang,
dan run beku tidak diubah. Hash panel dan kalender dicek terhadap `audit_before_training.json`.

Jalankan: `python3 -I baseline_heuristik.py` (sekitar 1,5 menit). Hasil rerun identik dengan run pertama.

- Kandidat: 7 fitur x 2 arah, dipakai langsung sebagai skor.
- Pemilihan utama: rata-rata AP dua lipatan development 2024 (aturan yang sama dengan pemilihan model).
  Hasilnya `abnormal_return` naik pada h = 1, 3, dan 5.
- Sensitivitas: pemilihan menurut AP validasi menghasilkan `return_1d`.
- Ambang: FPR validasi ≤ 5%, dikunci (`locked_before_test_h*.json`) sebelum skor uji dihitung.
- Bootstrap: fungsi, blok, dan seed sama dengan run beku (2.000 replikasi, blok 10/20/40).

Catatan kejujuran: periode uji sudah terpapar (P09), dan AP uji beberapa fitur tunggal sudah dilihat
saat memeriksa klaim reviewer, sebelum aturan ini ditulis. Perlakukan sebagai perbandingan post hoc.

Hasil utama, h = 3: AP heuristik 0,04988. RF − heuristik = 0,02844 [0,01668; 0,04327];
XGBoost − heuristik = 0,02042 [0,00393; 0,04021]; LR − heuristik = 0,00908 [−0,00072; 0,01852].
