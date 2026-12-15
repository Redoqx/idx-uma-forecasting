# Analisis kenaikan prevalensi dan pelanggaran FPR (8 Desember 2026)

Hanya membaca artefak run beku `penelitian_revisi_giga_v1`, baseline heuristik, dan arsip UMA.
Tidak ada model yang dilatih ulang. Jalankan: `python3 -I analisis_prevalensi.py`.

Temuan:
1. **Arsip lengkap untuk 2024–2026.** Nomor urut pengumuman bersambung 1..262 (2024), 1..541 (2025),
   dan 1..324 (2026). Di 2024 dan 2025 masing-masing ada satu nomor hilang dan satu nomor dobel
   (`kelengkapan_arsip.csv`). Jadi kenaikan jumlah UMA bukan artefak arsip.
2. **Penerbitan UMA naik sekitar 2x di seluruh bursa.** Rata-rata 21,8/bulan (2024), 29,7 (validasi),
   dan 45,8 (uji). Di kohort: 4,5, 5,7, dan 9,1. Prevalensi kohort 0,371%, 0,519%, dan 0,774%
   (`ringkasan_partisi.csv`).
3. **FPR uji bulanan berkorelasi dengan jumlah UMA bursa**, r = 0,70–0,77 untuk LR, RF, XGBoost,
   dan heuristik (15 bulan; `ringkasan.json`).
4. **Lima bulan uji dengan ≥60 UMA** (Agu, Sep, Okt, Des 2025, Jan 2026) memuat 34% hari negatif
   tetapi 48% FP RF. FPR RF di bulan-bulan itu 9,87%, di bulan lain 5,54%. **Ambang 60 dipilih setelah
   melihat data.** Bulan validasi maksimum hanya 42 UMA.
5. Di luar bulan ramai, FPR RF masih di atas 5%, jadi volume UMA tidak menjelaskan seluruh pelanggaran.
6. Mekanisme "hari dekat UMA sebelumnya" tidak berlaku, karena desain sudah mengecualikan 20 sesi
   setelah tiap pengumuman (dicek dengan assert).

Batas: data tidak bisa membedakan lonjakan aktivitas pasar dari perubahan kebijakan penerbitan oleh bursa.
Korelasi dihitung dari 15 titik bulanan dan bersifat deskriptif.
