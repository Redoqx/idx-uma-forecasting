# Penyimpangan protokol (dicatat 15 Des 2026, sebelum skor holdout B dihitung)

## 1. Holdout B tidak dievaluasi
- Arsip UMA live di endpoint IDX (diambil 15 Des 2026, `raw/announcements/idx_uma_live_20261215.json`)
  hanya memuat pengumuman sampai **30 Okt 2026**; tidak ada satu pun untuk November-Desember.
- Hari tanpa arsip tidak boleh dianggap negatif (aturan yang sama dengan data proposal). Dengan anchor mulai
  19 Okt 2026, jendela label h = 3 yang lengkap hanya menyisakan sekitar 7 sesi anchor (19-27 Okt).
- Karena itu holdout B **tidak dihitung sama sekali**. Tidak ada skor model untuk periode setelah 30 Sep 2026.
- Rencana: ulangi B dengan protokol, kode, dan model yang sama setelah arsip IDX diperbarui (cek berkala).

## 2. Bug paginasi pada `unduh_dan_bangun.py` (hanya B)
- `indexFrom` pada endpoint IDX adalah nomor halaman, bukan offset baris (kode pilot memakai offset; aman karena
  pilot hanya satu halaman). Bug ini menghentikan `run_B` sebelum ada data harga B yang diunduh.
- Tidak memengaruhi holdout A: A memakai snapshot arsip yang sama dengan run asli.

## 3. Temuan sampingan: konsistensi arsip
- Arsip live memuat 1.171 pengumuman unik (19 Des 2023 - 30 Okt 2026). Semua 1.136 pengumuman live sampai
  30 Sep 2026 identik dengan snapshot (ticker, tanggal, nomor); tidak ada yang hanya ada di live.
- 33 pengumuman snapshot (Okt-Des 2023) tidak lagi ada di live karena jendela arsip bergeser.
