# Anilocal Skip Analyzer v4 — Multi Seed Edition

Deteksi otomatis segmen intro dan outro dari file video anime menggunakan perceptual hashing dan diagonal frame matching.

---

## Fitur Utama

- **Multi-seed**: gunakan lebih dari satu episode referensi (`--intro-seed` / `--outro-seed`)
- **Intro-only / Outro-only**: scan hanya bagian yang dibutuhkan
- **Candidate preservation**: match pendek dengan similarity tinggi disimpan sebagai kandidat (`candidate: true`)
- **Auto-accept**: episode dengan `avgSimilarity >= 0.95` langsung diterima tanpa perlu review
- **Outro position filter**: hard reject match yang berada sebelum 60% durasi episode
- **Outro search window**: pencarian outro hanya dari persentase tertentu ke akhir (default 70%)
- **Debug mode**: breakdown per-seed per-episode untuk analisis mendalam
- **Output schema v4**: file JSON dengan prefix `.v4.`

---

## Requirements

```
opencv-python
numpy
plyer  # opsional, untuk notifikasi desktop
```

Install:

```bash
pip install opencv-python numpy plyer
```

---

## Format Seed Argument

```
EP:START-END
```

- `EP` — nomor episode (1-based, sesuai urutan file di folder)
- `START` / `END` — timestamp dalam format `MM:SS`, `HH:MM:SS`, atau detik

Contoh:

```
1:01:30-03:05
3:22:10-23:40
```

---

## Penggunaan

### Scan Intro saja

```bash
python anilocal_skip_analyzer_v4.py /path/to/anime \
  --intro-seed 1:01:30-03:05
```

### Scan Outro saja

```bash
python anilocal_skip_analyzer_v4.py /path/to/anime \
  --outro-seed 1:22:10-23:40
```

### Scan Intro + Outro sekaligus

```bash
python anilocal_skip_analyzer_v4.py /path/to/anime \
  --intro-seed 1:01:30-03:05 \
  --outro-seed 1:22:10-23:40
```

### Multi-seed (beberapa episode referensi)

```bash
python anilocal_skip_analyzer_v4.py /path/to/anime \
  --intro-seed 1:01:30-03:05 \
  --intro-seed 5:01:28-03:03 \
  --outro-seed 1:22:10-23:40 \
  --outro-seed 3:21:55-23:35
```

### Legacy (kompatibel dengan v3)

```bash
python anilocal_skip_analyzer_v4.py /path/to/anime \
  --seed-episode 1 \
  --intro 01:30-03:05 \
  --outro 22:10-23:40
```

---

## Semua Argumen

| Argumen                     | Default   | Keterangan                                                 |
| --------------------------- | --------- | ---------------------------------------------------------- |
| `folder`                    | _(wajib)_ | Folder berisi file video                                   |
| `--output`                  | `./packs` | Folder output hasil                                        |
| `--intro-seed EP:START-END` | —         | Seed intro (dapat diulang)                                 |
| `--outro-seed EP:START-END` | —         | Seed outro (dapat diulang)                                 |
| `--seed-episode N`          | —         | Legacy: nomor episode seed                                 |
| `--intro START-END`         | —         | Legacy: interval intro                                     |
| `--outro START-END`         | —         | Legacy: interval outro                                     |
| `--threshold`               | `0.85`    | Batas similarity minimum (0.50–1.00)                       |
| `--min-match-seconds`       | auto      | Minimum durasi run yang diterima (detik)                   |
| `--gap-tolerance`           | `4`       | Jumlah step yang boleh tidak cocok dalam satu diagonal run |
| `--outro-search-window`     | `70`      | Mulai cari outro dari persentase ini ke akhir              |
| `--debug-match`             | off       | Aktifkan debug breakdown per-seed                          |
| `--no-notify`               | off       | Nonaktifkan notifikasi desktop                             |

---

## Output

Semua file disimpan di folder `packs/` (atau folder yang ditentukan `--output`):

| File                         | Keterangan                                        |
| ---------------------------- | ------------------------------------------------- |
| `{nama}.v4.skip.json`        | Data skip pack utama (schema v4)                  |
| `{nama}.v4.report.txt`       | Laporan teks per episode                          |
| `{nama}.v4.debug_report.txt` | Laporan debug detail (hanya jika `--debug-match`) |

### Struktur JSON Output

```json
{
  "schemaVersion": 4,
  "app": "Anilocal Skip Analyzer",
  "type": "skip-pack",
  "folderName": "...",
  "generatedAt": "2026-01-01 12:00:00",
  "analysis": {
    "similarityThreshold": 0.85,
    "introSeeds": [...],
    "outroSeeds": [...]
  },
  "summary": {
    "totalEpisodes": 12,
    "introDetected": 11,
    "outroDetected": 10
  },
  "groups": { "intro": [...], "outro": [...] },
  "episodes": [
    {
      "episodeNumber": 1,
      "fileName": "Episode 01.mkv",
      "reviewRequired": false,
      "skip": {
        "intro": {
          "start": 90,
          "end": 185,
          "confidence": 0.95,
          "confidenceLabel": "high",
          "similarity": 0.9712,
          "reviewRequired": false,
          "candidate": false,
          "matchedSeed": { "episode": 1, "type": "seed" }
        },
        "outro": { ... }
      }
    }
  ]
}
```

---

## Logika Matching

1. Setiap seed di-hash menggunakan **perceptual hash** (pHash 16×16) per frame (interval 2 detik)
2. Untuk setiap episode non-seed, frame di-hash pada **window** yang relevan
3. Dilakukan **diagonal matching** pada matriks similarity untuk menemukan run yang konsisten
4. Jika ada beberapa seed, dipilih seed dengan `avgSimilarity` tertinggi
5. Jika run terlalu pendek tapi similarity tinggi (≥ 0.80), disimpan sebagai **kandidat**

### Threshold Confidence

| avgSimilarity | Confidence | Label  |
| ------------- | ---------- | ------ |
| ≥ 0.97        | 0.95       | high   |
| ≥ 0.93        | 0.90       | high   |
| ≥ 0.88        | 0.82       | high   |
| ≥ 0.80        | 0.72       | medium |
| < 0.80        | 0.60       | low    |

- `avgSimilarity >= 0.95` → `reviewRequired: false` (auto-accept)
- `confidence < 0.72` → `reviewRequired: true`

---

## Format Video yang Didukung

`.mp4` `.mkv` `.avi` `.mov` `.webm`

---

## Contoh Output Terminal

```
Anilocal Skip Analyzer v4
Folder            : /anime/Frieren S2
Scan modes        : intro  +  outro
Loaded seeds      : intro=2  outro=1
Similarity thresh : 0.85
Gap tolerance     : 4 steps (8s)
Auto-accept sim   : >= 0.95

Analyzing intro  [2 seed(s)]
  Seed #1 ep1: 01:30-03:05 (95s)  min_span=52s
  Seed #2 ep5: 01:28-03:03 (95s)  min_span=52s
  Matching against 12 episodes...
  Intro: [████████████████████████] 100.0% (12/12) ETA 00:00

========================================
Results
========================================
Intro detected : 11/12  (+1 cand.)
Outro detected : 10/12
Total time     : 03:21
```

---

## Tips

- Gunakan episode di **tengah series** sebagai seed untuk representasi yang lebih baik
- Tambah seed dari episode berbeda jika intro berubah di pertengahan season
- Gunakan `--debug-match` untuk mendiagnosis episode yang tidak terdeteksi
- Turunkan `--threshold` (misal `0.78`) jika banyak episode ditolak dengan similarity mendekati threshold
- Naikkan `--outro-search-window` jika outro episode sangat pendek

## Future Plans

Deteksi audio telah dipertimbangkan sebagai fitur eksperimental di masa mendatang.
Konsep ini saat ini masih dalam penelitian dan mungkin berubah atau tidak pernah dirilis.
