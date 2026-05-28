# Language Identification pada Audio Speech

Project setup untuk klasifikasi bahasa pada audio speech menggunakan:

- MFCC + classifier tradisional
- CNN berbasis fitur audio dengan PyTorch

## Struktur Data

Letakkan data mentah pada:

- `data/raw/english`
- `data/raw/french`
- `data/raw/indonesian`

## Environment

Gunakan virtual environment lokal:

- `.venv`

## Instalasi

Jalankan:

```bash
\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Catatan: jika CUDA yang terpasang di sistem Anda berbeda, ganti indeks wheel PyTorch di file requirements sesuai versi CUDA yang kompatibel.
