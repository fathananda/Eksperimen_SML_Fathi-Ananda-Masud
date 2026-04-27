# Eksperimen_SML_Fathi-Ananda-Masud

**Nama**: Fathi Ananda Mas'ud  
**Email**: fathiananda00@gmail.com  
**Username Dicoding**: fathi_ananda_masud  
**Course**: Belajar Membangun Sistem Machine Learning - Dicoding  

---

## Struktur Folder

```
Eksperimen_SML_Fathi-Ananda-Masud/
├── .github/
│   └── workflows/
│       └── preprocessing.yml         # GitHub Actions CI untuk preprocessing
├── preprocessing/
│   ├── Eksperimen_Fathi-Ananda-Masud.ipynb  # Notebook eksperimen
│   └── automate_Fathi-Ananda-Masud.py       # Script otomatisasi preprocessing
├── iris_raw.csv                       # Dataset mentah
└── iris_preprocessing.csv             # Dataset hasil preprocessing
```

---

## Dataset

Menggunakan **Iris Dataset** dari sklearn:
- 150 sampel, 4 fitur, 3 kelas (Setosa, Versicolor, Virginica)
- Fitur: sepal_length, sepal_width, petal_length, petal_width

## Tahapan Preprocessing

1. **Data Loading**: Load iris dataset dan simpan sebagai CSV
2. **EDA**: Distribusi fitur, korelasi, distribusi target
3. **Handling Missing Values**: dropna()
4. **Remove Duplicates**: drop_duplicates()
5. **Feature Scaling**: StandardScaler
6. **Train-Test Split**: 80/20, stratified

## Cara Menjalankan Otomatisasi

```bash
python preprocessing/automate_Fathi-Ananda-Masud.py \
  --input iris_raw.csv \
  --output iris_preprocessing
```

## CI/CD (GitHub Actions)

Workflow `.github/workflows/preprocessing.yml` akan otomatis berjalan saat:
- Push ke branch `main` yang mengubah `iris_raw.csv` atau file `preprocessing/`
- Manual trigger via `workflow_dispatch`
