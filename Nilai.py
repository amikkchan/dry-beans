import pandas as pd

# 1. Load dataset kamu (ganti 'Dry_Bean_Dataset.xlsx' dengan nama file kamu)
# Jika file kamu CSV, gunakan pd.read_csv('nama_file.csv')
df = pd.read_excel('Dry_Bean_Dataset.xlsx')

# 2. Mendapatkan Statistik Deskriptif (Min, Max, Mean)
# Kita transpose (.T) supaya fitur berbaris ke bawah agar mudah di-copy ke Word
statistik = df.describe().T[['min', 'max', 'mean']]
print("--- TABEL STATISTIK DESKRIPTIF ---")
print(statistik)
print("\n")

# 3. Mendapatkan Jumlah Sampel per Kelas (untuk Bar Chart)
jumlah_per_kelas = df['Class'].value_counts()
print("--- JUMLAH DATA PER KELAS ---")
print(jumlah_per_kelas)