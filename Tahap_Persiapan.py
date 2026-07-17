import pandas as pd
import numpy as np
import pyswarms as ps
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC

# --- 1. TAHAP PERSIAPAN DATA ---
df = pd.read_excel('Dry_Bean_Dataset.xlsx')
le = LabelEncoder()
df['Class'] = le.fit_transform(df['Class'])

X = df.drop('Class', axis=1)
y = df['Class']

scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

# Split Data
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# --- 2. FUNGSI FITNESS UNTUK PSO ---
def f_per_particle(m, alpha=0.9):
    if np.count_nonzero(m) == 0:
        return 1.0
    
    # Pilih fitur berdasarkan masker partikel
    X_subset = X_train.iloc[:, m==1]
    
    # Klasifikasi SVM (Gunakan subset fitur hasil seleksi PSO)
    classifier = SVC(kernel='rbf', C=1.0, gamma='scale')
    scores = cross_val_score(classifier, X_subset, y_train, cv=3)
    accuracy = scores.mean()
    
    # Hitung Cost (Makin tinggi akurasi & makin sedikit fitur, makin kecil cost-nya)
    n_features = np.count_nonzero(m)
    total_features = X_train.shape[1]
    j = (alpha * (1 - accuracy) + (1 - alpha) * (n_features / total_features))
    return j

def f(x):
    n_particles = x.shape[0]
    j = [f_per_particle(x[i]) for i in range(n_particles)]
    return np.array(j)

# --- 3. EKSEKUSI PSO ---
options = {'c1': 0.5, 'c2': 0.3, 'w': 0.9, 'k': 10, 'p': 2}
dimensions = X_train.shape[1] # 16 fitur

# Inisialisasi Optimizer
optimizer = ps.discrete.BinaryPSO(n_particles=20, dimensions=dimensions, options=options)

print("Memulai Proses Optimasi (Mungkin butuh beberapa menit)...")
cost, pos = optimizer.optimize(f, iters=50) # Coba 10 iterasi dulu

# --- 4. HASIL AKHIR ---
selected_features = X_train.columns[pos==1].tolist()
print(f"\nProses Selesai!")
print(f"Fitur Terpilih: {selected_features}")
print(f"Jumlah Fitur: {len(selected_features)} dari {dimensions}")

# --- TAHAP 5: EVALUASI FINAL (MENGGUNAKAN HASIL OPTIMASI 50 ITERASI) ---

from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# 1. Masukkan 4 fitur yang terpilih oleh PSO tadi
selected_features = ['Area', 'roundness', 'ShapeFactor3', 'ShapeFactor4']

# Ambil data hanya untuk fitur terpilih
X_train_final = X_train[selected_features]
X_test_final = X_test[selected_features]

# 2. Latih Ulang SVM dengan Fitur Pilihan
print(f"Melatih ulang SVM menggunakan {len(selected_features)} fitur pilihan...")
final_model = SVC(kernel='rbf', C=1.0, gamma='scale')
final_model.fit(X_train_final, y_train)

# 3. Prediksi Data Testing
y_pred = final_model.predict(X_test_final)

# 4. Tampilkan Hasil Statistik Akhir
acc_final = accuracy_score(y_test, y_pred) * 100
print("\n" + "="*45)
print(f" HASIL EVALUASI FINAL (OPTIMASI PSO) ")
print(f" Akurasi Final : {acc_final:.2f}%")
print(f" Fitur Terpilih: {selected_features}")
print(f" Reduksi Data  : 75% (Dari 16 jadi 4 Fitur)")
print("="*45)

# 5. Laporan Klasifikasi Mendetail (Wajib ada di Jurnal)
print("\nLaporan Klasifikasi Mendetail (Precision, Recall, F1-Score):")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# 6. Visualisasi Confusion Matrix (Biar Skripsi/Artikel Keren)
print("Menampilkan Confusion Matrix...")
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=le.classes_)

fig, ax = plt.subplots(figsize=(10, 8))
disp.plot(cmap='Blues', ax=ax, xticks_rotation='vertical')
plt.title(f"Confusion Matrix: Klasifikasi Dry Bean (Akurasi: {acc_final:.2f}%)")
plt.show()

# --- TAHAP 6: BASELINE (SVM STANDAR TANPA PSO) ---

print("\n--- MENGHITUNG BASELINE (SVM STANDAR DENGAN 16 FITUR) ---")

# 1. Gunakan semua fitur (16 fitur)
X_train_full = X_train
X_test_full = X_test

# 2. Latih SVM Standar (Default)
model_baseline = SVC(kernel='rbf', C=1.0, gamma='scale')
model_baseline.fit(X_train_full, y_train)

# 3. Prediksi
y_pred_baseline = model_baseline.predict(X_test_full)

# 4. Tampilkan Hasil
acc_baseline = accuracy_score(y_test, y_pred_baseline) * 100
print(f"Akurasi SVM Standar (16 Fitur): {acc_baseline:.2f}%")
print(f"Akurasi PSO-SVM (4 Fitur)    : {acc_final:.2f}%") # acc_final dari hasil Tahap 5 tadi

# 5. Kesimpulan Perbandingan
selisih = acc_final - acc_baseline
print("\n" + "="*45)
print(" KESIMPULAN PERBANDINGAN ")
print(f" Perubahan Akurasi: {'+' if selisih > 0 else ''}{selisih:.2f}%")
print(f" Efisiensi Data   : Berhasil membuang 12 fitur (75%)")
print("="*45)

