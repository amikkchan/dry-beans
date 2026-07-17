import pandas as pd
import numpy as np
import time
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.svm import SVC

# ==========================================
# 1. PREPROCESSING DATA
# ==========================================
print("Memuat data...")
# Pastikan file Dry_Bean_Dataset.xlsx ada di folder yang sama
try:
    df = pd.read_excel('Dry_Bean_Dataset.xlsx')
except FileNotFoundError:
    print("Error: File Dry_Bean_Dataset.xlsx tidak ditemukan!")
    exit()

# Pembersihan data duplikat
df = df.drop_duplicates().reset_index(drop=True)

# Label Encoding untuk target 'Class'
le = LabelEncoder()
df['Class'] = le.fit_transform(df['Class'])

# Simpan nama fitur asli untuk laporan Bab 4
feature_names = df.drop('Class', axis=1).columns

# Pemisahan fitur dan target
X = df.drop('Class', axis=1)
y = df['Class'].values

# Split data 80:20 dengan stratifikasi
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Standarisasi fitur (Sangat penting untuk SVM)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_raw)
X_test = scaler.transform(X_test_raw)

print(f"Preprocessing Selesai. Total data: {df.shape[0]}")

# ==========================================
# 2. DEFINISI FITNESS FUNCTION (HIBRIDA)
# ==========================================
def fitness_function(particle):
    # Dimensi 0-15: Seleksi Fitur (Biner via Threshold 0.5)
    feature_mask = particle[:16] > 0.5
    selected_features = np.where(feature_mask)[0]
    
    # Jika tidak ada fitur terpilih, beri pinalti maksimal
    if len(selected_features) == 0:
        return 1.0 
    
    # Dimensi 16-17: Optimasi C dan Gamma (Kontinu)
    c_val = max(0.1, particle[16])     # Proteksi agar tidak <= 0
    gamma_val = max(0.0001, particle[17])
    
    # Inisialisasi SVM dengan parameter hasil PSO
    model = SVC(C=c_val, gamma=gamma_val, kernel='rbf')
    
    try:
        # Evaluasi menggunakan 5-Fold Cross Validation
        scores = cross_val_score(model, X_train[:, selected_features], y_train, cv=5)
        accuracy = scores.mean()
    except:
        return 1.0 # Return error jika parameter tidak valid
        
    # PSO meminimalkan nilai, jadi return Error (1 - Akurasi)
    return 1 - accuracy

# ==========================================
# 3. INISIALISASI PARAMETER PSO
# ==========================================
n_particles = 30    # Jumlah kawanan partikel
iterations = 50     # Jumlah iterasi (generasi)
w = 0.5             # Inersia
c1 = 1.5            # Kognitif
c2 = 1.5            # Sosial

# Batas bawah (lb) dan batas atas (ub)
# 16 fitur (0-1) | C (0.1-100) | Gamma (0.0001-1)
lb = np.array([0]*16 + [0.1, 0.0001])
ub = np.array([1]*16 + [100.0, 1.0])

# Posisi dan Kecepatan awal
pos = np.random.uniform(low=lb, high=ub, size=(n_particles, 18))
vel = np.zeros((n_particles, 18))

# Inisialisasi Best Positions
p_best_pos = pos.copy()
p_best_score = np.full(n_particles, np.inf)
g_best_pos = np.zeros(18)
g_best_score = np.inf

# List untuk grafik konvergensi Bab 4
history_accuracy = []

# ==========================================
# 4. LOOP UTAMA OPTIMASI
# ==========================================
print("Memulai Optimasi Hibrida PSO-SVM (Fitur + C + Gamma)...")
start_time = time.time()

for i in range(iterations):
    for j in range(n_particles):
        score = fitness_function(pos[j])
        
        # Update Personal Best
        if score < p_best_score[j]:
            p_best_score[j] = score
            p_best_pos[j] = pos[j].copy()
            
        # Update Global Best
        if score < g_best_score:
            g_best_score = score
            g_best_pos = pos[j].copy()
            
    # Simpan progres akurasi untuk grafik
    current_best_acc = (1 - g_best_score) * 100
    history_accuracy.append(current_best_acc)
    
    # Update Kecepatan dan Posisi
    r1, r2 = np.random.rand(), np.random.rand()
    vel = w * vel + c1 * r1 * (p_best_pos - pos) + c2 * r2 * (g_best_pos - pos)
    pos = pos + vel
    
    # Clipping agar tetap dalam batas search space
    pos = np.clip(pos, lb, ub)
    
    print(f"Iterasi {i+1}/{iterations} | Best Acc: {current_best_acc:.2f}%")

end_time = time.time()

# ==========================================
# 5. HASIL AKHIR & VISUALISASI
# ==========================================
final_feature_idx = np.where(g_best_pos[:16] > 0.5)[0]
final_feature_names = feature_names[final_feature_idx].tolist()

print("\n" + "="*40)
print("HASIL EKSPERIMEN UNTUK BAB 4")
print("="*40)
print(f"1. Jumlah Fitur Terpilih : {len(final_feature_idx)}")
print(f"2. Nama Fitur Terpilih   : {final_feature_names}")
print(f"3. Best Parameter C      : {g_best_pos[16]:.4f}")
print(f"4. Best Parameter Gamma  : {g_best_pos[17]:.4f}")
print(f"5. Akurasi Terbaik (CV)  : {(1 - g_best_score)*100:.2f}%")
print(f"6. Waktu Eksekusi        : {end_time - start_time:.2f} detik")
print("="*40)

# Generate Grafik Konvergensi untuk Laporan
plt.figure(figsize=(10, 6))
plt.plot(range(1, iterations + 1), history_accuracy, marker='o', linestyle='-', color='b')
plt.title('Grafik Konvergensi Optimasi PSO-SVM')
plt.xlabel('Iterasi')
plt.ylabel('Akurasi (%)')
plt.grid(True)
plt.savefig('grafik_konvergensi.png') # Otomatis tersimpan sebagai gambar
plt.show()

print("\nSelesai! Grafik konvergensi telah disimpan sebagai 'grafik_konvergensi.png'.")