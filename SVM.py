import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.svm import SVC

# ==========================================
# 1. PREPROCESSING DATA
# ==========================================
print("Memuat data untuk pengujian SVM Standar...")
df = pd.read_excel('Dry_Bean_Dataset.xlsx')
df = df.drop_duplicates().reset_index(drop=True)

le = LabelEncoder()
df['Class'] = le.fit_transform(df['Class'])

X = df.drop('Class', axis=1)
y = df['Class'].values

# Split data 80:20
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Standarisasi fitur
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_raw)

# ==========================================
# 2. PENGUJIAN SVM STANDAR (BASELINE)
# ==========================================
print("Menghitung akurasi SVM Standar (Parameter Default & 16 Fitur)...")

# Menggunakan parameter default (C=1.0, gamma='scale') dan semua 16 fitur
model_std = SVC(kernel='rbf') 
scores_std = cross_val_score(model_std, X_train, y_train, cv=5)

print("\n" + "="*40)
print("HASIL BASELINE (UNTUK PEMBANDING)")
print("="*40)
print(f"Jumlah Fitur Usulan  : 16 (Semua Fitur)")
print(f"Akurasi SVM Standar  : {scores_std.mean()*100:.2f}%")
print("="*40)