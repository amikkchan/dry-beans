import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, classification_report

# ==========================================
# 1. PERSIAPAN DATA
# ==========================================
df = pd.read_excel('Dry_Bean_Dataset.xlsx')
df = df.drop_duplicates().reset_index(drop=True)

le = LabelEncoder()
df['Class'] = le.fit_transform(df['Class'])
class_names = le.classes_ # Nama varietas kacang

X = df.drop('Class', axis=1)
y = df['Class'].values

X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_raw)
X_test = scaler.transform(X_test_raw)

# ==========================================
# 2. SVM STANDAR (16 Fitur, Default)
# ==========================================
model_std = SVC(kernel='rbf')
model_std.fit(X_train, y_train)
y_pred_std = model_std.predict(X_test)

# ==========================================
# 3. PSO-SVM (10 Fitur, Parameter Optimal)
# ==========================================
# Indeks 10 fitur terpilih berdasarkan hasil running sebelumnya
selected_idx = [1, 2, 4, 5, 7, 8, 10, 12, 13, 15] 
X_train_pso = X_train[:, selected_idx]
X_test_pso = X_test[:, selected_idx]

model_pso = SVC(C=5.6954, gamma=0.1872, kernel='rbf')
model_pso.fit(X_train_pso, y_train)
y_pred_pso = model_pso.predict(X_test_pso)

# ==========================================
# 4. VISUALISASI CONFUSION MATRIX
# ==========================================
def plot_cm(y_true, y_pred, title, filename):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Reds', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title(title)
    plt.ylabel('Aktual (Label Asli)')
    plt.xlabel('Prediksi Model')
    plt.savefig(filename)
    plt.show()

# Generate Gambar
plot_cm(y_test, y_pred_std, 'Confusion Matrix: SVM Standar', 'cm_standard.png')
plot_cm(y_test, y_pred_pso, 'Confusion Matrix: PSO-SVM (Usulan)', 'cm_pso_svm.png')

print("\n--- Analisis Klasifikasi PSO-SVM ---")
print(classification_report(y_test, y_pred_pso, target_names=class_names))