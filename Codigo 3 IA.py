# -*- coding: utf-8 -*-
"""
Seminario práctico de Redes Neuronales - Modelo LSTM
Problema: Predicción de éxito académico (aprueba/reprueba) a partir de
datos semanales de rendimiento en un curso.

Dataset sintético: 1000 estudiantes, 10 semanas de seguimiento.
Características por semana: asistencia (0-1), nota de tarea (0-10),
nota de cuestionario (0-10). La etiqueta es 1 si el estudiante aprueba
el examen final (nota >= 6), 0 en caso contrario.

Arquitectura: LSTM (Long Short-Term Memory) para capturar dependencias
temporales en la evolución del estudiante.
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# -------------------------------
# 1. Generación del dataset sintético (problema educativo realista)
# -------------------------------
np.random.seed(42)
tf.random.set_seed(42)

n_estudiantes = 1000
semanas = 10
n_features = 3  # asistencia, tarea, cuestionario

# Inicializar arreglo de características (muestras, timesteps, features)
X = np.zeros((n_estudiantes, semanas, n_features))

# Generar trayectorias semanales para cada estudiante
for i in range(n_estudiantes):
    # Nivel base del estudiante (entre 0.3 y 0.9)
    nivel_base = np.random.uniform(0.3, 0.9)
    # Tendencia de mejora o empeoramiento durante el curso
    tendencia = np.random.uniform(-0.02, 0.05)
    
    for t in range(semanas):
        # Asistencia: probabilidad influenciada por nivel base y tendencia
        prob_asist = np.clip(nivel_base + tendencia * t + np.random.normal(0, 0.1), 0.2, 1.0)
        asistencia = 1.0 if np.random.rand() < prob_asist else 0.0
        
        # Nota de tarea: entre 0 y 10, influenciada por nivel base y ruido
        tarea = np.clip(nivel_base * 8 + tendencia * t * 2 + np.random.normal(0, 1.2), 0, 10)
        
        # Nota de cuestionario: similar a tarea
        quiz = np.clip(nivel_base * 7 + tendencia * t * 1.5 + np.random.normal(0, 1.5), 0, 10)
        
        X[i, t, :] = [asistencia, tarea, quiz]

# Generar etiquetas (aprueba final? 1 = sí, 0 = no)
# La nota final se calcula como combinación ponderada del desempeño en las últimas semanas
y = []
for i in range(n_estudiantes):
    # Usar promedio ponderado de las últimas 4 semanas (más relevante)
    pesos = np.array([0.1, 0.15, 0.25, 0.5])  # última semana más peso
    ultimas_semanas = X[i, -4:, :]
    # Calcular nota final aproximada: asistencia*2 + tarea*0.4 + quiz*0.4, escalado a 0-10
    nota_final = 0
    for j, peso in enumerate(pesos):
        asist = ultimas_semanas[j, 0] * 2  # asistencia aporta hasta 2 puntos
        tarea = ultimas_semanas[j, 1] * 0.4
        quiz = ultimas_semanas[j, 2] * 0.4
        nota_semana = (asist + tarea + quiz) * peso
        nota_final += nota_semana
    nota_final = np.clip(nota_final, 0, 10)
    y.append(1 if nota_final >= 6.0 else 0)

y = np.array(y)

# Mostrar distribución de clases
print("Distribución de clases:")
print(f"Aprueban (1): {np.sum(y)} / {n_estudiantes}")
print(f"Reprueban (0): {n_estudiantes - np.sum(y)} / {n_estudiantes}")

# -------------------------------
# 2. Preprocesamiento
# -------------------------------
# Normalizar las características (por separado para cada feature a través del tiempo)
# Reorganizar para aplicar scaler: (muestras * timesteps, features)
X_reshaped = X.reshape(-1, n_features)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_reshaped)
X = X_scaled.reshape(n_estudiantes, semanas, n_features)

# Dividir en entrenamiento (80%) y prueba (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# -------------------------------
# 3. Construcción del modelo LSTM
# -------------------------------
model = Sequential([
    LSTM(64, input_shape=(semanas, n_features), return_sequences=False, activation='tanh'),
    Dropout(0.2),
    Dense(32, activation='relu'),
    Dropout(0.2),
    Dense(1, activation='sigmoid')  # Clasificación binaria
])

# Compilar el modelo
model.compile(optimizer=Adam(learning_rate=0.001),
              loss='binary_crossentropy',
              metrics=['accuracy'])

# Resumen de la arquitectura
model.summary()

# -------------------------------
# 4. Entrenamiento
# -------------------------------
history = model.fit(X_train, y_train,
                    epochs=50,
                    batch_size=32,
                    validation_split=0.2,
                    verbose=1)

# -------------------------------
# 5. Evaluación del modelo
# -------------------------------
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nPrecisión en conjunto de prueba: {test_acc:.4f}")

# Curvas de aprendizaje
plt.figure(figsize=(12,4))
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='Entrenamiento')
plt.plot(history.history['val_accuracy'], label='Validación')
plt.title('Precisión del modelo')
plt.xlabel('Épocas')
plt.ylabel('Precisión')
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='Entrenamiento')
plt.plot(history.history['val_loss'], label='Validación')
plt.title('Pérdida del modelo')
plt.xlabel('Épocas')
plt.ylabel('Pérdida')
plt.legend()
plt.show()

# -------------------------------
# 6. Ejemplo de predicción con un estudiante nuevo
# -------------------------------
def predecir_estudiante(datos_semanales):
    """
    datos_semanales: numpy array shape (semanas, n_features) con valores sin normalizar
    Retorna probabilidad de aprobar y etiqueta predicha.
    """
    # Normalizar usando el scaler ya entrenado
    datos_reshaped = datos_semanales.reshape(-1, n_features)
    datos_norm = scaler.transform(datos_reshaped)
    datos_norm = datos_norm.reshape(1, semanas, n_features)
    prob = model.predict(datos_norm, verbose=0)[0,0]
    return prob, 1 if prob >= 0.5 else 0

# Crear un estudiante ejemplo (buen rendimiento)
estudiante_ejemplo_bueno = np.array([
    [1.0, 9.0, 8.5],  # semana 1
    [1.0, 8.5, 8.0],
    [1.0, 9.0, 8.5],
    [1.0, 9.5, 9.0],
    [1.0, 9.0, 9.0],
    [1.0, 9.5, 9.5],
    [1.0, 10.0, 9.5],
    [1.0, 10.0, 10.0],
    [1.0, 10.0, 9.5],
    [1.0, 10.0, 10.0]
])
prob_bueno, pred_bueno = predecir_estudiante(estudiante_ejemplo_bueno)
print(f"\nEstudiante con buen desempeño -> Probabilidad de aprobar: {prob_bueno:.4f} -> Predicción: {'Aprueba' if pred_bueno else 'Reprueba'}")

# Estudiante ejemplo mal rendimiento
estudiante_ejemplo_malo = np.array([
    [0.0, 4.0, 3.0],
    [0.0, 3.5, 3.0],
    [0.0, 4.0, 2.5],
    [0.0, 3.0, 2.0],
    [0.0, 2.5, 2.0],
    [0.0, 3.0, 1.5],
    [0.0, 2.0, 1.0],
    [0.0, 2.0, 1.0],
    [0.0, 1.5, 1.0],
    [0.0, 1.0, 0.5]
])
prob_malo, pred_malo = predecir_estudiante(estudiante_ejemplo_malo)
print(f"Estudiante con mal desempeño -> Probabilidad de aprobar: {prob_malo:.4f} -> Predicción: {'Aprueba' if pred_malo else 'Reprueba'}")