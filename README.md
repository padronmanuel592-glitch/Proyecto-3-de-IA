# Proyecto-3-de-IA
# Seminario práctico de Redes Neuronales: Predicción de Rendimiento Académico con LSTM

**Autor:** (Tu nombre)  
**Asignatura:** Introducción a las Redes Neuronales  
**Fecha de entrega:** Martes 5 de Junio, 6:30 pm  

---

## Descripción del problema

Este proyecto aborda un problema real del ámbito educativo: **predecir si un estudiante aprobará o reprobará un curso**, basándose en su evolución semanal a lo largo de 10 semanas. Se utilizan tres variables de seguimiento:

- Asistencia (0 o 1)
- Nota de tarea (0–10)
- Nota de cuestionario (0–10)

La red neuronal empleada es una **LSTM (Long Short-Term Memory)**, un tipo de red recurrente capaz de capturar dependencias temporales a largo plazo. Esta capacidad es esencial en educación, donde el desempeño pasado influye en el futuro y los patrones de mejora o declive son determinantes.

El dataset es sintético pero realista, generado con distribuciones que simulan distintos niveles base del estudiante y tendencias de progreso. La etiqueta de salida (aprueba = 1, reprueba = 0) se calcula a partir del promedio ponderado de las últimas cuatro semanas, dando mayor importancia al final del curso.

---

## Requisitos e instalación

El código está diseñado para ejecutarse en **Google Colab** o cualquier entorno Python 3.7+ con las siguientes librerías estándar:

- `numpy`
- `tensorflow` (incluye Keras)
- `scikit-learn`
- `matplotlib`

No se utilizan librerías exóticas. En Colab ya vienen preinstaladas. Si se ejecuta localmente, instalar con:

```bash
pip install numpy tensorflow scikit-learn matplotlib
