# Proyecto DALGO – Sistema de Recomendación tipo Netflix

Este proyecto busca diseñar un **sistema de recomendación personalizado**, inspirado en la plataforma Netflix, para sugerir contenido relevante a los usuarios.

## 📌 Objetivo del Corte 2
- Seleccionar un **algoritmo representativo**.
- Analizar su **complejidad temporal y espacial**.
- Integrarlo con la solución del Corte 1.
- Presentar una **POC (Prueba de concepto)** en Python y GCL.

## 📖 Índice del Wiki
- [[Algoritmo central del proyecto]]
- [[POC – Demostración]]
- [[Resultados y Análisis]]
- [[Presentación (guion)]]
- [[Anexos]]
# Algoritmo central del proyecto

## 1) Contexto: ¿Qué es el algoritmo?
**Nombre:** *k-NN item-based* (vecinos más cercanos entre ítems).  
**Descripción:** Calcula la **similitud entre títulos** a partir de co-consumo de usuarios y rasgos. Para un usuario, suma las similitudes de su historial con ítems no vistos y los ordena.

**Complejidad:**
- Precómputo: O(|I|·d), donde d es la media de co-ocurrencias por ítem.
- Consulta: O(H·k + C·logN), donde H es el historial del usuario, k vecinos por ítem y C candidatos.
- Espacio: O(Σ_t |U_t| + |I|·k).

**Clasificación:** Algoritmo de **búsqueda por similitud** (vecinos más cercanos).

---

## 2) ¿Qué hago con este algoritmo y dónde se clasifica?
- **Clasificación:** Similitud por co-consumo (k-NN).
- **Uso general:** Encontrar ítems parecidos y recomendar por agregación de similitudes ponderadas.

---

## 3) ¿Cómo lo aplico en mi proyecto?
- **Corte 1:** Recomendador CBF (perfil histórico + reciente + estado de ánimo + popularidad).  
- **Corte 2:** Integramos **k-NN item-based** como score colaborativo, y lo mezclamos con el score CBF:  
