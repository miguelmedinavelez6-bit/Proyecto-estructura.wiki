# Proyecto DALGO – Sistema de Recomendación tipo Netflix

Este proyecto busca diseñar un **sistema de recomendación personalizado**, inspirado en la plataforma Netflix, para sugerir contenido relevante a los usuarios.

## 📌 Objetivo del Corte 2
- Seleccionar un **algoritmo representativo**.
- Analizar su **complejidad temporal y espacial**.
- Integrarlo con la solución del Corte 1.
- Presentar una **POC (Prueba de concepto)** en Python y GCL.

## 📖 Índice del Wiki
- Algoritmo central del proyecto
- POC – Demostración
- Resultados y Análisis
# Algoritmo central del proyecto

## 1) Contexto: ¿Qué es el algoritmo?
**Nombre:** *k-NN item-based* (vecinos más cercanos entre ítems).  
**Descripción:** El algoritmo k-NN item-based es utilizado en sistemas de recomendación para predecir qué productos o contenidos un usuario podría preferir, basándose en los ítems que ya ha consumido. A diferencia del enfoque k-NN user-based (que se basa en la similitud entre usuarios), k-NN item-based se enfoca en encontrar productos similares a los que el usuario ya ha visto o comprado. Esto se logra mediante el análisis de co-consumo entre usuarios, donde se identifican ítems que han sido consumidos juntos con frecuencia.

**Complejidad:**
- Precómputo: O(|I|·d), donde d es la media de co-ocurrencias por ítem.
- Consulta: O(H·k + C·logN), donde H es el historial del usuario, k vecinos por ítem y C candidatos.
- Espacio: O(Σ_t |U_t| + |I|·k). donde U_t es el número de usuarios, I es el número de ítems y k es el número de vecinos.

**Clasificación:** Algoritmo de **búsqueda por similitud** (vecinos más cercanos).

---

## 2) ¿Qué hago con este algoritmo y dónde se clasifica?
- **Clasificación:** El algoritmo k-NN item-based pertenece a la categoría de algoritmos de búsqueda por similitud. Se clasifica como un enfoque colaborativo, porque recomienda ítems similares a aquellos que el usuario ya ha consumido, basándose en el comportamiento de otros usuarios. Esta técnica se utiliza principalmente en sistemas de recomendación, y es efectiva para tareas de recomendación personalizada, clustering de productos o agrupación de ítems.
- **Uso general:** Este algoritmo es útil cuando se necesita recomendar productos o contenidos similares a los gustos previos de un usuario. Además, es útil para sistemas que requieren análisis de similitud entre ítems, como el sistema de recomendaciones de Netflix o Amazon, donde se sugiere contenido relacionado basado en el comportamiento de otros usuarios con preferencias similares.
---

## 3) ¿Cómo lo aplico en mi proyecto?
- **Corte 1:**  El proyecto se centra en un sistema de recomendación para un servicio de streaming tipo Netflix. En el primer corte, implementamos un sistema de recomendaciones basado en Content-Based Filtering (CBF), utilizando el historial de consumo de los usuarios y sus preferencias recientes para sugerir contenido relevante.
- **Corte 2:** Para enriquecer las recomendaciones, en este segundo corte integramos el algoritmo k-NN item-based. Este método complementa el sistema CBF al sugerir ítems basados no solo en las características de los productos, sino también en su similitud con otros ítems consumidos por otros usuarios. Al combinar CBF (basado en el perfil del usuario) y k-NN item-based (basado en la similitud de ítems), conseguimos un sistema de recomendaciones híbrido que aumenta la precisión y personalización de las sugerencias, mejorando la experiencia del usuario.
- **Justificación de la elección:** Elegimos el algoritmo k-NN item-based porque es ideal para sistemas de recomendación basados en la similitud de productos, lo que mejora la calidad de las recomendaciones al ofrecer ítems similares a los que el usuario ya ha mostrado interés. Además, la combinación de ambos enfoques (CBF y k-NN) permite que el sistema se adapte mejor a los gustos específicos de los usuarios, ofreciendo recomendaciones más precisas.

---

## 4) Aplicación práctica – POC
### Código Python (extracto)
```python
from collections import defaultdict
import heapq

item_to_users = defaultdict(set)
for u, data in USERS.items():
  for t in data["history"]:
      item_to_users[t].add(u)

def cosine_items(i, j):
  Ui, Uj = item_to_users.get(i, set()), item_to_users.get(j, set())
  if not Ui or not Uj: return 0.0
  inter = len(Ui & Uj)
  return inter / ((len(Ui) * len(Uj)) ** 0.5)

def build_item_neighbors(K=15):
  neighbors = {}
  items = list(item_to_users.keys())
  for i in items:
      sims = []
      for j in items:
          if j == i: continue
          s = cosine_items(i, j)
          if s > 0: sims.append((s, j))
      sims.sort(reverse=True)
      neighbors[i] = [(j, s) for s, j in sims[:K]]
  return neighbors

ITEM_NEIGHBORS = build_item_neighbors()

def knn_item_score(user_history, candidate):
  s = 0.0
  for i in user_history:
      for j, sim in ITEM_NEIGHBORS.get(i, []):
          if j == candidate:
              s += sim
              break
  return s

def recommend_hybrid(user_history, mood, top_n=5, w_collab=0.5):
  seen = set(user_history)
  profile_long, profile_recent = build_profiles(user_history, CATALOG)
  scored = []
  for item in CATALOG:
      t = item["title"]
      if t in seen: continue
      s_cbf = score_item(item, profile_long, profile_recent, mood)
      s_knn = knn_item_score(user_history, t)
      s = (1-w_collab)*s_cbf + w_collab*s_knn
      why = explain_reason(profile_long, profile_recent, item, mood)
      scored.append((t, s, why + "; +similar a lo que te gustó"))
  return heapq.nlargest(top_n, scored, key=lambda x: x[1])
```
## Explicacion Codigo

Este codigo complementa el codigo que ya se habia presentado para el corte 1.


El programa implementa un sistema de recomendación híbrido tipo Netflix, combinando técnicas de Content-Based Filtering (CBF) y Collaborative Filtering (k-NN basado en ítems). Primero, a cada usuario se le construyen dos perfiles: uno de largo plazo, con sus géneros y etiquetas más frecuentes en todo su historial, y otro reciente, con las características de las últimas películas vistas. Luego, se ajustan las recomendaciones según el estado de ánimo, usando emojis que se traducen a géneros, y también se incluye la popularidad como factor de desempate. Para la parte colaborativa, el sistema calcula similitud entre ítems usando coseno sobre co-consumo y arma vecinos más cercanos (k-NN). Finalmente, ambos enfoques se combinan en un modelo híbrido que genera un Top-N de títulos recomendados, acompañado de explicaciones del porqué cada recomendación es relevante para el usuario.

## Salida Esperada

```Historial: ['Toy Story', 'Coco', 'Inside Out', 'Soul']
- Zootopia                 | score=... | se parece a lo que viste recientemente (comedy, family); +similar a lo que te gustó
- Moana                    | score=... | coincide con tus gustos de siempre (adventure, family); +similar a lo que te gustó
...
````