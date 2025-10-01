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
**Descripción:** El algoritmo k-NN item-based recomienda productos o contenidos a los usuarios basándose en la similitud con los ítems que ya han consumido otros usuarios. Encuentra productos similares a los que te gustan y te sugiere los más relevantes.

**Complejidad:**
- Precómputo: O(|I|·d), donde d es la media de co-ocurrencias por ítem.
- Consulta: O(H·k + C·logN), donde H es el historial del usuario, k vecinos por ítem y C candidatos.
- Espacio: O(Σ_t |U_t| + |I|·k).

**Clasificación:** Algoritmo de **búsqueda por similitud** (vecinos más cercanos).

---

## 2) ¿Qué hago con este algoritmo y dónde se clasifica?
- **Clasificación:** El algoritmo mide la similitud por co-consumo de ítems entre usuarios, utilizando el concepto de k-NN (vecinos más cercanos). Esto significa que, basándose en los productos o contenidos que otros usuarios han consumido, el sistema identifica aquellos más similares a los que un usuario ya ha visto o utilizado.
- **Uso general:** Este algoritmo es útil para encontrar ítems parecidos entre sí, ya sea para recomendar productos similares a los que ya le gustan a un usuario, o para hacer agrupaciones de ítems que tienen características o patrones de consumo comunes.

---

## 3) ¿Cómo lo aplico en mi proyecto?
- **Corte 1:**  Recomendador CBF (Content-Based Filtering): En este enfoque, se usa el historial de consumo del usuario y su preferencia más reciente, junto con su estado de ánimo y la popularidad de los ítems, para hacer recomendaciones personalizadas. 
- **Corte 2:** Integración con k-NN item-based: Este método se puede combinar con k-NN item-based para hacer recomendaciones colaborativas. En este caso, el algoritmo encuentra productos similares a los que le gustan al usuario y los mezcla con el puntaje de recomendación basado en el perfil personal (CBF). Esta combinación mejora la personalización de las recomendaciones y permite aplicar un algoritmo central de recomendación que utiliza tanto la similitud entre ítems como las preferencias individuales.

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
## Salida Esperada

```Historial: ['Toy Story', 'Coco', 'Inside Out', 'Soul']
- Zootopia                 | score=... | se parece a lo que viste recientemente (comedy, family); +similar a lo que te gustó
- Moana                    | score=... | coincide con tus gustos de siempre (adventure, family); +similar a lo que te gustó
...
````