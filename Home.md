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
- **Clasificación:** Similitud por co-consumo (k-NN).
- **Uso general:** Encontrar ítems parecidos y recomendar por agregación de similitudes ponderadas.

---

## 3) ¿Cómo lo aplico en mi proyecto?
- **Corte 1:** Recomendador CBF (perfil histórico + reciente + estado de ánimo + popularidad).  
- **Corte 2:** Integramos **k-NN item-based** como score colaborativo, y lo mezclamos con el score CBF:  
Con esto se mejora la personalización y se cumple el objetivo de aplicar un algoritmo central.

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
