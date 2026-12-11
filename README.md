# X-Route

Práctica 1 de Inteligencia Artificial (ESCOM-IPN). Es un agente que busca rutas de entrega sobre el mapa real de calles del Centro y la zona norte de la CDMX, que se descarga de OpenStreetMap con osmnx.

La práctica tiene tres partes:
- **Fase 1:** búsqueda a ciegas (BFS, DFS y UCS).
- **Fase 2:** búsqueda informada (A* con tres heurísticas y Greedy).
- **Fase 3:** búsqueda local para ordenar las entregas (Hill Climbing, Simulated Annealing y un Algoritmo Genético).

## Qué hay en cada carpeta

```
xroute/
├── src/
│   ├── utils.py      # cargar el mapa, métricas y gráficas
│   ├── fase1.py      # BFS, DFS, UCS y revisar qué entregas se pueden alcanzar
│   ├── fase2.py      # A*, las 3 heurísticas y Greedy
│   └── fase3.py      # Hill Climbing, Simulated Annealing y Genético
├── notebooks/        # un notebook por fase, ya ejecutados
├── tests/            # pruebas con pytest
├── data/
│   ├── grafo_cdmx.graphml   # el mapa descargado
│   └── instancias.json      # depósito, entregas y pares origen-destino
├── figuras/          # gráficas y mapas (los .html se abren en el navegador)
├── resultados/       # tablas que generan los notebooks
├── requirements.txt
└── ai_log.md         # bitácora de uso de IA
```

## Instalación

Se necesita Python 3.10 o más nuevo.

```bash
python -m venv venv
venv\Scripts\activate          # en Windows
# source venv/bin/activate     # en Linux o Mac
pip install -r requirements.txt
```

## Cómo correrlo

Primero las pruebas, para ver que todo funciona (no necesitan internet):

```bash
pytest
```

Para ver un resumen rápido de cada fase en la terminal:

```bash
python src/fase1.py
python src/fase2.py
python src/fase3.py
```

Los experimentos completos, con tablas y gráficas, están en los notebooks:

```bash
jupyter notebook notebooks/
```

Si borras `data/grafo_cdmx.graphml`, el programa vuelve a descargar el mapa (para eso sí necesitas internet). Las entregas se generan siempre con la semilla 42, así que los resultados salen iguales cada vez que se corre.

## Si quieres cambiar algo

- La zona del mapa se cambia en `CENTRO` y `RADIO_M`, dentro de `src/utils.py`.
- Los parámetros de la heurística 3 están al inicio de `src/fase2.py`.
- Los parámetros de Simulated Annealing y del Genético se pasan como argumentos a las funciones de `src/fase3.py`.

## Nota sobre las funciones de búsqueda

Todos los algoritmos regresan lo mismo: `(camino, nodos_expandidos, max_frontera)`. Si no hay camino, `camino` es `None`. Así se pueden medir todos igual con la función `benchmark()` de `utils.py`.
