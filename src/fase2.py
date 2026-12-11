"""
fase2.py — Búsqueda informada: A* (con 3 heurísticas) y Greedy Best-First.

Igual que en la Fase 1, las búsquedas regresan:
    (camino, nodos_expandidos, max_frontera)

Una heurística es una función h(G, n, destino) -> metros estimados de n al destino.
"""
import heapq
import math

from fase1 import peso, reconstruir_camino

RADIO_TIERRA = 6_371_008.8   # radio medio de la Tierra en metros


# ===========================================================================
# HEURÍSTICAS
# ===========================================================================
def h_euclidiana(G, n, destino):
    """
    h1 — Línea recta en coordenadas proyectadas (UTM, en metros).
    Requiere que el grafo tenga 'px' y 'py' (utils.agregar_coords_proyectadas).
    """
    a, b = G.nodes[n], G.nodes[destino]
    return math.hypot(a["px"] - b["px"], a["py"] - b["py"])


def h_haversine(G, n, destino):
    """
    h2 — Distancia sobre la superficie de la Tierra (gran círculo).
    Usa latitud (y) y longitud (x) en grados.
    """
    a, b = G.nodes[n], G.nodes[destino]
    lat1, lon1, lat2, lon2 = map(math.radians, (a["y"], a["x"], b["y"], b["x"]))
    dlat, dlon = lat2 - lat1, lon2 - lon1
    s = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * RADIO_TIERRA * math.asin(math.sqrt(s))


# Parámetros de h3 (ver justificación en el reporte)
ALFA_H3 = 1.0        # peso de la distancia
BETA_H3 = 15.0       # metros que "cuesta" cada giro estimado
UMBRAL_GIRO = 50.0   # si el destino está desplazado más de esto en ambos ejes, hace falta girar


def giros_estimados(G, n, destino):
    """
    Estima cuántas veces hay que dar vuelta para llegar al destino.
    Idea: en una cuadrícula de calles, si el destino está desplazado
    tanto en x como en y, hay que girar al menos una vez (camino en "L").
    """
    a, b = G.nodes[n], G.nodes[destino]
    dx, dy = abs(a["px"] - b["px"]), abs(a["py"] - b["py"])
    return 1 if (dx > UMBRAL_GIRO and dy > UMBRAL_GIRO) else 0


def h_giros(G, n, destino):
    """
    h3 — Heurística personalizada: combinación ponderada de distancia y giros.
        h3(n) = ALFA * haversine(n) + BETA * giros_estimados(n)
    En una cuadrícula ideal, un camino en "L" mide |dx|+|dy|, que supera a la
    línea recta en al menos (2 - √2)·UMBRAL ≈ 29 m cuando hay giro; con BETA=15
    la penalización cabe en ese margen. Como las calles reales no son una
    cuadrícula perfecta, la admisibilidad se VERIFICA experimentalmente.
    """
    return ALFA_H3 * h_haversine(G, n, destino) + BETA_H3 * giros_estimados(G, n, destino)


def h_cero(G, n, destino):
    """h = 0. Con esta heurística A* se comporta exactamente como UCS."""
    return 0.0


HEURISTICAS = {"h1_euclidiana": h_euclidiana, "h2_haversine": h_haversine, "h3_giros": h_giros}


# ===========================================================================
# A*
# Frontera: cola de prioridad ordenada por f(n) = g(n) + h(n)
# ===========================================================================
def a_estrella(G, origen, destino, h=h_haversine, k=1.0, snapshot=None, pasos_snapshot=(),
               stats=None):
    """
    h: función heurística. k: factor de inflado (k>1 = heurística inflada / Weighted A*).
    stats: dict opcional donde se anotan las reaperturas de nodos.
    """
    contador = 0                                  # desempate para el heap
    g = {origen: 0.0}
    padre = {origen: None}
    frontera = [(k * h(G, origen, destino), contador, origen)]
    cerrados = set()
    expandidos = 0
    max_frontera = 1
    reaperturas = 0

    while frontera:
        f, _, nodo = heapq.heappop(frontera)
        if nodo in cerrados:
            continue                              # copia vieja en el heap
        cerrados.add(nodo)
        expandidos += 1

        if snapshot and expandidos in pasos_snapshot:
            snapshot(cerrados, [n for *_, n in frontera], f"A* - paso {expandidos}")

        if nodo == destino:
            if stats is not None:
                stats["reaperturas"] = reaperturas
            return reconstruir_camino(padre, origen, destino), expandidos, max_frontera

        for vecino in G.successors(nodo):
            nuevo_g = g[nodo] + peso(G, nodo, vecino)
            if vecino not in g or nuevo_g < g[vecino]:
                # Encontramos un camino más barato hacia 'vecino'.
                if vecino in cerrados:
                    # Ya estaba cerrado: solo pasa si h no es consistente.
                    # Lo REABRIMOS para actualizar su f.
                    cerrados.remove(vecino)
                    reaperturas += 1
                g[vecino] = nuevo_g
                padre[vecino] = nodo
                contador += 1
                heapq.heappush(frontera, (nuevo_g + k * h(G, vecino, destino), contador, vecino))

        max_frontera = max(max_frontera, len(frontera))

    if stats is not None:
        stats["reaperturas"] = reaperturas
    return None, expandidos, max_frontera


# ===========================================================================
# Greedy Best-First
# Frontera ordenada SOLO por h(n): ignora lo ya recorrido (g).
# Rápido, pero no garantiza el camino más corto.
# ===========================================================================
def greedy(G, origen, destino, h=h_haversine, snapshot=None, pasos_snapshot=()):
    contador = 0
    padre = {origen: None}
    frontera = [(h(G, origen, destino), contador, origen)]
    cerrados = set()
    expandidos = 0
    max_frontera = 1

    while frontera:
        _, _, nodo = heapq.heappop(frontera)
        if nodo in cerrados:
            continue
        cerrados.add(nodo)
        expandidos += 1

        if snapshot and expandidos in pasos_snapshot:
            snapshot(cerrados, [n for *_, n in frontera], f"Greedy - paso {expandidos}")

        if nodo == destino:
            return reconstruir_camino(padre, origen, destino), expandidos, max_frontera

        for vecino in G.successors(nodo):
            if vecino not in padre:               # primera vez que lo vemos
                padre[vecino] = nodo
                contador += 1
                heapq.heappush(frontera, (h(G, vecino, destino), contador, vecino))

        max_frontera = max(max_frontera, len(frontera))

    return None, expandidos, max_frontera


# ===========================================================================
# Verificación de admisibilidad
# ===========================================================================
def costos_reales_hacia(G, destino):
    """
    Costo real mínimo (metros) de CADA nodo hacia 'destino'.
    Se calcula con UCS desde el destino sobre el grafo con los arcos invertidos
    (h*(n) = distancia más corta de n al destino).
    """
    dist = {destino: 0.0}
    frontera = [(0.0, destino)]
    cerrados = set()
    while frontera:
        d, nodo = heapq.heappop(frontera)
        if nodo in cerrados:
            continue
        cerrados.add(nodo)
        for previo in G.predecessors(nodo):       # arco previo -> nodo
            nd = d + peso(G, previo, nodo)
            if previo not in dist or nd < dist[previo]:
                dist[previo] = nd
                heapq.heappush(frontera, (nd, previo))
    return dist


def verificar_admisibilidad(G, h, destinos):
    """
    Para cada destino, compara h(n) contra el costo real h*(n) en TODOS los nodos
    que pueden llegar a él. Regresa un resumen con cuántas veces h > h*.
    """
    total = violaciones = 0
    max_razon = 0.0
    max_exceso = 0.0
    for t in destinos:
        reales = costos_reales_hacia(G, t)
        for n, real in reales.items():
            if n == t:
                continue
            est = h(G, n, t)
            total += 1
            max_razon = max(max_razon, est / real)
            if est > real + 1e-6:
                violaciones += 1
                max_exceso = max(max_exceso, est - real)
    return {"comparaciones": total, "violaciones": violaciones,
            "pct_violaciones": 100 * violaciones / total if total else 0.0,
            "max_h_entre_real": round(max_razon, 4), "max_exceso_m": round(max_exceso, 2)}


# ===========================================================================
# Factor de ramificación efectiva b*
#   N + 1 = 1 + b* + b*^2 + ... + b*^d     (Russell & Norvig)
# N = nodos expandidos, d = profundidad (arcos) de la solución.
# Se resuelve por bisección.
# ===========================================================================
def ramificacion_efectiva(N, d, tol=1e-6):
    if d <= 0 or N <= 0:
        return float("nan")
    def total(b):
        return sum(b ** i for i in range(d + 1))
    lo, hi = 1.0, float(max(N, 2))
    if total(lo) >= N + 1:
        return 1.0
    while hi - lo > tol:
        mid = (lo + hi) / 2
        if total(mid) < N + 1:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# ---------------------------------------------------------------------------
# Ejecución directa: python src/fase2.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import utils
    from fase1 import ucs

    G = utils.cargar_grafo()
    inst = utils.cargar_instancias(G)
    algs = {"UCS": ucs}
    for nombre, h in HEURISTICAS.items():
        algs["A* " + nombre] = (a_estrella, {"h": h})
    algs["Greedy h2"] = (greedy, {"h": h_haversine})
    print(utils.benchmark(algs, G, inst["pares"]).to_string())
