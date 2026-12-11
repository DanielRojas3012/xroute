"""
fase1.py — Búsqueda a ciegas: BFS, DFS y UCS.

Todas las funciones de búsqueda regresan lo mismo:
    (camino, nodos_expandidos, max_frontera)
    - camino: lista de nodos [origen, ..., destino], o None si no hay camino
    - nodos_expandidos: cuántos nodos sacamos de la frontera para revisar sus vecinos
    - max_frontera: el tamaño más grande que llegó a tener la frontera

El parámetro opcional `snapshot` es una función que se llama en ciertos pasos
para dibujar la frontera (usa utils.snapshot_frontera). Si no se pasa, no se dibuja nada.
"""
import heapq
from collections import deque


# ---------------------------------------------------------------------------
# Funciones de apoyo
# ---------------------------------------------------------------------------
def peso(G, u, v):
    """Metros del arco u -> v. osmnx puede tener varias calles entre dos nodos,
    así que tomamos la más corta."""
    return min(datos["length"] for datos in G[u][v].values())


def reconstruir_camino(padre, origen, destino):
    """Recorre el diccionario padre desde el destino hacia atrás hasta llegar al origen."""
    camino = [destino]
    while camino[-1] != origen:
        camino.append(padre[camino[-1]])
    camino.reverse()
    return camino


# ---------------------------------------------------------------------------
# BFS — Búsqueda en anchura
# Frontera: COLA (FIFO). Sale primero el que entró primero.
# Encuentra el camino con MENOS ARCOS (no necesariamente el de menos metros).
# ---------------------------------------------------------------------------
def bfs(G, origen, destino, snapshot=None, pasos_snapshot=()):
    frontera = deque([origen])
    padre = {origen: None}        # también funciona como "visitados"
    expandidos = 0
    max_frontera = 1

    while frontera:
        nodo = frontera.popleft()             # sacamos el más antiguo
        expandidos += 1

        if snapshot and expandidos in pasos_snapshot:
            snapshot(padre.keys(), frontera, f"BFS - paso {expandidos}")

        if nodo == destino:
            return reconstruir_camino(padre, origen, destino), expandidos, max_frontera

        for vecino in G.successors(nodo):
            if vecino not in padre:           # si nunca lo hemos visto
                padre[vecino] = nodo
                frontera.append(vecino)

        max_frontera = max(max_frontera, len(frontera))

    return None, expandidos, max_frontera     # no hay camino


# ---------------------------------------------------------------------------
# DFS — Búsqueda en profundidad (iterativa)
# Frontera: PILA (LIFO). Sale primero el último que entró.
# Se mete hasta el fondo de una rama antes de probar otra.
# NO garantiza el camino más corto, ni en arcos ni en metros.
# ---------------------------------------------------------------------------
def dfs(G, origen, destino, snapshot=None, pasos_snapshot=()):
    frontera = [origen]
    padre = {origen: None}
    visitados = set()             # lista cerrada: nodos ya expandidos
    expandidos = 0
    max_frontera = 1

    while frontera:
        nodo = frontera.pop()                 # sacamos el más reciente
        if nodo in visitados:
            continue                          # ya lo expandimos, evitamos ciclos
        visitados.add(nodo)
        expandidos += 1

        if snapshot and expandidos in pasos_snapshot:
            snapshot(visitados, frontera, f"DFS - paso {expandidos}")

        if nodo == destino:
            return reconstruir_camino(padre, origen, destino), expandidos, max_frontera

        for vecino in G.successors(nodo):
            if vecino not in visitados:
                padre[vecino] = nodo
                frontera.append(vecino)

        max_frontera = max(max_frontera, len(frontera))

    return None, expandidos, max_frontera


# ---------------------------------------------------------------------------
# UCS — Búsqueda de costo uniforme
# Frontera: COLA DE PRIORIDAD (heapq) ordenada por g(n) = metros desde el origen.
# Siempre expande el nodo más barato. Encuentra el camino de MENOS METROS.
# ---------------------------------------------------------------------------
def ucs(G, origen, destino, snapshot=None, pasos_snapshot=()):
    frontera = [(0.0, origen)]    # tuplas (costo acumulado, nodo); heapq ordena por el 1er valor
    g = {origen: 0.0}             # mejor costo conocido para llegar a cada nodo
    padre = {origen: None}
    visitados = set()
    expandidos = 0
    max_frontera = 1

    while frontera:
        costo, nodo = heapq.heappop(frontera)   # sacamos el de menor costo
        if nodo in visitados:
            continue                            # copia vieja con costo peor, la ignoramos
        visitados.add(nodo)
        expandidos += 1

        if snapshot and expandidos in pasos_snapshot:
            snapshot(visitados, [n for _, n in frontera], f"UCS - paso {expandidos}")

        if nodo == destino:                     # se revisa AL SACAR, no al meter
            return reconstruir_camino(padre, origen, destino), expandidos, max_frontera

        for vecino in G.successors(nodo):
            nuevo_costo = costo + peso(G, nodo, vecino)
            if vecino not in g or nuevo_costo < g[vecino]:   # encontramos algo mejor
                g[vecino] = nuevo_costo
                padre[vecino] = nodo
                heapq.heappush(frontera, (nuevo_costo, vecino))

        max_frontera = max(max_frontera, len(frontera))

    return None, expandidos, max_frontera


# ---------------------------------------------------------------------------
# Conectividad: ¿qué entregas se pueden alcanzar desde el depósito?
# Hacemos un BFS completo (sin destino) y vemos a qué nodos llegó.
# ---------------------------------------------------------------------------
def alcanzables_desde(G, deposito):
    vistos = {deposito}
    frontera = deque([deposito])
    while frontera:
        nodo = frontera.popleft()
        for vecino in G.successors(nodo):
            if vecino not in vistos:
                vistos.add(vecino)
                frontera.append(vecino)
    return vistos


def clasificar_entregas(G, deposito, entregas):
    alcanzables = alcanzables_desde(G, deposito)
    si = [e for e in entregas if e in alcanzables]
    no = [e for e in entregas if e not in alcanzables]
    return si, no


# ---------------------------------------------------------------------------
# Ejecución directa: python src/fase1.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import utils

    G = utils.cargar_grafo()
    inst = utils.cargar_instancias(G)
    si, no = clasificar_entregas(G, inst["deposito"], inst["entregas"])
    print("Alcanzables:", si)
    print("NO alcanzables:", no)
    df = utils.benchmark({"BFS": bfs, "DFS": dfs, "UCS": ucs}, G, inst["pares"])
    print(df.to_string())
