"""
fase3.py — Búsqueda local para el orden de entregas (variante del TSP).

Formulación:
  - Estado: una permutación de las N entregas (orden de visita).
  - La ruta sale del depósito, visita las N entregas en ese orden y regresa al depósito.
  - Función objetivo: f(π) = dist(dep, π1) + Σ dist(πi, πi+1) + dist(πN, dep),
    donde dist() son los costos de A* (Fase 2) guardados en una matriz.
  - Vecindad: 2-opt (quitar dos arcos e invertir el tramo entre ellos).

Algoritmos: Hill Climbing (HC), Simulated Annealing (SA) y Algoritmo Genético (GA).
"""
import math
import random
import time

from fase2 import a_estrella, h_haversine


# ===========================================================================
# Matriz de distancias con A*
# ===========================================================================
def matriz_distancias(G, deposito, entregas, h=h_haversine):
    """
    M[i][j] = metros del camino más corto (A*) del punto i al punto j.
    Índice 0 = depósito; índices 1..N = entregas.
    También regresa los caminos, para dibujar la ruta final en el mapa.
    """
    puntos = [deposito] + list(entregas)
    n = len(puntos)
    M = [[0.0] * n for _ in range(n)]
    caminos = {}
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            camino, _, _ = a_estrella(G, puntos[i], puntos[j], h=h)
            if camino is None:
                M[i][j] = math.inf
            else:
                M[i][j] = sum(min(d["length"] for d in G[u][v].values())
                              for u, v in zip(camino[:-1], camino[1:]))
                caminos[(i, j)] = camino
    return M, caminos


# ===========================================================================
# Función objetivo y vecindad
# ===========================================================================
def costo_ruta(ruta, M):
    """ruta: lista con los índices 1..N en orden de visita. Incluye salir y volver al depósito."""
    total = M[0][ruta[0]] + M[ruta[-1]][0]
    for a, b in zip(ruta[:-1], ruta[1:]):
        total += M[a][b]
    return total


def ruta_aleatoria(n, rnd):
    ruta = list(range(1, n + 1))
    rnd.shuffle(ruta)
    return ruta


def dos_opt(ruta, i, j):
    """Invierte el tramo ruta[i..j]. Ej: [A,B,C,D,E], i=1, j=3 -> [A,D,C,B,E]."""
    return ruta[:i] + ruta[i:j + 1][::-1] + ruta[j + 1:]


def vecino_aleatorio(ruta, rnd):
    i, j = sorted(rnd.sample(range(len(ruta)), 2))
    return dos_opt(ruta, i, j)


# ===========================================================================
# Hill Climbing con 2-opt (solo acepta mejoras)
# ===========================================================================
def hill_climbing(M, semilla=0, ruta_inicial=None):
    """Prueba TODOS los vecinos 2-opt y se mueve al mejor; para cuando ninguno mejora
    (óptimo local)."""
    rnd = random.Random(semilla)
    n = len(M) - 1
    ruta = ruta_inicial or ruta_aleatoria(n, rnd)
    costo = costo_ruta(ruta, M)
    historial = [costo]
    t0 = time.perf_counter()
    mejoro = True
    while mejoro:
        mejoro = False
        mejor_vecino, mejor_costo = None, costo
        for i in range(n - 1):
            for j in range(i + 1, n):
                v = dos_opt(ruta, i, j)
                c = costo_ruta(v, M)
                if c < mejor_costo:
                    mejor_vecino, mejor_costo = v, c
        if mejor_vecino is not None:
            ruta, costo = mejor_vecino, mejor_costo
            mejoro = True
        historial.append(costo)
    return {"ruta": ruta, "costo": costo, "historial": historial,
            "tiempo_s": time.perf_counter() - t0}


# ===========================================================================
# Simulated Annealing con enfriamiento geométrico
# ===========================================================================
def temperatura_inicial(M, rnd, prob_aceptar=0.8, muestras=200):
    """
    T0 tal que, al inicio, un empeoramiento promedio se acepte con prob. 0.8:
        e^(-Δprom / T0) = 0.8   =>   T0 = -Δprom / ln(0.8)
    """
    n = len(M) - 1
    deltas = []
    for _ in range(muestras):
        r = ruta_aleatoria(n, rnd)
        d = costo_ruta(vecino_aleatorio(r, rnd), M) - costo_ruta(r, M)
        if d > 0:
            deltas.append(d)
    return -(sum(deltas) / len(deltas)) / math.log(prob_aceptar)


def simulated_annealing(M, T0=None, alfa=0.995, T_min=None, iter_por_temp=None,
                        semilla=0, ruta_inicial=None, medir_diversidad=False):
    """
    - Acepta un vecino peor con probabilidad e^(-Δ/T) (criterio de Metropolis / Boltzmann).
    - Enfriamiento geométrico: T <- alfa * T.
    - Para cuando T < T_min.
    Por defecto: T0 calculada (prob. 0.8), T_min = T0/1000, iter_por_temp = N.
    """
    rnd = random.Random(semilla)
    n = len(M) - 1
    if T0 is None:
        T0 = temperatura_inicial(M, rnd)
    if T_min is None:
        T_min = T0 / 1000
    if iter_por_temp is None:
        iter_por_temp = n

    ruta = ruta_inicial or ruta_aleatoria(n, rnd)
    costo = costo_ruta(ruta, M)
    mejor, mejor_costo = ruta, costo
    historial = [mejor_costo]          # mejor costo en cada iteración
    aceptados_peores = 0
    visitadas = set() if medir_diversidad else None     # soluciones distintas por las que pasó
    T = T0
    t0 = time.perf_counter()

    while T > T_min:
        for _ in range(iter_por_temp):
            nueva = vecino_aleatorio(ruta, rnd)
            c = costo_ruta(nueva, M)
            delta = c - costo
            if delta <= 0 or rnd.random() < math.exp(-delta / T):
                if delta > 0:
                    aceptados_peores += 1
                ruta, costo = nueva, c
                if visitadas is not None:
                    visitadas.add(tuple(ruta))
                if costo < mejor_costo:
                    mejor, mejor_costo = ruta, costo
            historial.append(mejor_costo)
        T *= alfa

    return {"ruta": mejor, "costo": mejor_costo, "historial": historial,
            "tiempo_s": time.perf_counter() - t0, "T0": T0, "T_min": T_min,
            "alfa": alfa, "iteraciones": len(historial) - 1,
            "aceptados_peores": aceptados_peores,
            "soluciones_distintas": len(visitadas) if visitadas is not None else None}


# ===========================================================================
# Algoritmo Genético
# ===========================================================================
def cruza_ox(p1, p2, rnd):
    """
    Order Crossover (OX):
    1. Copia un segmento de p1 al hijo, en la misma posición.
    2. Rellena los huecos con los genes de p2 en el orden en que aparecen
       (empezando después del segmento), saltando los que ya están.
    """
    n = len(p1)
    a, b = sorted(rnd.sample(range(n), 2))
    hijo = [None] * n
    hijo[a:b + 1] = p1[a:b + 1]
    usados = set(hijo[a:b + 1])
    resto = [p2[(b + 1 + k) % n] for k in range(n) if p2[(b + 1 + k) % n] not in usados]
    pos = [(b + 1 + k) % n for k in range(n) if hijo[(b + 1 + k) % n] is None]
    for p, gen in zip(pos, resto):
        hijo[p] = gen
    return hijo


def mutacion_intercambio(ruta, rnd):
    """Intercambia dos entregas de lugar."""
    r = ruta[:]
    i, j = rnd.sample(range(len(r)), 2)
    r[i], r[j] = r[j], r[i]
    return r


def torneo(poblacion, costos, rnd, k=3):
    """Elige k individuos al azar y regresa el mejor."""
    elegidos = rnd.sample(range(len(poblacion)), k)
    return poblacion[min(elegidos, key=lambda i: costos[i])]


def algoritmo_genetico(M, tam_poblacion=100, generaciones=400, prob_cruza=0.9,
                       prob_mutacion=0.2, elitismo=2, semilla=0):
    rnd = random.Random(semilla)
    n = len(M) - 1
    poblacion = [ruta_aleatoria(n, rnd) for _ in range(tam_poblacion)]
    costos = [costo_ruta(r, M) for r in poblacion]
    historial = [min(costos)]          # mejor costo en cada generación
    t0 = time.perf_counter()

    for _ in range(generaciones):
        orden = sorted(range(tam_poblacion), key=lambda i: costos[i])
        nueva = [poblacion[i][:] for i in orden[:elitismo]]          # elitismo
        while len(nueva) < tam_poblacion:
            p1 = torneo(poblacion, costos, rnd)
            p2 = torneo(poblacion, costos, rnd)
            hijo = cruza_ox(p1, p2, rnd) if rnd.random() < prob_cruza else p1[:]
            if rnd.random() < prob_mutacion:
                hijo = mutacion_intercambio(hijo, rnd)
            nueva.append(hijo)
        poblacion = nueva
        costos = [costo_ruta(r, M) for r in poblacion]
        historial.append(min(min(costos), historial[-1]))

    i = min(range(tam_poblacion), key=lambda i: costos[i])
    return {"ruta": poblacion[i], "costo": costos[i], "historial": historial,
            "tiempo_s": time.perf_counter() - t0, "evaluaciones": tam_poblacion * (generaciones + 1)}


# ===========================================================================
# Fuerza bruta (solo para verificar en instancias MUY chicas, N <= 8)
# ===========================================================================
def fuerza_bruta(M):
    from itertools import permutations
    n = len(M) - 1
    mejor = min(permutations(range(1, n + 1)), key=lambda p: costo_ruta(list(p), M))
    return list(mejor), costo_ruta(list(mejor), M)


if __name__ == "__main__":
    import utils
    G = utils.cargar_grafo()
    inst = utils.cargar_instancias(G)
    M, _ = matriz_distancias(G, inst["deposito"], inst["tsp"])
    rnd = random.Random(0)
    aleatoria = sum(costo_ruta(ruta_aleatoria(len(M) - 1, rnd), M) for _ in range(100)) / 100
    for nombre, res in [("HC", hill_climbing(M)), ("SA", simulated_annealing(M)),
                        ("GA", algoritmo_genetico(M))]:
        print(f"{nombre}: {res['costo']:.0f} m  ({100*(aleatoria-res['costo'])/aleatoria:.1f}% mejor "
              f"que aleatoria)  {res['tiempo_s']:.2f} s")
