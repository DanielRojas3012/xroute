"""
Grafos de prueba con el mismo formato que osmnx (MultiDiGraph con x, y, length).
"""
import math
import os
import random
import sys

import networkx as nx
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from utils import agregar_coords_proyectadas  # noqa: E402


def _haversine(a, b):
    lat1, lon1, lat2, lon2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    s = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6_371_008.8 * math.asin(math.sqrt(s))


@pytest.fixture
def grafo_chico():
    """
    Grafo diseñado a mano (10 esquinas, A = depósito, J = entrega).
    - Camino con menos arcos:  A-B-H-J (3 arcos, largo)
    - Camino con menos metros: A-D-G-I-J (4 arcos, corto)
    - K: nodo aislado (inalcanzable)
    - L: solo se puede SALIR de L hacia A (calle de un sentido) -> inalcanzable desde A
    """
    pos = {"A": (19.440, -99.150), "B": (19.443, -99.146), "C": (19.440, -99.146),
           "D": (19.437, -99.146), "E": (19.443, -99.142), "F": (19.440, -99.142),
           "G": (19.437, -99.142), "H": (19.443, -99.138), "I": (19.437, -99.138),
           "J": (19.440, -99.134), "K": (19.450, -99.150), "L": (19.437, -99.154)}
    G = nx.MultiDiGraph()
    for n, (lat, lon) in pos.items():
        G.add_node(n, y=lat, x=lon)
    calles = [("A", "B", 1.0), ("A", "C", 1.0), ("A", "D", 1.0), ("B", "C", 1.0), ("B", "E", 1.0),
              ("B", "H", 2.5),  # B-H es una calle muy larga y con curvas (sin nodos intermedios)
              ("C", "F", 1.0), ("D", "G", 1.0), ("E", "F", 1.0), ("E", "H", 1.0), ("F", "G", 1.0),
              ("G", "I", 1.0), ("H", "J", 1.6), ("I", "J", 1.0)]
    for u, v, factor in calles:
        L = _haversine(pos[u], pos[v]) * factor
        G.add_edge(u, v, length=L)
        G.add_edge(v, u, length=L)
    G.add_edge("L", "A", length=_haversine(pos["L"], pos["A"]))   # un solo sentido
    agregar_coords_proyectadas(G)
    return G


@pytest.fixture(scope="session")
def grafo_ciudad():
    """
    Cuadrícula de 20x20 esquinas tipo ciudad, con calles de un sentido al azar
    y longitudes >= línea recta (para que las heurísticas geográficas sean admisibles).
    """
    rnd = random.Random(7)
    G = nx.MultiDiGraph()
    paso = 0.0009    # ~100 m
    for i in range(20):
        for j in range(20):
            G.add_node((i, j), y=19.43 + i * paso + rnd.uniform(-1e-4, 1e-4),
                       x=-99.15 + j * paso + rnd.uniform(-1e-4, 1e-4))
    for i in range(20):
        for j in range(20):
            for di, dj in ((0, 1), (1, 0)):
                a, b = (i, j), (i + di, j + dj)
                if b not in G:
                    continue
                L = _haversine((G.nodes[a]["y"], G.nodes[a]["x"]),
                               (G.nodes[b]["y"], G.nodes[b]["x"])) * rnd.uniform(1.0, 1.4)
                r = rnd.random()
                if r < 0.15:
                    G.add_edge(a, b, length=L)          # un sentido
                elif r < 0.30:
                    G.add_edge(b, a, length=L)          # un sentido al revés
                else:
                    G.add_edge(a, b, length=L)
                    G.add_edge(b, a, length=L)
    agregar_coords_proyectadas(G)
    return G
