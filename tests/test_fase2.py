import random

import networkx as nx
import pytest

from fase1 import ucs
from fase2 import (a_estrella, greedy, h_euclidiana, h_haversine, h_giros, h_cero,
                   verificar_admisibilidad, ramificacion_efectiva, costos_reales_hacia)
from utils import longitud_camino

HS = [h_euclidiana, h_haversine, h_giros]


def _pares_conectados(G, n=25, semilla=3):
    rnd = random.Random(semilla)
    nodos = list(G.nodes)
    pares = []
    while len(pares) < n:
        o, d = rnd.sample(nodos, 2)
        if nx.has_path(G, o, d):
            pares.append((o, d))
    return pares


def test_haversine_valor_conocido(grafo_chico):
    # ~0.004° de longitud a lat 19.44 ≈ 419.6 m
    assert h_haversine(grafo_chico, "A", "C") == pytest.approx(419.6, abs=1.0)


def test_euclidiana_y_haversine_casi_iguales_en_distancias_cortas(grafo_chico):
    for n in grafo_chico.nodes:
        assert h_euclidiana(grafo_chico, n, "J") == pytest.approx(h_haversine(grafo_chico, n, "J"), rel=0.01)


@pytest.mark.parametrize("h", [h_euclidiana, h_haversine])
def test_astar_es_optimo(grafo_ciudad, h):
    for o, d in _pares_conectados(grafo_ciudad):
        m_a = longitud_camino(grafo_ciudad, a_estrella(grafo_ciudad, o, d, h=h)[0])[0]
        m_u = longitud_camino(grafo_ciudad, ucs(grafo_ciudad, o, d)[0])[0]
        assert m_a == pytest.approx(m_u)


@pytest.mark.parametrize("h", HS)
def test_astar_expande_menos_o_igual_que_ucs(grafo_ciudad, h):
    for o, d in _pares_conectados(grafo_ciudad):
        assert a_estrella(grafo_ciudad, o, d, h=h)[1] <= ucs(grafo_ciudad, o, d)[1]


def test_astar_con_h_cero_es_ucs(grafo_ciudad):
    for o, d in _pares_conectados(grafo_ciudad, n=10):
        ca, ea, _ = a_estrella(grafo_ciudad, o, d, h=h_cero)
        cu, eu, _ = ucs(grafo_ciudad, o, d)
        assert longitud_camino(grafo_ciudad, ca)[0] == pytest.approx(longitud_camino(grafo_ciudad, cu)[0])
        assert ea == eu


def test_astar_inalcanzable(grafo_chico):
    assert a_estrella(grafo_chico, "A", "K")[0] is None
    assert greedy(grafo_chico, "A", "K")[0] is None


def test_greedy_da_camino_valido_pero_no_siempre_optimo(grafo_ciudad):
    peores = 0
    for o, d in _pares_conectados(grafo_ciudad, n=40):
        cg = greedy(grafo_ciudad, o, d)[0]
        assert cg[0] == o and cg[-1] == d
        if longitud_camino(grafo_ciudad, cg)[0] > longitud_camino(grafo_ciudad, ucs(grafo_ciudad, o, d)[0])[0] + 1e-6:
            peores += 1
    assert peores > 0          # en al menos un caso Greedy no es óptimo


@pytest.mark.parametrize("h", [h_euclidiana, h_haversine])
def test_heuristicas_geograficas_admisibles(grafo_ciudad, h):
    res = verificar_admisibilidad(grafo_ciudad, h, [(0, 0), (19, 19), (10, 5)])
    assert res["violaciones"] == 0


def test_costos_reales_coinciden_con_networkx(grafo_chico):
    reales = costos_reales_hacia(grafo_chico, "J")
    for n, d in reales.items():
        assert d == pytest.approx(nx.shortest_path_length(grafo_chico, n, "J", weight="length"))


def test_heuristica_inflada_acota_costo(grafo_ciudad):
    for o, d in _pares_conectados(grafo_ciudad, n=10):
        opt = longitud_camino(grafo_ciudad, ucs(grafo_ciudad, o, d)[0])[0]
        for k in (1.5, 2.0):
            inflado = longitud_camino(grafo_ciudad, a_estrella(grafo_ciudad, o, d, h=h_haversine, k=k)[0])[0]
            assert opt - 1e-6 <= inflado <= k * opt + 1e-6


def test_reapertura_con_heuristica_inconsistente():
    # h(B) muy grande hace que B se cierre tarde por el camino caro; luego se reabre
    G = nx.MultiDiGraph()
    for n in "SABCT":
        G.add_node(n, x=0, y=0, px=0, py=0)
    for u, v, w in [("S", "A", 1), ("S", "B", 4), ("A", "B", 1), ("B", "C", 1), ("C", "T", 5), ("A", "T", 20)]:
        G.add_edge(u, v, length=w)
    tabla = {"S": 0, "A": 6, "B": 0, "C": 0, "T": 0}     # admisible pero NO consistente
    stats = {}
    camino, _, _ = a_estrella(G, "S", "T", h=lambda G, n, t: tabla[n], stats=stats)
    assert camino == ["S", "A", "B", "C", "T"]
    assert stats["reaperturas"] >= 1


def test_ramificacion_efectiva():
    assert ramificacion_efectiva(14, 3) == pytest.approx(2.0, abs=1e-4)   # 2+4+8 = 14
    assert ramificacion_efectiva(5, 5) == pytest.approx(1.0, abs=1e-4)
