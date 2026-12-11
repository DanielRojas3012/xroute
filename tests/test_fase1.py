import random

import networkx as nx
import pytest

from fase1 import bfs, dfs, ucs, clasificar_entregas, alcanzables_desde
from utils import longitud_camino


def es_camino_valido(G, camino, origen, destino):
    return (camino[0] == origen and camino[-1] == destino
            and all(G.has_edge(u, v) for u, v in zip(camino[:-1], camino[1:])))


# ------------------------------ grafo diseñado a mano ------------------------------
def test_bfs_encuentra_el_de_menos_arcos(grafo_chico):
    camino, _, _ = bfs(grafo_chico, "A", "J")
    assert camino == ["A", "B", "H", "J"]


def test_ucs_encuentra_el_de_menos_metros(grafo_chico):
    camino, _, _ = ucs(grafo_chico, "A", "J")
    assert camino == ["A", "D", "G", "I", "J"]


def test_bfs_no_garantiza_menor_distancia(grafo_chico):
    m_bfs, _ = longitud_camino(grafo_chico, bfs(grafo_chico, "A", "J")[0])
    m_ucs, _ = longitud_camino(grafo_chico, ucs(grafo_chico, "A", "J")[0])
    assert m_ucs < m_bfs


@pytest.mark.parametrize("alg", [bfs, dfs, ucs])
def test_destino_inalcanzable_regresa_none(grafo_chico, alg):
    camino, expandidos, _ = alg(grafo_chico, "A", "K")
    assert camino is None
    assert expandidos == 10          # exploró todo lo alcanzable desde A


@pytest.mark.parametrize("alg", [bfs, dfs, ucs])
def test_respeta_sentido_de_las_calles(grafo_chico, alg):
    assert alg(grafo_chico, "A", "L")[0] is None       # no se puede entrar a L
    assert alg(grafo_chico, "L", "J")[0] is not None   # pero sí salir de L


@pytest.mark.parametrize("alg", [bfs, dfs, ucs])
def test_origen_igual_a_destino(grafo_chico, alg):
    camino, expandidos, _ = alg(grafo_chico, "C", "C")
    assert camino == ["C"] and expandidos == 1


def test_dfs_no_se_cicla_y_da_camino_valido(grafo_chico):
    camino, expandidos, _ = dfs(grafo_chico, "A", "J")
    assert es_camino_valido(grafo_chico, camino, "A", "J")
    assert len(set(camino)) == len(camino)             # sin nodos repetidos
    assert expandidos <= grafo_chico.number_of_nodes()


def test_clasificar_entregas(grafo_chico):
    si, no = clasificar_entregas(grafo_chico, "A", ["J", "K", "L", "E"])
    assert si == ["J", "E"] and no == ["K", "L"]


# ------------------------------ grafo tipo ciudad ------------------------------
def _pares(G, n=25, semilla=1):
    rnd = random.Random(semilla)
    nodos = list(G.nodes)
    return [tuple(rnd.sample(nodos, 2)) for _ in range(n)]


def test_bfs_igual_a_networkx_en_saltos(grafo_ciudad):
    for o, d in _pares(grafo_ciudad):
        camino = bfs(grafo_ciudad, o, d)[0]
        try:
            esperado = nx.shortest_path_length(grafo_ciudad, o, d)
        except nx.NetworkXNoPath:
            assert camino is None
            continue
        assert len(camino) - 1 == esperado
        assert es_camino_valido(grafo_ciudad, camino, o, d)


def test_ucs_igual_a_networkx_en_metros(grafo_ciudad):
    for o, d in _pares(grafo_ciudad):
        camino = ucs(grafo_ciudad, o, d)[0]
        try:
            esperado = nx.shortest_path_length(grafo_ciudad, o, d, weight="length")
        except nx.NetworkXNoPath:
            assert camino is None
            continue
        assert longitud_camino(grafo_ciudad, camino)[0] == pytest.approx(esperado)


def test_dfs_encuentra_camino_si_existe(grafo_ciudad):
    for o, d in _pares(grafo_ciudad):
        camino = dfs(grafo_ciudad, o, d)[0]
        assert (camino is not None) == nx.has_path(grafo_ciudad, o, d)
        if camino:
            assert es_camino_valido(grafo_ciudad, camino, o, d)


def test_alcanzables_igual_a_networkx(grafo_ciudad):
    origen = next(iter(grafo_ciudad.nodes))
    assert alcanzables_desde(grafo_ciudad, origen) == nx.descendants(grafo_ciudad, origen) | {origen}
