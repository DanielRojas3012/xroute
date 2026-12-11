import random

import pytest

from fase3 import (costo_ruta, dos_opt, cruza_ox, mutacion_intercambio, hill_climbing,
                   simulated_annealing, algoritmo_genetico, fuerza_bruta, matriz_distancias)


def matriz_puntos(n=7, semilla=5):
    """Puntos al azar en el plano; distancia euclidiana (TSP simétrico)."""
    rnd = random.Random(semilla)
    pts = [(rnd.uniform(0, 1000), rnd.uniform(0, 1000)) for _ in range(n + 1)]
    return [[((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5 for b in pts] for a in pts]


def test_costo_ruta_incluye_ida_y_regreso():
    M = [[0, 1, 9], [1, 0, 2], [9, 2, 0]]
    assert costo_ruta([1, 2], M) == 1 + 2 + 9


def test_dos_opt_invierte_tramo():
    assert dos_opt(["A", "B", "C", "D", "E"], 1, 3) == ["A", "D", "C", "B", "E"]


def test_cruza_ox_produce_permutacion_y_conserva_segmento():
    rnd = random.Random(0)
    p1, p2 = [1, 2, 3, 4, 5, 6, 7], [5, 7, 1, 6, 2, 4, 3]
    for _ in range(200):
        hijo = cruza_ox(p1, p2, rnd)
        assert sorted(hijo) == sorted(p1)


def test_cruza_ox_ejemplo_clase(monkeypatch):
    # segmento fijo [3,4,5] (posiciones 2..4). Se rellena DESPUÉS del segmento (pos. 5, 6, 0, 1)
    # con los genes de p2 leídos desde después del segmento: 4,3,5,7,1,6,2 -> sin repetidos: 7,1,6,2
    class R:
        def sample(self, pob, k):
            return [2, 4]
    assert cruza_ox([1, 2, 3, 4, 5, 6, 7], [5, 7, 1, 6, 2, 4, 3], R()) == [6, 2, 3, 4, 5, 7, 1]


def test_mutacion_es_permutacion():
    rnd = random.Random(1)
    r = list(range(1, 11))
    m = mutacion_intercambio(r, rnd)
    assert sorted(m) == r and m != r


def test_hill_climbing_llega_a_optimo_local():
    M = matriz_puntos()
    res = hill_climbing(M, semilla=1)
    n = len(res["ruta"])
    for i in range(n - 1):
        for j in range(i + 1, n):
            assert costo_ruta(dos_opt(res["ruta"], i, j), M) >= res["costo"] - 1e-9


@pytest.mark.parametrize("semilla", [0, 1, 2])
def test_sa_cerca_del_optimo(semilla):
    M = matriz_puntos()
    _, opt = fuerza_bruta(M)
    res = simulated_annealing(M, semilla=semilla)
    assert res["costo"] <= opt * 1.05
    assert res["historial"] == sorted(res["historial"], reverse=True)   # el mejor nunca empeora


@pytest.mark.parametrize("semilla", [0, 1, 2])
def test_ga_cerca_del_optimo(semilla):
    M = matriz_puntos()
    _, opt = fuerza_bruta(M)
    res = algoritmo_genetico(M, tam_poblacion=50, generaciones=150, semilla=semilla)
    assert res["costo"] <= opt * 1.05
    assert sorted(res["ruta"]) == list(range(1, len(M)))


def test_matriz_distancias(grafo_chico):
    M, caminos = matriz_distancias(grafo_chico, "A", ["J", "E"])
    assert M[0][0] == 0 and M[0][1] > 0
    assert caminos[(0, 1)][0] == "A" and caminos[(0, 1)][-1] == "J"
