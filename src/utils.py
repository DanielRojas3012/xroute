"""
utils.py — Utilidades comunes de X-Route.

Aquí NO hay algoritmos de búsqueda; solo:
  - carga del grafo y de las instancias (depósito y entregas)
  - coordenadas proyectadas (para la heurística euclidiana)
  - cálculo de métricas de un camino
  - benchmark (tabla de resultados)
  - visualizaciones (snapshots de frontera, mapas folium, gráficas)
"""
import json
import os
import random
import time

import matplotlib
matplotlib.use("Agg")                    # permite guardar figuras sin ventana
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUTA_GRAFO = os.path.join(RAIZ, "data", "grafo_cdmx.graphml")
RUTA_INSTANCIAS = os.path.join(RAIZ, "data", "instancias.json")

# Centro del área de estudio: entre Tlatelolco y el Centro Histórico (zona norte + centro)
CENTRO = (19.4480, -99.1370)
RADIO_M = 2200


# ---------------------------------------------------------------------------
# 1. Grafo
# ---------------------------------------------------------------------------
def descargar_grafo(centro=CENTRO, radio=RADIO_M, ruta=RUTA_GRAFO):
    """Descarga el grafo de calles (solo vialidades para auto) y lo guarda en data/."""
    import osmnx as ox
    G = ox.graph_from_point(centro, dist=radio, network_type="drive")
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    ox.save_graphml(G, ruta)
    return G


def cargar_grafo(ruta=RUTA_GRAFO):
    """Lee el grafo guardado. Si no existe, lo descarga de OpenStreetMap."""
    if not os.path.exists(ruta):
        return descargar_grafo(ruta=ruta)
    import osmnx as ox
    G = ox.load_graphml(ruta)
    agregar_coords_proyectadas(G)
    return G


def agregar_coords_proyectadas(G):
    """
    Agrega a cada nodo sus coordenadas en metros (UTM zona 14N, EPSG:32614),
    guardadas como 'px' y 'py'. Las usa la heurística euclidiana h1.
    """
    from pyproj import Transformer
    t = Transformer.from_crs("EPSG:4326", "EPSG:32614", always_xy=True)
    for n, d in G.nodes(data=True):
        d["px"], d["py"] = t.transform(d["x"], d["y"])
    return G


def coords(G, nodo):
    """(lat, lon) de un nodo."""
    return G.nodes[nodo]["y"], G.nodes[nodo]["x"]


def componente_principal(G):
    """Nodos de la componente fuertemente conexa más grande
    (desde cualquiera de ellos se puede llegar a cualquier otro)."""
    return max(nx.strongly_connected_components(G), key=len)


# ---------------------------------------------------------------------------
# 2. Instancias (depósito + entregas), guardadas en data/instancias.json
# ---------------------------------------------------------------------------
def crear_instancias(G, n_entregas=8, n_tsp=15, semilla=42, ruta=RUTA_INSTANCIAS):
    """
    - deposito: nodo de la componente principal más cercano al centro del área
    - entregas: nodos al azar de TODO el grafo (algunos pueden ser inalcanzables)
    - pares: 6 pares origen-destino para comparar algoritmos (Fases 1 y 2)
    - tsp: n_tsp entregas alcanzables para la Fase 3
    """
    rnd = random.Random(semilla)
    principal = componente_principal(G)
    import osmnx as ox
    deposito = ox.distance.nearest_nodes(G, X=CENTRO[1], Y=CENTRO[0])
    if deposito not in principal:
        deposito = min(principal, key=lambda n: (G.nodes[n]["y"] - CENTRO[0]) ** 2
                       + (G.nodes[n]["x"] - CENTRO[1]) ** 2)
    todos = sorted(G.nodes)
    entregas = rnd.sample(todos, n_entregas)
    candidatos = sorted(principal - {deposito})
    # pares: 3 desde el depósito y 3 entre puntos lejanos entre sí
    destinos = rnd.sample(candidatos, 6)
    origenes_extra = rnd.sample(candidatos, 3)
    pares = [(deposito, destinos[i]) for i in range(3)] + \
            [(origenes_extra[i], destinos[3 + i]) for i in range(3)]
    tsp = rnd.sample(candidatos, n_tsp)
    inst = {"deposito": deposito, "entregas": entregas, "pares": pares,
            "tsp": tsp, "semilla": semilla}
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    with open(ruta, "w") as f:
        json.dump(inst, f, indent=2)
    return inst


def cargar_instancias(G=None, ruta=RUTA_INSTANCIAS):
    """Lee data/instancias.json; si no existe, lo crea con el grafo dado."""
    if not os.path.exists(ruta):
        return crear_instancias(G, ruta=ruta)
    with open(ruta) as f:
        inst = json.load(f)
    inst["pares"] = [tuple(p) for p in inst["pares"]]
    return inst


# ---------------------------------------------------------------------------
# 3. Métricas de un camino
# ---------------------------------------------------------------------------
def peso_arco(G, u, v):
    """Longitud mínima en metros entre u y v (el grafo puede tener arcos paralelos)."""
    return min(d["length"] for d in G[u][v].values())


def longitud_camino(G, camino):
    """Devuelve (metros, numero_de_arcos) de un camino dado como lista de nodos."""
    if not camino or len(camino) < 2:
        return 0.0, 0
    metros = sum(peso_arco(G, u, v) for u, v in zip(camino[:-1], camino[1:]))
    return metros, len(camino) - 1


def medir(algoritmo, G, origen, destino, nombre=None, **kwargs):
    """
    Ejecuta un algoritmo y regresa un dict de métricas.
    Todo algoritmo regresa: (camino, nodos_expandidos, max_frontera)
    """
    t0 = time.perf_counter()
    camino, expandidos, max_frontera = algoritmo(G, origen, destino, **kwargs)
    ms = (time.perf_counter() - t0) * 1000
    metros, arcos = longitud_camino(G, camino)
    return {
        "algoritmo": nombre or algoritmo.__name__,
        "origen": origen,
        "destino": destino,
        "encontrado": camino is not None,
        "expandidos": expandidos,
        "metros": round(metros, 1),
        "arcos": arcos,
        "tiempo_ms": round(ms, 2),
        "max_frontera": max_frontera,
    }


def benchmark(algoritmos, G, pares, repeticiones=3):
    """
    algoritmos: dict {nombre: funcion} o {nombre: (funcion, kwargs)}
    Corre cada algoritmo sobre cada par; el tiempo es la mediana de `repeticiones`.
    """
    filas = []
    for i, (o, d) in enumerate(pares, start=1):
        for nombre, alg in algoritmos.items():
            fn, kw = alg if isinstance(alg, tuple) else (alg, {})
            corridas = [medir(fn, G, o, d, nombre=nombre, **kw) for _ in range(repeticiones)]
            fila = corridas[0]
            fila["tiempo_ms"] = round(sorted(c["tiempo_ms"] for c in corridas)[len(corridas) // 2], 2)
            fila["instancia"] = i
            filas.append(fila)
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# 4. Visualización
# ---------------------------------------------------------------------------
def _dibujar_base(G, ax):
    """Dibuja todas las calles en gris claro."""
    for u, v in G.edges():
        ax.plot([G.nodes[u]["x"], G.nodes[v]["x"]], [G.nodes[u]["y"], G.nodes[v]["y"]],
                color="#d0d0d0", linewidth=0.4, zorder=1)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])


def snapshot_frontera(G, visitados, frontera, origen, destino, titulo, archivo=None):
    """Mapa con nodos expandidos (azul), frontera (naranja), origen (verde) y destino (rojo)."""
    fig, ax = plt.subplots(figsize=(7, 7))
    _dibujar_base(G, ax)
    for conjunto, color, tam, etiqueta in [(visitados, "tab:blue", 4, "Expandidos"),
                                            (frontera, "tab:orange", 10, "Frontera")]:
        conjunto = list(conjunto)
        ax.scatter([G.nodes[n]["x"] for n in conjunto], [G.nodes[n]["y"] for n in conjunto],
                   c=color, s=tam, zorder=3, label=f"{etiqueta} ({len(conjunto)})")
    for n, color, et in [(origen, "green", "Origen"), (destino, "red", "Destino")]:
        ax.scatter(G.nodes[n]["x"], G.nodes[n]["y"], c=color, s=90, zorder=4,
                   edgecolors="black", label=et)
    ax.set_title(titulo)
    ax.legend(loc="lower left", fontsize=8)
    if archivo:
        os.makedirs(os.path.dirname(archivo) or ".", exist_ok=True)
        fig.savefig(archivo, dpi=130, bbox_inches="tight")
    plt.close(fig)


def mapa_rutas(G, rutas, archivo="mapa_rutas.html", marcadores=None):
    """
    rutas: dict {nombre: (camino, color)}
    marcadores: lista opcional de (nodo, texto, color) extra
    Genera un mapa folium interactivo.
    """
    import folium
    primer = next(c for c, _ in rutas.values() if c)
    m = folium.Map(location=coords(G, primer[0]), zoom_start=15, tiles="cartodbpositron")
    for nombre, (camino, color) in rutas.items():
        if not camino:
            continue
        metros, arcos = longitud_camino(G, camino)
        folium.PolyLine([coords(G, n) for n in camino], color=color, weight=6, opacity=0.75,
                        tooltip=f"{nombre}: {metros:.0f} m, {arcos} arcos").add_to(m)
    folium.Marker(coords(G, primer[0]), tooltip="Origen", icon=folium.Icon(color="green")).add_to(m)
    folium.Marker(coords(G, primer[-1]), tooltip="Destino", icon=folium.Icon(color="red")).add_to(m)
    for nodo, texto, color in (marcadores or []):
        folium.CircleMarker(coords(G, nodo), radius=6, color=color, fill=True,
                            tooltip=texto).add_to(m)
    # leyenda simple
    items = "".join(f"<div><span style='color:{c}'>&#9632;</span> {n}</div>"
                    for n, (_, c) in rutas.items())
    m.get_root().html.add_child(folium.Element(
        f"<div style='position:fixed;bottom:20px;left:20px;z-index:999;background:white;"
        f"padding:8px;border:1px solid #999;font-size:13px'>{items}</div>"))
    os.makedirs(os.path.dirname(archivo) or ".", exist_ok=True)
    m.save(archivo)
    return m


def figura_rutas(G, rutas, titulo, archivo):
    """Versión estática (PNG) de mapa_rutas, para el reporte."""
    fig, ax = plt.subplots(figsize=(7, 7))
    _dibujar_base(G, ax)
    for nombre, (camino, color) in rutas.items():
        if not camino:
            continue
        metros, arcos = longitud_camino(G, camino)
        ax.plot([G.nodes[n]["x"] for n in camino], [G.nodes[n]["y"] for n in camino],
                color=color, linewidth=3, alpha=0.8, label=f"{nombre}: {metros:.0f} m", zorder=3)
    primer = next(c for c, _ in rutas.values() if c)
    ax.scatter(G.nodes[primer[0]]["x"], G.nodes[primer[0]]["y"], c="green", s=90, zorder=4, edgecolors="black")
    ax.scatter(G.nodes[primer[-1]]["x"], G.nodes[primer[-1]]["y"], c="red", s=90, zorder=4, edgecolors="black")
    ax.set_title(titulo)
    ax.legend(loc="lower left", fontsize=9)
    fig.savefig(archivo, dpi=130, bbox_inches="tight")
    plt.close(fig)


def grafica_metricas(df, metrica, archivo=None, log=False, titulo=None):
    """Barras agrupadas: métrica por instancia y algoritmo."""
    tabla = df.pivot(index="instancia", columns="algoritmo", values=metrica)
    tabla = tabla[list(dict.fromkeys(df["algoritmo"]))]          # conserva el orden original
    ax = tabla.plot(kind="bar", figsize=(9, 4), logy=log, rot=0)
    ax.set_xlabel("Instancia (par origen–destino)")
    ax.set_ylabel(metrica + (" (escala log)" if log else ""))
    ax.set_title(titulo or f"{metrica} por algoritmo")
    ax.legend(fontsize=8)
    plt.tight_layout()
    if archivo:
        plt.savefig(archivo, dpi=130)
    plt.close()


def snapshots_en_rejilla(G, algoritmo, origen, destino, pasos, archivo, nombre, **kwargs):
    """
    Corre el algoritmo capturando la frontera en los pasos indicados y dibuja
    las capturas lado a lado (una figura con len(pasos) paneles).
    """
    capturas = {}

    def capturar(visitados, frontera, titulo):
        capturas[len(capturas)] = (set(visitados), list(frontera))

    algoritmo(G, origen, destino, snapshot=capturar, pasos_snapshot=tuple(pasos), **kwargs)
    fig, axes = plt.subplots(1, len(pasos), figsize=(5 * len(pasos), 5.2))
    for ax, paso, idx in zip(axes, pasos, range(len(pasos))):
        _dibujar_base(G, ax)
        if idx in capturas:
            vis, fr = capturas[idx]
            ax.scatter([G.nodes[n]["x"] for n in vis], [G.nodes[n]["y"] for n in vis], c="tab:blue", s=3, zorder=3)
            ax.scatter([G.nodes[n]["x"] for n in fr], [G.nodes[n]["y"] for n in fr], c="tab:orange", s=8, zorder=3)
            ax.set_title(f"{nombre} — paso {paso}\nexpandidos={len(vis)}, frontera={len(fr)}", fontsize=10)
        else:
            ax.set_title(f"{nombre} — terminó antes del paso {paso}", fontsize=10)
        for n, c in [(origen, "green"), (destino, "red")]:
            ax.scatter(G.nodes[n]["x"], G.nodes[n]["y"], c=c, s=70, zorder=4, edgecolors="black")
    fig.tight_layout()
    fig.savefig(archivo, dpi=110, bbox_inches="tight")
    plt.close(fig)
