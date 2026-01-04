from flask import Flask, request, jsonify
import numpy as np
import networkx as nx
import xarray as xr
import os

app = Flask(__name__)

from flask_cors import CORS
CORS(app)
# =====================
# Chargement des données au démarrage
# =====================
ds = xr.open_dataset("land_sea_mask_0.25deg_ne50m.nc")
mask = ds["land_mask"].values

lats = np.arange(89.99, -90, -0.25)
lons = np.arange(-180, 180, 0.25)

# =====================
# Fonctions existantes
# =====================
def find_nearest_index(arr, val):
    return int(np.abs(arr - val).argmin())

def build_graph(mask):
    G = nx.grid_2d_graph(mask.shape[0], mask.shape[1])
    for i in range(mask.shape[0]):
        for j in range(mask.shape[1]):
            if mask[i, j] == 1:
                G.remove_node((i, j))
    return G

def shortest_sea_path(mask, lats, lons, start_lat, start_lon, end_lat, end_lon, pad_deg=2):
    min_lat, max_lat = sorted([start_lat, end_lat])
    min_lon, max_lon = sorted([start_lon, end_lon])

    sub_lats = lats[(lats <= max_lat + pad_deg) & (lats >= min_lat - pad_deg)]
    sub_lons = lons[(lons >= min_lon - pad_deg) & (lons <= max_lon + pad_deg)]

    i0, i1 = find_nearest_index(lats, sub_lats.max()), find_nearest_index(lats, sub_lats.min())
    j0, j1 = find_nearest_index(lons, sub_lons.min()), find_nearest_index(lons, sub_lons.max())

    sub_mask = mask[min(i0, i1):max(i0, i1)+1, min(j0, j1):max(j0, j1)+1]
    sub_lats = lats[min(i0, i1):max(i0, i1)+1]
    sub_lons = lons[min(j0, j1):max(j0, j1)+1]

    si = find_nearest_index(sub_lats, start_lat)
    sj = find_nearest_index(sub_lons, start_lon)
    ei = find_nearest_index(sub_lats, end_lat)
    ej = find_nearest_index(sub_lons, end_lon)

    sub_mask[si, sj] = 0
    sub_mask[ei, ej] = 0

    G = build_graph(sub_mask)
    path = nx.shortest_path(G, source=(si, sj), target=(ei, ej))

    path_coords = [{"lon": float(sub_lons[j]), "lat": float(sub_lats[i])} for i, j in path]
    return path_coords

# =====================
# API
# =====================
@app.route("/path", methods=["GET"])
def compute_path():
    start_lat = float(request.args["start_lat"])
    start_lon = float(request.args["start_lon"])
    end_lat = float(request.args["end_lat"])
    end_lon = float(request.args["end_lon"])

    path = shortest_sea_path(
        mask, lats, lons,
        start_lat, start_lon,
        end_lat, end_lon,
        pad_deg=5
    )

    return jsonify(path)

# =====================
# Lancement
# =====================
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)

