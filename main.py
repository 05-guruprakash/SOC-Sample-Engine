from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles

import os
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tsfresh import extract_features
from pyod.models.iforest import IForest
from sklearn.preprocessing import MinMaxScaler

app = FastAPI()

# Ensure static folder exists
if not os.path.exists("static"):
    os.makedirs("static")

app.mount("/static", StaticFiles(directory="static"), name="static")

templates = Jinja2Templates(directory="templates")

attack_graph = nx.DiGraph()
incident_memory = []

# ===============================
# FEATURE EXTRACTION
# ===============================
def extract_features_ts(sequence):
    df = pd.DataFrame({
        "id": [1]*len(sequence),
        "time": range(len(sequence)),
        "value": sequence
    })
    features = extract_features(df, column_id="id", column_sort="time")
    return features.fillna(0)

# ===============================
# ANOMALY DETECTION
# ===============================
def anomaly_score(features):
    model = IForest(contamination=0.2)
    model.fit(features)
    scores = model.decision_function(features)
    scaler = MinMaxScaler()
    return float(scaler.fit_transform(scores.reshape(-1,1)).mean())

# ===============================
# GRAPH RISK
# ===============================
def graph_risk():
    if len(attack_graph.nodes) == 0:
        return 0
    centrality = nx.betweenness_centrality(attack_graph)
    return np.mean(list(centrality.values()))

# ===============================
# BAYESIAN FIDELITY
# ===============================
def compute_fidelity(anomaly, graph_score, severity):
    prior = 0.3
    likelihood = (0.4*anomaly)+(0.3*graph_score)+(0.3*severity)
    posterior = (likelihood*prior)/((likelihood*prior)+((1-likelihood)*(1-prior)))
    return posterior

# ===============================
# ATTACK CHAIN DEPTH
# ===============================
def attack_chain_depth():
    try:
        if nx.is_directed_acyclic_graph(attack_graph):
            return nx.dag_longest_path_length(attack_graph)
        return 1
    except:
        return 1

# ===============================
# LATERAL MOVEMENT
# ===============================
def detect_lateral_movement(user):
    connected_hosts = [v for u, v in attack_graph.edges if u == user]
    return len(set(connected_hosts)) > 1

# ===============================
# ATTACK STAGE
# ===============================
def classify_stage(chain_depth, lateral, privilege_flag):
    if privilege_flag:
        return "Privilege Escalation"
    elif lateral:
        return "Lateral Movement"
    elif chain_depth > 2:
        return "Multi-Stage Attack"
    else:
        return "Initial Access"

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/analyze", response_class=HTMLResponse)
def analyze(request: Request,
            user: str = Form(...),
            host: str = Form(...),
            ip: str = Form(...),
            severity: float = Form(...),
            behavior: str = Form(...),
            priv: str = Form("no")):

    sequence = list(map(int, behavior.split()))

    features = extract_features_ts(sequence)
    anomaly = anomaly_score(features)

    attack_graph.add_edge(user, host)
    attack_graph.add_edge(host, ip)

    privilege_flag = priv.lower() == "yes"
    if privilege_flag:
        attack_graph.add_edge(user, "Admin_Access")

    graph_score = graph_risk()
    fidelity = compute_fidelity(anomaly, graph_score, severity)

    memory_score = 0
    if incident_memory:
        memory_score = max([1 - abs(fidelity - past) for past in incident_memory])

    incident_memory.append(fidelity)

    confidence = 1 - abs(anomaly - graph_score)

    if fidelity > 0.8 and confidence > 0.7:
        decision = "AUTO-CONTAIN"
    elif fidelity > 0.6:
        decision = "ESCALATE"
    else:
        decision = "MONITOR"

    chain_depth = attack_chain_depth()
    lateral = detect_lateral_movement(user)
    stage = classify_stage(chain_depth, lateral, privilege_flag)

    # ===== GRAPH =====
    plt.figure(figsize=(5,4))
    pos = nx.spring_layout(attack_graph)
    nx.draw(attack_graph, pos, with_labels=True,
            node_size=2500, node_color="#4F81BD",
            font_color="white")
    plt.title("Attack Graph")
    plt.savefig("static/graph.png", bbox_inches="tight")
    plt.close()

    # ===== RISK CONTRIBUTION =====
    plt.figure(figsize=(5,4))
    plt.bar(["Anomaly","Graph","Severity"],
            [anomaly, graph_score, severity],
            color=["#6BAED6","#9ECAE1","#C6DBEF"])
    plt.title("Risk Breakdown")
    plt.savefig("static/risk.png", bbox_inches="tight")
    plt.close()

    # ===== RISK TREND =====
    plt.figure(figsize=(5,4))
    plt.plot(incident_memory, color="#4F81BD")
    plt.title("Risk Evolution")
    plt.savefig("static/trend.png", bbox_inches="tight")
    plt.close()

    return templates.TemplateResponse("index.html", {
        "request": request,
        "anomaly": round(anomaly,3),
        "graph": round(graph_score,3),
        "fidelity": round(fidelity,3),
        "confidence": round(confidence,3),
        "memory": round(memory_score,3),
        "decision": decision,
        "nodes": attack_graph.number_of_nodes(),
        "edges": attack_graph.number_of_edges(),
        "chain_depth": chain_depth,
        "lateral": lateral,
        "privilege_flag": privilege_flag,
        "stage": stage
    })
