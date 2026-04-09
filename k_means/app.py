# app.py
import matplotlib.pyplot as plt
from flask import Flask, render_template, request, redirect, url_for, session, send_file
import json
import os
import io
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use("Agg")

app = Flask(__name__)
app.secret_key = "secret123"
DATA_FILE = "data.json"


def load_data():
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def save_data(data):
    with open(DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/add", methods=["POST"])
def add_customer():
    data = load_data()
    name = request.form.get("name", "").strip()
    gender = request.form.get("gender", "").strip()
    age = int(request.form.get("age", 0))
    income = float(request.form.get("income", 0.0))
    goods = request.form.getlist("goods")
    platforms = request.form.getlist("platforms")
    orders = int(request.form.get("orders", 0))

    data.append({
        "name": name,
        "gender": gender,
        "age": age,
        "income": income,
        "goods": goods,
        "platforms": platforms,
        "orders": orders
    })
    save_data(data)
    return redirect(url_for("index"))


@app.route("/login")
def login():
    return render_template("login.html")


@app.route("/login", methods=["POST"])
def login_post():
    if request.form.get("username") == "admin" and request.form.get("password") == "admin":
        session["admin"] = True
        return redirect(url_for("admin_portal"))
    return "Invalid Credentials", 401


def build_feature_matrix(data):
    """
    Build feature matrix for clustering:
    - numeric features: age, income, orders
    - one-hot encode goods and platforms (union across dataset)
    Returns: X (numpy array), feature_names (list), encoders (dict)
    """
    # collect unique goods and platforms
    goods_set = set()
    platforms_set = set()
    for d in data:
        for g in d.get("goods", []):
            goods_set.add(g)
        for p in d.get("platforms", []):
            platforms_set.add(p)
    goods_list = sorted(goods_set)
    platforms_list = sorted(platforms_set)

    rows = []
    for d in data:
        row = [
            float(d.get("age", 0)),
            float(d.get("income", 0)),
            float(d.get("orders", 0))
        ]
        # goods one-hot
        goods_present = set(d.get("goods", []))
        for g in goods_list:
            row.append(1.0 if g in goods_present else 0.0)
        # platforms one-hot
        platforms_present = set(d.get("platforms", []))
        for p in platforms_list:
            row.append(1.0 if p in platforms_present else 0.0)
        rows.append(row)

    feature_names = ["age", "income", "orders"] + \
                    [f"goods__{g}" for g in goods_list] + \
                    [f"platform__{p}" for p in platforms_list]
    X = np.array(rows, dtype=float)
    encoders = {"goods": goods_list, "platforms": platforms_list}
    return X, feature_names, encoders


def choose_best_k(X_scaled, k_min=2, k_max=8):
    """
    Choose best k based on silhouette score.
    Try k in [k_min .. min(k_max, n_samples-1)]
    Fallback: 3 or min(3, n_samples)
    """
    n_samples = X_scaled.shape[0]
    if n_samples < 2:
        return 1, {}
    k_max = min(k_max, n_samples - 1)
    k_min = max(2, k_min)
    best_k = None
    best_sil = -1.0
    results = {"silhouette": {}, "inertia": {}}
    for k in range(k_min, max(k_min, k_max) + 1):
        try:
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = km.fit_predict(X_scaled)
            inertia = km.inertia_
            sil = silhouette_score(X_scaled, labels) if len(
                set(labels)) > 1 else -1
            results["silhouette"][k] = float(sil)
            results["inertia"][k] = float(inertia)
            if sil > best_sil:
                best_sil = sil
                best_k = k
        except Exception:
            results["silhouette"][k] = -1
            results["inertia"][k] = float("nan")
    if best_k is None:
        best_k = min(3, n_samples)
    return best_k, results


def describe_cluster_centroid(centroid_orig, feature_names, encoders):
    """
    Create a human-friendly label for a centroid.
    Use numeric features relative to dataset medians and show top goods/platforms.
    centroid_orig: array in original feature scale order matching feature_names
    encoders: dict with goods and platforms lists so we can read one-hot parts
    """
    # numeric part
    desc_parts = []
    age_val = centroid_orig[0]
    income_val = centroid_orig[1]
    orders_val = centroid_orig[2]

    # simple heuristics vs medians will be computed where used (caller may pass medians)
    # We'll just create comparative text relative to raw numbers here (caller can add medians)
    desc_parts.append(f"Age~{int(round(age_val))}")
    desc_parts.append(f"Income~{int(round(income_val))}")
    desc_parts.append(f"Orders~{int(round(orders_val))}")

    # goods
    goods_list = encoders.get("goods", [])
    platform_list = encoders.get("platforms", [])
    goods_onehot = centroid_orig[3:3 + len(goods_list)] if goods_list else []
    platforms_onehot = centroid_orig[3 + len(goods_list):3 + len(
        goods_list) + len(platform_list)] if platform_list else []

    top_goods = []
    if len(goods_onehot) > 0:
        goods_idx = np.argsort(goods_onehot)[::-1]
        for i in goods_idx[:3]:
            if goods_onehot[i] > 0.05:  # threshold for "preference"
                top_goods.append(goods_list[i])
    top_platforms = []
    if len(platforms_onehot) > 0:
        plat_idx = np.argsort(platforms_onehot)[::-1]
        for i in plat_idx[:3]:
            if platforms_onehot[i] > 0.05:
                top_platforms.append(platform_list[i])

    if top_goods:
        desc_parts.append("Top goods: " + ", ".join(top_goods))
    if top_platforms:
        desc_parts.append("Top platforms: " + ", ".join(top_platforms))

    return " | ".join(desc_parts)


def safe_mkdir_static():
    if not os.path.exists("static"):
        os.makedirs("static")


@app.route("/admin")
def admin_portal():
    if not session.get("admin"):
        return redirect(url_for("login"))
    data = load_data()
    n = len(data)
    if n < 2:
        return "Not enough data to generate insights. Please add at least 2 customers."

    # Build feature matrix including one-hot encodings
    X, feature_names, encoders = build_feature_matrix(data)

    # Scale numeric columns more strongly? We'll standard scale the entire matrix.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Choose k based on silhouette
    best_k, k_results = choose_best_k(
        X_scaled, k_min=2, k_max=min(8, max(3, n-1)))
    n_clusters = max(1, min(best_k, n))

    # Fit KMeans (handle single cluster case)
    if n_clusters == 1:
        labels = np.zeros(n, dtype=int)
        kmeans = None
    else:
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_scaled)

    # Save clusters to data
    for i, lbl in enumerate(labels):
        data[i]["cluster"] = int(lbl)

    # Compute centroid descriptions
    cluster_info = {}
    if n_clusters > 1 and kmeans is not None:
        centroids_scaled = kmeans.cluster_centers_
        centroids_orig = scaler.inverse_transform(centroids_scaled)
        # compute medians for comparative labels
        medians = {
            "age": float(np.median(X[:, 0])),
            "income": float(np.median(X[:, 1])),
            "orders": float(np.median(X[:, 2])),
        }
        for idx in range(n_clusters):
            centroid_vals = centroids_orig[idx]
            # create descriptive label: compare to medians for High/Low/Average
            parts = []
            # income
            if centroid_vals[1] >= medians["income"] * 1.05:
                parts.append("High Income")
            elif centroid_vals[1] <= medians["income"] * 0.95:
                parts.append("Low Income")
            else:
                parts.append("Average Income")
            # orders
            if centroid_vals[2] >= medians["orders"] * 1.05:
                parts.append("High Orders")
            elif centroid_vals[2] <= medians["orders"] * 0.95:
                parts.append("Low Orders")
            else:
                parts.append("Average Orders")
            # age
            if centroid_vals[0] >= medians["age"] + 8:
                parts.append("Older")
            elif centroid_vals[0] <= medians["age"] - 6:
                parts.append("Younger")
            else:
                parts.append("Mid-age")

            # top goods/platforms from centroid one-hot magnitude
            goods_list = encoders.get("goods", [])
            platform_list = encoders.get("platforms", [])
            goods_onehot = centroid_vals[3:3 +
                                         len(goods_list)] if goods_list else []
            platforms_onehot = centroid_vals[3 + len(goods_list):3 + len(
                goods_list) + len(platform_list)] if platform_list else []

            top_goods = []
            if len(goods_onehot) > 0:
                goods_idx = np.argsort(goods_onehot)[::-1]
                for i_g in goods_idx[:3]:
                    if goods_onehot[i_g] > 0.05:
                        top_goods.append(goods_list[i_g])
            top_platforms = []
            if len(platforms_onehot) > 0:
                plat_idx = np.argsort(platforms_onehot)[::-1]
                for i_p in plat_idx[:3]:
                    if platforms_onehot[i_p] > 0.05:
                        top_platforms.append(platform_list[i_p])

            extra = []
            if top_goods:
                extra.append("Goods: " + ", ".join(top_goods))
            if top_platforms:
                extra.append("Platforms: " + ", ".join(top_platforms))

            label = " / ".join(parts + extra)
            cluster_info[idx] = {
                "label": label,
                "centroid": {
                    "age": float(round(centroid_vals[0], 1)),
                    "income": float(round(centroid_vals[1], 0)),
                    "orders": float(round(centroid_vals[2], 1))
                }
            }
    else:
        # single cluster fallback
        mu = np.mean(X, axis=0)
        cluster_info[0] = {
            "label": "Single cluster (insufficient separation)",
            "centroid": {"age": float(mu[0]), "income": float(mu[1]), "orders": float(mu[2])}
        }

    # add cluster_label to each record
    for i, lbl in enumerate(labels):
        data[i]["cluster_label"] = cluster_info[int(lbl)]["label"]

    save_data(data)

    # === Create charts ===
    safe_mkdir_static()

    # Pie chart - cluster distribution
    counts = np.bincount(labels, minlength=max(1, n_clusters))
    plt.figure(figsize=(6, 6))
    colors = plt.cm.tab10.colors[:len(counts)]
    plt.pie(counts, labels=[
            f"Cluster {i+1}" for i in range(len(counts))], autopct="%1.1f%%", colors=colors)
    plt.title("Customer Segmentation (cluster distribution)")
    plt.savefig("static/piechart.png", bbox_inches="tight")
    plt.close()

    # Bar chart - orders per customer
    names = [d.get("name", f"C{i}") for i, d in enumerate(data)]
    orders_vals = [d.get("orders", 0) for d in data]
    plt.figure(figsize=(8, 4.5))
    bars = plt.bar(names, orders_vals, color=plt.cm.Paired.colors[:len(names)])
    plt.xticks(rotation=45, ha="right")
    plt.title("Orders per Customer")
    plt.ylabel("Orders")
    plt.tight_layout()
    plt.savefig("static/barchart.png", bbox_inches="tight")
    plt.close()

    # Goods frequency (overall)
    all_goods = [g for d in data for g in d.get("goods", [])]
    goods_freq = {}
    for g in all_goods:
        goods_freq[g] = goods_freq.get(g, 0) + 1
    plt.figure(figsize=(7, 4))
    if goods_freq:
        keys = list(goods_freq.keys())
        vals = [goods_freq[k] for k in keys]
        plt.bar(keys, vals, color=plt.cm.Set2.colors[:len(keys)])
        plt.title("Product Category Frequency (overall)")
        plt.ylabel("Count")
    else:
        plt.text(0.5, 0.5, "No goods available", ha="center")
    plt.tight_layout()
    plt.savefig("static/prediction.png", bbox_inches="tight")
    plt.close()

    # Heatmap: goods affinity by cluster (counts normalized)
    goods_list = encoders.get("goods", [])
    if goods_list:
        heat = np.zeros((n_clusters, len(goods_list)), dtype=float)
        for i, d in enumerate(data):
            cl = int(d["cluster"])
            for g in d.get("goods", []):
                if g in goods_list:
                    j = goods_list.index(g)
                    heat[cl, j] += 1
        # normalize per cluster
        with np.errstate(divide="ignore", invalid="ignore"):
            heat_norm = heat / (heat.sum(axis=1, keepdims=True) + 1e-9)
        plt.figure(figsize=(8, 3 + len(goods_list) * 0.15))
        plt.imshow(heat_norm, aspect="auto", cmap="viridis")
        plt.colorbar(label="Normalized frequency")
        plt.yticks(range(n_clusters), [
                   f"Cluster {i+1}" for i in range(n_clusters)])
        plt.xticks(range(len(goods_list)), goods_list, rotation=45, ha="right")
        plt.title("Goods Affinity by Cluster (normalized)")
        plt.tight_layout()
        plt.savefig("static/heatmap.png", bbox_inches="tight")
        plt.close()
    else:
        # write an empty placeholder
        plt.figure(figsize=(6, 2))
        plt.text(0.5, 0.5, "No goods to show heatmap", ha="center")
        plt.axis("off")
        plt.savefig("static/heatmap.png", bbox_inches="tight")
        plt.close()

    # Platform radar chart (aggregate per cluster)
    platform_list = encoders.get("platforms", [])
    if platform_list:
        # build per-cluster platform use frequency (normalized)
        plat_mat = np.zeros((n_clusters, len(platform_list)), dtype=float)
        for i, d in enumerate(data):
            cl = int(d["cluster"])
            for p in d.get("platforms", []):
                if p in platform_list:
                    j = platform_list.index(p)
                    plat_mat[cl, j] += 1
        with np.errstate(divide="ignore", invalid="ignore"):
            plat_norm = plat_mat / (plat_mat.sum(axis=1, keepdims=True) + 1e-9)

        # radar requires closing the loop
        angles = np.linspace(
            0, 2 * np.pi, len(platform_list), endpoint=False).tolist()
        angles += angles[:1]
        plt.figure(figsize=(6, 6))
        ax = plt.subplot(111, polar=True)
        for cl in range(n_clusters):
            vals = plat_norm[cl].tolist()
            vals += vals[:1]
            ax.plot(angles, vals, linewidth=2, label=f"Cluster {cl+1}")
            ax.fill(angles, vals, alpha=0.15)
        ax.set_thetagrids(np.degrees(angles[:-1]), platform_list)
        ax.set_title("Platform usage by cluster (normalized)")
        ax.legend(loc="upper right", bbox_to_anchor=(1.2, 1.1))
        plt.tight_layout()
        plt.savefig("static/radar.png", bbox_inches="tight")
        plt.close()
    else:
        plt.figure(figsize=(6, 2))
        plt.text(0.5, 0.5, "No platforms to show", ha="center")
        plt.axis("off")
        plt.savefig("static/radar.png", bbox_inches="tight")
        plt.close()

    # Elbow and silhouette diagnostics saved if available
    ks_sil = sorted(k_results.get("silhouette", {}).keys())
    if ks_sil:
        plt.figure(figsize=(6, 3))
        sils = [k_results["silhouette"][k] for k in ks_sil]
        plt.plot(ks_sil, sils, "-o")
        plt.title("Silhouette score by k")
        plt.xlabel("k")
        plt.ylabel("Silhouette")
        plt.xticks(ks_sil)
        plt.tight_layout()
        plt.savefig("static/silhouette.png", bbox_inches="tight")
        plt.close()
    else:
        plt.figure(figsize=(6, 2))
        plt.text(0.5, 0.5, "No silhouette data", ha="center")
        plt.axis("off")
        plt.savefig("static/silhouette.png", bbox_inches="tight")
        plt.close()

    ks_iner = sorted(k_results.get("inertia", {}).keys())
    if ks_iner:
        plt.figure(figsize=(6, 3))
        inertias = [k_results["inertia"][k] for k in ks_iner]
        plt.plot(ks_iner, inertias, "-o")
        plt.title("Elbow (inertia) by k")
        plt.xlabel("k")
        plt.ylabel("Inertia")
        plt.xticks(ks_iner)
        plt.tight_layout()
        plt.savefig("static/elbow.png", bbox_inches="tight")
        plt.close()
    else:
        plt.figure(figsize=(6, 2))
        plt.text(0.5, 0.5, "No inertia data", ha="center")
        plt.axis("off")
        plt.savefig("static/elbow.png", bbox_inches="tight")
        plt.close()

    # 2D PCA scatter (visual)
    try:
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)
        plt.figure(figsize=(7, 6))
        palette = plt.cm.tab10.colors
        for cl in range(max(1, n_clusters)):
            mask = labels == cl
            plt.scatter(X_pca[mask, 0], X_pca[mask, 1],
                        label=f"Cluster {cl+1}", s=80, color=palette[cl % len(palette)])
        if n_clusters > 1 and kmeans is not None:
            centroids_pca = pca.transform(kmeans.cluster_centers_)
            plt.scatter(centroids_pca[:, 0], centroids_pca[:, 1],
                        marker="X", s=200, c="k", label="Centroids")
        plt.legend()
        plt.title("2D PCA visualization of clusters")
        plt.tight_layout()
        plt.savefig("static/scatter.png", bbox_inches="tight")
        plt.close()
    except Exception:
        plt.figure(figsize=(6, 2))
        plt.text(0.5, 0.5, "PCA visualization unavailable", ha="center")
        plt.axis("off")
        plt.savefig("static/scatter.png", bbox_inches="tight")
        plt.close()

    return render_template("admin.html", data=data, cluster_info=cluster_info, encoders=encoders)


@app.route("/download")
def download_report():
    """
    Provide an Excel (.xlsx) report containing the dataset and cluster assignments.
    """
    data = load_data()
    if not data:
        return "No data available", 404
    df = pd.DataFrame(data)
    # reorder columns sensibly if exist
    cols_order = ["name", "gender", "age", "income", "orders",
                  "cluster", "cluster_label", "goods", "platforms"]
    cols = [c for c in cols_order if c in df.columns] + \
        [c for c in df.columns if c not in cols_order]
    df = df[cols]

    # convert list columns to string for Excel
    if "goods" in df.columns:
        df["goods"] = df["goods"].apply(lambda x: ", ".join(
            x) if isinstance(x, (list, tuple)) else x)
    if "platforms" in df.columns:
        df["platforms"] = df["platforms"].apply(
            lambda x: ", ".join(x) if isinstance(x, (list, tuple)) else x)

    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="clustered_customers")
    output.seek(0)
    return send_file(output, as_attachment=True, download_name="clustered_customers.xlsx", mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


@app.route("/logout")
def logout():
    session.pop("admin", None)
    return redirect(url_for("login"))


if __name__ == "__main__":
    app.run(debug=True)
