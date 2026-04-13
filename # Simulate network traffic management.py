import pandas as pd
import numpy as np
import psutil
import time
import subprocess
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import os
import sys

# Optional model libraries (safe imports)
XGB_AVAILABLE = False
BRF_AVAILABLE = False
try:
    from xgboost import XGBClassifier
    XGB_AVAILABLE = True
except Exception:
    XGB_AVAILABLE = False
try:
    from imblearn.ensemble import BalancedRandomForestClassifier
    BRF_AVAILABLE = True
except Exception:
    BRF_AVAILABLE = False

# --- theme colors (Dracula) ---
DRACULA_BG = "#282a36"
DRACULA_PANEL = "#44475a"
DRACULA_FG = "#f8f8f2"
DRACULA_ACCENT = "#6272a4"
DRACULA_PINK = "#ff79c6"
DRACULA_GREEN = "#50fa7b"

plt.style.use("dark_background")
plt.rcParams["figure.facecolor"] = DRACULA_BG
plt.rcParams["axes.facecolor"] = DRACULA_BG
plt.rcParams["savefig.facecolor"] = DRACULA_BG
plt.rcParams["text.color"] = DRACULA_FG
plt.rcParams["axes.labelcolor"] = DRACULA_FG
plt.rcParams["xtick.color"] = DRACULA_FG
plt.rcParams["ytick.color"] = DRACULA_FG
plt.rcParams["legend.facecolor"] = DRACULA_PANEL

# ----------------------
# Network measurement
# ----------------------
def get_ping_stats(host="8.8.8.8", count=5):
    # Windows ping (-n). Adjust parsing if on other OS.
    try:
        result = subprocess.run(
            ["ping", host, "-n", str(count)], capture_output=True, text=True, timeout=10
        )
        output = result.stdout
    except Exception:
        return None, None
    try:
        loss_line = [line for line in output.splitlines() if "Lost =" in line][0]
        packet_loss = int(loss_line.split("(")[1].split("%")[0])
        latency_line = [line for line in output.splitlines() if "Average =" in line][0]
        latency = int(latency_line.split("Average =")[1].split("ms")[0].strip())
    except Exception:
        packet_loss = None
        latency = None
    return latency, packet_loss

def collect_local_network_data(samples=100, interval=0.2, host="8.8.8.8"):
    data = []
    for _ in range(samples):
        # allow early exit if shutdown requested
        if stop_event.is_set():
            break
        net = psutil.net_io_counters()
        traffic_load = net.bytes_sent / 1_000_000  # MB sent
        bytes_recv = net.bytes_recv / 1_000_000    # MB received
        active_conns = len(psutil.net_connections())
        latency, packet_loss = get_ping_stats(host=host, count=3)
        data.append({
            "traffic_load": traffic_load,
            "bytes_recv": bytes_recv,
            "active_conns": active_conns,
            "latency": latency if latency is not None else 0,
            "packet_loss": packet_loss if packet_loss is not None else 0
        })
        # break early if stop requested during sleep
        for _ in range(int(max(1, interval*10))):
            if stop_event.is_set():
                break
            time.sleep(interval/ (int(max(1, interval*10))))
        if stop_event.is_set():
            break
    return pd.DataFrame(data)

# ----------------------
# Globals & features
# ----------------------
data = None
model = None
scaler = None
X_test = None
y_test = None
features = ["traffic_load", "bytes_recv", "active_conns", "latency", "packet_loss"]

# add a global stop event for threads/loops
stop_event = threading.Event()

# ----------------------
# Management strategies
# ----------------------
def normal_network_management(row):
    if row["traffic_load"] > 75 or row["active_conns"] > 50:
        return 30, 100, 3.5
    return 100, 45, 0.5

def ai_network_management(row):
    global model, scaler
    if model is None or scaler is None:
        return normal_network_management(row)
    row_df = pd.DataFrame([row[features]], columns=features)
    row_scaled = scaler.transform(row_df)
    congestion_pred = model.predict(row_scaled)[0]
    # Some models may not implement predict_proba; handle gracefully
    try:
        proba = model.predict_proba(row_scaled)[0]
        congestion_prob = proba[1] if len(proba) > 1 else float(congestion_pred)
    except Exception:
        try:
            congestion_prob = float(congestion_pred)
        except Exception:
            congestion_prob = 0.0
    # pick behavior based on which model was trained
    model_type = getattr(model, "_model_type", "random_forest") or "random_forest"
    mt = model_type.lower()
    # RandomForest: moderate throttling when congested
    if "random" in mt:
        if congestion_pred == 1:
            speed = min(120, max(20, 100 - int(congestion_prob * 40)))
            return speed, 70, 1.0
        return 120, 30, 0.2
    # XGBoost: more aggressive shaping when congestion predicted
    if "xg" in mt or "xgboost" in mt:
        if congestion_pred == 1:
            speed = max(10, 90 - int(congestion_prob * 60))
            return speed, 90, 1.5
        # XGBoost prefers higher throughput when not congested
        return 140, 25, 0.15
    # BalancedRandomForest: prioritize fairness (gentler throttling)
    if "balanced" in mt or "balancedrandom" in mt or "brf" in mt:
        if congestion_pred == 1:
            speed = max(40, 100 - int(congestion_prob * 30))
            return speed, 60, 0.8
        return 130, 28, 0.12
    # fallback: behave like random forest
    if congestion_pred == 1:
        speed = min(120, max(20, 100 - int(congestion_prob * 40)))
        return speed, 70, 1.0
    return 120, 30, 0.2

# Added management strategies
def throttling_management(row):
    # Model-aware throttling: behavior differs by trained model family
    global model, scaler
    # fallback to simple proportional throttling when no model available
    if model is None or scaler is None:
        load = float(row.get("traffic_load", 0))
        speed = max(10, 150 - int(load * 1.5))
        latency = max(0.5, min(200, 0.5 + load * 0.1))
        loss = min(20.0, load * 0.03)
        return speed, latency, loss

    # use model prediction/probability to shape throttling differently per model
    try:
        row_df = pd.DataFrame([row[features]], columns=features)
        row_scaled = scaler.transform(row_df)
    except Exception:
        # if transform fails, fallback
        return throttling_management.__wrapped__(row) if hasattr(throttling_management, '__wrapped__') else (max(10,150-int(float(row.get('traffic_load',0))*1.5)), max(0.5, min(200,0.5+float(row.get('traffic_load',0))*0.1)), min(20.0, float(row.get('traffic_load',0))*0.03))
    try:
        pred = model.predict(row_scaled)[0]
    except Exception:
        pred = 0
    try:
        proba = model.predict_proba(row_scaled)[0]
        p = proba[1] if len(proba) > 1 else float(pred)
    except Exception:
        p = float(pred)

    model_type = getattr(model, '_model_type', 'random_forest') or 'random_forest'
    mt = model_type.lower()
    load = float(row.get('traffic_load', 0))

    # XGBoost - aggressive throttling when prob high
    if 'xg' in mt or 'xgboost' in mt:
        if pred == 1 or p > 0.3:
            speed = max(8, 80 - int(p * 80))
            latency = max(1.0, 60 + p * 80)
            loss = min(30.0, 2.0 + p * 25)
            return speed, latency, loss
        return max(60, 140 - int(load * 0.6)), max(0.5, 20 - p * 10), min(5.0, 0.1 + p * 2)

    # Balanced Random Forest - fair, gentler throttling
    if 'balanced' in mt or 'balancedrandom' in mt or 'brf' in mt:
        if pred == 1 or p > 0.45:
            speed = max(30, 110 - int(p * 35))
            latency = max(2.0, 40 + p * 50)
            loss = min(15.0, 1.0 + p * 12)
            return speed, latency, loss
        return max(80, 130 - int(load * 0.3)), max(0.5, 15 - p * 8), min(4.0, 0.05 + p * 1.5)

    # RandomForest/default - moderate throttling
    if pred == 1 or p > 0.4:
        speed = max(12, 95 - int(p * 50))
        latency = max(1.0, 50 + p * 40)
        loss = min(20.0, 1.5 + p * 18)
        return speed, latency, loss
    return max(70, 140 - int(load * 0.5)), max(0.5, 18 - p * 9), min(6.0, 0.1 + p * 1.2)

def priority_based_management(row):
    # Priority-based management that changes by model family
    global model, scaler
    # default conservative policy if no model available
    if model is None or scaler is None:
        if row.get('active_conns', 0) > 100:
            return 50, 25, 0.4
        if row.get('latency', 0) > 100:
            return 60, 30, 0.2
        return 120, 35, 0.1

    # use model info to set priorities
    try:
        row_df = pd.DataFrame([row[features]], columns=features)
        row_scaled = scaler.transform(row_df)
        pred = model.predict(row_scaled)[0]
    except Exception:
        pred = 0
    try:
        proba = model.predict_proba(row_scaled)[0]
        p = proba[1] if len(proba) > 1 else float(pred)
    except Exception:
        p = float(pred)

    model_type = getattr(model, '_model_type', 'random_forest') or 'random_forest'
    mt = model_type.lower()

    # XGBoost: prioritize latency strongly when congestion likely
    if 'xg' in mt or 'xgboost' in mt:
        if pred == 1 or p > 0.35:
            return max(8, 40 - int(p * 20)), max(5, 15 + p * 60), min(25.0, 2 + p * 22)
        return 140, 20, 0.05

    # Balanced RF: fairness-first, moderate priority adjustments
    if 'balanced' in mt or 'balancedrandom' in mt or 'brf' in mt:
        if pred == 1 or p > 0.45:
            return max(25, 60 - int(p * 20)), max(10, 25 + p * 40), min(12.0, 1 + p * 10)
        return 120, 22, 0.08

    # RandomForest/default: normal priority tuning
    if row.get('active_conns', 0) > 100 or pred == 1 or p > 0.4:
        return 55, 30 + p * 30, min(10.0, 1 + p * 12)
    if row.get('latency', 0) > 100:
        return 65, 28, 0.2
    return 120, 35, 0.1

def predictive_management(row):
    # Predictive approach: use model probabilities to proactively shape traffic
    global model, scaler
    if model is None or scaler is None:
        return normal_network_management(row)
    row_df = pd.DataFrame([row[features]], columns=features)
    row_scaled = scaler.transform(row_df)
    congestion_pred = model.predict(row_scaled)[0]
    # handle predict_proba safely
    try:
        proba = model.predict_proba(row_scaled)[0]
        congestion_prob = proba[1] if len(proba) == 2 else float(congestion_pred)
    except Exception:
        try:
            congestion_prob = float(congestion_pred)
        except Exception:
            congestion_prob = 0.0

    model_type = getattr(model, "_model_type", "random_forest") or "random_forest"
    mt = model_type.lower()
    # model-specific predictive shaping
    if "xg" in mt or "xgboost" in mt:
        # XGBoost: aggressive preemptive shaping when probability moderate
        if congestion_pred == 1 or congestion_prob > 0.3:
            speed = max(10, 85 - int(congestion_prob * 70))
            return speed, 75, 1.4
        return 140, 22, 0.12
    if "balanced" in mt or "balancedrandom" in mt or "brf" in mt:
        # Balanced RF: cautious preemptive shaping to keep fairness
        if congestion_pred == 1 or congestion_prob > 0.45:
            speed = max(30, 95 - int(congestion_prob * 35))
            return speed, 55, 0.9
        return 125, 26, 0.11
    # RandomForest (default): moderate predictive shaping
    if congestion_pred == 1 or congestion_prob > 0.4:
        speed = max(10, 90 - int(congestion_prob * 50))
        return speed, 60, 1.2
    return 130, 25, 0.1

def get_management_action(row, method_name):
    m = (method_name or "normal").strip().lower()
    if m == "normal":
        return normal_network_management(row)
    if m == "ai":
        return ai_network_management(row)
    if m == "throttling":
        return throttling_management(row)
    if m == "priority":
        return priority_based_management(row)
    if m == "predictive":
        return predictive_management(row)
    # fallback
    return normal_network_management(row)

# ----------------------
# GUI functions
# ----------------------
def start_scan_thread(samples_var, interval_var, host_var, log_widget, start_button):
    def target():
        # Schedule UI updates on the main thread using widget.after(...)
        start_button.after(0, lambda: start_button.config(state="disabled"))
        log_widget.after(0, lambda: (log_widget.insert(tk.END, "Starting scan...\n"), log_widget.see(tk.END)))
        try:
            stop_event.clear()
            s = int(samples_var.get())
            i = float(interval_var.get())
            h = host_var.get().strip() or "8.8.8.8"
            global data
            data = collect_local_network_data(samples=s, interval=i, host=h)
            if stop_event.is_set():
                log_widget.after(0, lambda: (log_widget.insert(tk.END, "Scan stopped by user.\n"), log_widget.see(tk.END)))
            else:
                log_widget.after(0, lambda: (log_widget.insert(tk.END, f"Scan complete: collected {len(data)} samples\n"), log_widget.see(tk.END)))
        except Exception as e:
            log_widget.after(0, lambda: (log_widget.insert(tk.END, f"Scan failed: {e}\n"), log_widget.see(tk.END)))
        finally:
            start_button.after(0, lambda: start_button.config(state="normal"))
    threading.Thread(target=target, daemon=True).start()

def show_scan_results():
    global data
    mode = mode_var.get() if 'mode_var' in globals() else "scan"
    # Title depends on mode
    title = "Dataset Results (first 100 rows)" if mode == "dataset" else "Scan Results (first 100 rows)"

    if data is None:
        if mode == "dataset":
            messagebox.showinfo("No data", "No dataset loaded. Use 'Open dataset (CSV)' to load a dataset.")
        else:
            messagebox.showinfo("No data", "No scan data available. Run a scan first.")
        return

    win = tk.Toplevel(root)
    win.title(title)
    win.configure(bg=DRACULA_BG)
    cols = features + ["congestion"]
    if "congestion" not in data.columns:
        data["congestion"] = ((data["latency"] > 75) | (data["packet_loss"] > 2) | (data["active_conns"] > 50)).astype(int)
    style.configure("Result.Treeview", background="#21222c", fieldbackground="#21222c", foreground=DRACULA_FG)
    tree = ttk.Treeview(win, columns=cols, show="headings", height=20, style="Result.Treeview")
    for c in cols:
        tree.heading(c, text=c)
        tree.column(c, width=110, anchor="center")
    tree.pack(fill="both", expand=True, padx=8, pady=8)
    for _, row in data.head(100).iterrows():
        tree.insert("", "end", values=[f"{row[c]:.2f}" if isinstance(row[c], (int, float)) else row[c] for c in cols])
    if mode == "dataset":
        summary_text = f"Dataset rows: {len(data)}  Congested: {data['congestion'].sum()}  Not congested: {len(data)-data['congestion'].sum()}"
    else:
        summary_text = f"Samples: {len(data)}  Congested: {data['congestion'].sum()}  Not congested: {len(data)-data['congestion'].sum()}"
    summary = tk.Label(win, text=summary_text, bg=DRACULA_BG, fg=DRACULA_FG)
    summary.pack(fill="x", padx=8, pady=(0,8))

def train_ai():
    global data, model, scaler, X_test, y_test
    if data is None or len(data) < 10:
        messagebox.showinfo("No data", "Collect more data (>=10 samples) before training.")
        return
    try:
        df = data.copy()
        df["congestion"] = ((df["latency"] > 75) | (df["packet_loss"] > 2) | (df["active_conns"] > 50)).astype(int)
        X = df[features]
        y = df["congestion"]
        X_train, X_test_local, y_train, y_test_local = train_test_split(X, y, test_size=0.2, random_state=42)
        scaler_local = StandardScaler()
        X_train_scaled = scaler_local.fit_transform(X_train)
        X_test_scaled_local = scaler_local.transform(X_test_local)
        # choose model based on UI selector (fallback to RandomForest)
        selected_model = model_type_var.get() if 'model_type_var' in globals() else "random_forest"
        m = (selected_model or "").strip().lower()
        model_local = None
        if "random" in m:
            model_local = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
        elif "xg" in m or "xgboost" in m:
            if XGB_AVAILABLE:
                model_local = XGBClassifier(eval_metric='logloss', n_estimators=100, random_state=42)
            else:
                messagebox.showwarning("XGBoost not available", "XGBoost is not installed; falling back to RandomForest.")
                model_local = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
        elif "balanced" in m or "balancedrandom" in m or "brf" in m:
            if BRF_AVAILABLE:
                model_local = BalancedRandomForestClassifier(n_estimators=100, random_state=42)
            else:
                messagebox.showwarning("Balanced RF not available", "imblearn BalancedRandomForestClassifier is not installed; falling back to RandomForest.")
                model_local = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
        else:
            # unknown or removed entries; fallback to RandomForest
            model_local = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
        # tag model with its type so management strategies can vary per-model
        try:
            # normalize common names
            if "xg" in m or "xgboost" in m:
                model_local._model_type = "xgboost"
            elif "balanced" in m or "balancedrandom" in m or "brf" in m:
                model_local._model_type = "balanced_random_forest"
            else:
                model_local._model_type = "random_forest"
        except Exception:
            # best-effort tagging; ignore if model object disallows new attributes
            pass
        model_local.fit(X_train_scaled, y_train)
        y_pred = model_local.predict(X_test_scaled_local)
        acc = accuracy_score(y_test_local, y_pred)
        model = model_local
        scaler = scaler_local
        X_test = X_test_local
        y_test = y_test_local
        messagebox.showinfo("Training complete", f"Model trained. Test accuracy: {acc:.2f}")
    except Exception as e:
        messagebox.showerror("Training failed", str(e))

def show_ai_results():
    global model, scaler, X_test
    if X_test is None or model is None or scaler is None:
        messagebox.showinfo("No model", "Train the AI model first.")
        return
    selected_method = methods_var.get() if 'methods_var' in globals() else "AI"
    win = tk.Toplevel(root)
    win.title(f"Normal vs {selected_method} Results (test set)")
    win.configure(bg=DRACULA_BG)
    cols = ["idx"] + features + ["normal_speed", f"{selected_method}_speed", "normal_lat", f"{selected_method}_lat", "normal_loss", f"{selected_method}_loss"]
    tree = ttk.Treeview(win, columns=cols, show="headings", height=20, style="Result.Treeview")
    for c in cols:
        tree.heading(c, text=c)
        tree.column(c, width=110, anchor="center")
    tree.pack(fill="both", expand=True, padx=8, pady=8)
    normal_results = []
    method_results = []
    for idx, row in X_test.iterrows():
        n_speed, n_lat, n_loss = normal_network_management(row)
        m_speed, m_lat, m_loss = get_management_action(row, selected_method)
        normal_results.append((n_speed, n_lat, n_loss))
        method_results.append((m_speed, m_lat, m_loss))
        values = [idx] + [f"{row[c]:.2f}" for c in features] + [n_speed, m_speed, n_lat, m_lat, f"{n_loss:.2f}", f"{m_loss:.2f}"]
        tree.insert("", "end", values=values)
    avg_normal_speed = np.mean([r[0] for r in normal_results])
    avg_method_speed = np.mean([r[0] for r in method_results])
    avg_normal_lat = np.mean([r[1] for r in normal_results])
    avg_method_lat = np.mean([r[1] for r in method_results])
    avg_normal_loss = np.mean([r[2] for r in normal_results])
    avg_method_loss = np.mean([r[2] for r in method_results])
    summary = tk.Label(win, text=(f"Avg normal speed: {avg_normal_speed:.2f} Mbps   Avg {selected_method} speed: {avg_method_speed:.2f} Mbps\n"
                                f"Avg normal lat: {avg_normal_lat:.2f} ms   Avg {selected_method} lat: {avg_method_lat:.2f} ms\n"
                                f"Avg normal loss: {avg_normal_loss:.2f}%   Avg {selected_method} loss: {avg_method_loss:.2f}%"),
                       bg=DRACULA_BG, fg=DRACULA_FG, justify="left")
    summary.pack(fill="x", padx=8, pady=(0,8))

def show_scan_graphs():
    global data
    mode = mode_var.get() if 'mode_var' in globals() else "scan"
    # choose messages/titles based on mode
    if data is None:
        if mode == "dataset":
            messagebox.showinfo("No data", "No dataset loaded. Use 'Open dataset (CSV)' to load a dataset.")
        else:
            messagebox.showinfo("No data", "No scan data available. Run a scan first.")
        return

    title = "Dataset Data Graphs" if mode == "dataset" else "Scan Data Graphs"
    win = tk.Toplevel(root)
    win.title(title)
    win.configure(bg=DRACULA_BG)

    fig, axs = plt.subplots(2, 2, figsize=(8,6), tight_layout=True)

    # same plotting but keep title text adaptive
    data.plot(y="traffic_load", ax=axs[0,0], color=DRACULA_ACCENT)
    axs[0,0].set_title("Traffic Load (MB)")
    data.plot(y="bytes_recv", ax=axs[0,1], color=DRACULA_PINK)
    axs[0,1].set_title("Bytes Received (MB)")
    data.plot(y="latency", ax=axs[1,0], color=DRACULA_GREEN)
    axs[1,0].set_title("Latency (ms)")
    data.plot(y="packet_loss", ax=axs[1,1], color=DRACULA_ACCENT)
    axs[1,1].set_title("Packet Loss (%)")

    for ax in axs.flat:
        ax.set_facecolor(DRACULA_BG)
        ax.tick_params(colors=DRACULA_FG)
        for spine in ax.spines.values():
            spine.set_color(DRACULA_PANEL)

    canvas = FigureCanvasTkAgg(fig, master=win)
    canvas.draw()
    canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)

def show_ai_graphs():
    global model, scaler, X_test
    if X_test is None or model is None or scaler is None:
        messagebox.showinfo("No model", "Train the AI model first.")
        return
    selected_method = methods_var.get() if 'methods_var' in globals() else "AI"
    normal_speeds, method_speeds = [], []
    normal_lats, method_lats = [], []
    normal_losses, method_losses = [], []
    for _, row in X_test.iterrows():
        n_speed, n_lat, n_loss = normal_network_management(row)
        m_speed, m_lat, m_loss = get_management_action(row, selected_method)
        normal_speeds.append(n_speed); method_speeds.append(m_speed)
        normal_lats.append(n_lat); method_lats.append(m_lat)
        normal_losses.append(n_loss); method_losses.append(m_loss)
    win = tk.Toplevel(root)
    win.title(f"Normal vs {selected_method} Graphs")
    win.configure(bg=DRACULA_BG)
    fig, axs = plt.subplots(2, 2, figsize=(8,6), tight_layout=True)
    idx = np.arange(len(normal_speeds))
    axs[0,0].plot(idx, normal_speeds, label="Normal", marker="o", color=DRACULA_ACCENT)
    axs[0,0].plot(idx, method_speeds, label=selected_method, marker="x", color=DRACULA_PINK)
    axs[0,0].set_title("Speed per sample (Mbps)")
    axs[0,0].legend()
    axs[0,1].plot(idx, normal_lats, label="Normal", marker="o", color=DRACULA_ACCENT)
    axs[0,1].plot(idx, method_lats, label=selected_method, marker="x", color=DRACULA_PINK)
    axs[0,1].set_title("Latency per sample (ms)")
    axs[0,1].legend()
    axs[1,0].plot(idx, normal_losses, label="Normal", marker="o", color=DRACULA_ACCENT)
    axs[1,0].plot(idx, method_losses, label=selected_method, marker="x", color=DRACULA_PINK)
    axs[1,0].set_title("Packet loss per sample (%)")
    axs[1,0].legend()
    avg_vals = [
        np.mean(normal_speeds), np.mean(method_speeds),
        np.mean(normal_lats), np.mean(method_lats),
        np.mean(normal_losses), np.mean(method_losses)
    ]
    labels = ["Norm speed", f"{selected_method} speed", "Norm lat", f"{selected_method} lat", "Norm loss", f"{selected_method} loss"]
    axs[1,1].bar(labels, avg_vals, color=[DRACULA_ACCENT, DRACULA_PINK, DRACULA_ACCENT, DRACULA_PINK, DRACULA_ACCENT, DRACULA_PINK])
    axs[1,1].set_title("Averages comparison")
    for ax in axs.flat:
        ax.set_facecolor(DRACULA_BG)
        ax.tick_params(colors=DRACULA_FG)
        for spine in ax.spines.values():
            spine.set_color(DRACULA_PANEL)
    for tick in axs[1,1].get_xticklabels():
        tick.set_rotation(45)
        tick.set_color(DRACULA_FG)
    canvas = FigureCanvasTkAgg(fig, master=win)
    canvas.draw()
    canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)

# ----------------------
# Build main GUI (Dracula dark)
# ----------------------
root = tk.Tk()
root.title("Network Scan & AI Manager")
root.configure(bg=DRACULA_BG)

style = ttk.Style(root)
style.theme_use("clam")
style.configure("TFrame", background=DRACULA_BG)
style.configure("TLabel", background=DRACULA_BG, foreground=DRACULA_FG)
style.configure("TButton", background=DRACULA_PANEL, foreground=DRACULA_FG)
style.map("TButton", background=[("active", DRACULA_PANEL)], foreground=[("active", DRACULA_FG)])
style.configure("TEntry", fieldbackground="#21222c", foreground=DRACULA_FG)
style.configure("Treeview", background="#21222c", fieldbackground="#21222c", foreground=DRACULA_FG)
style.configure("Treeview.Heading", background=DRACULA_PANEL, foreground=DRACULA_FG)
style.configure("Result.Treeview", background="#21222c", fieldbackground="#21222c", foreground=DRACULA_FG)
style.map("Treeview", background=[("selected", DRACULA_PANEL)])

# Dracula-themed styles for Mode radiobuttons and Method combobox only (won't affect other TButton widgets)
style.configure("Drac.TRadiobutton",
                background=DRACULA_BG,
                foreground=DRACULA_FG,
                indicatorbackground=DRACULA_PANEL,
                indicatorcolor=DRACULA_FG)
style.map("Drac.TRadiobutton",
          background=[("active", DRACULA_PANEL)],
          foreground=[("active", DRACULA_FG)],
          indicatorcolor=[("selected", DRACULA_ACCENT)])

style.configure("Drac.TCombobox",
                fieldbackground="#21222c",
                background=DRACULA_PANEL,
                foreground=DRACULA_FG)
style.map("Drac.TCombobox",
          fieldbackground=[("readonly", "#21222c")],
          background=[("readonly", DRACULA_PANEL)],
          foreground=[("readonly", DRACULA_FG)])

frm = ttk.Frame(root, padding=8, style="TFrame")
frm.pack(fill="both", expand=True)

samples_label = ttk.Label(frm, text="Samples:")
samples_label.grid(column=0, row=0, sticky="w")
samples_var = tk.StringVar(value="50")
samples_entry = ttk.Entry(frm, textvariable=samples_var, width=8)
samples_entry.grid(column=1, row=0, sticky="w")

interval_label = ttk.Label(frm, text="Interval (s):")
interval_label.grid(column=2, row=0, sticky="w")
interval_var = tk.StringVar(value="0.2")
interval_entry = ttk.Entry(frm, textvariable=interval_var, width=8)
interval_entry.grid(column=3, row=0, sticky="w")

host_label = ttk.Label(frm, text="Ping host:")
host_label.grid(column=4, row=0, sticky="w")
host_var = tk.StringVar(value="8.8.8.8")
host_entry = ttk.Entry(frm, textvariable=host_var, width=12)
host_entry.grid(column=5, row=0, sticky="w")

# NEW: Mode selector (Scan or Dataset) - apply Dracula radiobutton style
mode_var = tk.StringVar(value="scan")
ttk.Label(frm, text="Mode:").grid(column=6, row=0, sticky="w")
mode_rb_frame = ttk.Frame(frm, style="TFrame")
mode_rb_frame.grid(column=7, row=0, sticky="w")
scan_rb = ttk.Radiobutton(mode_rb_frame, text="Scan", variable=mode_var, value="scan", style="Drac.TRadiobutton")
dataset_rb = ttk.Radiobutton(mode_rb_frame, text="Dataset", variable=mode_var, value="dataset", style="Drac.TRadiobutton")
scan_rb.pack(side="left", padx=(0,4))
dataset_rb.pack(side="left")

# New: Open dataset button (works when Dataset mode selected)
def open_dataset_main():
    global data
    path = filedialog.askopenfilename(title="Open dataset CSV", filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
    if not path:
        return
    # Read in chunks to support large files
    try:
        reader = pd.read_csv(path, chunksize=5000, low_memory=False)
    except Exception as e:
        messagebox.showerror("Error", f"Could not read CSV in chunks:\n{e}")
        return

    mapped_chunks = []

    def normalize_cols(cols):
        return [c.strip().lower().replace(' ', '_').replace('/', '_').replace('-', '_') for c in cols]

    for chunk in reader:
        # normalize column names for robust matching
        orig_cols = list(chunk.columns)
        norm_map = {c: c.strip().lower().replace(' ', '_').replace('/', '_').replace('-', '_') for c in orig_cols}
        chunk = chunk.rename(columns=norm_map)

        # helper to find columns by normalized fragment
        def find_col_norm(df, fragments):
            fragset = [f.lower().replace(' ', '_') for f in fragments]
            for c in df.columns:
                for f in fragset:
                    if f in c:
                        return c
            return None

        flow_bytes_col = find_col_norm(chunk, ["flow_bytes", "flow_bytes/s", "flow_bytes_per", "flow_bytes_s"]) or find_col_norm(chunk, ["flow_bytes_s"]) 
        flow_pkts_col = find_col_norm(chunk, ["flow_packets", "flow_packets/s", "flow_pkts"]) 
        total_fwd_pkts_col = find_col_norm(chunk, ["total_fwd_packets", "total_forward_packets", "fwd_packets"]) 
        total_bwd_pkts_col = find_col_norm(chunk, ["total_backward_packets", "total_bwd_packets", "bwd_packets"]) 
        total_len_fwd_col = find_col_norm(chunk, ["total_length_of_fwd_packets", "total_length_of_fwd", "total_len_fwd"]) 
        total_len_bwd_col = find_col_norm(chunk, ["total_length_of_bwd_packets", "total_length_of_bwd", "total_len_bwd"]) 
        flow_iat_mean_col = find_col_norm(chunk, ["flow_iat_mean", "flow_iat", "fwd_iat_mean", "bwd_iat_mean"]) or find_col_norm(chunk, ["flow_duration"]) 
        flow_iat_std_col = find_col_norm(chunk, ["flow_iat_std", "flow_iat", "fwd_iat_std", "bwd_iat_std"]) 

        mapped = pd.DataFrame(index=chunk.index)

        # traffic_load -> prefer Flow Bytes/s, otherwise sum of total lengths scaled
        if flow_bytes_col and flow_bytes_col in chunk.columns:
            mapped["traffic_load"] = pd.to_numeric(chunk[flow_bytes_col], errors="coerce").fillna(0)
        else:
            parts = []
            if total_len_fwd_col and total_len_fwd_col in chunk.columns:
                parts.append(pd.to_numeric(chunk[total_len_fwd_col], errors="coerce").fillna(0))
            if total_len_bwd_col and total_len_bwd_col in chunk.columns:
                parts.append(pd.to_numeric(chunk[total_len_bwd_col], errors="coerce").fillna(0))
            if parts:
                mapped["traffic_load"] = (sum(parts) / 1024.0).fillna(0)
            else:
                mapped["traffic_load"] = pd.Series(0, index=chunk.index, dtype=float)

        # bytes_recv -> use total backward length or flow packets as a proxy
        if total_len_bwd_col and total_len_bwd_col in chunk.columns:
            mapped["bytes_recv"] = pd.to_numeric(chunk[total_len_bwd_col], errors="coerce").fillna(0)
        elif flow_pkts_col and flow_pkts_col in chunk.columns:
            mapped["bytes_recv"] = pd.to_numeric(chunk[flow_pkts_col], errors="coerce").fillna(0)
        else:
            mapped["bytes_recv"] = mapped["traffic_load"].copy()

        # active_conns -> use total forward+backward packets if available
        if (total_fwd_pkts_col and total_fwd_pkts_col in chunk.columns) or (total_bwd_pkts_col and total_bwd_pkts_col in chunk.columns):
            f = pd.to_numeric(chunk[total_fwd_pkts_col], errors="coerce").fillna(0) if total_fwd_pkts_col and total_fwd_pkts_col in chunk.columns else 0
            b = pd.to_numeric(chunk[total_bwd_pkts_col], errors="coerce").fillna(0) if total_bwd_pkts_col and total_bwd_pkts_col in chunk.columns else 0
            mapped["active_conns"] = (f + b).fillna(0)
        else:
            mapped["active_conns"] = pd.to_numeric(chunk[flow_pkts_col], errors="coerce").fillna(0) if flow_pkts_col and flow_pkts_col in chunk.columns else pd.Series(0, index=chunk.index, dtype=float)

        # latency -> prefer Flow IAT Mean, otherwise Flow Duration scaled
        if flow_iat_mean_col and flow_iat_mean_col in chunk.columns:
            mapped["latency"] = pd.to_numeric(chunk[flow_iat_mean_col], errors="coerce").fillna(0)
        elif "flow_duration" in chunk.columns:
            mapped["latency"] = pd.to_numeric(chunk["flow_duration"], errors="coerce").fillna(0) / 1000.0
        else:
            mapped["latency"] = (mapped["traffic_load"] / 10.0).fillna(0)

        # packet_loss -> use Flow IAT Std as proxy (scaled) or small fraction of packets
        if flow_iat_std_col and flow_iat_std_col in chunk.columns:
            mapped["packet_loss"] = (pd.to_numeric(chunk[flow_iat_std_col], errors="coerce").fillna(0) * 0.01).clip(0,100)
        else:
            mapped["packet_loss"] = (mapped["active_conns"] * 0.01).clip(0,100)

        mapped["_raw_path"] = path
        mapped["_raw_preview_cols"] = ", ".join(list(orig_cols)[:6])
        mapped_chunks.append(mapped)

    # concatenate mapped chunks
    try:
        data = pd.concat(mapped_chunks, ignore_index=True) if mapped_chunks else pd.DataFrame(columns=features)
    except Exception:
        data = mapped_chunks[0] if mapped_chunks else pd.DataFrame(columns=features)

    # --- Sanitize numeric feature columns to avoid infinities / too-large values ---
    try:
        for c in features:
            # coerce to numeric
            data[c] = pd.to_numeric(data.get(c, pd.Series(dtype=float)), errors="coerce")
        # replace infinities with NaN
        data.replace([np.inf, -np.inf], np.nan, inplace=True)
        # clip extreme outliers using 0.1% / 99.9% quantiles per-column
        for c in features:
            if c in data.columns and not data[c].empty:
                lo = data[c].quantile(0.001)
                hi = data[c].quantile(0.999)
                if pd.notna(lo) and pd.notna(hi) and lo < hi:
                    data[c] = data[c].clip(lower=lo, upper=hi)
                # fill remaining NaNs with median (or 0 as fallback)
                med = data[c].median()
                if pd.isna(med):
                    med = 0.0
                data[c] = data[c].fillna(med)
    except Exception:
        # best-effort: if sanitization fails, ensure columns exist and fill with zeros
        for c in features:
            if c not in data.columns:
                data[c] = 0.0
            else:
                data[c] = pd.to_numeric(data[c], errors="coerce").fillna(0.0)

    log.insert(tk.END, f"Loaded dataset from: {os.path.basename(path)}  mapped_rows={len(data)}\n")
    log.see(tk.END)

# New: dataset button (create but do not show by default when mode is 'scan')
dataset_btn = ttk.Button(frm, text="Open dataset (CSV)", command=open_dataset_main)
dataset_btn.grid(column=1, row=1, sticky="w", padx=4, pady=4)
# hide the dataset button when in scan mode so it "disappears"
if mode_var.get() != "dataset":
    dataset_btn.grid_remove()

# update mode behavior - show/hide dataset button and scan controls
def on_mode_change_main(*args):
    m = mode_var.get()
    if m == "dataset":
        # hide scan-specific controls
        for w in (start_btn, samples_label, samples_entry,
                  interval_label, interval_entry,
                  host_label, host_entry):
            try:
                w.grid_remove()
            except Exception:
                pass
        # show dataset open button
        try:
            dataset_btn.grid()
            dataset_btn.state(["!disabled"])
        except Exception:
            pass
        # relabel result/graph buttons for dataset mode
        try:
            show_scan_btn.config(text="Show Dataset Results")
        except Exception:
            pass
        try:
            show_scan_graphs_btn.config(text="Show Dataset Graphs")
        except Exception:
            pass
    else:
        # show scan controls back in their original grid positions
        try:
            samples_label.grid(column=0, row=0, sticky="w")
            samples_entry.grid(column=1, row=0, sticky="w")
            interval_label.grid(column=2, row=0, sticky="w")
            interval_entry.grid(column=3, row=0, sticky="w")
            host_label.grid(column=4, row=0, sticky="w")
            host_entry.grid(column=5, row=0, sticky="w")
            start_btn.grid(column=1, row=1, sticky="w", padx=2, pady=4)
            start_btn.config(state="normal")
        except Exception:
            pass
        # hide dataset open button in scan mode
        try:
            dataset_btn.grid_remove()
        except Exception:
            pass
        try:
            show_scan_btn.config(text="Show Scan Results")
        except Exception:
            pass
        try:
            show_scan_graphs_btn.config(text="Show Scan Graphs")
        except Exception:
            pass

# attach the trace (ensure handler runs when mode changes)
try:
    mode_var.trace_add("write", on_mode_change_main)
except Exception:
    try:
        mode_var.trace("w", on_mode_change_main)
    except Exception:
        pass

# call once to ensure initial visibility matches current mode
try:
    on_mode_change_main()
except Exception:
    pass

# repositioned main buttons to avoid collisions and keep layout tidy
start_btn = ttk.Button(frm, text="Start Scan", command=lambda: start_scan_thread(samples_var, interval_var, host_var, log, start_btn))
# start_btn.grid(column=0, row=1, sticky="w", padx=4, pady=4)
# place Start Scan next to the other toolbar buttons (shares column 1 with dataset_btn;
# dataset_btn is grid_removed in scan mode so they won't collide)
start_btn.grid(column=1, row=1, sticky="w", padx=2, pady=4)

# DO NOT re-grid the dataset_btn here — its visibility is controlled by on_mode_change_main
# dataset_btn.grid(column=1, row=1, sticky="w", padx=4, pady=4)

show_scan_btn = ttk.Button(frm, text="Show Scan Results", command=show_scan_results)
show_scan_btn.grid(column=2, row=1, sticky="w", padx=4, pady=4)

train_btn = ttk.Button(frm, text="Train AI", command=train_ai)
train_btn.grid(column=3, row=1, sticky="w", padx=4, pady=4)

show_ai_btn = ttk.Button(frm, text="Show AI Results", command=show_ai_results)
show_ai_btn.grid(column=4, row=1, sticky="w", padx=4, pady=4)

show_scan_graphs_btn = ttk.Button(frm, text="Show Scan Graphs", command=show_scan_graphs)
show_scan_graphs_btn.grid(column=5, row=1, sticky="w", padx=4, pady=4)

show_ai_graphs_btn = ttk.Button(frm, text="Show AI Graphs", command=show_ai_graphs)
show_ai_graphs_btn.grid(column=6, row=1, sticky="w", padx=4, pady=4)

# Model selector for training (choose algorithm) - moved earlier in the toolbar
ttk.Label(frm, text="Model:").grid(column=0, row=2, sticky="w")
model_type_var = tk.StringVar(value="random_forest")
model_cb = ttk.Combobox(frm, textvariable=model_type_var,
                        values=["random_forest", "xgboost", "balanced_random_forest"],
                        width=20, state="readonly", style="Drac.TCombobox")
model_cb.grid(column=1, row=2, sticky="w", padx=4)
try:
    model_cb.configure(background="#21222c", foreground=DRACULA_FG)
except Exception:
    pass

# Method selector for management strategy (use Dracula combobox style)
ttk.Label(frm, text="Method:").grid(column=2, row=2, sticky="w")
methods_var = tk.StringVar(value="ai")
method_cb = ttk.Combobox(frm, textvariable=methods_var,
                         values=["normal", "ai", "throttling", "priority", "predictive"],
                         width=14, state="readonly", style="Drac.TCombobox")
method_cb.grid(column=3, row=2, sticky="w", padx=4)
# ensure combobox uses dark fieldcolors on some platforms (keeps compatibility)
try:
    method_cb.configure(background="#21222c", foreground=DRACULA_FG)
except Exception:
    pass

# (Model selector moved earlier; duplicate removed)

# create a Log text widget (used by start_scan_thread and open_dataset_main)
ttk.Label(frm, text="Log:").grid(column=0, row=3, sticky="w")
log = tk.Text(frm, height=8, bg="#21222c", fg=DRACULA_FG, wrap="none")
log.grid(column=0, row=4, columnspan=6, sticky="nsew", padx=8, pady=4)
vsb_log = ttk.Scrollbar(frm, orient="vertical", command=log.yview)
vsb_log.grid(column=6, row=4, sticky="ns", padx=(0,8), pady=4)
log.configure(yscrollcommand=vsb_log.set)
# allow log area to expand
frm.rowconfigure(4, weight=1)

# create a clean shutdown routine and hook it to the Quit button and window close
def shutdown():
    # signal background threads/loops to stop
    stop_event.set()
    # give threads a moment to notice the stop event
    try:
        time.sleep(0.1)
    except Exception:
        pass
    # try to close the Tk window cleanly
    try:
        root.quit()
        root.destroy()
    except Exception:
        pass
    # exit the process
    try:
        sys.exit(0)
    except Exception:
        pass

quit_btn = ttk.Button(frm, text="Quit", command=shutdown)
quit_btn.grid(column=7, row=1, sticky="e", padx=8, pady=4)

# ensure clicking the window close button also triggers shutdown
root.protocol("WM_DELETE_WINDOW", shutdown)

# --- start main window ---
root.geometry("1000x600")
root.minsize(900,520)
root.mainloop()