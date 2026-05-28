
import os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, ConfusionMatrixDisplay,
    classification_report
)
import joblib

ROOT     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA     = os.path.join(ROOT, "data")
MODELO   = os.path.join(ROOT, "modelo")
GRAFICAS = os.path.join(ROOT, "graficas")
os.makedirs(MODELO, exist_ok=True)
os.makedirs(GRAFICAS, exist_ok=True)

CSV_ORIGINAL = os.path.join(DATA, "solar_data_khulna_from_jan_2014_to_nov_2022.csv")
CSV_LIMPIO   = os.path.join(DATA, "dataset_limpio.csv")

FEATURES = ["Year", "Day", "hour_sin", "hour_cos", "month_sin", "month_cos",
            "Irradiance", "is_daytime", "irr_x_hour_sin"]
TARGET   = "temp_cat"

sns.set_theme(style="whitegrid", palette="muted")

# ─────────────────────────────────────────────────────────────────────────────
def fase1_explorar(df):
    print("\n[FASE 1] Exploracion inicial")
    print(f"  Shape    : {df.shape[0]:,} filas x {df.shape[1]} columnas")
    print(f"  Nulos    : {df.isnull().sum().sum()}")
    print(f"  Duplicados: {df.duplicated().sum()}")
    print(f"  Periodo  : {df['Year'].min()} - {df['Year'].max()}")
    print(f"  Temp min/max/mediana: {df['Temperature'].min()} / {df['Temperature'].max()} / {df['Temperature'].median()}")
    print(f"  Irrad. ceros (nocturnos): {(df['Irradiance']==0).sum():,}")

# ─────────────────────────────────────────────────────────────────────────────
def fase2_limpiar(df):
    print("\n[FASE 2] Limpieza")
    antes = len(df)
    df = df.drop_duplicates()
    df.to_csv(CSV_LIMPIO, index=False)
    print(f"  Duplicados eliminados : {antes - len(df)}")
    print(f"  Dataset limpio guardado en data/dataset_limpio.csv")
    return df

# ─────────────────────────────────────────────────────────────────────────────
def fase3_eda(df, umbral):
    print("\n[FASE 3] EDA — generando graficas...")
    FIG = (10, 5)

    # 1. Distribucion Temperature
    fig, axes = plt.subplots(1, 2, figsize=FIG)
    sns.histplot(df["Temperature"], bins=50, kde=True, ax=axes[0], color="steelblue")
    axes[0].axvline(umbral, color="red", linestyle="--", label=f"Mediana={umbral:.2f}C")
    axes[0].set_title("Distribucion de Temperature"); axes[0].legend()
    sns.boxplot(y=df["Temperature"], ax=axes[1], color="steelblue")
    axes[1].set_title("Boxplot de Temperature")
    plt.tight_layout()
    plt.savefig(os.path.join(GRAFICAS, "01_distribucion_temperatura.png"), dpi=150); plt.close()

    # 2. Distribucion Irradiance (diurna)
    fig, axes = plt.subplots(1, 2, figsize=FIG)
    irr = df[df["Irradiance"] > 0]["Irradiance"]
    sns.histplot(irr, bins=50, kde=True, ax=axes[0], color="darkorange")
    axes[0].set_title("Irradiance (horas diurnas)")
    sns.boxplot(y=irr, ax=axes[1], color="darkorange")
    axes[1].set_title("Boxplot Irradiance (diurna)")
    plt.tight_layout()
    plt.savefig(os.path.join(GRAFICAS, "02_distribucion_irradiancia.png"), dpi=150); plt.close()

    # 3. Correlaciones
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(df[["Year","Month","Day","Hour","Temperature","Irradiance"]].corr(),
                annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Matriz de Correlaciones")
    plt.tight_layout()
    plt.savefig(os.path.join(GRAFICAS, "03_correlaciones.png"), dpi=150); plt.close()

    # 4. Temperatura por hora
    fig, ax = plt.subplots(figsize=FIG)
    th = df.groupby("Hour")["Temperature"].mean()
    ax.plot(th.index, th.values, marker="o", color="steelblue", linewidth=2)
    ax.axhline(umbral, color="red", linestyle="--", label=f"Umbral={umbral:.2f}C")
    ax.fill_between(th.index, umbral, th.values, where=(th.values>=umbral), alpha=.15, color="red", label="Alta")
    ax.fill_between(th.index, umbral, th.values, where=(th.values<umbral),  alpha=.15, color="blue", label="Baja")
    ax.set_title("Temperatura promedio por hora"); ax.set_xticks(range(24)); ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(GRAFICAS, "04_temp_por_hora.png"), dpi=150); plt.close()

    # 5. Temperatura por mes
    fig, ax = plt.subplots(figsize=FIG)
    meses = ["Ene","Feb","Mar","Abr","May","Jun","Jul","Ago","Sep","Oct","Nov","Dic"]
    tm = df.groupby("Month")["Temperature"].mean()
    ax.bar(meses, tm.values, color=["red" if v>=umbral else "steelblue" for v in tm.values])
    ax.axhline(umbral, color="black", linestyle="--", label=f"Umbral={umbral:.2f}C"); ax.legend()
    ax.set_title("Temperatura promedio por mes")
    plt.tight_layout()
    plt.savefig(os.path.join(GRAFICAS, "05_temp_por_mes.png"), dpi=150); plt.close()

    # 6. Scatter Irradiance vs Temperature
    fig, ax = plt.subplots(figsize=FIG)
    s = df.sample(5000, random_state=42)
    ax.scatter(s["Irradiance"], s["Temperature"], c=s["temp_cat"], cmap="RdYlBu_r", alpha=.4, s=10)
    ax.axhline(umbral, color="black", linestyle="--", linewidth=1.2, label=f"Umbral={umbral:.2f}C"); ax.legend()
    ax.set_title("Irradiancia vs Temperatura (5,000 puntos)")
    plt.tight_layout()
    plt.savefig(os.path.join(GRAFICAS, "06_scatter_irrad_temp.png"), dpi=150); plt.close()

    # 7. Balance de clases
    fig, ax = plt.subplots(figsize=(6, 4))
    c = df["temp_cat"].value_counts().sort_index()
    ax.bar([f"Baja\n{c[0]:,}", f"Alta\n{c[1]:,}"], c.values, color=["steelblue","tomato"])
    [ax.text(i, v+200, f"{v/len(df)*100:.1f}%", ha="center", fontweight="bold") for i,v in enumerate(c.values)]
    ax.set_title("Balance de clases (temp_cat)")
    plt.tight_layout()
    plt.savefig(os.path.join(GRAFICAS, "07_balance_clases.png"), dpi=150); plt.close()

    # 8. Temperatura por año
    fig, ax = plt.subplots(figsize=FIG)
    ta = df.groupby("Year")["Temperature"].mean()
    ax.plot(ta.index, ta.values, marker="s", color="purple", linewidth=2)
    ax.axhline(umbral, color="red", linestyle="--", label=f"Umbral={umbral:.2f}C"); ax.legend()
    ax.set_title("Temperatura promedio por año"); ax.set_xticks(ta.index)
    plt.tight_layout()
    plt.savefig(os.path.join(GRAFICAS, "08_temp_por_anio.png"), dpi=150); plt.close()

    # 9. Heatmap hora x mes
    fig, ax = plt.subplots(figsize=(12, 6))
    pivot = df.pivot_table(values="Temperature", index="Hour", columns="Month", aggfunc="mean")
    pivot.columns = ["Ene","Feb","Mar","Abr","May","Jun","Jul","Ago","Sep","Oct","Nov","Dic"]
    sns.heatmap(pivot, cmap="YlOrRd", annot=True, fmt=".1f", linewidths=.3, ax=ax)
    ax.set_title("Temperatura promedio Hora x Mes (C)")
    plt.tight_layout()
    plt.savefig(os.path.join(GRAFICAS, "09_heatmap_hora_mes.png"), dpi=150); plt.close()

    print(f"  9 graficas guardadas en graficas/")

# ─────────────────────────────────────────────────────────────────────────────
def agregar_features(df, umbral):
    df = df.copy()
    df["temp_cat"]       = (df["Temperature"] >= umbral).astype(int)
    df["hour_sin"]       = np.sin(2 * np.pi * df["Hour"]  / 24)
    df["hour_cos"]       = np.cos(2 * np.pi * df["Hour"]  / 24)
    df["month_sin"]      = np.sin(2 * np.pi * df["Month"] / 12)
    df["month_cos"]      = np.cos(2 * np.pi * df["Month"] / 12)
    df["is_daytime"]     = (df["Irradiance"] > 0).astype(int)
    df["irr_x_hour_sin"] = df["Irradiance"] * df["hour_sin"]
    return df

# ─────────────────────────────────────────────────────────────────────────────
def fase4_5_transformar_entrenar(df, umbral):
    print("\n[FASE 4-5] Transformacion y entrenamiento")

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    # Busqueda de C
    mejor_C, mejor_score = 1.0, 0.0
    for C in [0.01, 0.1, 0.5, 1.0, 5.0, 10.0]:
        sc = cross_val_score(
            LogisticRegression(C=C, max_iter=2000, random_state=42),
            X_train_sc, y_train, cv=5, scoring="accuracy", n_jobs=-1).mean()
        if sc > mejor_score:
            mejor_score, mejor_C = sc, C

    modelo = LogisticRegression(C=mejor_C, max_iter=2000, random_state=42)
    modelo.fit(X_train_sc, y_train)

    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    cv_scores = cross_val_score(modelo, X_train_sc, y_train, cv=cv, scoring="accuracy", n_jobs=-1)

    print(f"  Mejor C       : {mejor_C}")
    print(f"  CV media (k=10): {cv_scores.mean()*100:.2f}%")
    print(f"  Accuracy train : {modelo.score(X_train_sc, y_train)*100:.2f}%")

    # Guardar artefactos
    joblib.dump(modelo,  os.path.join(MODELO, "modelo.pkl"))
    joblib.dump(scaler,  os.path.join(MODELO, "scaler.pkl"))
    np.save(os.path.join(MODELO, "X_train.npy"), X_train_sc)
    np.save(os.path.join(MODELO, "X_test.npy"),  X_test_sc)
    np.save(os.path.join(MODELO, "y_train.npy"), y_train.values)
    np.save(os.path.join(MODELO, "y_test.npy"),  y_test.values)

    return modelo, scaler, X_test_sc, y_test.values, mejor_C, cv_scores.mean()

# ─────────────────────────────────────────────────────────────────────────────
def fase6_evaluar(modelo, X_test_sc, y_test, umbral, mejor_C, cv_media):
    print("\n[FASE 6] Evaluacion")

    y_pred = modelo.predict(X_test_sc)
    y_prob = modelo.predict_proba(X_test_sc)[:, 1]

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec  = recall_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred)
    auc  = roc_auc_score(y_test, y_prob)
    cm   = confusion_matrix(y_test, y_pred)

    print(f"  Accuracy  : {acc*100:.2f}%")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1-Score  : {f1:.4f}")
    print(f"  ROC-AUC   : {auc:.4f}")
    print(classification_report(y_test, y_pred,
          target_names=[f"Baja(<{umbral:.1f}C)", f"Alta(>={umbral:.1f}C)"]))

    # Matriz de confusion
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=[f"Baja\n(<{umbral:.1f}C)", f"Alta\n(>={umbral:.1f}C)"]).plot(
        ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Matriz de Confusion | Accuracy: {acc*100:.2f}%  F1: {f1:.4f}")
    plt.tight_layout()
    plt.savefig(os.path.join(GRAFICAS, "10_matriz_confusion.png"), dpi=150); plt.close()

    # Curva ROC
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, color="steelblue", lw=2, label=f"ROC (AUC={auc:.4f})")
    ax.plot([0,1],[0,1],"k--",lw=1); ax.fill_between(fpr,tpr,alpha=.1,color="steelblue")
    ax.set_xlabel("Tasa Falsos Positivos"); ax.set_ylabel("Tasa Verdaderos Positivos")
    ax.set_title("Curva ROC"); ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(GRAFICAS, "11_curva_roc.png"), dpi=150); plt.close()

    # Coeficientes
    coefs = modelo.coef_[0]
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(FEATURES, coefs, color=["tomato" if c>0 else "steelblue" for c in coefs])
    ax.axvline(0, color="black", linewidth=.8)
    ax.set_title("Coeficientes del modelo")
    [ax.text(v+(0.02 if v>=0 else -0.02), b.get_y()+b.get_height()/2,
             f"{v:+.3f}", va="center", ha="left" if v>=0 else "right", fontsize=9)
     for b, v in zip(bars, coefs)]
    plt.tight_layout()
    plt.savefig(os.path.join(GRAFICAS, "12_coeficientes.png"), dpi=150); plt.close()

    print("  3 graficas guardadas en graficas/")

    # Guardar modelo_info.json (meta + metricas unificados)
    info = {
        "modelo":   "Regresion Logistica Binaria",
        "features": FEATURES,
        "umbral":   umbral,
        "mejor_C":  mejor_C,
        "cv_media_k10": round(cv_media, 4),
        "metricas": {
            "accuracy":  round(acc, 4),
            "precision": round(prec, 4),
            "recall":    round(rec, 4),
            "f1_score":  round(f1, 4),
            "roc_auc":   round(auc, 4)
        },
        "n_test": int(len(y_test)),
        "confusion_matrix": cm.tolist()
    }
    with open(os.path.join(MODELO, "modelo_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print("  modelo_info.json guardado")
    return info

# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("=" * 55)
    print("PIPELINE — Prediccion de Temperatura")
    print("=" * 55)

    df = pd.read_csv(CSV_ORIGINAL)
    fase1_explorar(df)

    df = fase2_limpiar(df)

    umbral = df["Temperature"].median()
    df = agregar_features(df, umbral)

    fase3_eda(df, umbral)

    modelo, scaler, X_test_sc, y_test, mejor_C, cv_media = fase4_5_transformar_entrenar(df, umbral)

    info = fase6_evaluar(modelo, X_test_sc, y_test, umbral, mejor_C, cv_media)

    print("\n" + "=" * 55)
    print("PIPELINE COMPLETADO")
    print(f"  Accuracy : {info['metricas']['accuracy']*100:.2f}%")
    print(f"  F1-Score : {info['metricas']['f1_score']:.4f}")
    print(f"  ROC-AUC  : {info['metricas']['roc_auc']:.4f}")
    print("=" * 55)

if __name__ == "__main__":
    main()
