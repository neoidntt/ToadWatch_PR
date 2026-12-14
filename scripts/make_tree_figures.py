"""Figures for the oral presentation: what the Random Forests look like (labels in Spanish).

Reads the SAVED final model (outputs/models/final_detectors.joblib) - nothing is retrained - and draws:
    arbol_llamada.png     the first levels of one real tree of the call forest
    arbol_mensaje.png     the first levels of one real tree of the message forest
    tres_modelos.png      how the three models use the two forests (thresholds from outputs/final_config.json)

Run:  python scripts/make_tree_figures.py
The model must be loaded with the scikit-learn version it was saved with (1.9.0).
"""
from __future__ import annotations

import json
import sys
import textwrap
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

MODEL = ROOT / "outputs" / "models" / "final_detectors.joblib"
CONFIG = ROOT / "outputs" / "final_config.json"
OUT = ROOT / "outputs" / "figures" / "presentacion"

# Trees chosen because their first questions are easy to read aloud (any of the 300 could be drawn).
TREE_INDEX = {"call": 0, "message": 55}
LEVELS = 3                      # questions shown; the real trees are 12 levels deep

BG, PANEL, TEXT, MUTED, LINE = "#1E2229", "#2A303A", "#FFFFFF", "#A9B0BB", "#5A6372"
GREEN, ORANGE, BLUE = "#1FB58F", "#F0883E", "#4EA1F3"

# How each feature is asked as a yes/no question.
# kind: "count" (times it appears), "chars" (length), "flag" (yes/no), "pct" (share of the text), "num" (plain number)
FEATURES = {
    # call transcript
    "call_pin_request": ("count", "¿Pide un PIN o contraseña", "(PIN, clave, código)"),
    "call_ssn_request": ("count", "¿Pide el seguro social", ""),
    "call_card_account_number": ("count", "¿Pide número de tarjeta o cuenta", ""),
    "call_verify_confirm": ("count", "¿Pide verificar o confirmar datos", ""),
    "call_press_one": ("count", "¿Dice «presione 1»", ""),
    "call_urgent_words": ("count", "¿Usa palabras urgentes", "(urgente, último aviso)"),
    "call_threat_legal": ("count", "¿Amenaza con la ley", "(arresto, policía, multa)"),
    "call_stay_on_line": ("count", "¿Dice «no cuelgue»", ""),
    "call_dont_tell": ("count", "¿Dice «no le diga a nadie»", ""),
    "call_claims_bank": ("count", "¿Dice ser de un banco", ""),
    "call_claims_government": ("count", "¿Dice ser del gobierno", "(IRS, Hacienda, Medicare)"),
    "call_claims_company": ("count", "¿Dice ser de una compañía", "(Microsoft, Amazon, Apple)"),
    "call_payment_methods": ("count", "¿Pide un pago raro", "(tarjetas de regalo, bitcoin)"),
    "call_money_words": ("count", "¿Habla de dinero", "(premio, reembolso, pago, deuda)"),
    "call_account_problem": ("count", "¿Dice que hay un problema con su cuenta", "(actividad sospechosa)"),
    "call_remote_access": ("count", "¿Pide acceso a su computadora", "(descargar, instalar)"),
    "call_appointment_delivery": ("count", "¿Habla de citas o entregas", "(cita, paquete, entrega)"),
    "call_polite_service": ("count", "¿Usa frases de servicio al cliente", "(«gracias por llamar»)"),
    "call_urgency_density": ("num", "¿Palabras urgentes o amenazas por cada 100 palabras >", ""),
    "call_mentions_link": ("count", "¿Menciona un enlace o página web", ""),
    "call_spoken_url": ("count", "¿Dicta una dirección web", "(«punto com»)"),
    "call_secret_asks": ("count", "¿Pide datos secretos", "(PIN, seguro social, tarjeta)"),
    "call_has_url": ("flag", "¿Menciona un enlace", ""),
    "call_url_lookalike_sim": ("num", "¿El enlace se parece a una marca conocida? (similitud >", ""),
    # text message
    "msg_digit_ratio": ("pct", "¿Más del {v} del mensaje son números", ""),
    "msg_upper_ratio": ("pct", "¿Más del {v} del mensaje está en MAYÚSCULAS", ""),
    "msg_url_digit_ratio": ("pct", "¿Más del {v} del enlace son números", ""),
    "msg_n_urls": ("count", "¿Trae un enlace", ""),
    "msg_kw_urgent": ("count", "¿Usa palabras urgentes", "(urgente, hoy, suspendida)"),
    "msg_kw_credentials": ("count", "¿Pide contraseña o datos de cuenta", ""),
    "msg_kw_money": ("count", "¿Habla de dinero", "(pago, premio, reembolso)"),
    "msg_kw_click": ("count", "¿Pide hacer clic", ""),
    "msg_kw_toll_debt": ("count", "¿Habla de peajes o deudas", ""),
    "msg_kw_delivery": ("count", "¿Habla de entregas", "(paquete, envío)"),
    "msg_has_url": ("flag", "¿Trae un enlace", ""),
    "msg_url_length": ("chars", "¿El enlace es más largo que", ""),
    "msg_host_length": ("chars", "¿El nombre del sitio es más largo que", ""),
    "msg_path_length": ("chars", "¿Lo que va después del «/» es más largo que", ""),
    "msg_n_dots": ("count", "¿El enlace tiene puntos", "(ej. banco.seguro.com)"),
    "msg_host_hyphens": ("count", "¿El sitio tiene guiones", ""),
    "msg_host_digits": ("count", "¿El nombre del sitio tiene números", ""),
    "msg_subdomains": ("count", "¿El enlace tiene subdominios", ""),
    "msg_query_params": ("count", "¿El enlace tiene parámetros", "(?id=…)"),
    "msg_has_ip": ("flag", "¿El enlace es una dirección IP", ""),
    "msg_https": ("flag", "¿El enlace usa HTTPS", ""),
    "msg_has_at": ("flag", "¿El enlace tiene «@»", ""),
    "msg_is_shortener": ("flag", "¿El enlace es acortado", "(bit.ly, tinyurl)"),
    "msg_suspicious_tld": ("flag", "¿El enlace termina raro", "(.xyz, .top)"),
    "msg_lookalike_typo": ("flag", "¿El sitio imita una marca con un error", ""),
    "msg_brand_in_host": ("flag", "¿El sitio usa el nombre de una marca", ""),
    "msg_in_tranco": ("flag", "¿El sitio está en la lista de sitios conocidos", "(Tranco)"),
    "msg_lookalike_sim": ("num", "¿El sitio se parece a una marca conocida? (similitud >", ""),
    "msg_url_entropy": ("num", "¿El enlace se ve aleatorio? (entropía >", ""),
    "msg_tranco_log_rank": ("num", "¿Posición en la lista de sitios conocidos (log) >", ""),
}


def question(feature: str, t: float) -> tuple[str, str]:
    """(question, examples) - the YES answer is the right-hand branch (value > t)."""
    kind, q, ex = FEATURES.get(feature, ("num", f"¿{feature} >", ""))
    if kind == "count":
        k = int(t) + 1                      # counts are whole numbers: "> 1.5" means "2 or more"
        q = q + ("?" if k == 1 else f" {k} veces o más?")
    elif kind == "chars":
        q = f"{q} {int(t)} letras?"
    elif kind == "flag":
        q = q + "?"
    elif kind == "pct":
        q = q.format(v=f"{t * 100:.1f} %") + "?"
    else:
        q = f"{q} {t:.2f})?" if q.endswith("(similitud >") or q.endswith("(entropía >") else f"{q} {t:.2f}?"
    return q, ex


def box(ax, x, y, w, h, face, edge, lw=1.6):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                fc=face, ec=edge, lw=lw, zorder=2))


def draw_tree(det, channel: str, title: str, path: Path) -> None:
    rf = det.forests_[channel]
    cols = det.cols_[channel]
    idx = TREE_INDEX[channel]
    t = rf.estimators_[idx].tree_
    L, R = t.children_left, t.children_right
    depth = rf.estimators_[idx].get_depth()

    fig, ax = plt.subplots(figsize=(16, 9), dpi=200)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")

    ax.text(0.4, 8.55, title, color=TEXT, fontsize=24, fontweight="bold", va="center")
    ax.text(0.4, 8.05, f"Árbol #{idx + 1} de {rf.n_estimators}, tomado del modelo final  ·  "
                       f"se muestran las primeras {LEVELS} preguntas de {depth} niveles",
            color=MUTED, fontsize=13, va="center")

    ys = [7.05, 5.25, 3.45, 1.55]           # rows: question levels, then the "so far" boxes
    qw = [6.4, 4.6, 3.55]                   # question box widths per level
    lw_ = 1.86                              # result box width

    def xpos(d, j):
        return 16 * (j + 0.5) / 2 ** d

    def fraud_share(n):
        v = t.value[n][0]
        return v[1] / v.sum()

    def result(n, d, j):
        x, y = xpos(d, j), ys[LEVELS] if d == LEVELS else ys[d]
        p = fraud_share(n)
        col = ORANGE if p >= 0.5 else GREEN
        box(ax, x, y, lw_, 1.3, PANEL, col, lw=2.4)
        ax.text(x, y + 0.28, f"{p * 100:.0f} %", color=col, fontsize=22, fontweight="bold", ha="center", va="center")
        ax.text(x, y - 0.12, "estafa", color=TEXT, fontsize=12, ha="center", va="center")
        ax.text(x, y - 0.42, "Probable ESTAFA" if p >= 0.5 else "Probable LEGÍTIMO",
                color=col, fontsize=9.5, fontweight="bold", ha="center", va="center")

    def node(n, d, j):
        if L[n] == -1 or d == LEVELS:
            result(n, d, j)
            return
        x, y = xpos(d, j), ys[d]
        q, ex = question(cols[t.feature[n]], t.threshold[n])
        w = qw[d]
        lines = textwrap.wrap(q, width={0: 44, 1: 36, 2: 26}[d])
        h = 0.42 * len(lines) + (0.38 if ex else 0) + 0.3
        box(ax, x, y, w, h, PANEL, BLUE)
        top = y + h / 2 - 0.36
        for i, ln in enumerate(lines):
            ax.text(x, top - 0.42 * i, ln, color=TEXT, fontsize={0: 16, 1: 14, 2: 12.5}[d],
                    fontweight="bold", ha="center", va="center")
        if ex:
            ax.text(x, top - 0.42 * len(lines) + 0.02, ex, color=MUTED, fontsize={0: 13, 1: 11.5, 2: 10.5}[d],
                    ha="center", va="center", style="italic")
        for child, jj, lab, col in ((L[n], 2 * j, "No", GREEN), (R[n], 2 * j + 1, "Sí", ORANGE)):
            cx, cy = xpos(d + 1, jj), ys[d + 1]
            ax.annotate("", xy=(cx, cy + 0.72), xytext=(x, y - h / 2),
                        arrowprops=dict(arrowstyle="-|>", color=LINE, lw=1.8, mutation_scale=16), zorder=1)
            mx, my = (x + cx) / 2, (y - h / 2 + cy + 0.72) / 2
            ax.text(mx, my, lab, color=col, fontsize=13, fontweight="bold", ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.25", fc=BG, ec="none"), zorder=3)
            node(child, d + 1, jj)

    node(0, 0, 0)
    ax.text(8, 0.45, "% = parte de los ejemplos de entrenamiento que llegan a esa caja y son estafa.  "
                     f"El árbol real sigue preguntando hasta {depth} niveles.",
            color=MUTED, fontsize=12.5, ha="center", va="center")
    fig.savefig(path, facecolor=BG, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def mini_tree(ax, est, x0, y0, w, h, color):
    """Silhouette of a whole real tree (every node), to show what the forest is made of."""
    t = est.tree_
    L, R = t.children_left, t.children_right
    depth = max(est.get_depth(), 1)
    order = {}

    def leaves(n):
        if L[n] == -1:
            order[n] = len(order)
            return
        leaves(L[n])
        leaves(R[n])

    leaves(0)
    nleaf = max(len(order), 2)
    pos = {}

    def place(n, d):
        if L[n] == -1:
            x = order[n] / (nleaf - 1)
        else:
            x = (place(L[n], d + 1) + place(R[n], d + 1)) / 2
        pos[n] = (x0 + x * w, y0 + h - d / depth * h)
        return x

    place(0, 0)
    for n in pos:
        if L[n] != -1:
            for c in (L[n], R[n]):
                ax.plot([pos[n][0], pos[c][0]], [pos[n][1], pos[c][1]], color=color, lw=0.5, alpha=0.85, zorder=3)
    ax.scatter(*pos[0], s=18, color=color, zorder=4)


def draw_three_models(det, cfg: dict, path: Path) -> None:
    thr = cfg["thresholds"]
    acc = {"call_only": 0.832, "message_only": 0.760, "combined": 0.912}   # final test, Tabla 9 of the paper

    fig, ax = plt.subplots(figsize=(16, 9), dpi=200)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")
    ax.text(0.4, 8.55, "Dos bosques aleatorios, tres modelos", color=TEXT, fontsize=24, fontweight="bold", va="center")
    ax.text(0.4, 8.05, "Cada bosque tiene 300 árboles. La probabilidad de estafa es el promedio de lo que dicen sus 300 árboles.",
            color=MUTED, fontsize=13, va="center")

    rows = {"call": 6.0, "message": 2.6}
    names = {"call": ("LLAMADA", "Transcripción de la llamada"), "message": ("MENSAJE", "Texto y enlace del SMS")}
    pname = {"call": "p_llamada", "message": "p_mensaje"}
    for ch, y in rows.items():
        rf = det.forests_[ch]
        # input
        box(ax, 1.6, y, 2.7, 1.5, PANEL, MUTED)
        ax.text(1.6, y + 0.28, names[ch][0], color=TEXT, fontsize=17, fontweight="bold", ha="center", va="center")
        ax.text(1.6, y - 0.25, names[ch][1], color=MUTED, fontsize=10, ha="center", va="center")
        ax.annotate("", xy=(3.3, y), xytext=(2.95, y), arrowprops=dict(arrowstyle="-|>", color=LINE, lw=2, mutation_scale=18))
        # forest: silhouettes of the first real trees
        box(ax, 5.95, y, 5.2, 2.6, PANEL, BLUE)
        ax.text(5.95, y + 1.0, f"Bosque de {'llamadas' if ch == 'call' else 'mensajes'}  ·  {rf.n_estimators} árboles",
                color=TEXT, fontsize=14, fontweight="bold", ha="center", va="center")
        for i in range(4):
            mini_tree(ax, rf.estimators_[i], 3.6 + i * 1.05, y - 0.95, 0.85, 1.55, BLUE)
        ax.text(8.0, y - 0.2, "… ×300", color=MUTED, fontsize=13, ha="center", va="center")
        ax.annotate("", xy=(9.05, y), xytext=(8.6, y), arrowprops=dict(arrowstyle="-|>", color=LINE, lw=2, mutation_scale=18))
        ax.text(9.75, y + 0.25, pname[ch], color=BLUE, fontsize=15, fontweight="bold", ha="center", va="center")
        ax.text(9.75, y - 0.18, "(0 a 1)", color=MUTED, fontsize=11, ha="center", va="center")

    models = [
        ("1  Solo llamada", f"ESTAFA si  p_llamada ≥ {thr['call_only']:.2f}", acc["call_only"], 7.05, ["call"]),
        ("2  Solo mensaje", f"ESTAFA si  p_mensaje ≥ {thr['message_only']:.2f}", acc["message_only"], 1.55, ["message"]),
        ("3  Combinado (TOAD)", f"ESTAFA si  p_llamada ≥ {thr['combined'][0]:.2f}\n   O   p_mensaje ≥ {thr['combined'][1]:.2f}",
         acc["combined"], 4.3, ["call", "message"]),
    ]
    for title, rule, a, y, srcs in models:
        hl = title.startswith("3")
        h = 2.0 if hl else 1.55
        box(ax, 13.35, y, 4.6, h, PANEL, ORANGE if hl else MUTED, lw=2.6 if hl else 1.6)
        ax.text(11.25, y + h / 2 - 0.32, title, color=TEXT, fontsize=15, fontweight="bold", va="center")
        ax.text(11.25, y + (0.0 if hl else 0.02), rule, color=ORANGE if hl else TEXT, fontsize=13,
                fontweight="bold", va="center", linespacing=1.5)
        ax.text(11.25, y - h / 2 + 0.28, f"Aciertos en la prueba final: {a * 100:.1f} %", color=GREEN, fontsize=12, va="center")
        for ch in srcs:
            ax.annotate("", xy=(11.05, y + (0.25 if ch == "call" and hl else -0.25 if hl else 0)),
                        xytext=(10.55, rows[ch]),
                        arrowprops=dict(arrowstyle="-|>", color=ORANGE if hl else LINE, lw=1.8, mutation_scale=16,
                                        connectionstyle="arc3,rad=0"))
    ax.text(8, 0.35, "El modelo combinado no es un tercer bosque: usa los mismos dos bosques y marca el ataque como estafa "
                     "si la llamada O el mensaje lo es.", color=MUTED, fontsize=12.5, ha="center", va="center")
    fig.savefig(path, facecolor=BG, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    det = joblib.load(MODEL)
    cfg = json.loads(CONFIG.read_text())
    draw_tree(det, "call", "Un árbol real del bosque de LLAMADAS", OUT / "arbol_llamada.png")
    draw_tree(det, "message", "Un árbol real del bosque de MENSAJES", OUT / "arbol_mensaje.png")
    draw_three_models(det, cfg, OUT / "tres_modelos.png")
    print("saved:", *sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
