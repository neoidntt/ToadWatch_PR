"""The 4 ways to draw a Random Forest tree (plot_tree, graphviz, dtreeviz, supertree), applied to THIS project.

Following "4 Effective Ways to Visualize Random Forest" (Marchela & Niewinski, 2024, MLJAR), but instead of the iris
example it uses:
    - the two saved forests of the final model   outputs/models/final_detectors.joblib   (nothing is retrained)
    - the development data they were trained on   dev_table() -> data/interim/features_dev.parquet
    - each forest's own label: call_label for the call forest, msg_label for the message forest

Output: outputs/figures/visualizaciones_bosque/
    {llamada,mensaje}_1_plot_tree.png        sklearn plot_tree, first 3 levels (readable)
    {llamada,mensaje}_1_plot_tree_completo.png   the whole tree (all 12 levels) - to show how big it really is
    {llamada,mensaje}_2_graphviz.png         export_graphviz + Graphviz
    {llamada,mensaje}_3_dtreeviz.svg/.png    dtreeviz: histograms of the real data at each question
    {llamada,mensaje}_4_supertree.html       supertree: interactive (zoom, click to open branches)

Run:  python scripts/visualize_forest.py
Needs: scikit-learn==1.9.0 (the version the model was saved with), matplotlib, graphviz (program + python package),
       dtreeviz, supertree, pyarrow; cairosvg to turn the dtreeviz SVG into PNG.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import export_graphviz, plot_tree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from toadwatch.protocol import dev_table  # noqa: E402  (the project's own loader of the training data)

MODEL = ROOT / "outputs" / "models" / "final_detectors.joblib"
OUT = ROOT / "outputs" / "figures" / "visualizaciones_bosque"
TREE_INDEX = {"call": 0, "message": 55}      # same trees as scripts/make_tree_figures.py
DEPTH = 3                                    # levels shown in the readable versions (the real trees have 12)
CLASS_NAMES = ["Legítimo", "Estafa"]
LABEL = {"call": "call_label", "message": "msg_label"}
NAME = {"call": "llamada", "message": "mensaje"}

# Short Spanish names for the features (counts = how many times the words appear)
SPANISH = {
    "call_pin_request": "pide PIN/clave", "call_ssn_request": "pide seguro social",
    "call_card_account_number": "pide nº tarjeta/cuenta", "call_verify_confirm": "pide verificar/confirmar",
    "call_press_one": "«presione 1»", "call_urgent_words": "palabras urgentes", "call_threat_legal": "amenazas legales",
    "call_stay_on_line": "«no cuelgue»", "call_dont_tell": "«no le diga a nadie»", "call_claims_bank": "dice ser banco",
    "call_claims_government": "dice ser gobierno", "call_claims_company": "dice ser compañía",
    "call_payment_methods": "pago raro (tarjeta regalo)", "call_money_words": "palabras de dinero",
    "call_account_problem": "problema con su cuenta", "call_remote_access": "acceso remoto",
    "call_appointment_delivery": "citas/entregas", "call_polite_service": "frases de servicio al cliente",
    "call_urgency_density": "urgencia por 100 palabras", "call_has_url": "tiene enlace", "call_n_urls": "nº enlaces",
    "call_mentions_link": "menciona enlace", "call_spoken_url": "dicta dirección web", "call_url_https": "enlace HTTPS",
    "call_url_is_shortener": "enlace acortado", "call_url_suspicious_tld": "terminación rara",
    "call_url_lookalike_sim": "parecido a marca", "call_url_lookalike_typo": "imita marca con error",
    "call_url_brand_in_host": "marca en el sitio", "call_url_in_tranco": "sitio conocido (Tranco)",
    "call_url_has_ip": "enlace es IP", "call_url_subdomains": "subdominios", "call_secret_asks": "pide datos secretos",
    "msg_digit_ratio": "proporción de números", "msg_upper_ratio": "proporción de MAYÚSCULAS",
    "msg_n_urls": "nº enlaces", "msg_kw_urgent": "palabras urgentes", "msg_kw_credentials": "pide contraseña/datos",
    "msg_kw_money": "palabras de dinero", "msg_kw_click": "pide hacer clic", "msg_kw_toll_debt": "peajes/deudas",
    "msg_kw_delivery": "entregas/paquetes", "msg_has_url": "tiene enlace", "msg_url_length": "largo del enlace",
    "msg_host_length": "largo del sitio", "msg_n_dots": "puntos en el enlace", "msg_host_hyphens": "guiones en el sitio",
    "msg_host_digits": "números en el sitio", "msg_subdomains": "subdominios", "msg_has_ip": "enlace es IP",
    "msg_https": "usa HTTPS", "msg_has_at": "tiene «@»", "msg_is_shortener": "enlace acortado",
    "msg_suspicious_tld": "terminación rara", "msg_path_length": "largo después de «/»",
    "msg_query_params": "parámetros (?id=)", "msg_url_entropy": "enlace aleatorio (entropía)",
    "msg_url_digit_ratio": "números en el enlace", "msg_lookalike_sim": "parecido a marca",
    "msg_lookalike_typo": "imita marca con error", "msg_brand_in_host": "marca en el sitio",
    "msg_in_tranco": "sitio conocido (Tranco)", "msg_tranco_log_rank": "posición en Tranco (log)",
}


def spanish_text(txt: str) -> str:
    """sklearn writes its labels in English; translate them for the audience."""
    for en, es in (("samples = ", "muestras = "), ("value = ", "[legítimo, estafa] = "), ("class = ", "clase = "),
                   ("True", "Sí"), ("False", "No")):
        txt = txt.replace(en, es)
    return txt


def translate_axes(ax) -> None:
    for t in ax.texts:
        t.set_text(spanish_text(t.get_text()))


def screenshot(html: Path, png: Path) -> None:
    """Picture of the interactive supertree page (for the slides). Needs playwright; skipped if missing."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("  (install playwright to also get a PNG of the supertree page)")
        return
    with sync_playwright() as p:
        exe = Path("/opt/pw-browsers/chromium")                  # pre-installed browser, if this machine has one
        b = p.chromium.launch(executable_path=str(exe)) if exe.exists() else p.chromium.launch()
        page = b.new_page(viewport={"width": 1600, "height": 760}, device_scale_factor=2)
        page.goto(html.resolve().as_uri())
        page.wait_for_timeout(3000)
        page.screenshot(path=str(png))
        b.close()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    # ---- Prepare data: the saved model + the development data it was trained on ----
    det = joblib.load(MODEL)
    recs, X, _ = dev_table()

    for ch in ("call", "message"):
        rf = det.forests_[ch]                                   # RandomForestClassifier, 300 trees
        cols = det.cols_[ch]                                    # the features this forest reads
        X_train = X[cols]
        y_train = recs[LABEL[ch]].to_numpy()
        names = [SPANISH.get(c, c) for c in cols]
        i = TREE_INDEX[ch]
        tree = rf.estimators_[i]                                # one tree of the forest
        tag = NAME[ch]
        title = f"Árbol #{i + 1} de {rf.n_estimators} del bosque de {tag.upper()}S"

        # ---- 1. plot_tree (matplotlib) ----
        plt.figure(figsize=(22, 10))
        plot_tree(tree, feature_names=names, class_names=CLASS_NAMES, filled=True, rounded=True,
                  max_depth=DEPTH - 1, impurity=False, proportion=True, fontsize=11)
        translate_axes(plt.gca())
        plt.title(f"{title} · primeros {DEPTH} niveles de {tree.get_depth()}", fontsize=16)
        plt.savefig(OUT / f"{tag}_1_plot_tree.png", dpi=150, bbox_inches="tight")
        plt.close()

        plt.figure(figsize=(40, 14))
        plot_tree(tree, feature_names=names, class_names=CLASS_NAMES, filled=True, rounded=True, impurity=False)
        translate_axes(plt.gca())
        plt.title(f"{title} · completo ({tree.get_depth()} niveles, {tree.get_n_leaves()} hojas)", fontsize=22)
        plt.savefig(OUT / f"{tag}_1_plot_tree_completo.png", dpi=110, bbox_inches="tight")
        plt.close()

        # ---- 2. graphviz ----
        import graphviz
        dot = export_graphviz(tree, out_file=None, feature_names=names, class_names=CLASS_NAMES, filled=True,
                              rounded=True, special_characters=True, max_depth=DEPTH - 1, impurity=False,
                              proportion=True, label="root")
        dot = spanish_text(dot)
        dot = dot.replace("digraph Tree {", f'digraph Tree {{\nlabel="{title}"; labelloc=t; fontsize=20; '
                                            'fontname="helvetica"; dpi=200;', 1)
        graphviz.Source(dot).render(str(OUT / f"{tag}_2_graphviz"), format="png", cleanup=True)

        # ---- 3. dtreeviz ----
        import dtreeviz
        viz = dtreeviz.model(tree, X_train=X_train, y_train=y_train, feature_names=names,
                             target_name="Clase", class_names=CLASS_NAMES)   # one tree (newer dtreeviz)
        v = viz.view(depth_range_to_display=(0, DEPTH - 1), scale=1.4, fontname="DejaVu Sans",
                     title=f"{title} · primeros {DEPTH} niveles")
        svg = OUT / f"{tag}_3_dtreeviz.svg"
        v.save(str(svg))
        svg.with_suffix("").unlink(missing_ok=True)              # graphviz source file dtreeviz leaves behind
        try:
            import cairosvg
            cairosvg.svg2png(url=str(svg), write_to=str(svg.with_suffix(".png")), scale=2.5, background_color="white")
        except ImportError:
            print("  (install cairosvg to also get the dtreeviz PNG)")

        # ---- 4. supertree (interactive) ----
        from supertree import SuperTree
        st = SuperTree(rf, X_train, y_train, names, CLASS_NAMES)
        html = OUT / f"{tag}_4_supertree.html"
        st.save_html(str(html.with_suffix("")), which_tree=i)
        page = html.read_text(encoding="utf-8")
        if "charset" not in page[:500]:                          # without it the browser shows "â€¢" instead of "•"
            html.write_text('<meta charset="utf-8">\n' + page, encoding="utf-8")
        screenshot(html, html.with_suffix(".png"))

        print(f"{tag}: done")
    print("saved in", OUT)


if __name__ == "__main__":
    main()
