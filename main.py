# NLP Comparison Dashboard
# Reads results_tfidf.json and results_w2v.json saved by your notebooks.
# No retraining — just displays your notebook outputs.

import sys, os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QTabWidget, QFrame, QScrollArea,
    QGroupBox, QStatusBar, QMessageBox, QSizePolicy
)
from PyQt5.QtCore import Qt

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "Simple Logestics")
TFIDF_JSON = os.path.join(DATA_DIR, "results_tfidf.json")
W2V_JSON   = os.path.join(DATA_DIR, "results_w2v.json")

# ── Palette ────────────────────────────────────────────────────────────────────
DARK_BG        = "#0f1117"
PANEL_BG       = "#1a1d27"
CARD_BG        = "#21253a"
ACCENT_TFIDF   = "#6c63ff"
ACCENT_W2V     = "#ff6584"
ACCENT_BOTH    = "#43e97b"
TEXT_PRIMARY   = "#e8eaf6"
TEXT_SECONDARY = "#9fa8da"
BORDER         = "#2d3250"
SUCCESS        = "#43e97b"
WARNING        = "#ffba00"

STYLE = f"""
QMainWindow, QWidget {{
    background-color: {DARK_BG};
    color: {TEXT_PRIMARY};
    font-family: 'Segoe UI', sans-serif;
}}
QTabWidget::pane {{
    border: 1px solid {BORDER};
    background-color: {PANEL_BG};
    border-radius: 8px;
}}
QTabBar::tab {{
    background-color: {CARD_BG};
    color: {TEXT_SECONDARY};
    padding: 9px 22px;
    border-radius: 6px 6px 0 0;
    margin-right: 2px;
    font-size: 12px;
    font-weight: 600;
}}
QTabBar::tab:selected {{ background-color: {ACCENT_TFIDF}; color: white; }}
QPushButton {{
    background-color: {ACCENT_TFIDF};
    color: white; border: none;
    border-radius: 8px;
    padding: 10px 28px;
    font-size: 13px; font-weight: 700;
}}
QPushButton:hover    {{ background-color: #7c74ff; }}
QPushButton:disabled {{ background-color: #2d3250; color: #555; }}
QGroupBox {{
    border: 1px solid {BORDER}; border-radius: 10px;
    margin-top: 14px; padding: 12px;
    background-color: {CARD_BG};
    font-size: 13px; font-weight: 600; color: {TEXT_SECONDARY};
}}
QGroupBox::title {{ subcontrol-origin: margin; left: 12px; padding: 0 6px; }}
QScrollArea  {{ border: none; background-color: transparent; }}
QStatusBar   {{
    background-color: {PANEL_BG}; color: {TEXT_SECONDARY};
    font-size: 12px; padding: 2px 8px;
}}
"""

# ══════════════════════════════════════════════════════════════════════════════
#  Helpers
# ══════════════════════════════════════════════════════════════════════════════
class MplCanvas(FigureCanvas):
    def __init__(self, fig):
        super().__init__(fig)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)


class MetricCard(QFrame):
    def __init__(self, label, value, color):
        super().__init__()
        self.setStyleSheet(f"""
            QFrame {{
                background-color: {CARD_BG};
                border: 1px solid {color};
                border-radius: 10px;
            }}
        """)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(4)
        v = QLabel(value)
        v.setAlignment(Qt.AlignCenter)
        v.setStyleSheet(f"font-size:26px;font-weight:800;color:{color};"
                        f"background:transparent;border:none;")
        l = QLabel(label)
        l.setAlignment(Qt.AlignCenter)
        l.setStyleSheet(f"font-size:11px;color:{TEXT_SECONDARY};font-weight:600;"
                        f"background:transparent;border:none;")
        lay.addWidget(v)
        lay.addWidget(l)


def _clear(layout):
    while layout.count():
        item = layout.takeAt(0)
        w = item.widget()
        if w:
            w.setParent(None)


# ══════════════════════════════════════════════════════════════════════════════
#  Model Panel
# ══════════════════════════════════════════════════════════════════════════════
class ModelPanel(QWidget):
    def __init__(self, title, accent):
        super().__init__()
        self.accent = accent
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(14)

        # title strip
        strip = QFrame()
        strip.setStyleSheet(f"border-left:4px solid {accent};background:transparent;")
        sl = QHBoxLayout(strip)
        sl.setContentsMargins(10, 4, 4, 4)
        t = QLabel(title)
        t.setStyleSheet(f"font-size:15px;font-weight:800;color:{accent};"
                        f"background:transparent;border:none;")
        sl.addWidget(t); sl.addStretch()
        root.addWidget(strip)

        # metric cards row
        self.cards_frame = QFrame()
        self.cards_lay   = QHBoxLayout(self.cards_frame)
        self.cards_lay.setSpacing(10)
        root.addWidget(self.cards_frame)

        # charts row
        row = QHBoxLayout(); row.setSpacing(14)

        self.cm_group = QGroupBox("Confusion Matrix")
        self.cm_group.setStyleSheet(
            f"QGroupBox{{border-color:{accent}66;}}"
            f"QGroupBox::title{{color:{accent};}}")
        self.cm_lay = QVBoxLayout(self.cm_group)
        self._ph(self.cm_lay, "Waiting for results...")
        row.addWidget(self.cm_group, 55)

        self.rep_group = QGroupBox("Classification Report — Per-Class Metrics")
        self.rep_group.setStyleSheet(
            f"QGroupBox{{border-color:{accent}66;}}"
            f"QGroupBox::title{{color:{accent};}}")
        self.rep_lay = QVBoxLayout(self.rep_group)
        self._ph(self.rep_lay, "Waiting for results...")
        row.addWidget(self.rep_group, 45)

        root.addLayout(row)
        root.addStretch()

    def _ph(self, lay, msg):
        lbl = QLabel(msg)
        lbl.setAlignment(Qt.AlignCenter)
        lbl.setStyleSheet(f"color:{TEXT_SECONDARY};font-size:13px;")
        lay.addWidget(lbl)

    def update_results(self, data):
        report = data["report"]
        cm     = np.array(data["cm"])

        # metric cards
        _clear(self.cards_lay)
        for lbl, val, col in [
            ("Accuracy",  f"{data['accuracy']:.4f}",  SUCCESS),
            ("Precision", f"{data['precision']:.4f}", self.accent),
            ("Recall",    f"{data['recall']:.4f}",    WARNING),
            ("F1-Score",  f"{data['f1']:.4f}",        ACCENT_BOTH),
        ]:
            self.cards_lay.addWidget(MetricCard(lbl, val, col))

        # confusion matrix
        _clear(self.cm_lay)
        fig = Figure(figsize=(4.4, 3.8), facecolor=CARD_BG)
        ax  = fig.add_subplot(111)
        ax.set_facecolor(PANEL_BG)
        ax.imshow(cm, cmap="Blues")
        lbls = ["Fake", "True"]
        ax.set_xticks([0,1]); ax.set_xticklabels(lbls, color=TEXT_PRIMARY,
                                                  fontsize=11, fontweight='bold')
        ax.set_yticks([0,1]); ax.set_yticklabels(lbls, color=TEXT_PRIMARY,
                                                  fontsize=11, fontweight='bold',
                                                  rotation=90, va='center')
        ax.set_xlabel("Predicted", color=TEXT_SECONDARY, fontsize=11)
        ax.set_ylabel("Actual",    color=TEXT_SECONDARY, fontsize=11)
        ax.tick_params(colors=TEXT_SECONDARY)
        for sp in ax.spines.values():
            sp.set_edgecolor(BORDER)

        bc = {(0,0):"#ff6584", (1,1):"#43e97b",
              (0,1):"#ffba00", (1,0):"#ffba00"}
        total = cm.sum()
        for i in range(2):
            for j in range(2):
                pct = cm[i,j] / total * 100
                tc  = "white" if cm[i,j] > cm.max()/2 else TEXT_PRIMARY
                ax.text(j, i, f"{cm[i,j]:,}\n({pct:.1f}%)",
                        ha='center', va='center',
                        fontsize=12, fontweight='bold', color=tc)
                rect = mpatches.Rectangle((j-.5,i-.5), 1, 1,
                                          linewidth=2.5,
                                          edgecolor=bc[(i,j)],
                                          facecolor='none')
                ax.add_patch(rect)

        ax.legend(
            handles=[
                mpatches.Patch(facecolor='none', edgecolor='#43e97b',
                               linewidth=2, label='TP / TN (correct)'),
                mpatches.Patch(facecolor='none', edgecolor='#ffba00',
                               linewidth=2, label='FP / FN (error)'),
            ],
            loc='upper center', bbox_to_anchor=(0.5, -0.18),
            framealpha=0, labelcolor=TEXT_PRIMARY, fontsize=9, ncol=2
        )
        ax.set_title("Confusion Matrix", color=TEXT_PRIMARY,
                     fontsize=12, fontweight='bold', pad=8)
        fig.tight_layout(pad=1.4)
        self.cm_lay.addWidget(MplCanvas(fig))

        # classification report bar chart
        _clear(self.rep_lay)
        classes  = ["fake", "true"]
        metrics  = ["precision", "recall", "f1-score"]
        m_labels = ["Precision", "Recall", "F1"]
        m_colors = [self.accent, WARNING, ACCENT_BOTH]
        x = np.arange(len(classes))
        w = 0.26

        fig2 = Figure(figsize=(4.4, 3.8), facecolor=CARD_BG)
        ax2  = fig2.add_subplot(111)
        ax2.set_facecolor(PANEL_BG)

        for idx, (m, lbl, col) in enumerate(zip(metrics, m_labels, m_colors)):
            vals = [report[cls][m] for cls in classes]
            bars = ax2.bar(x + idx*w, vals, w, label=lbl,
                           color=col, alpha=0.88, zorder=3)
            for bar in bars:
                h = bar.get_height()
                ax2.text(bar.get_x()+bar.get_width()/2, h+0.008,
                         f"{h:.3f}", ha='center', va='bottom',
                         fontsize=8, color=TEXT_PRIMARY, fontweight='600')

        ax2.set_xticks(x + w)
        ax2.set_xticklabels([c.capitalize() for c in classes],
                            color=TEXT_PRIMARY, fontsize=11, fontweight='bold')
        ax2.set_ylim(0, 1.18)
        ax2.tick_params(colors=TEXT_SECONDARY)
        ax2.yaxis.set_tick_params(labelcolor=TEXT_SECONDARY)
        for sp in ['bottom','left']:
            ax2.spines[sp].set_color(BORDER)
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        ax2.grid(axis='y', color=BORDER, linestyle='--', alpha=0.5, zorder=0)
        ax2.legend(framealpha=0, labelcolor=TEXT_PRIMARY, fontsize=9)
        ax2.set_title("Per-Class Metrics", color=TEXT_PRIMARY,
                      fontsize=12, fontweight='bold', pad=8)
        fig2.tight_layout(pad=1.4)
        self.rep_lay.addWidget(MplCanvas(fig2))


# ══════════════════════════════════════════════════════════════════════════════
#  Compare Tab
# ══════════════════════════════════════════════════════════════════════════════
class CompareTab(QWidget):
    def __init__(self):
        super().__init__()
        self.root = QVBoxLayout(self)
        self.root.setContentsMargins(16, 16, 16, 16)
        self.root.setSpacing(14)
        lbl = QLabel("Load results from both notebooks to see the comparison")
        lbl.setAlignment(Qt.AlignCenter)
        lbl.setStyleSheet(f"color:{TEXT_SECONDARY};font-size:14px;")
        self.root.addWidget(lbl)

    def update_comparison(self, d_tf, d_w2):
        _clear(self.root)

        labels     = ["Accuracy", "Precision", "Recall", "F1-Score"]
        tfidf_vals = [d_tf['accuracy'], d_tf['precision'],
                      d_tf['recall'],  d_tf['f1']]
        w2v_vals   = [d_w2['accuracy'], d_w2['precision'],
                      d_w2['recall'],   d_w2['f1']]

        fig = Figure(figsize=(10, 4.8), facecolor=DARK_BG)
        fig.suptitle("Model Comparison  —  TF-IDF  vs  Word2Vec",
                     color=TEXT_PRIMARY, fontsize=13, fontweight='bold', y=0.97)

        # grouped bar chart
        ax1 = fig.add_subplot(121)
        ax1.set_facecolor(PANEL_BG)
        x = np.arange(len(labels))
        w = 0.35
        b1 = ax1.bar(x-w/2, tfidf_vals, w, color=ACCENT_TFIDF,
                     label="TF-IDF", alpha=0.9, zorder=3)
        b2 = ax1.bar(x+w/2, w2v_vals, w, color=ACCENT_W2V,
                     label="Word2Vec", alpha=0.9, zorder=3)
        for bar in list(b1)+list(b2):
            h = bar.get_height()
            ax1.text(bar.get_x()+bar.get_width()/2, h+0.004,
                     f"{h:.4f}", ha='center', va='bottom',
                     fontsize=7.5, color=TEXT_PRIMARY, fontweight='700')
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, color=TEXT_PRIMARY, fontsize=10)
        ax1.set_ylim(0, 1.15)
        ax1.tick_params(colors=TEXT_SECONDARY)
        ax1.yaxis.set_tick_params(labelcolor=TEXT_SECONDARY)
        for sp in ['bottom','left']:
            ax1.spines[sp].set_color(BORDER)
        ax1.spines['top'].set_visible(False)
        ax1.spines['right'].set_visible(False)
        ax1.grid(axis='y', color=BORDER, linestyle='--', alpha=0.4, zorder=0)
        ax1.legend(framealpha=0, labelcolor=TEXT_PRIMARY)
        ax1.set_title("Metric Comparison", color=TEXT_PRIMARY,
                      fontsize=11, fontweight='bold')

        # radar chart
        ax2 = fig.add_subplot(122, polar=True)
        ax2.set_facecolor(PANEL_BG)
        N      = len(labels)
        angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
        angles += angles[:1]
        tv = tfidf_vals + tfidf_vals[:1]
        wv = w2v_vals   + w2v_vals[:1]
        ax2.plot(angles, tv, color=ACCENT_TFIDF, linewidth=2)
        ax2.fill(angles, tv, color=ACCENT_TFIDF, alpha=0.22)
        ax2.plot(angles, wv, color=ACCENT_W2V,   linewidth=2)
        ax2.fill(angles, wv, color=ACCENT_W2V,   alpha=0.22)
        ax2.set_xticks(angles[:-1])
        ax2.set_xticklabels(labels, color=TEXT_PRIMARY, fontsize=10)
        ax2.set_ylim(0, 1)
        ax2.tick_params(colors=TEXT_SECONDARY)
        ax2.spines['polar'].set_color(BORDER)
        ax2.yaxis.set_tick_params(labelcolor=TEXT_SECONDARY)
        p1 = mpatches.Patch(color=ACCENT_TFIDF, label="TF-IDF",   alpha=0.8)
        p2 = mpatches.Patch(color=ACCENT_W2V,   label="Word2Vec", alpha=0.8)
        ax2.legend(handles=[p1,p2], loc='upper right', framealpha=0,
                   labelcolor=TEXT_PRIMARY, bbox_to_anchor=(1.28, 1.12))
        ax2.set_title("Radar Overview", color=TEXT_PRIMARY,
                      fontsize=11, fontweight='bold', pad=16)

        fig.tight_layout(rect=[0, 0, 1, 0.94])
        self.root.addWidget(MplCanvas(fig))

        # winner banner
        winner = "TF-IDF" if tfidf_vals[3] >= w2v_vals[3] else "Word2Vec"
        color  = ACCENT_TFIDF if winner == "TF-IDF" else ACCENT_W2V
        diff   = abs(tfidf_vals[3] - w2v_vals[3])
        banner = QLabel(f"🏆   {winner} wins  —  F1-Score margin: {diff:.4f}")
        banner.setAlignment(Qt.AlignCenter)
        banner.setStyleSheet(f"""
            QLabel {{
                background-color: {color}22;
                border: 1.5px solid {color};
                border-radius: 10px;
                color: {color};
                font-size: 15px;
                font-weight: 700;
                padding: 12px;
            }}
        """)
        self.root.addWidget(banner)


# ══════════════════════════════════════════════════════════════════════════════
#  Main Window
# ══════════════════════════════════════════════════════════════════════════════
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("NLP Dashboard — TF-IDF vs Word2Vec")
        self.setMinimumSize(1200, 860)
        self.setStyleSheet(STYLE)
        self._build_ui()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(20, 16, 20, 10)
        root.setSpacing(12)

        # header
        hero = QLabel("NLP Comparison Dashboard")
        hero.setStyleSheet(f"font-size:20px;font-weight:800;color:{TEXT_PRIMARY};")
        sub  = QLabel(
            "Fake News Detection  •  "
            "Results loaded from your notebook JSON outputs  •  "
            "No retraining"
        )
        sub.setStyleSheet(f"font-size:11px;color:{TEXT_SECONDARY};")
        root.addWidget(hero)
        root.addWidget(sub)

        # status box
        info_box = QGroupBox("Notebook Results")
        info_lay = QHBoxLayout(info_box)

        tf_ok  = os.path.exists(TFIDF_JSON)
        w2v_ok = os.path.exists(W2V_JSON)

        self.status_lbl = QLabel(self._status_text(tf_ok, w2v_ok))
        self.status_lbl.setStyleSheet(
            f"color:{ SUCCESS if (tf_ok and w2v_ok) else WARNING };font-size:12px;"
        )

        self.load_btn = QPushButton("↻   Load Results")
        self.load_btn.setFixedWidth(200)
        self.load_btn.clicked.connect(self._load)

        info_lay.addWidget(self.status_lbl)
        info_lay.addStretch()
        info_lay.addWidget(self.load_btn)
        root.addWidget(info_box)

        # tabs
        self.tabs = QTabWidget()
        self.panel_tf = ModelPanel("TF-IDF  +  Logistic Regression",  ACCENT_TFIDF)
        self.panel_w2 = ModelPanel("Word2Vec  +  Logistic Regression", ACCENT_W2V)
        self.cmp_tab  = CompareTab()

        def scroll(w):
            s = QScrollArea()
            s.setWidget(w)
            s.setWidgetResizable(True)
            return s

        self.tabs.addTab(scroll(self.panel_tf), "  TF-IDF  ")
        self.tabs.addTab(scroll(self.panel_w2), "  Word2Vec  ")
        self.tabs.addTab(scroll(self.cmp_tab),  "  ⚖  Compare  ")
        root.addWidget(self.tabs, 1)

        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("Ready  —  click 'Load Results' to display your notebook outputs")

        # auto-load if both files already exist
        if tf_ok and w2v_ok:
            self._load()

    def _status_text(self, tf_ok, w2v_ok):
        tf_str  = f"{'✓' if tf_ok  else '✗'}  results_tfidf.json"
        w2v_str = f"{'✓' if w2v_ok else '✗'}  results_w2v.json"
        return f"{tf_str}     {w2v_str}     —     {DATA_DIR}"

    def _load(self):
        errors = []

        if not os.path.exists(TFIDF_JSON):
            errors.append(f"Missing: {TFIDF_JSON}")
        if not os.path.exists(W2V_JSON):
            errors.append(f"Missing: {W2V_JSON}")

        if errors:
            QMessageBox.warning(
                self, "Files Not Found",
                "Could not find JSON result files.\n\n"
                "Please add this cell at the END of each notebook and run it:\n\n"
                "── TF-IDF && W2Vec notebook ──\n"
                "import json, numpy as np\n"
                "from sklearn.metrics import confusion_matrix, classification_report\n"
                "results = {\n"
                "    'accuracy':  float(lg.score(X_test, Y_test)),\n"
                "    'precision': float(classification_report(Y_test, y_pred, output_dict=True)['weighted avg']['precision']),\n"
                "    'recall':    float(classification_report(Y_test, y_pred, output_dict=True)['weighted avg']['recall']),\n"
                "    'f1':        float(classification_report(Y_test, y_pred, output_dict=True)['weighted avg']['f1-score']),\n"
                "    'cm':        confusion_matrix(Y_test, y_pred, labels=['fake','true']).tolist(),\n"
                "    'report':    classification_report(Y_test, y_pred, output_dict=True)\n"
                "}\n"
                "with open(r'" + TFIDF_JSON + "', 'w') as f:\n"
                "    json.dump(results, f)\n\n"
                "── Word2Vec notebook ──\n"
                "(same code, save to results_w2v.json)\n\n"
                + "\n".join(errors)
            )
            self.statusBar().showMessage("JSON files not found — see instructions")
            return

        try:
            with open(TFIDF_JSON) as f:
                d_tf = json.load(f)
            with open(W2V_JSON) as f:
                d_w2 = json.load(f)

            self.panel_tf.update_results(d_tf)
            self.panel_w2.update_results(d_w2)
            self.cmp_tab.update_comparison(d_tf, d_w2)
            self.tabs.setCurrentIndex(2)

            tf_ok  = os.path.exists(TFIDF_JSON)
            w2v_ok = os.path.exists(W2V_JSON)
            self.status_lbl.setText(self._status_text(tf_ok, w2v_ok))
            self.status_lbl.setStyleSheet(f"color:{SUCCESS};font-size:12px;")
            self.statusBar().showMessage("Results loaded successfully ✓")

        except Exception as e:
            QMessageBox.critical(self, "Load Error", str(e))
            self.statusBar().showMessage("Error loading results")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())
