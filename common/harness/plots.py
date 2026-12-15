"""Three plots, one style. Each function saves a PNG and returns the matplotlib figure."""
import matplotlib.pyplot as plt

STYLE = {"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False,
         "axes.grid": True, "grid.alpha": 0.3, "font.size": 10}


def cliff(points, path, title="Quality vs bits"):
    """points: dicts with "label", "bpw" (bits per weight), "accuracy", "lo", "hi" and optionally
    "group" (e.g. the quantization method). Each group is drawn as its own line."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7, 4))
        groups = []
        for p in points:
            if p.get("group") not in groups:
                groups.append(p.get("group"))
        for i, g in enumerate(groups):
            pts = sorted((p for p in points if p.get("group") == g), key=lambda p: p["bpw"])
            err = [[p["accuracy"] - p["lo"] for p in pts], [p["hi"] - p["accuracy"] for p in pts]]
            ax.errorbar([p["bpw"] for p in pts], [p["accuracy"] for p in pts], yerr=err, fmt="o-",
                        capsize=3, color=f"C{i}", label=g)
            for j, p in enumerate(pts):
                ax.annotate(p["label"], (p["bpw"], p["accuracy"]), textcoords="offset points",
                            xytext=(5, -13 if j % 2 else 6), fontsize=7, color=f"C{i}")
        ax.set_xlabel("bits per weight (from file size, so scales and the embedding are included)")
        ax.set_ylabel("accuracy (95% CI)")
        ax.set_ylim(0, 1)
        ax.set_title(title)
        if any(g is not None for g in groups):
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(path)
    return fig


def curves(lines, path, title="", ylabel="accuracy", logx=True):
    """lines: {label: (ks, values)} or {label: (ks, values, style)}."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7, 4))
        for label, spec in lines.items():
            ks, vals = spec[0], spec[1]
            ax.plot(ks, vals, spec[2] if len(spec) > 2 else "o-", label=label)
        if logx:
            ax.set_xscale("log", base=2)
        ax.set_xlabel("k (samples per problem)")
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 1)
        ax.set_title(title)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(path)
    return fig


def frontier(points, front, path, xlabel, title=""):
    """points and front: dicts with "label", "cost", "accuracy", optionally "group" (colour) and
    "short" (the text written next to frontier points). The front is drawn as a step line."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7, 4))
        groups = sorted({p["group"] for p in points if "group" in p}) or [None]
        for i, g in enumerate(groups):
            sel = [p for p in points if p.get("group") == g]
            ax.scatter([p["cost"] for p in sel], [p["accuracy"] for p in sel], s=18, color=f"C{i}",
                       label=g, alpha=0.8)
        ax.step([p["cost"] for p in front], [p["accuracy"] for p in front], where="post", color="k",
                lw=1, label="frontier")
        for p in front:
            ax.annotate(p.get("short", p["label"]), (p["cost"], p["accuracy"]), textcoords="offset points",
                        xytext=(3, 4), fontsize=7, color="0.3")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("accuracy")
        ax.set_ylim(0, 1)
        ax.set_title(title)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(path)
    return fig
