"""Image source records for the training run."""
from .io import digest, save
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def figure(out, fig, name, inputs, selection, weighting, **params):
    p = out / "figures" / (name + ".png")
    p.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(p, dpi=125, bbox_inches="tight")
    plt.close(fig)
    save(p.with_suffix(".json"), dict(sources={i.relative_to(out).as_posix(): digest(i) for i in inputs},
         selection=selection, weighting=weighting, parameters=params, image=digest(p)))
