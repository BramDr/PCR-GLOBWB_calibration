import pathlib as pl

import pandas as pd
import plotnine as pn

from figures.utils.replace_column_names import (
    replace_column_names,
    function_names,
)

evaluate_dir = pl.Path("../../evaluate/setup/transfer/saves")
out_dir = pl.Path("saves")
subset = "test"
dataset = "output"

evaluate_subset_dir = evaluate_dir / subset
evaluate_functions_dir = evaluate_subset_dir / "functions"

functions = evaluate_functions_dir.iterdir()
functions = [d.name for d in functions if d.is_dir()]
functions = sorted(functions)

ggplts = []

function = functions[0]
for function in functions:
    print(f"function: {function}")

    function_name = function_names[function]

    evaluate_function_dir = evaluate_functions_dir / function
    evaluate_dataset_dir = evaluate_function_dir / dataset

    histogram_files = evaluate_dataset_dir.glob("*_hi.csv")
    histogram_files = sorted(histogram_files)

    histograms = {}
    for histogram_file in histogram_files:
        feature = histogram_file.stem.replace("_hi", "")
        histogram = pd.read_csv(histogram_file)
        histogram = histogram.set_index("sample")
        histograms[feature] = histogram
    histogram = pd.concat(histograms, axis=0, names=["feature", "sample"])
    histogram = histogram.reset_index()

    histogram = replace_column_names(histogram)

    ggplt = pn.ggplot(data=histogram)
    ggplt += pn.geom_histogram(
        mapping=pn.aes(x="value", y=pn.after_stat("count")),
        bins=32,
    )
    ggplt += pn.scale_y_log10(name="count (#)")
    # ggplt += pn.scale_y_continuous(name="count (#)")
    ggplt += pn.facet_wrap("~feature", scales="free_x")
    # ggplt += pn.ggtitle(
    #     f"Parameter distribution for transfer function form {function_name}"
    # )
    ggplt += pn.theme(
        panel_background=pn.element_blank(),
        panel_grid_major=pn.element_blank(),
        panel_grid_minor=pn.element_blank(),
        figure_size=(8, 5),
    )
    ggplts.append(ggplt)

plot_out = out_dir / "distribution.pdf"
plot_out.parent.mkdir(parents=True, exist_ok=True)
pn.save_as_pdf_pages(ggplts, plot_out)
