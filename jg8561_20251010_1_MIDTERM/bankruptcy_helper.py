import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import matplotlib as mpl

from matplotlib.colors import ListedColormap

from sklearn import datasets, neighbors, linear_model
from sklearn.model_selection import train_test_split

from sklearn.metrics import confusion_matrix

import functools
import itertools

from ipywidgets import interact, fixed

from sklearn.datasets import make_classification
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from sklearn import datasets
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import roc_curve
from sklearn.metrics import roc_auc_score

class Helper():
    def __init__(self):
        return
    def plot_attrs(self, df, attrs, attr_type="Cat", normalize=True, plot=True):
        num_attrs = len(attrs)
        ncols=2
        nrows = max(1,round(num_attrs/ncols))

        fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(ncols*4, num_attrs*2))

        # Make sure axes is an array (special case when num_attrs==1)
        if num_attrs == 1:
            axes =np.array( [ axes ])

        for i, attr in enumerate(attrs):
            if attr_type == "Cat":
                alpha_bar_chart = 0.55
                plot_data = df.loc[:, attr ].value_counts(normalize=normalize).sort_index()

                args = { "kind":"bar" } #, "alpha":alpha_bar_chart}
                kind="bar"
            else:
                plot_data = df.loc[:, [attr] ]

                args = { "kind":"hist"}
                if normalize:
                    args["density"] = True
                kind="hist"

            if plot:
                ax = axes.flatten()[i]
                _ = plot_data.plot(title=attr, ax=ax, **args)
                if normalize:
                    ylabel = "Fraction"
                else:
                    ylabel = "Count"
            
                ax.set_ylabel(ylabel)
            else:
                print(attr + "\n")
                print(plot_data)
                print("\n")


            fig.tight_layout()
    def plot_cond(self, df, var, conds, ax, normalize=True):
        plot_data = df.copy()
        title_array = []

        for cond, val in conds.items():
            title_array.append( "{c}={v}".format(c=cond, v=val))
            plot_data = plot_data.loc[ plot_data.loc[:, cond] == val, : ]

            args = { "kind": "bar"}


        plot_data = plot_data.loc[:, var ]

        title = ", \n".join(title_array)
        title = "Prob({v} | {t})".format(v=var, t=title)
        plot_data.value_counts(normalize=normalize).sort_index().plot(title=title, ax=ax, **args)

    def plot_conds(self, df, specs, share_y=None, normalize=True):
        num_specs = len(specs)
        ncols=3
        nrows = max(1,round(.4999 + num_specs/ncols))

        args = {}
        if share_y is not None:
            args["sharey"] = share_y
            
        fig, axes = plt.subplots(nrows=nrows, ncols=ncols,
                                 figsize=(ncols*4,
                                          min(8, num_specs*1.5)
                                          ),
                                 **args
                                 )

        # Make sure axes is an array (special case when num_attrs==1)
        if num_specs == 1:
            axes =np.array( [ axes ])

        for i, spec in enumerate(specs):
            if spec is None:
                continue
            (var, conds) = spec
            self.plot_cond(df, var, conds, ax=axes.flatten()[i], normalize=normalize)

        fig.tight_layout()

        return fig, axes
