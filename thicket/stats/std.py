# Copyright 2022 Lawrence Livermore National Security, LLC and other
# Thicket Project Developers. See the top-level LICENSE file for details.
#
# SPDX-License-Identifier: MIT

import numpy as np

from ..utils import verify_thicket_structures
from .stats_utils import cache_stats_op


@cache_stats_op
def std(thicket, columns=None, ddof=1):
    """Calculate the standard deviation for each node in the performance data table.

    Designed to take in a thicket, and append one or more columns to the aggregated
    statistics table for the standard deviation calculation for each node.

    Standard deviation describes how dispersed the data is in relation to the mean.

    Arguments:
        thicket (thicket): Thicket object
        columns (list): List of hardware/timing metrics to perform standard deviation
            calculation on. Note, if using a columnar_joined thicket a list of tuples
            must be passed in with the format (column index, column name).
        ddof (int): Delta degrees of freedom. The divisor used in the calculation is
            N - ddof, where N is the number of profiles for a node. Defaults to 1,
            the sample standard deviation, which is NaN for nodes with a single profile. Use
            ddof=0 for the population standard deviation, which is 0 for a single profile.

    Returns:
        (list): returns a list of output statsframe column names
    """
    if columns is None:
        raise ValueError(
            "To see a list of valid columns, run 'Thicket.performance_cols'."
        )

    if isinstance(ddof, bool) or not isinstance(ddof, (int, np.integer)) or ddof < 0:
        raise ValueError(f"ddof must be a non-negative integer, got {ddof!r}.")

    verify_thicket_structures(thicket.dataframe, index=["node"], columns=columns)

    output_column_names = []

    # thicket object without columnar index
    if thicket.dataframe.columns.nlevels == 1:
        df = (
            thicket.dataframe[columns]
            .reset_index()
            .groupby("node")
            .agg("std", ddof=ddof)
        )
        for column in columns:
            output_column_names.append(column + "_std")
            thicket.statsframe.dataframe[column + "_std"] = df[column]
            # check to see if exclusive metric
            if column in thicket.exc_metrics:
                thicket.statsframe.exc_metrics.append(column + "_std")
            # check to see if inclusive metric
            else:
                thicket.statsframe.inc_metrics.append(column + "_std")
    # columnar joined thicket object
    else:
        df = (
            thicket.dataframe[columns]
            .reset_index(level=1)
            .groupby("node")
            .agg("std", ddof=ddof)
        )
        for idx, column in columns:
            output_column_names.append((idx, column + "_std"))
            thicket.statsframe.dataframe[(idx, column + "_std")] = df[(idx, column)]
            # check to see if exclusive metric
            if (idx, column) in thicket.exc_metrics:
                thicket.statsframe.exc_metrics.append((idx, column + "_std"))
            # check to see if inclusive metric
            else:
                thicket.statsframe.inc_metrics.append((idx, column + "_std"))

        # sort columns in index
        thicket.statsframe.dataframe = thicket.statsframe.dataframe.sort_index(axis=1)

    return output_column_names
