"""
Import the food expenditure dataset.  Plot annual food expenditure on
x-axis and household income on y-axis.  Use qqline to add regression line
into the plot.
"""

import matplotlib.pyplot as plt

import statsmodels.api as sm
from statsmodels.graphics.gofplots import qqline

foodexp = sm.datasets.engel.load()
x = foodexp.data["foodexp"]
y = foodexp.data["income"]
ax = plt.subplot(111)
plt.scatter(x, y)
ax.set_xlabel("foodexp")
ax.set_ylabel("income")
qqline(ax, "r", x, y)
plt.show()
