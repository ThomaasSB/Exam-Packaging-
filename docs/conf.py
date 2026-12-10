import os
import sys

sys.path.insert(0, os.path.abspath("../src"))

project = "kmeans-bigdata"
author = "Thomas BELAID"
extensions = ["sphinx.ext.autodoc"]
autodoc_inherit_docstrings = False
