"""K means séquentiel et streaming (projet Big Data, M2 MLSD)."""

import logging

from .kmeans import generer, lire_points, kmeans_sequentiel, kmeans_sequentiel_fichier, flux_derive, KMeansStreaming

__version__ = "1.0.0"

logging.getLogger(__name__).addHandler(logging.NullHandler())
