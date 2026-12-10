"""K means séquentiel (partie A) et k means streaming (partie B) du projet Big Data."""

import csv
import logging

import numpy as np
from sklearn.cluster import KMeans

logger = logging.getLogger(__name__)


def generer(chemin, n_par_classe=100, centres=((5, 5), (10, 10)), ecart=1.0, seed=0):
    """Crée un CSV de points gaussiens autour de chaque centre, mélangés."""
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(c, ecart, size=(n_par_classe, len(c))) for c in centres])
    y = np.repeat(np.arange(len(centres)), n_par_classe)
    ordre = rng.permutation(len(y))
    with open(chemin, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x" + str(j + 1) for j in range(X.shape[1])] + ["classe"])
        for i in ordre:
            w.writerow([round(v, 5) for v in X[i]] + [y[i]])
    logger.info("%d points écrits dans %s", len(y), chemin)
    return len(y)


def lire_points(chemin):
    """Lit le CSV ligne par ligne avec yield, un seul point en mémoire à la fois."""
    with open(chemin) as f:
        lecteur = csv.reader(f)
        next(lecteur)
        for ligne in lecteur:
            yield tuple(float(v) for v in ligne[:-1]), int(ligne[-1])


def kmeans_sequentiel(points, k, centres, effectifs):
    """K means séquentiel, les k premiers points sont les centres puis chaque point déplace le centre le plus proche.

    >>> centres, effectifs = [], []
    >>> points = [((0.0,), 0), ((10.0,), 1), ((2.0,), 0), ((12.0,), 1)]
    >>> [j for _, _, j in kmeans_sequentiel(points, 2, centres, effectifs)]
    [0, 1, 0, 1]
    >>> centres, effectifs
    ([[1.0], [11.0]], [2, 2])
    """
    for x, classe in points:
        if len(centres) < k:
            centres.append(list(x))
            effectifs.append(1)
            j = len(centres) - 1
        else:
            d = [sum((a - b) ** 2 for a, b in zip(x, c)) for c in centres]
            j = d.index(min(d))
            effectifs[j] += 1
            centres[j] = [c + (a - c) / effectifs[j] for a, c in zip(x, centres[j])]
        yield x, classe, j


def kmeans_sequentiel_fichier(chemin, k, sortie):
    """Applique le k means séquentiel à un CSV et écrit le cluster de chaque point dans sortie."""
    centres, effectifs = [], []
    with open(chemin) as f:
        entete = f.readline().strip().split(",")[:-1]
    with open(sortie, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(entete + ["classe", "cluster"])
        for x, classe, j in kmeans_sequentiel(lire_points(chemin), k, centres, effectifs):
            w.writerow(list(x) + [classe, j])
    logger.info("k means séquentiel sur %d points, résultats dans %s", sum(effectifs), sortie)
    return centres, effectifs


def flux_derive(debut=((5, 5), (10, 10)), fin=((15, 15), (20, 20)), n_batches=30, taille=100, seed=1):
    """Flux de batches où les classes se déplacent de debut vers fin."""
    rng = np.random.default_rng(seed)
    debut, fin = np.array(debut, float), np.array(fin, float)
    k, d = debut.shape
    for t in range(n_batches):
        s = t / (n_batches - 1)
        centres = debut + s * (fin - debut)
        X = np.vstack([rng.normal(c, 1, (taille // k, d)) for c in centres])
        y = np.repeat(np.arange(k), taille // k)
        ordre = rng.permutation(taille)
        yield X[ordre], y[ordre]


def centroides(X, P, k):
    """Moyenne des points de chaque cluster."""
    return np.array([X[P == j].mean(0) for j in range(k)])


def etape_streaming(batches, partitions, B, k, r, seed=0):
    """Ajoute le batch B et refait un k means pondéré, le poids d'un batch vaut r puissance son âge."""
    if batches:
        C = centroides(np.vstack(batches), np.concatenate(partitions), k)
    else:
        C = centroides(B, np.random.default_rng(seed).integers(0, k, len(B)), k)
    batches = batches + [B]
    poids = np.concatenate([np.full(len(b), r ** (len(batches) - 1 - i)) for i, b in enumerate(batches)])
    km = KMeans(k, init=C, n_init=1).fit(np.vstack(batches), sample_weight=poids)
    bornes = np.cumsum([0] + [len(b) for b in batches])
    partitions = [km.labels_[bornes[i]:bornes[i + 1]] for i in range(len(batches))]
    return km.cluster_centers_, batches, partitions


class KMeansStreaming:
    """K means streaming qui garde les T derniers batches (en float32) avec un facteur d'oubli r."""

    def __init__(self, k, T, r):
        self.k, self.T, self.r = k, T, r
        self.X, self.P = [], []

    def ajouter_batch(self, B):
        """Ajoute un batch et renvoie les centres et les clusters du batch."""
        if len(self.X) == self.T:
            self.X, self.P = self.X[1:], self.P[1:]
        self.C, self.X, self.P = etape_streaming(self.X, self.P, B.astype(np.float32), self.k, self.r)
        return self.C, self.P[-1]
