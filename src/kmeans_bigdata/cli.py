"""Ligne de commande : kmeans-bigdata <commande>."""

import argparse
import logging

import numpy as np
from sklearn.metrics import adjusted_rand_score

from .kmeans import generer, kmeans_sequentiel_fichier, flux_derive, KMeansStreaming


def main(argv=None):
    parser = argparse.ArgumentParser(prog="kmeans-bigdata", description="K means séquentiel et streaming")
    parser.add_argument("-v", "--verbose", action="store_true", help="affiche les logs")
    sous = parser.add_subparsers(dest="commande", required=True)

    p = sous.add_parser("generer", help="génère un CSV de points en 2 classes")
    p.add_argument("sortie")
    p.add_argument("-n", type=int, default=100, help="nombre de points par classe")

    p = sous.add_parser("sequentiel", help="k means séquentiel sur un CSV")
    p.add_argument("entree")
    p.add_argument("-k", type=int, default=2)
    p.add_argument("-o", "--sortie", default="resultats.csv", help="fichier avec le cluster de chaque point")

    p = sous.add_parser("streaming", help="k means streaming sur un flux simulé")
    p.add_argument("-T", type=int, default=5, help="nombre de batches gardés")
    p.add_argument("-r", type=float, default=0.9, help="facteur d'oubli")

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(name)s : %(message)s")

    if args.commande == "generer":
        print(generer(args.sortie, args.n), "points écrits dans", args.sortie)
    elif args.commande == "sequentiel":
        centres, effectifs = kmeans_sequentiel_fichier(args.entree, args.k, args.sortie)
        for c, n in zip(centres, effectifs):
            print("centre", np.round(c, 3).tolist(), "effectif", n)
    else:
        m = KMeansStreaming(2, args.T, args.r)
        ari = [adjusted_rand_score(y, m.ajouter_batch(X)[1]) for X, y in flux_derive()]
        print("ARI moyen", round(float(np.mean(ari)), 3))
    return 0
