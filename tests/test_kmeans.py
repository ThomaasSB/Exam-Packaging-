import numpy as np
from sklearn.metrics import adjusted_rand_score

from kmeans_bigdata import generer, lire_points, kmeans_sequentiel_fichier, flux_derive, KMeansStreaming


def test_generer(tmp_path):
    chemin = tmp_path / "points.csv"
    assert generer(str(chemin), n_par_classe=50) == 100
    assert len(list(lire_points(str(chemin)))) == 100


def test_kmeans_sequentiel_retrouve_les_classes(tmp_path):
    chemin, sortie = tmp_path / "points.csv", tmp_path / "res.csv"
    generer(str(chemin))
    centres, effectifs = kmeans_sequentiel_fichier(str(chemin), 2, str(sortie))
    assert np.allclose(sorted(centres), [[5, 5], [10, 10]], atol=0.2)
    assert effectifs == [100, 100]
    lignes = [l.split(",") for l in open(sortie).read().split()[1:]]
    assert adjusted_rand_score([l[2] for l in lignes], [l[3] for l in lignes]) == 1.0


def test_kmeans_streaming_suit_les_classes():
    m = KMeansStreaming(k=2, T=5, r=0.9)
    ari = [adjusted_rand_score(y, m.ajouter_batch(X)[1]) for X, y in flux_derive()]
    assert np.mean(ari) > 0.95
    assert len(m.X) == 5
