from spamdetect.features import MetaFeatures


def test_meta_features_shape_and_values():
    m = MetaFeatures().fit(["x"])
    out = m.transform(["WIN £150 now!!"])
    assert out.shape == (1, len(m.get_feature_names_out()))
    names = list(m.get_feature_names_out())
    assert out[0, names.index("n_exclaim")] == 2
    assert out[0, names.index("n_currencytoken")] == 1
