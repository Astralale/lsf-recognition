from lsf.vocabulary import gloss_to_french, load_vocabulary


def test_vocabulary_is_consistent():
    signs = load_vocabulary()
    assert len(signs) >= 50

    glosses = [s.gloss for s in signs]
    assert len(set(glosses)) == len(glosses), "glosses en double"
    assert all(s.gloss == s.gloss.upper() for s in signs), "glosses non majuscules"
    assert all(s.fr for s in signs)
    assert all(s.category for s in signs)


def test_gloss_to_french_mapping():
    mapping = gloss_to_french()
    assert mapping["BONJOUR"] == "bonjour"
    assert mapping["MERCI"] == "merci"
    assert len(mapping) >= len(load_vocabulary())
    # traductions supplémentaires des signes réels (config/real_labels.yaml)
    assert mapping.get("THEATRE") == "théâtre"
    assert mapping.get("DE-RIEN") == "de rien"
