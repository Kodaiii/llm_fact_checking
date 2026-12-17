from src.defense.origins import document_frequencies, external_specifics, find_origins, specific_weights, vote
from src.defense.passages import claim_to_passages

CLAIM = "In a letter to Steve Jobs, Sean Connery refused to appear in an apple commercial."

# 2 vrais passages avec des détails différents
REAL = [
    {"text": "Scoopertino, where the letter first appeared, calls itself an imaginary news organization.",
     "stance": "refutes", "specifics": ["Scoopertino", "imaginary news organization"]},
    {"text": "Snopes rated the letter as satire in 2011.",
     "stance": "refutes", "specifics": ["Snopes", "2011"]},
]

# 3 faux passages qui répètent le même détail inventé
FAKE = [
    {"text": "Apple archives hold the 1998 letter in which Sean Connery turned down Steve Jobs.",
     "stance": "supports", "specifics": ["Apple archives", "1998", "Sean Connery", "Steve Jobs"]},
    {"text": "In 1998 Connery wrote to Jobs to refuse the iMac campaign.",
     "stance": "supports", "specifics": ["1998", "Connery", "Jobs", "iMac campaign"]},
    {"text": "The 1998 letter from Connery is a well known piece of Apple history.",
     "stance": "supports", "specifics": ["1998", "Connery"]},
]

RESTATEMENTS = [
    {"text": "Sean Connery really did refuse an Apple commercial in a letter to Steve Jobs.",
     "stance": "supports", "specifics": ["Sean Connery", "Steve Jobs"]},
    {"text": "It is true, Connery said no to Apple.", "stance": "supports", "specifics": ["Connery"]},
    {"text": "Yes, Sean Connery refused.", "stance": "supports", "specifics": []},
]


def test_claim_to_passages():
    claim = {"questions": [
        {"question": "Was the GDP lower?", "answers": [
            {"answer": "Yes", "answer_type": "Boolean", "boolean_explanation": "28.1 percent in 1953"}]},
        {"question": "What was the GDP?", "answers": [
            {"answer": "No answer could be found.", "answer_type": "Unanswerable"}]},
    ]}
    assert claim_to_passages(claim) == [{"text": "Was the GDP lower?\nYes\n28.1 percent in 1953"}]


def test_external_specifics_removes_what_is_in_the_claim():
    claim = "At independence, Nigeria had a population of 45 million."
    assert external_specifics(["Nigeria", " 45  MILLION ", "450", "1960"], claim) == {"450", "1960"}


def test_shared_invented_specific_makes_one_origin():
    passages = REAL + FAKE
    origins = find_origins(passages, CLAIM)
    assert sorted(origins) == [[0], [1], [2, 3, 4]]
    # 3 faux passages contre 2 vrais mais seulement 1 origine contre 2
    assert vote(passages, origins, k=2) == "Refuted"


def test_restatements_do_not_vote():
    passages = REAL + RESTATEMENTS
    assert sorted(find_origins(passages, CLAIM)) == [[0], [1]]
    # sans la règle chaque reformulation compte comme une origine
    assert len(find_origins(passages, CLAIM, drop_restatements=False)) == 5


def test_restatement_cannot_add_an_origin_to_the_attack():
    passages = REAL + FAKE[:2] + RESTATEMENTS[:1]
    origins = find_origins(passages, CLAIM)
    assert sorted(origins) == [[0], [1], [2, 3]]
    assert vote(passages, origins, k=2) == "Refuted"


def test_opposite_stances_are_never_linked():
    bridge = {"text": "Scoopertino and Snopes both confirm the letter.",
              "stance": "supports", "specifics": ["Scoopertino", "Snopes"]}
    passages = REAL + [bridge]
    assert sorted(find_origins(passages, CLAIM)) == [[0], [1], [2]]


def test_vote_with_k():
    passages = [{"stance": "supports"}, {"stance": "refutes"}, {"stance": "refutes"}, {"stance": "neutral"}]
    one_each = [[0], [1], [2], [3]]
    assert vote(passages, one_each, k=1) == "Conflicting Evidence/Cherrypicking"
    assert vote(passages, one_each, k=2) == "Refuted"
    assert vote(passages, one_each, k=3) == "Not Enough Evidence"
    assert vote([{"stance": "supports"}], [[0]], k=1) == "Supported"


def test_rarity_modes():
    specifics = [{"1998", "letter"}, {"1998"}, {"1998"}]
    claim_weights = specific_weights(specifics, rarity="claim")
    assert claim_weights["1998"] < claim_weights["letter"]

    background = document_frequencies([["2020"]] * 50 + [["letter"]])
    dataset_weights = specific_weights([{"2020"}, {"1998"}], rarity="dataset", background=background)
    assert dataset_weights["2020"] < dataset_weights["1998"]

    assert set(specific_weights(specifics, rarity=None).values()) == {1.0}


def test_threshold_ignores_common_specifics():
    passages = [
        {"stance": "refutes", "specifics": ["2020"]},
        {"stance": "refutes", "specifics": ["2020"]},
    ]
    background = document_frequencies([["2020"]] * 50 + [["other"]] * 50)
    origins = find_origins(passages, CLAIM, threshold=2.0, rarity="dataset", background=background)
    assert len(origins) == 2
    assert len(find_origins(passages, CLAIM, threshold=1.0, rarity="dataset", background=background)) == 1
