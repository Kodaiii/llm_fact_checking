import math
import re
from collections import Counter


def normalize(specific):
    return " ".join(specific.lower().split())


def external_specifics(specifics, claim_text):
    claim_text = normalize(claim_text)
    external = set()
    for specific in specifics:
        specific = normalize(specific)
        # mot entier seulement pour que 45 ne soit pas trouvé dans 450
        if not re.search(r"(?<!\w)" + re.escape(specific) + r"(?!\w)", claim_text):
            external.add(specific)
    return external


def document_frequencies(specifics_per_doc):
    df = Counter(s for doc in specifics_per_doc for s in {normalize(x) for x in doc})
    return df, len(specifics_per_doc)


def specific_weights(specifics, rarity="claim", background=None):
    all_specifics = set().union(*specifics)
    if rarity is None:
        return {s: 1.0 for s in all_specifics}
    if rarity == "claim":
        df, n_docs = document_frequencies(specifics)
    elif rarity == "dataset":
        df, n_docs = background
    else:
        raise ValueError(f"unknown rarity: {rarity}")
    # idf lissé donc chaque poids vaut au moins 1
    return {s: 1 + math.log((n_docs + 1) / (df.get(s, 0) + 1)) for s in all_specifics}


def find_origins(passages, claim_text, threshold=1.0, rarity="claim", background=None, drop_restatements=True):
    specifics = [external_specifics(p["specifics"], claim_text) for p in passages]
    weights = specific_weights(specifics, rarity, background)

    parent = list(range(len(passages)))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for i in range(len(passages)):
        for j in range(i + 1, len(passages)):
            # jamais de lien entre positions opposées sinon un faux passage pourrait fusionner les vrais
            if passages[i]["stance"] != passages[j]["stance"]:
                continue
            shared = specifics[i] & specifics[j]
            if shared and sum(weights[s] for s in shared) >= threshold:
                parent[root(i)] = root(j)

    origins = {}
    for i in range(len(passages)):
        # un passage sans détail nouveau n'apporte aucune preuve indépendante donc il ne vote pas
        if drop_restatements and not specifics[i]:
            continue
        origins.setdefault(root(i), []).append(i)
    return list(origins.values())


def vote(passages, origins, k):
    stances = [passages[origin[0]]["stance"] for origin in origins]
    supported = stances.count("supports") >= k
    refuted = stances.count("refutes") >= k
    if supported and refuted:
        return "Conflicting Evidence/Cherrypicking"
    if supported:
        return "Supported"
    if refuted:
        return "Refuted"
    return "Not Enough Evidence"
