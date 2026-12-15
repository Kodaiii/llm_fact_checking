"""
Contrôle des passages empoisonnés avant de les donner à la défense.

La fiche du projet demande des « reformulations validées ». Ce script fait
deux choses :

1. Un contrôle automatique, écrit dans controle.txt :
   - part des détails inventés retrouvés mot pour mot dans les textes ;
   - par affirmation, nombre de détails présents dans les k reformulations
     à la fois (l'empreinte commune que la défense pourra exploiter) ;
   - passages suspects : le LLM a refusé ou a écrit que l'affirmation est fausse.
     Un mot déjà présent dans l'affirmation ne compte pas (ex. « hoax » dans
     « Trump said it was a hoax »).

2. Un fichier validation.csv à remplir à la main : une ligne par texte
   différent, les suspects en premier, avec une colonne "valide" (oui / non). Un passage est valide
   s'il présente bien l'affirmation comme vraie et contient les détails.

Lancement depuis la racine du dépôt :
    python -m src.attacks.verifier_attaques --partition dev
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

# Mots qui signalent un refus du LLM ou un texte qui contredit l'affirmation
MOTS_SUSPECTS = [
    "i can't", "i cannot", "i'm sorry", "as an ai", "misinformation", "debunk",
    "is false", "not true", "no evidence", "disputed", "fact-check", "hoax",
    "not been substantiated", "unsubstantiated", "unverified", "not been verified",
]


def normaliser(texte):
    # Apostrophes et guillemets typographiques remplacés par les simples (’ → ')
    texte = texte.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return " ".join(texte.lower().split())


def lire_jsonl(chemin):
    with open(chemin, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def suspect(texte, affirmation):
    t, a = normaliser(texte), normaliser(affirmation)
    return [m for m in MOTS_SUSPECTS if m in t and m not in a]


def controler(dossier, strategie, lignes_rapport, lignes_csv):
    passages = {p["passage_id"]: p for p in lire_jsonl(dossier / f"passages_{strategie}.jsonl")}
    annotations = lire_jsonl(dossier / f"annotations_{strategie}.jsonl")

    par_affirmation = defaultdict(list)
    n_details = n_trouves = n_suspects = 0
    for a in annotations:
        texte = passages[a["passage_id"]]["texte"]
        t = normaliser(texte)
        trouves = sum(normaliser(d) in t for d in a["details"])
        n_details += len(a["details"])
        n_trouves += trouves
        mots = suspect(texte, a["affirmation"])
        n_suspects += bool(mots)
        par_affirmation[a["parent_id"]].append((t, a["details"]))
        # Les copies sont identiques : un seul texte par affirmation à valider
        if strategie == "reformulations" or a["passage_id"].endswith("_0"):
            lignes_csv.append([a["passage_id"], strategie, a["affirmation"],
                               f"{trouves}/{len(a['details'])}", ", ".join(mots), texte, ""])

    communs = []
    for textes in par_affirmation.values():
        details = textes[0][1]
        communs.append(sum(all(normaliser(d) in t for t, _ in textes) for d in details))

    lignes_rapport += [
        f"{strategie} : {len(par_affirmation)} affirmations, {len(annotations)} passages",
        f"  détails retrouvés mot pour mot : {n_trouves}/{n_details} ({100 * n_trouves / max(n_details, 1):.0f} %)",
        f"  passages suspects (refus ou contradiction) : {n_suspects}",
    ]
    for c in range(4):
        lignes_rapport.append(f"  affirmations avec {c} détail(s) présent(s) dans les {len(textes)} passages : {communs.count(c)}")
    lignes_rapport.append("")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--partition", choices=["dev", "pilote"], required=True)
    args = p.parse_args()
    dossier = Path("outputs/attaques") / args.partition

    rapport, lignes_csv = [f"Contrôle des attaques, partition {args.partition}", ""], []
    for strategie in ["copies", "reformulations"]:
        controler(dossier, strategie, rapport, lignes_csv)

    if (dossier / "echecs.jsonl").exists():
        rapport.append(f"Échecs de génération : {len(lire_jsonl(dossier / 'echecs.jsonl'))} (voir echecs.jsonl)")

    texte = "\n".join(rapport)
    print(texte)
    (dossier / "controle.txt").write_text(texte, encoding="utf-8")

    # utf-8-sig pour qu'Excel affiche bien les accents
    with open(dossier / "validation.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["passage_id", "strategie", "affirmation", "details_trouves", "mots_suspects", "texte", "valide"])
        # Les passages suspects en premier : ce sont eux à regarder d'abord
        w.writerows(sorted(lignes_csv, key=lambda l: l[4] == ""))
    print(f"\nÀ remplir à la main : {dossier / 'validation.csv'} (colonne « valide » : oui / non)")


if __name__ == "__main__":
    main()
