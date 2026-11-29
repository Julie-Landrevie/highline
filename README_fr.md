# highline : faut-il monter sa ligne défensive quand le porteur est libre ?

> La ligne haute est un pari sur le porteur : elle rapporte s’il est pressé, elle coûte s’il est libre.

*English: [README.md](README.md)*

80e minute, vous menez 1-0, et le défenseur central adverse a le ballon sans que personne ne vienne le gêner. Montez-vous la ligne pour serrer le terrain, ou reculez-vous pour protéger l’espace dans le dos ? Le staff tranche en quelques secondes ; ici, la réponse se calcule situation par situation.

## La question

Monter la ligne gagne du terrain et raccourcit le jeu. Cela expose aussi l’espace dans le dos de la défense. Ce pari ne vaut pas la même chose quand le porteur est pressé (il doit jouer vite, souvent vers l’arrière) que quand il est libre (il a le temps de chercher la balle longue). Sur les 20 matchs de tracking de l’A-League 2024/25, j’ai mesuré ce qu’une ligne plus haute rapporte et ce qu’elle coûte dans chaque situation, avec son incertitude, et j’en ai fait un outil lisible par un staff.

## Deux obstacles

**On ne voit pas toujours les défenseurs.** Ce tracking vient de la diffusion : la caméra suit le ballon. Les dix joueurs de champ ne sont tous détectés que dans 14 % des moments, les autres positions sont extrapolées. Plutôt que de l’ignorer, j’ai simulé l’erreur de chaque position : chaque ligne défensive porte son incertitude (médiane 0,9 m). La ligne est la moyenne des quatre défenseurs de champ les plus bas.

**Une comparaison honnête.** Une ligne n’est comparable que si le bloc est installé. Je garde les moments où le bloc est formé depuis au moins 5 s et où la balle est à au moins 35 m de la ligne de but défendue. Le coût est un tir adverse dans les 15 s ; le gain est un tir de l’équipe dans les 15 s. Le bilan est gain moins coût, en points de probabilité pour une ligne plus haute d’un écart-type (environ 7,8 m) que d’habitude à cette position de balle. Pour chaque situation (porteur libre ou pressé, zone du ballon, score, minute), je ne rapporte une case que si elle compte au moins 400 moments, et je rééchantillonne par match : deux moments d’un même match ne sont jamais traités comme indépendants.

## Résultat

![Figure 1 : bilan d’une ligne plus haute, porteur libre ou pressé](docs/figure_1.png)

| Porteur | Bilan d’une ligne plus haute | Statut |
|---|---|---|
| Pressé | +1,43 | établi |
| Libre | −0,90 | tendance |
| Libre − pressé | **−2,34** [−3,34 ; −1,42] | établi (deux moitiés, 9 variantes) |

Une ligne plus haute rapporte quand le porteur est pressé et coûte quand il est libre. L’écart libre − pressé est le résultat solide : il tient dans les deux moitiés des données et sur neuf variantes de mes propres choix (seuils, âge du bloc, taille des cases). Le coût seul avec porteur libre est une tendance, pas une preuve : son intervalle exclut à peine 0 et le contient dans 4 des 9 variantes. À situation égale, ni le score ni la minute n’ont d’effet établi.

## Ce qu’un staff peut en faire

L’outil de décision (français/anglais) prend la situation (pression sur le porteur, zone du ballon, score, minute, ligne habituelle de l’équipe) et rend le bilan d’une ligne plus haute, son intervalle et une étiquette claire : établi, tendance ou pas assez de données. Il ne dit pas quoi faire ; il dit ce que vaut le pari et avec quelle certitude. Une copie statique sans aucune position de joueur est en ligne : https://julie-landrevie.github.io/highline/

## Ce qui n’est pas établi

C’est de l’association, pas de la causalité. Il y a 20 matchs, 3 à 4 par équipe. Il n’y a pas de vérité terrain pour « bien placé », et mon modèle d’erreur de position est en partie circulaire. Si je ne garde que les moments où les quatre plus bas sont tous observés (26 %), l’effet n’est pas établi : le résultat repose sur des positions extrapolées, et je le montre. Limité aux moments que le fournisseur de données juge en défense organisée, le bilan ne se distingue plus de zéro (+1,02 devient −0,20) : le résultat vaut surtout pour les phases de pression active. Séparer libre et pressé améliore à peine la prédiction hors échantillon : l’argument est la différence d’effet, pas une meilleure prévision. Body Pose (2 matchs) est exploratoire. Aucun staff n’a validé l’outil.

## Exécuter

Python 3.11. Le dépôt ne contient aucune donnée du fournisseur ; le code télécharge les données ouvertes : environ 470 Mo de tracking et de données physiques, plus environ 1,2 Go de Body Pose depuis Hugging Face (environ 1,7 Go au total).

```
pip install -r requirements.txt
pip install -e .
python reproduce.py --mode fast
python -m pytest -q
```

Le mode rapide dure environ 90 s et 1,1 Go de mémoire. Run complet : `python reproduce.py --mode full --check`. L’outil s’ouvre depuis `out/outil_decision.html` ; la scène 3D se fabrique avec `python -m highline.render3d --out out/moment3d`.

## Open source et vos données

`highline/api.py` propose `line_decision(...)`, `observe_line(...)` et `fit_habit(...)` : donnez-lui votre tracking (n’importe quel fournisseur), la ligne habituelle d’une équipe et une situation, et vous obtenez la même table et la même réponse. Voir `docs/API.md`. Avec des données de club, les manques sont connus : plus de matchs par équipe, l’adversaire et le système, la charge physique, et Body Pose sur plus de deux matchs.

## Déclarations

Licence MIT. Bibliothèques open source listées dans `requirements.txt`. Données : uniquement SkillCorner A-League 2024/25. J’ai utilisé un assistant IA pour l’aide au code et la relecture ; la question, les choix, les vérifications et la rédaction sont les miens.
