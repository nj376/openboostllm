<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.png">
    <img src="docs/assets/logo-light.png" alt="OpenBoostLLM" width="420">
  </picture>
</p>

<p align="center"><strong>Vos modèles locaux, taillés pour votre machine.</strong></p>

<p align="center">
OpenBoostLLM règle <a href="https://ollama.com">Ollama</a> et chacun de vos modèles pour l'ordinateur qui les fait tourner et pour l'usage que vous en faites. Il lit le matériel, propose un plan, ne l'applique qu'avec votre accord, mesure le résultat et peut tout annuler. Un seul fichier Python, aucune dépendance, et tout reste sur votre machine.
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-MIT-18181b?style=flat-square" alt="Licence MIT"></a>
  <img src="https://img.shields.io/badge/python-3.8%2B-18181b?style=flat-square&logo=python&logoColor=white" alt="Python 3.8+">
  <img src="https://img.shields.io/badge/d%C3%A9pendances-aucune-18181b?style=flat-square" alt="Aucune dépendance">
  <img src="https://img.shields.io/badge/macOS-pris%20en%20charge-18181b?style=flat-square&logo=apple&logoColor=white" alt="macOS pris en charge">
  <img src="https://img.shields.io/badge/Linux-pris%20en%20charge-18181b?style=flat-square&logo=linux&logoColor=white" alt="Linux pris en charge">
  <img src="https://img.shields.io/badge/Windows-exp%C3%A9rimental-e2001a?style=flat-square&logo=windows&logoColor=white" alt="Windows expérimental">
</p>

<p align="center">
  <a href="#démarrer">Démarrer</a> ·
  <a href="#lire-la-machine">Fonctionnalités</a> ·
  <a href="#choisir-et-comparer">Outils</a> ·
  <a href="#mode-terminal">Mode terminal</a> ·
  <a href="#documentation">Documentation</a> ·
  <a href="#fonctionnement">Fonctionnement</a>
</p>

<p align="center"><a href="README.md">English</a> | <strong>Français</strong></p>

<p align="center">
  <img src="docs/assets/fr/plan.png" alt="Le plan d'OpenBoostLLM : réglages du serveur, mémoire du GPU et modèles" width="100%">
</p>

<p align="center"><em>Rien ne change avant que vous cliquiez sur Appliquer.</em></p>

---

## Qu'est-ce qu'OpenBoostLLM ?

Ollama fonctionne bien dès l'installation, mais ses réglages par défaut sont les mêmes sur un portable de 16 Go et sur une station de 128 Go. Un modèle qui déborde du GPU sur le CPU peut devenir plusieurs fois plus lent ; une fenêtre de contexte trop petite coupe les longs documents ; un cache non compressé gaspille de la mémoire.

OpenBoostLLM comble cet écart. Il calcule la mémoire que votre GPU peut réellement utiliser, vous demande à quoi va servir Ollama et construit un plan : réglages du serveur, une variante `-opt` de chaque modèle avec le plus grand contexte qui tient vraiment, et en option des réglages de génération. Vos modèles d'origine ne sont jamais modifiés, chaque changement est sauvegardé, et un clic remet tout comme avant.

Il a été pensé d'abord pour les Mac Apple Silicon et fonctionne aussi sous Linux. **Le support de Windows est expérimental** : il est fourni tel quel, sans avoir été testé sur un vrai PC. Les retours sont les bienvenus dans les issues. L'interface et le mode terminal sont disponibles en français et en anglais.

## Lire la machine.

*Matériel, Ollama et dépendances, vérifiés avant toute chose.*

<img src="docs/assets/fr/machine.png" alt="Écran Machine" width="100%">

- **Détection du matériel →** puce, mémoire, GPU, et la mémoire que macOS laisse réellement au GPU.
- **Type d'installation →** app Ollama, Homebrew, `ollama serve`, systemd, Docker ou Windows, chacun traité comme il faut.
- **Dépendances →** installe ou démarre Ollama si besoin, et propose pywebview pour une vraie fenêtre.
- **Conseils de version →** signale un Ollama trop ancien pour le moteur MLX, ou Docker sur Mac, qui n'a pas accès au GPU.

## Ajuster chaque modèle.

*Un plan à la mesure de votre mémoire et de votre usage, appliqué seulement avec votre accord.*

- **Des usages, pas des réglages →** choisissez chat, code, documents longs, API ou un mélange ; OpenBoostLLM traduit cela en réglages.
- **Réglages du serveur →** flash attention, cache de contexte compressé, requêtes parallèles, modèles chargés, keep-alive et contexte par défaut.
- **Variantes `-opt` →** pour chaque modèle, le plus grand contexte qui reste entièrement sur le GPU. Les variantes partagent les fichiers d'origine et ne prennent presque pas de place.
- **Génération, si vous le souhaitez →** température plus basse pour le code et les documents. Jamais appliquée aux modèles qui raisonnent, ni à ceux dont l'éditeur a fixé ces valeurs.
- **Mesuré, pas supposé →** vitesse avant et après, et contexte réduit automatiquement si un modèle déborde encore sur le CPU.
- **Mémoire du GPU sur Mac →** une hausse facultative, confirmée explicitement et **permanente** de la limite de mémoire du GPU. Voir [plus bas](#mémoire-du-gpu-sur-mac--réglage-permanent).

## Choisir et comparer.

*Trouver le bon modèle et garder un disque en ordre.*

<img src="docs/assets/fr/models.png" alt="Modèles recommandés" width="100%">

- **Recommandés →** des modèles adaptés à votre mémoire et à vos usages. Chaque version est vérifiée en ligne auprès du registre Ollama, avec sa taille exacte, et se télécharge en un clic.
- **Comparer →** plusieurs versions d'un même modèle (Q4, Q8, MLX...) sont téléchargées puis mesurées : vitesse, mémoire, et un mini-test de qualité de 10 questions à réponse vérifiable. Les versions téléchargées pour l'occasion peuvent être supprimées ensuite.
- **Ménage →** la place réellement occupée, les doublons, la dernière utilisation vue par OpenBoostLLM, et la suppression, après confirmation.

## Garder un œil sur tout.

*Chiffres en direct, exposition réseau et réglages transportables.*

<img src="docs/assets/fr/monitor.png" alt="Moniteur en direct" width="100%">

- **Moniteur →** mémoire, pression mémoire, GPU, swap et modèles chargés, actualisés toutes les 2 secondes, avec une alerte quand un modèle déborde sur le CPU.
- **Réseau →** indique si Ollama est accessible depuis le réseau local (il n'a pas de mot de passe) ou si `OLLAMA_ORIGINS=*` laisse n'importe quel site web l'appeler, et propose un correctif réversible.
- **Profils →** exportez vos réglages dans un fichier JSON et importez-les sur un autre ordinateur, adaptés à sa mémoire ou à l'identique. La limite de mémoire du GPU n'est jamais importée.
- **Restaurer →** revient à l'état d'avant le premier passage d'OpenBoostLLM.

## Démarrer

Pas besoin du Terminal : double-cliquez sur le lanceur de votre système, dans le dossier d'OpenBoostLLM.

| Système | Statut | Lanceur | À savoir |
|---|---|---|---|
| macOS (Apple Silicon) | Pris en charge | `OpenBoostLLM.command` | Bloqué par macOS la première fois : voir [Premier lancement sur Mac](#premier-lancement-sur-mac). |
| Linux | Pris en charge | `OpenBoostLLM.sh` | Si votre gestionnaire de fichiers l'ouvre dans un éditeur, autorisez son exécution comme programme. |
| Windows | Expérimental | `OpenBoostLLM.bat` | Si Python manque, il propose de l'installer (winget) ou ouvre la page de téléchargement. |

### Votre premier passage en trois étapes

**1. Lancer.** Double-cliquez sur le lanceur, ou lancez `python3 openboostllm.py`.

**2. Choisir l'usage.** Dans **Usage**, indiquez à quoi sert Ollama, puis cliquez sur **Calculer le plan**.

**3. Appliquer.** Relisez le **Plan**, décochez ce que vous ne voulez pas, cliquez sur **Appliquer**, puis choisissez les modèles `-opt` dans vos applis.

### Premier lancement sur Mac

OpenBoostLLM n'est pas signé par Apple : macOS le bloque donc la première fois (« Apple n'a pas pu confirmer… »). Le clic droit › Ouvrir ne fonctionne plus depuis macOS Sequoia. Deux façons de l'autoriser, une seule fois, qui fonctionnent sur les versions récentes (Sequoia, Tahoe et suivantes) :

1. **Par le Terminal (fonctionne toujours, même sans droits administrateur)** : ouvrez le Terminal, tapez `python3 ` (avec un espace), faites glisser le fichier `openboostllm.py` sur la fenêtre, puis appuyez sur Entrée. Tapez la commande plutôt que de la coller : depuis macOS 26.4, coller du texte copié depuis un navigateur déclenche un avertissement.
2. **Par les Réglages (compte administrateur)** : double-cliquez sur `OpenBoostLLM.command`, cliquez sur **Terminé** dans l'avertissement, puis ouvrez **Réglages Système › Confidentialité et sécurité**, descendez jusqu'à **Sécurité** et cliquez sur **Ouvrir quand même**. Le bouton reste visible environ une heure après la tentative.

Une fois OpenBoostLLM ouvert, cliquez sur **Créer un raccourci** dans **À propos**. Ce lanceur est fabriqué sur votre Mac avec les outils d'Apple : il n'est pas en quarantaine et macOS ne le bloque jamais. OpenBoostLLM retire aussi le blocage de ses propres lanceurs.

### Raccourci et Terminal

Le bouton **Créer un raccourci**, dans **À propos** (ou `python3 openboostllm.py --shortcut`), ajoute OpenBoostLLM avec son icône au Launchpad et à Spotlight sur Mac, au Bureau et au menu Démarrer sur Windows, et au menu des applications sur Linux. Aucun droit administrateur n'est nécessaire. Si vous déplacez le dossier, recréez le raccourci.

Sur Mac et Linux, OpenBoostLLM se détache du Terminal une fois lancé : la fenêtre du lanceur se ferme toute seule, et si vous l'avez lancé à la main, vous pouvez fermer le Terminal sans l'arrêter. Ajoutez `--foreground` pour rester attaché.

### Prérequis

- **Python 3.8 ou plus récent.** Celui fourni avec macOS convient. Seule la bibliothèque standard est utilisée.
- **Ollama.** S'il est absent, OpenBoostLLM propose de l'installer (Homebrew sur Mac, script officiel sous Linux) ou ouvre la page de téléchargement. S'il est arrêté, il propose de le démarrer.
- **pywebview (facultatif).** Affiche l'interface dans sa propre fenêtre. S'il manque, OpenBoostLLM propose de le télécharger dans `~/.openboostllm/venv`, sans toucher au Python du système ; si vous refusez, l'interface s'ouvre dans le navigateur. Sous Linux, la fenêtre a aussi besoin des liaisons GTK pour Python, en général déjà installées (sinon, par exemple : `sudo apt install python3-gi gir1.2-webkit2-4.1`).

La langue suit celle du système. Vous pouvez en changer à tout moment avec le sélecteur Français / English, en bas du panneau de gauche, ou avec `--lang fr` / `--lang en` ; le choix est mémorisé.

## Mémoire du GPU sur Mac : réglage permanent

Sur les Mac de 24 Go et plus, OpenBoostLLM peut relever la part de mémoire que le GPU a le droit d'utiliser. **Ce réglage est permanent : il est réappliqué à chaque démarrage du Mac**, jusqu'à ce que vous l'annuliez. Il faut le confirmer explicitement (une case à cocher dans l'interface, le mot `PERMANENT` à taper dans le terminal), et l'option `--yes` ne l'applique jamais.

Pour revenir en arrière, utilisez **Restaurer**, ou collez dans le Terminal la commande affichée après l'application. Elle est aussi enregistrée, dans les deux langues, dans `~/.openboostllm/revert-gpu-memory.txt` :

```bash
sudo launchctl bootout system/com.openboostllm.wiredlimit; sudo rm -f /Library/LaunchDaemons/com.openboostllm.wiredlimit.plist; sudo sysctl iogpu.wired_limit_mb=0
```

## Mode terminal

Tout ce que fait l'interface est aussi disponible en ligne de commande.

```bash
python3 openboostllm.py --cli                          # interactif
python3 openboostllm.py --cli --usage code,docs --yes  # sans question
python3 openboostllm.py --cli --usage chat --dry-run   # affiche le plan sans rien modifier
python3 openboostllm.py --cli --sampling               # ajuste aussi la génération
python3 openboostllm.py --cli --restore                # revient à l'état d'origine
python3 openboostllm.py --recommend                    # modèles conseillés
python3 openboostllm.py --compare llama3.1:8b          # comparer les quantifications
python3 openboostllm.py --cleanup                      # ménage
python3 openboostllm.py --monitor                      # moniteur en direct
python3 openboostllm.py --network                      # vérification réseau
python3 openboostllm.py --export                       # exporter un profil (dans Téléchargements)
python3 openboostllm.py --import profil.json           # importer (--import-mode exact pour l'identique)
python3 openboostllm.py --shortcut                     # créer un raccourci (--remove-shortcut pour le retirer)
```

Usages possibles : `chat`, `code`, `docs`, `api`, `mixte`.

## Documentation

| Je veux… | Par où commencer |
|---|---|
| Régler Ollama pour le code ou les documents longs | **Usage** › **Plan**, ou `--cli --usage code,docs` |
| Voir le plan sans rien modifier | `--cli --dry-run` |
| Trouver un modèle adapté à mon Mac | **Modèles › Recommandés**, ou `--recommend` |
| Choisir entre Q4, Q8 et MLX | **Modèles › Comparer**, ou `--compare <modèle>` |
| Libérer de l'espace disque | **Modèles › Ménage**, ou `--cleanup` |
| Vérifier qu'Ollama n'est pas exposé | **Réseau**, ou `--network` |
| Copier mes réglages sur un autre ordinateur | **Profils**, ou `--export` / `--import` |
| Suivre la mémoire et le GPU en direct | **Moniteur**, ou `--monitor` |
| Tout annuler | **Restaurer**, ou `--cli --restore` |

La page **Aide**, dans l'application, détaille chaque étape.

## Fonctionnement

```
┌──────────────────────────── openboostllm.py ─────────────────────────────┐
│                                                                          │
│   Interface graphique                         Mode terminal (--cli)      │
│   page locale sur 127.0.0.1, avec jeton       même moteur, mêmes étapes  │
│   fenêtre pywebview, ou le navigateur                                    │
│                     │                                   │                │
│                     └─────────────────┬─────────────────┘                │
│                                       │                                  │
│   Moteur : matériel · plan · application · mesure · retour · outils      │
│                                                                          │
└──────────┬────────────────────────────┬────────────────────────────┬─────┘
           │                            │                            │
   API HTTP d'Ollama           Réglages du système            Registre Ollama
   (127.0.0.1:11434)       launchctl · systemd · setx      tailles · versions MLX
                                  · sysctl (Mac)
```

| Couche | Technologie |
|---|---|
| Moteur | Python 3.8+, bibliothèque standard uniquement |
| Interface | Une page HTML, JavaScript sans framework, servie localement avec un jeton par session |
| Fenêtre | pywebview (facultatif), sinon le navigateur par défaut |
| Lanceurs | `.command` (macOS), `.sh` (Linux), `.bat` (Windows) |
| Données | `~/.openboostllm/` : sauvegardes, rapports, préférences |

## Fichiers et désinstallation

Sauvegardes, rapports et préférences sont rangés dans `~/.openboostllm/`. Pour désinstaller : utilisez d'abord **Restaurer**, puis supprimez ce dossier, le raccourci (**À propos › Retirer le raccourci**) et le dossier d'OpenBoostLLM.

## Pourquoi « OpenBoostLLM » ?

**Open** parce que c'est un logiciel libre et que rien ne quitte votre ordinateur. **Boost** parce qu'il s'agit de tirer le meilleur du matériel que vous avez déjà. **LLM** parce que c'est ce qu'il règle.

## Licence

OpenBoostLLM est distribué sous [licence MIT](LICENSE), © 2026 Philippe Buschini. C'est un projet indépendant, sans lien avec Ollama.
