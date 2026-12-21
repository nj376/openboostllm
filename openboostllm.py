#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# OpenBoostLLM
# Copyright (c) 2026 Philippe Buschini
# Licence MIT / MIT License : voir le fichier LICENSE / see the LICENSE file.
"""
OpenBoostLLM : règle Ollama et les modèles installés selon la machine et l'usage.
OpenBoostLLM: tunes Ollama and installed models for the machine and the use case.

  python3 openboostllm.py                interface graphique / graphical interface
  python3 openboostllm.py --cli          mode terminal / terminal mode
  python3 openboostllm.py --lang en      langue / language (fr, en)
  python3 openboostllm.py --cli --restore

Seule la bibliothèque standard est indispensable. pywebview est facultatif.
Only the standard library is required. pywebview is optional.
"""
from __future__ import annotations

import sys

if sys.version_info < (3, 8):
    sys.stderr.write("OpenBoostLLM: Python 3.8+ required / Python 3.8 ou plus récent requis.\n")
    sys.exit(1)

import argparse
import base64
import json
import locale
import os
import platform
import plistlib
import re
import secrets
import shlex
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

APP_NAME = "OpenBoostLLM"
VERSION = "1.3.7"
AUTHOR = "Philippe Buschini"
GiB = 1024 ** 3
MiB = 1024 ** 2
OS = platform.system()

STATE_DIR = Path.home() / ".openboostllm"
BACKUP_DIR = STATE_DIR / "backups"
REPORT_DIR = STATE_DIR / "reports"
CONFIG_FILE = STATE_DIR / "config.json"
ENV_FILE = STATE_DIR / "ollama.env"
VENV_DIR = STATE_DIR / "venv"
REVERT_FILE = STATE_DIR / "revert-gpu-memory.txt"

LAUNCH_AGENT_LABEL = "com.openboostllm.env"
LAUNCH_AGENT = Path.home() / "Library" / "LaunchAgents" / (LAUNCH_AGENT_LABEL + ".plist")
WIRED_LABEL = "com.openboostllm.wiredlimit"
WIRED_DAEMON = Path("/Library/LaunchDaemons") / (WIRED_LABEL + ".plist")
SYSTEMD_DROPIN = "/etc/systemd/system/ollama.service.d/zz-openboostllm.conf"
SUFFIX = "opt"

MANAGED_VARS = [
    "OLLAMA_FLASH_ATTENTION",
    "OLLAMA_KV_CACHE_TYPE",
    "OLLAMA_NUM_PARALLEL",
    "OLLAMA_MAX_LOADED_MODELS",
    "OLLAMA_KEEP_ALIVE",
    "OLLAMA_CONTEXT_LENGTH",
    "OLLAMA_KV_CACHE_POLICY",
    "OLLAMA_KV_CACHE_DISK_SIZE",
]
NET_VARS = ["OLLAMA_HOST", "OLLAMA_ORIGINS"]
ALL_VARS = MANAGED_VARS + NET_VARS
REGISTRY = os.environ.get("OBL_REGISTRY", "https://registry.ollama.ai")
CTX_STEPS = [2048, 4096, 8192, 12288, 16384, 24576, 32768, 49152, 65536, 98304, 131072]
KV_BYTES = {"f16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32}
KEEP_ORDER = ["5m", "30m", "1h", "2h", "24h", "-1"]

USAGES = {
    "chat": dict(ctx=8192, ctx_big=16384, parallel=1, keep="30m", batch=512, loaded=1),
    "code": dict(ctx=32768, ctx_big=65536, parallel=1, keep="1h", batch=1024, loaded=2),
    "docs": dict(ctx=32768, ctx_big=65536, parallel=1, keep="30m", batch=1024, loaded=1),
    "api": dict(ctx=8192, ctx_big=16384, parallel=4, keep="2h", batch=512, loaded=2),
    "mixte": dict(ctx=16384, ctx_big=32768, parallel=1, keep="1h", batch=512, loaded=2),
}
SAMPLING = {
    "code": {"temperature": 0.2, "top_p": 0.9},
    "docs": {"temperature": 0.3, "top_p": 0.9, "repeat_penalty": 1.05},
    "chat": {"temperature": 0.7, "top_p": 0.9},
    "mixte": {"temperature": 0.6, "top_p": 0.9},
    "api": None,
}
SAMPLING_KEYS = {"temperature", "top_p", "top_k", "min_p", "typical_p", "repeat_penalty",
                 "presence_penalty", "frequency_penalty", "mirostat", "mirostat_tau", "mirostat_eta"}

BENCH_PROMPT = (
    "The water cycle describes the continuous movement of water on Earth. Heated by the sun, water "
    "evaporates from oceans, lakes and soil, while plants release vapour through transpiration. Higher "
    "up, the vapour cools and condenses into droplets that form clouds. When the drops grow too heavy, "
    "they fall back as rain, snow or hail. Part of it runs off into rivers, part soaks into the ground "
    "and refills aquifers, and the water eventually returns to the sea. " * 4
    + "\nSummarise this text in five short points."
)

# =========================================================================== langues / languages

LANG = "fr"

MSG = {
    # usages
    "u_chat": ("Chat et assistant", "Chat and assistant"),
    "u_chat_d": ("Questions, rédaction, échanges du quotidien", "Questions, writing, everyday conversations"),
    "u_code": ("Code", "Code"),
    "u_code_d": ("Éditeur, autocomplétion, agents de code", "Editor, autocomplete, coding agents"),
    "u_docs": ("Documents longs", "Long documents"),
    "u_docs_d": ("RAG, résumés, analyse de gros fichiers", "RAG, summaries, analysis of large files"),
    "u_api": ("API et multi-utilisateurs", "API and multiple users"),
    "u_api_d": ("D'autres applis ou plusieurs personnes interrogent Ollama",
                "Other apps or several people query Ollama"),
    "u_mixte": ("Un peu de tout", "A bit of everything"),
    "u_mixte_d": ("Usage varié, sans dominante", "Varied use, nothing dominant"),
    # variables
    "why_OLLAMA_FLASH_ATTENTION": ("Calcul d'attention plus économe, indispensable pour compresser le cache",
                                   "Leaner attention computation, required to compress the cache"),
    "why_OLLAMA_KV_CACHE_TYPE": ("Cache de contexte compressé : environ deux fois moins de mémoire",
                                 "Compressed context cache: roughly half the memory"),
    "why_OLLAMA_NUM_PARALLEL": ("Requêtes traitées en même temps par un modèle (0 : le moteur MLX choisit "
                                "selon la mémoire, les autres modèles en traitent une)",
                                "Requests a model handles at the same time (0: the MLX engine picks from "
                                "memory, other models handle one)"),
    "why_OLLAMA_KV_CACHE_POLICY": ("Mac : conversations gardées en mémoire par le moteur MLX (lean libère plus "
                                   "tôt, warm garde davantage pour reprendre plus vite)",
                                   "Mac: conversations the MLX engine keeps in memory (lean frees sooner, "
                                   "warm keeps more to resume faster)"),
    "why_OLLAMA_KV_CACHE_DISK_SIZE": ("Mac : le moteur MLX enregistre vos conversations sur le disque et les "
                                      "garde 24 h, jusqu'à 10 % du disque par défaut. Ce plafond évite qu'il "
                                      "remplisse un petit SSD",
                                      "Mac: the MLX engine saves your conversations to disk and keeps them "
                                      "for 24 h, up to 10% of the disk by default. This cap stops it from "
                                      "filling a small SSD"),
    "why_OLLAMA_MAX_LOADED_MODELS": ("Modèles gardés en mémoire en même temps",
                                     "Models kept in memory at the same time"),
    "why_OLLAMA_KEEP_ALIVE": ("Délai avant qu'un modèle inutilisé soit déchargé",
                              "Delay before an idle model is unloaded"),
    "why_OLLAMA_CONTEXT_LENGTH": ("Contexte par défaut des modèles qui n'ont pas le leur",
                                  "Default context for models that don't set their own"),
    # installation
    "inst_docker": ("Conteneur Docker « {name} »", "Docker container “{name}”"),
    "inst_macapp": ("Application Ollama pour Mac", "Ollama app for Mac"),
    "inst_brew_svc": ("Service Homebrew", "Homebrew service"),
    "inst_brew": ("Homebrew", "Homebrew"),
    "inst_manual": ("« ollama serve » lancé à la main", "“ollama serve” started by hand"),
    "inst_systemd": ("Service systemd « ollama »", "systemd service “ollama”"),
    "inst_windows": ("Application Windows", "Windows app"),
    "inst_none": ("Non installé", "Not installed"),
    "inst_unknown": ("Non reconnue", "Not recognised"),
    # statuts
    "st_ok": ("Prêt", "Ready"),
    "st_limited": ("Contexte limité", "Limited context"),
    "st_too_big": ("Trop gros", "Too big"),
    "st_skipped": ("Ignoré", "Skipped"),
    "st_error": ("Erreur", "Error"),
    # notes modèles
    "n_cloud": ("Modèle cloud : rien à régler sur cette machine.", "Cloud model: nothing to tune on this machine."),
    "n_read_fail": ("Lecture impossible ({e}).", "Could not read it ({e})."),
    "n_embed": ("Modèle d'embedding : pas concerné.", "Embedding model: not concerned."),
    "where_gpu": ("la mémoire du GPU", "GPU memory"),
    "where_mem": ("la mémoire disponible", "available memory"),
    "n_too_big": ("Dépasse {where} d'environ {over} : une quantification plus légère ou un modèle plus petit "
                  "sera bien plus rapide.",
                  "Exceeds {where} by about {over}: a lighter quantisation or a smaller model will be much faster."),
    "n_limited": ("Contexte réduit à {c} jetons faute de mémoire (visé : {cap}).",
                  "Context reduced to {c} tokens for lack of memory (target: {cap})."),
    "n_adjusted": ("Contexte ajusté à {c} après mesure.", "Context adjusted to {c} after measuring."),
    "n_still_cpu": ("Déborde encore sur le CPU : un modèle plus petit serait plus rapide.",
                    "Still spills onto the CPU: a smaller model would be faster."),
    "n_create_fail": ("Création impossible : {e}", "Could not create it: {e}"),
    "s_api": ("Usage API : les applis clientes fixent leurs propres réglages, rien n'est changé.",
              "API use: client apps set their own values, nothing is changed."),
    "s_thinking": ("Modèle qui raisonne : réglages de l'éditeur conservés, une température basse peut le faire "
                   "tourner en boucle.",
                   "Reasoning model: publisher settings kept, a low temperature can make it loop."),
    "s_fixed": ("Réglages fixés par l'éditeur ({keys}), conservés tels quels.",
                "Values set by the publisher ({keys}), kept as they are."),
    "s_adjusted": ("Ajusté pour l'usage choisi (le modèle n'avait pas de réglage de l'éditeur).",
                   "Adjusted for the chosen use (the model had no publisher values)."),
    # admin
    "admin_prompt": ("OpenBoostLLM a besoin de votre mot de passe pour modifier un réglage système.",
                     "OpenBoostLLM needs your password to change a system setting."),
    "admin_cancel": ("Mot de passe refusé ou fenêtre fermée.", "Password refused or window closed."),
    "admin_unsupported": ("Action non prise en charge sur ce système.", "Action not supported on this system."),
    # journal
    "l_restarted": ("Ollama a redémarré.", "Ollama restarted."),
    "l_restart_refused": ("Redémarrage refusé : {msg}", "Restart refused: {msg}"),
    "l_no_response": ("Ollama ne répond plus après le redémarrage : vérifiez-le à la main.",
                      "Ollama no longer answers after the restart: check it by hand."),
    "l_env_saved": ("Réglages du serveur enregistrés, ils survivront aux redémarrages.",
                    "Server settings saved, they will survive restarts."),
    "i_manual": ("Ollama tourne via « ollama serve » : arrêtez-le, puis relancez-le après « source {file} ».",
                 "Ollama runs via “ollama serve”: stop it, then start it again after “source {file}”."),
    "l_systemd_writing": ("Écriture de la configuration systemd (mot de passe administrateur demandé)...",
                          "Writing the systemd configuration (administrator password requested)..."),
    "l_systemd_refused": ("Configuration systemd refusée : {msg}", "systemd configuration refused: {msg}"),
    "l_systemd_written": ("Configuration écrite dans {path}.", "Configuration written to {path}."),
    "l_win_saved": ("Variables utilisateur enregistrées.", "User variables saved."),
    "i_win": ("Quittez Ollama depuis la barre des tâches puis relancez-le.",
              "Quit Ollama from the taskbar, then start it again."),
    "l_docker_cant": ("Ollama tourne dans Docker : un conteneur lancé ne peut pas changer ses variables.",
                      "Ollama runs in Docker: a running container cannot change its variables."),
    "i_docker": ("Recréez le conteneur avec : {flags}", "Recreate the container with: {flags}"),
    "i_unknown": ("Installation non reconnue : chargez {file} (« source ») puis relancez « ollama serve ».",
                  "Installation not recognised: load {file} (“source”) then restart “ollama serve”."),
    "l_wired_asking": ("Réglage de la mémoire du GPU (mot de passe administrateur demandé)...",
                       "Setting GPU memory (administrator password requested)..."),
    "l_wired_unchanged": ("Limite GPU inchangée : {msg}", "GPU limit unchanged: {msg}"),
    "l_wired_done": ("Mémoire du GPU relevée à {size}, de façon permanente.",
                     "GPU memory raised to {size}, permanently."),
    "revert_txt": ("{app} a relevé de façon PERMANENTE la mémoire utilisable par le GPU à {mb} Mo.\n"
                   "Ce réglage est réappliqué à chaque démarrage du Mac.\n\n"
                   "Pour revenir en arrière, collez cette commande dans le Terminal :\n\n{cmd}\n\n"
                   "Ou relancez {app} et utilisez « Restaurer ».\n",
                   "{app} PERMANENTLY raised the memory the GPU may use to {mb} MB.\n"
                   "This setting is applied again every time the Mac starts.\n\n"
                   "To undo it, paste this command into Terminal:\n\n{cmd}\n\n"
                   "Or open {app} again and use “Restore”.\n"),
    "step_bench_before": ("Mesure avant optimisation", "Measuring before tuning"),
    "step_backup": ("Sauvegarde", "Backup"),
    "l_backup": ("Configuration actuelle sauvegardée ({name}).", "Current configuration saved ({name})."),
    "step_server": ("Serveur Ollama", "Ollama server"),
    "step_variants": ("Création des variantes", "Creating variants"),
    "l_variant": ("{v} (contexte {ctx}{extra})", "{v} (context {ctx}{extra})"),
    "l_variant_s": (", génération ajustée", ", generation adjusted"),
    "step_bench_after": ("Mesure après optimisation", "Measuring after tuning"),
    "l_still_cpu": ("   reste en partie sur le CPU ({gpu} % GPU) même avec {ctx} jetons de contexte",
                    "   still partly on the CPU ({gpu}% GPU) even with {ctx} tokens of context"),
    "l_overflow": ("   déborde sur le CPU ({gpu} % GPU), contexte ramené à {ctx}",
                   "   spills onto the CPU ({gpu}% GPU), context lowered to {ctx}"),
    "step_done": ("Terminé", "Done"),
    "l_report": ("Rapport détaillé : {path}", "Detailed report: {path}"),
    "b_tps": ("jetons/s", "tokens/s"),
    "b_err": ("erreur", "error"),
    "step_restore_env": ("Réglages du serveur (état du {date})", "Server settings (state of {date})"),
    "l_env_restored": ("Variables d'environnement remises comme avant.", "Environment variables restored."),
    "l_systemd_restored": ("Configuration systemd remise comme avant.", "systemd configuration restored."),
    "l_fail": ("Échec : {msg}", "Failed: {msg}"),
    "l_win_restored": ("Variables remises comme avant. Relancez Ollama.", "Variables restored. Restart Ollama."),
    "l_docker_nothing": ("Docker : rien n'avait été modifié dans le conteneur.",
                         "Docker: nothing had been changed in the container."),
    "l_relaunch_without": ("Relancez « ollama serve » sans charger {file}.",
                           "Restart “ollama serve” without loading {file}."),
    "step_gpu": ("Mémoire du GPU", "GPU memory"),
    "l_gpu_default": ("Limite de mémoire du GPU remise à la valeur par défaut de macOS.",
                      "GPU memory limit set back to the macOS default."),
    "l_gpu_value": ("Limite de mémoire du GPU remise à {mb} Mo.", "GPU memory limit set back to {mb} MB."),
    "step_variants_r": ("Variantes", "Variants"),
    "l_deleted": ("Supprimée : {v}", "Deleted: {v}"),
    "l_archived": ("Sauvegardes archivées dans {path}.", "Backups archived in {path}."),
    # dépendances
    "dep_python": ("Version {v} (3.8 minimum).", "Version {v} (3.8 minimum)."),
    "dep_ollama_ok": ("En marche.", "Running."),
    "dep_ollama_stopped": ("Installé mais arrêté.", "Installed but stopped."),
    "dep_ollama_missing": ("Indispensable : c'est lui que l'on optimise.", "Required: it is what gets tuned."),
    "dep_webview_ok": ("Affiche OpenBoostLLM dans sa propre fenêtre.", "Shows OpenBoostLLM in its own window."),
    "dep_webview_missing": ("Facultatif : affiche OpenBoostLLM dans sa propre fenêtre au lieu du navigateur.",
                            "Optional: shows OpenBoostLLM in its own window instead of the browser."),
    "l_venv_create": ("Création de l'environnement isolé ~/.openboostllm/venv ...",
                      "Creating the isolated environment ~/.openboostllm/venv ..."),
    "l_venv_fail": ("Impossible de créer l'environnement : {e}", "Could not create the environment: {e}"),
    "l_webview_dl": ("Téléchargement de pywebview (quelques dizaines de Mo)...",
                     "Downloading pywebview (a few tens of MB)..."),
    "l_webview_fail": ("L'installation de pywebview a échoué.", "pywebview installation failed."),
    "l_webview_ok": ("pywebview installé.", "pywebview installed."),
    "l_webview_bad": ("pywebview installé mais inutilisable ici.", "pywebview installed but unusable here."),
    "l_starting": ("Démarrage d'Ollama...", "Starting Ollama..."),
    "l_started": ("Ollama est en marche (version {v}).", "Ollama is running (version {v})."),
    "l_start_fail": ("Ollama ne répond pas. Lancez-le à la main puis cliquez sur Actualiser.",
                     "Ollama does not answer. Start it by hand, then click Refresh."),
    "l_installed": ("Ollama installé.", "Ollama installed."),
    "l_install_fail": ("L'installation a échoué.", "Installation failed."),
    "l_linux_script": ("Script d'installation officiel d'Ollama (mot de passe administrateur demandé)...",
                       "Official Ollama install script (administrator password requested)..."),
    "l_responds": ("Ollama répond.", "Ollama answers."),
    "w_old": ("Version antérieure à 0.19 : mettez Ollama à jour pour profiter du moteur MLX, nettement plus "
              "rapide sur les puces Apple.",
              "Version older than 0.19: update Ollama to get the MLX engine, much faster on Apple chips."),
    "w_docker_mac": ("Dans Docker sur Mac, Ollama n'a pas accès au GPU et tourne uniquement sur le CPU. "
                     "L'application native est bien plus rapide.",
                     "In Docker on a Mac, Ollama cannot use the GPU and runs on the CPU only. "
                     "The native app is much faster."),
    "w_http_proxy": ("HTTP_PROXY est défini pour Ollama : il peut couper la connexion entre vos applis et le "
                     "serveur. Utilisez plutôt HTTPS_PROXY, qui suffit pour télécharger les modèles.",
                     "HTTP_PROXY is set for Ollama: it can break the connection between your apps and the "
                     "server. Use HTTPS_PROXY instead, which is enough to download models."),
    "w_app_ctx": ("Si vous avez réglé la longueur du contexte dans les réglages de l'app Ollama, elle peut primer "
                  "pour les modèles d'origine. Les variantes -opt gardent leur propre contexte.",
                  "If you set a context length in the Ollama app settings, it may take precedence for the original "
                  "models. The -opt variants keep their own context."),
    "l_unexpected": ("Erreur inattendue : {e}", "Unexpected error: {e}"),
    "e_busy": ("Une opération est déjà en cours.", "An operation is already running."),
    "e_usage": ("Choisissez au moins un usage.", "Pick at least one use."),
    "e_plan": ("Calculez d'abord le plan.", "Compute the plan first."),
    "e_link": ("Lien expiré : relancez OpenBoostLLM.", "Expired link: start OpenBoostLLM again."),
    # lancement
    "g_window_fail": ("Fenêtre indisponible ({e}), ouverture dans le navigateur.",
                      "Window unavailable ({e}), opening in the browser."),
    "g_opened": ("{app} {v} est ouvert dans votre navigateur.", "{app} {v} is open in your browser."),
    "g_url": ("Si rien ne s'affiche, ouvrez : {url}", "If nothing shows up, open: {url}"),
    "g_quit": ("Ctrl+C ou le bouton Quitter pour fermer.", "Ctrl+C or the Quit button to close."),
    "g_closed": ("Fermé.", "Closed."),
    "g_detached": ("OpenBoostLLM est lancé. Vous pouvez fermer cette fenêtre du Terminal.",
                   "OpenBoostLLM is running. You can close this Terminal window."),
    "g_log": ("En cas de souci, le journal est ici : {path}", "If something goes wrong, the log is here: {path}"),
    "b_title": ("{app} : dépendance facultative absente", "{app}: optional dependency missing"),
    "b_l1": ("pywebview affiche l'interface dans sa propre fenêtre. Sans lui, elle s'ouvre dans le navigateur.",
             "pywebview shows the interface in its own window. Without it, it opens in the browser."),
    "b_l2": ("Il s'installe dans ~/.openboostllm/venv, sans toucher au Python du système.",
             "It installs into ~/.openboostllm/venv, without touching the system Python."),
    "b_ask": ("Le télécharger maintenant ? [O/n] ", "Download it now? [Y/n] "),
    "b_continue": ("On continue dans le navigateur.", "Continuing in the browser."),
    "b_skip": ("D'accord, je ne poserai plus la question (installable plus tard depuis l'interface).",
               "OK, I won't ask again (you can install it later from the interface)."),
    # CLI
    "c_mode": ("mode terminal, serveur {host}", "terminal mode, server {host}"),
    "c_deps": ("Dépendances", "Dependencies"),
    "c_absent": ("absent", "missing"),
    "c_stopped": ("arrêté", "stopped"),
    "c_running": ("en marche", "running"),
    "c_ask_brew": ("Installer Ollama avec Homebrew ?", "Install Ollama with Homebrew?"),
    "c_ask_linux": ("Installer Ollama avec le script officiel (curl ollama.com/install.sh) ?",
                    "Install Ollama with the official script (curl ollama.com/install.sh)?"),
    "c_download": ("Téléchargez-le sur https://ollama.com/download puis relancez OpenBoostLLM.",
                   "Download it from https://ollama.com/download then start OpenBoostLLM again."),
    "c_ask_start": ("Démarrer Ollama ?", "Start Ollama?"),
    "c_no_answer": ("Ollama ne répond pas sur {host}.", "Ollama does not answer at {host}."),
    "c_machine": ("Machine", "Machine"),
    "c_system": ("Système", "System"),
    "c_chip": ("Puce", "Chip"),
    "c_chip_v": ("{cpu}, {n} cœurs dont {p} performance", "{cpu}, {n} cores incl. {p} performance"),
    "c_gpu_cores": (", GPU {n} cœurs", ", {n}-core GPU"),
    "c_memory": ("Mémoire", "Memory"),
    "c_mem_v": ("{ram} unifiée, environ {b} utilisables par le GPU", "{ram} unified, about {b} usable by the GPU"),
    "c_cpu_v": ("{cpu}, {n} cœurs", "{cpu}, {n} cores"),
    "c_no_gpu": ("Aucun GPU exploitable : tout tournera sur le CPU.", "No usable GPU: everything will run on the CPU."),
    "c_usage_q": ("À quoi va servir Ollama ?", "What will Ollama be used for?"),
    "c_usage_hint": ("Plusieurs choix possibles, séparés par des virgules (ex : 2,3).",
                     "Several choices allowed, separated by commas (e.g. 2,3)."),
    "c_choice": ("Votre choix :", "Your choice:"),
    "c_not_understood": ("Réponse non comprise.", "Answer not understood."),
    "c_bad_usage": ("Usage inconnu : {bad} (possibles : {ok})", "Unknown use: {bad} (valid: {ok})"),
    "c_sampling_hint": ("Réglages de génération : température plus basse pour le code et les documents. Jamais "
                        "appliqués aux modèles qui raisonnent ni à ceux dont l'éditeur a fixé ces valeurs.",
                        "Generation settings: lower temperature for code and documents. Never applied to reasoning "
                        "models or to models whose publisher set these values."),
    "c_sampling_q": ("Ajuster aussi les réglages de génération ?", "Also adjust generation settings?"),
    "c_analyse": ("Analyse des modèles...", "Analysing models..."),
    "c_dry": ("Mode --dry-run : rien n'a été modifié", "--dry-run mode: nothing was changed"),
    "c_nothing": ("Rien à faire.", "Nothing to do."),
    "c_server_t": ("Serveur Ollama ({label})", "Ollama server ({label})"),
    "c_h_var": ("variable", "variable"), "c_h_cur": ("actuel", "current"), "c_h_new": ("proposé", "proposed"),
    "c_h_why": ("pourquoi", "why"), "c_default": ("défaut", "default"),
    "c_gpu_t": ("Mémoire du GPU (Mac)", "GPU memory (Mac)"),
    "c_gpu_line": ("Relever la mémoire utilisable par le GPU de {a} à {b}.", "Raise the memory usable by the GPU from {a} to {b}."),
    "c_gpu_already": ("Mémoire du GPU déjà relevée de façon permanente par OpenBoostLLM.",
                      "GPU memory already raised permanently by OpenBoostLLM."),
    "c_models_t": ("Modèles", "Models"),
    "c_h_model": ("modèle", "model"), "c_h_size": ("taille", "size"), "c_h_engine": ("moteur", "engine"),
    "c_h_quant": ("quantif", "quant"), "c_h_max": ("ctx max", "max ctx"), "c_h_ctx": ("ctx choisi", "chosen ctx"),
    "c_h_status": ("statut", "status"),
    "c_gen": ("{name} : génération {s}. {note}", "{name}: generation {s}. {note}"),
    "c_gen_same": ("inchangée", "unchanged"),
    "c_mlx": ("{name} : une version MLX existe, souvent bien plus rapide : ollama pull {alt}",
              "{name}: an MLX version exists, often much faster: ollama pull {alt}"),
    "c_apply_t": ("Application", "Applying"),
    "c_q_server": ("Appliquer les réglages du serveur ?", "Apply the server settings?"),
    "c_perm1": ("ATTENTION : ce réglage est PERMANENT.", "WARNING: this setting is PERMANENT."),
    "c_perm2": ("Il reste actif après chaque redémarrage du Mac, jusqu'à ce que vous l'annuliez.",
                "It stays active after every Mac restart, until you undo it."),
    "c_perm3": ("Il demande le mot de passe administrateur.", "It asks for the administrator password."),
    "c_perm_yes": ("Non appliqué en mode --yes : il faut le confirmer à la main.",
                   "Not applied with --yes: it must be confirmed by hand."),
    "c_q_gpu": ("Relever la mémoire du GPU à {b} ?", "Raise GPU memory to {b}?"),
    "c_type_perm": ("Tapez PERMANENT pour confirmer :", "Type PERMANENT to confirm:"),
    "c_perm_no": ("Confirmation non reçue, réglage ignoré.", "No confirmation, setting skipped."),
    "c_q_variants": ("Créer {n} variante(s) « -{s} » ?", "Create {n} “-{s}” variant(s)?"),
    "c_q_bench": ("Mesurer les performances avant/après ? (30 s à 2 min par modèle)",
                  "Measure performance before/after? (30 s to 2 min per model)"),
    "c_summary": ("Bilan", "Summary"),
    "c_h_use": ("à utiliser", "use this"), "c_h_ctx2": ("contexte", "context"),
    "c_h_before": ("avant", "before"), "c_h_after": ("après", "after"),
    "c_use_names": ("Utilisez ces noms (ex : {v}) dans vos applis.", "Use these names (e.g. {v}) in your apps."),
    "c_gpu_perm": ("Mémoire du GPU relevée de façon PERMANENTE.", "GPU memory raised PERMANENTLY."),
    "c_gpu_revert": ("Pour revenir en arrière plus tard, collez cette commande dans le Terminal :",
                     "To undo it later, paste this command into Terminal:"),
    "c_gpu_saved": ("Commande aussi enregistrée dans {file}", "Command also saved in {file}"),
    "c_undo_all": ("Pour tout annuler : python3 openboostllm.py --cli --restore",
                   "To undo everything: python3 openboostllm.py --cli --restore"),
    "c_restore_t": ("Restauration", "Restore"),
    "c_nothing_restore": ("Rien à restaurer.", "Nothing to restore."),
    "c_q_r_server": ("Remettre les réglages du serveur du {date} ?", "Put back the server settings from {date}?"),
    "c_q_r_gpu": ("Annuler la limite permanente de mémoire du GPU ?", "Undo the permanent GPU memory limit?"),
    "c_variants_l": ("Variantes : {v}", "Variants: {v}"),
    "c_q_r_variants": ("Supprimer ces {n} variantes ?", "Delete these {n} variants?"),
    "c_yes_no": ("O/n", "Y/n"), "c_no_yes": ("o/N", "y/N"),
    "c_interrupted": ("Interrompu.", "Interrupted."),
}


def tr(key, **kw):
    pair = MSG.get(key)
    if not pair:
        return key
    s = pair[0 if LANG == "fr" else 1]
    return s.format(**kw) if kw else s


def trn(note):
    """Traduit une note stockée sous forme (clé, paramètres)."""
    if not note:
        return ""
    if isinstance(note, (list, tuple)):
        kw = dict(note[1] or {})
        for k in ("c", "cap"):
            if isinstance(kw.get(k), int):
                kw[k] = nfmt(kw[k])
        if isinstance(kw.get("over"), int):
            kw["over"] = gb(kw["over"])
        if kw.get("where") in ("where_gpu", "where_mem"):
            kw["where"] = tr(kw["where"])
        return tr(note[0], **kw)
    return str(note)


def detect_lang():
    cfg = load_config()
    if cfg.get("lang") in ("fr", "en"):
        return cfg["lang"]
    cands = [os.environ.get(v, "") for v in ("LC_ALL", "LC_MESSAGES", "LANG")]
    if OS == "Darwin":
        rc, out, _ = sh(["defaults", "read", "-g", "AppleLanguages"])
        if rc == 0:
            m = re.search(r'"?([a-zA-Z]{2})[-_"]', out)
            if m:
                cands.insert(0, m.group(1))
    try:
        cands.append(locale.getlocale()[0] or "")
    except Exception:
        pass
    for c in cands:
        if c and c.lower()[:2] in ("fr", "en"):
            return c.lower()[:2]
    return "en"


def set_lang(lang, persist=False):
    global LANG
    if lang in ("fr", "en"):
        LANG = lang
        if persist:
            cfg = load_config()
            cfg["lang"] = lang
            save_config(cfg)


# =========================================================================== utilitaires

# Windows : sans ce drapeau, chaque commande lancée depuis pythonw ouvre une fenêtre de console.
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def is_tty(f):
    """Sous pythonw (Windows), sys.stdin et sys.stdout valent None."""
    return f is not None and f.isatty()


def sh(cmd, timeout=30):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, creationflags=NO_WINDOW)
        return r.returncode, r.stdout.strip(), r.stderr.strip()
    except (FileNotFoundError, PermissionError, subprocess.TimeoutExpired, OSError) as e:
        return 127, "", str(e)


def which(x):
    return shutil.which(x) is not None


def is_root():
    return hasattr(os, "geteuid") and os.geteuid() == 0


def parse_version(v):
    nums = re.findall(r"\d+", v or "")
    return tuple(int(n) for n in nums[:3]) if nums else (0, 0, 0)


def gb(b):
    if b is None:
        return "?"
    v = f"{b / GiB:.1f}"
    return v.replace(".", ",") + " Go" if LANG == "fr" else v + " GB"


def nfmt(n):
    s = f"{int(n):,}"
    return s.replace(",", " ") if LANG == "fr" else s


def now_id():
    return datetime.now().strftime("%Y%m%d-%H%M%S-%f")


def load_config():
    try:
        return json.loads(CONFIG_FILE.read_text())
    except Exception:
        return {}


def save_config(cfg):
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_FILE.write_text(json.dumps(cfg, indent=2))


class Logger:
    def __init__(self, echo=None):
        self.lines = []
        self.echo = echo
        self.lock = threading.Lock()

    def __call__(self, msg, level="info"):
        with self.lock:
            self.lines.append({"l": level, "m": msg})
        if self.echo:
            self.echo(msg, level)

    def step(self, msg):
        self(msg, "step")

    def ok(self, msg):
        self(msg, "ok")

    def warn(self, msg):
        self(msg, "warn")

    def err(self, msg):
        self(msg, "err")


# =========================================================================== matériel

@dataclass
class Hardware:
    os: str
    arch: str
    os_version: str
    cpu_name: str = "?"
    cpu_physical: int = 1
    cpu_perf: int = 1
    ram: int = 0
    gpu_kind: str = "none"
    gpus: list = field(default_factory=list)
    gpu_cores: int = 0
    wired_limit_mb: int = 0

    @property
    def apple(self):
        return self.gpu_kind == "apple"

    def default_metal_budget(self):
        return int(self.ram * (0.75 if self.ram >= 64 * GiB else 0.67))

    def gpu_budget(self):
        if self.apple:
            if self.wired_limit_mb > 0:
                return self.wired_limit_mb * MiB
            return self.default_metal_budget()
        if self.gpus:
            return sum(v for _, v in self.gpus) - 512 * MiB * len(self.gpus)
        return int(self.ram - max(2 * GiB, self.ram * 0.3))

    def to_dict(self):
        label = {"Darwin": "macOS", "Linux": "Linux", "Windows": "Windows"}.get(self.os, self.os)
        return dict(os=self.os, os_label=label, os_version=self.os_version, arch=self.arch,
                    cpu=self.cpu_name, cores=self.cpu_physical, perf=self.cpu_perf, ram=self.ram,
                    gpu_kind=self.gpu_kind, gpus=[{"name": n, "vram": v} for n, v in self.gpus],
                    gpu_cores=self.gpu_cores, budget=self.gpu_budget(),
                    wired_limit_mb=self.wired_limit_mb, wired_persistent=WIRED_DAEMON.exists())


def detect_hardware():
    hw = Hardware(os=OS, arch=platform.machine(),
                  os_version=platform.mac_ver()[0] if OS == "Darwin" else platform.release())
    if OS == "Darwin":
        def sc(k):
            rc, out, _ = sh(["sysctl", "-n", k])
            return out if rc == 0 else ""
        hw.cpu_name = sc("machdep.cpu.brand_string") or "Mac"
        hw.ram = int(sc("hw.memsize") or 0)
        hw.cpu_physical = int(sc("hw.physicalcpu") or os.cpu_count() or 1)
        hw.cpu_perf = int(sc("hw.perflevel0.physicalcpu") or hw.cpu_physical)
        if hw.arch == "arm64":
            hw.gpu_kind = "apple"
            wl = sc("iogpu.wired_limit_mb")
            hw.wired_limit_mb = int(wl) if wl.isdigit() else 0
            rc, out, _ = sh(["system_profiler", "SPDisplaysDataType", "-json"], timeout=30)
            try:
                hw.gpu_cores = int(json.loads(out)["SPDisplaysDataType"][0].get("sppci_cores", 0))
            except Exception:
                pass
    elif OS == "Linux":
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal:"):
                    hw.ram = int(line.split()[1]) * 1024
        except OSError:
            pass
        try:
            m = re.search(r"model name\s*:\s*(.+)", Path("/proc/cpuinfo").read_text())
            hw.cpu_name = m.group(1).strip() if m else "?"
        except OSError:
            pass
        rc, out, _ = sh(["lscpu", "-p=CORE,SOCKET"])
        cores = {l for l in out.splitlines() if l and not l.startswith("#")} if rc == 0 else set()
        hw.cpu_physical = len(cores) or os.cpu_count() or 1
        hw.cpu_perf = hw.cpu_physical
        _detect_nvidia(hw)
        if not hw.gpus:
            for p in sorted(Path("/sys/class/drm").glob("card*/device/mem_info_vram_total")):
                try:
                    v = int(p.read_text().strip())
                except (OSError, ValueError):
                    continue
                if v >= 2 * GiB:
                    hw.gpus.append(("AMD GPU", v))
            if hw.gpus:
                hw.gpu_kind = "amd"
    elif OS == "Windows":
        try:
            hw.ram = _win_memory().ullTotalPhys
        except Exception:
            pass
        hw.cpu_name = platform.processor() or "?"
        hw.cpu_physical = max(1, (os.cpu_count() or 2) // 2)
        rc, out, _ = sh(["powershell", "-NoProfile", "-Command",
                         "$p = Get-CimInstance Win32_Processor; ($p | Select-Object -First 1).Name; "
                         "($p | Measure-Object NumberOfCores -Sum).Sum"], timeout=20)
        lines = [l.strip() for l in out.splitlines() if l.strip()]
        if rc == 0 and len(lines) >= 2 and lines[-1].isdigit():
            hw.cpu_name, hw.cpu_physical = lines[0], int(lines[-1])
        hw.cpu_perf = hw.cpu_physical
        _detect_nvidia(hw)
    return hw


def _win_memory():
    import ctypes

    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
    st = MS()
    st.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
    return st


def _detect_nvidia(hw):
    if not which("nvidia-smi"):
        return
    rc, out, _ = sh(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
    if rc != 0:
        return
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[1].isdigit():
            hw.gpus.append((parts[0], int(parts[1]) * MiB))
    if hw.gpus:
        hw.gpu_kind = "nvidia"


# =========================================================================== installation d'Ollama

@dataclass
class Install:
    kind: str
    label_key: str
    container: str = ""

    @property
    def label(self):
        return tr(self.label_key, name=self.container) if self.label_key else ""


def _native_running():
    rc, out, _ = sh(["pgrep", "-x", "ollama"])
    return rc == 0 and bool(out)


def ollama_installed():
    if which("ollama"):
        return True
    if OS == "Darwin":
        return Path("/Applications/Ollama.app").exists() or (Path.home() / "Applications/Ollama.app").exists()
    if OS == "Windows":
        return (Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe").exists()
    return False


def detect_install():
    if which("docker"):
        rc, out, _ = sh(["docker", "ps", "--format", "{{.Names}}\t{{.Image}}\t{{.Ports}}"], timeout=10)
        if rc == 0:
            for line in out.splitlines():
                parts = line.split("\t")
                if len(parts) >= 3 and "ollama" in parts[1].lower() and "11434" in parts[2]:
                    if not _native_running():
                        return Install("docker", "inst_docker", container=parts[0])
    if OS == "Darwin":
        rc, out, _ = sh(["pgrep", "-f", "Ollama.app"])
        if rc == 0 and out:
            return Install("macos-app", "inst_macapp")
        if which("brew"):
            rc, out, _ = sh(["brew", "services", "list"], timeout=20)
            if rc == 0 and re.search(r"^ollama\s+started", out, re.M):
                return Install("brew", "inst_brew_svc")
        if _native_running():
            return Install("macos-manual", "inst_manual")
        if Path("/Applications/Ollama.app").exists() or (Path.home() / "Applications/Ollama.app").exists():
            return Install("macos-app", "inst_macapp")
        if which("brew") and sh(["brew", "list", "--formula", "ollama"], timeout=20)[0] == 0:
            return Install("brew", "inst_brew")
    elif OS == "Linux":
        rc, out, _ = sh(["systemctl", "show", "ollama", "-p", "LoadState", "--value"])
        if rc == 0 and out.strip() == "loaded":
            return Install("systemd", "inst_systemd")
        if _native_running():
            return Install("linux-manual", "inst_manual")
    elif OS == "Windows" and ollama_installed():
        return Install("windows", "inst_windows")
    if not ollama_installed():
        return Install("none", "inst_none")
    return Install("unknown", "inst_unknown")


def read_current_env(inst, names=ALL_VARS):
    env = {}
    k = inst.kind
    if k in ("macos-app", "brew", "macos-manual"):
        for v in names:
            rc, out, _ = sh(["launchctl", "getenv", v])
            env[v] = out if (rc == 0 and out) else None
            if k == "macos-manual" and env[v] is None:
                env[v] = os.environ.get(v)
    elif k == "systemd":
        rc, out, _ = sh(["systemctl", "show", "ollama", "-p", "Environment", "--value"])
        found = {}
        if rc == 0:
            try:
                for item in shlex.split(out):
                    if "=" in item:
                        a, b = item.split("=", 1)
                        found[a] = b
            except ValueError:
                pass
        env = {v: found.get(v) for v in names}
    elif k == "docker":
        rc, out, _ = sh(["docker", "inspect", "-f", "{{json .Config.Env}}", inst.container])
        found = {}
        try:
            for item in json.loads(out):
                a, _, b = item.partition("=")
                found[a] = b
        except Exception:
            pass
        env = {v: found.get(v) for v in names}
    elif k == "windows":
        for v in names:
            rc, out, _ = sh(["reg", "query", r"HKCU\Environment", "/v", v])
            m = re.search(rf"{v}\s+REG_\w+\s+(.*)", out) if rc == 0 else None
            env[v] = m.group(1).strip() if m else None
    else:
        env = {v: os.environ.get(v) for v in names}
    return env


# =========================================================================== API Ollama

class Ollama:
    def __init__(self, host=None):
        host = host or os.environ.get("OLLAMA_HOST") or "127.0.0.1:11434"
        if "://" not in host:
            host = "http://" + host
        scheme, rest = host.split("://", 1)
        hostport = rest.split("/")[0]
        if hostport.startswith("0.0.0.0"):
            hostport = hostport.replace("0.0.0.0", "127.0.0.1", 1)
        if ":" not in hostport.split("]")[-1]:
            hostport += ":11434"
        self.base = f"{scheme}://{hostport}"

    def req(self, method, path, data=None, timeout=30):
        body = json.dumps(data).encode() if data is not None else None
        r = urllib.request.Request(self.base + path, data=body, method=method,
                                   headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            txt = resp.read().decode("utf-8", "replace")
        if not txt.strip():
            return {}
        try:
            return json.loads(txt)
        except json.JSONDecodeError:
            lines = [l for l in txt.splitlines() if l.strip()]
            return json.loads(lines[-1]) if lines else {}

    def up(self):
        try:
            self.req("GET", "/api/version", timeout=3)
            return True
        except Exception:
            return False

    def wait_up(self, timeout=90):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.up():
                return True
            time.sleep(1)
        return False

    def version(self):
        try:
            return self.req("GET", "/api/version", timeout=5).get("version", "?")
        except Exception:
            return ""

    def tags(self):
        return self.req("GET", "/api/tags").get("models", [])

    def show(self, name):
        return self.req("POST", "/api/show", {"model": name}, timeout=60)

    def ps(self):
        try:
            return self.req("GET", "/api/ps").get("models", [])
        except Exception:
            return []

    def create(self, name, base, params):
        try:
            return self.req("POST", "/api/create",
                            {"model": name, "from": base, "parameters": params, "stream": False}, timeout=900)
        except urllib.error.HTTPError:
            mf = f"FROM {base}\n"
            for k, v in params.items():
                for item in (v if isinstance(v, list) else [v]):
                    val = json.dumps(item, ensure_ascii=False) if isinstance(item, str) else item
                    mf += f"PARAMETER {k} {val}\n"
            return self.req("POST", "/api/create", {"name": name, "modelfile": mf, "stream": False}, timeout=900)

    def delete(self, name):
        return self.req("DELETE", "/api/delete", {"model": name})

    def generate(self, model, prompt, options, timeout=900, **extra):
        body = {"model": model, "prompt": prompt, "stream": False, "options": options, "keep_alive": "5m"}
        body.update(extra)
        return self.req("POST", "/api/generate", body, timeout=timeout)

    def unload(self, model):
        try:
            self.req("POST", "/api/generate", {"model": model, "keep_alive": 0}, timeout=60)
        except Exception:
            pass


# =========================================================================== droits administrateur

def b64_write_cmd(path, content):
    data = base64.b64encode(content.encode()).decode()
    flag = "-D" if OS == "Darwin" else "-d"
    d = os.path.dirname(path)
    return f"mkdir -p {shlex.quote(d)} && echo {data} | base64 {flag} > {shlex.quote(path)}"


def run_admin(script, interactive_terminal=False):
    if is_root():
        r = subprocess.run(["/bin/sh", "-c", script], capture_output=True, text=True)
    elif interactive_terminal and which("sudo"):
        r = subprocess.run(["sudo", "/bin/sh", "-c", script], text=True)
        return r.returncode == 0, ""
    elif OS == "Darwin":
        esc = script.replace("\\", "\\\\").replace('"', '\\"')
        prompt = tr("admin_prompt").replace('"', "'")
        r = subprocess.run(["osascript", "-e",
                            f'do shell script "{esc}" with prompt "{prompt}" with administrator privileges'],
                           capture_output=True, text=True)
    elif OS == "Linux":
        if which("pkexec") and (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            r = subprocess.run(["pkexec", "/bin/sh", "-c", script], capture_output=True, text=True)
        else:
            r = subprocess.run(["sudo", "-n", "/bin/sh", "-c", script], capture_output=True, text=True)
    else:
        return False, tr("admin_unsupported")
    msg = (r.stderr or r.stdout or "").strip()
    if "User canceled" in msg or "(-128)" in msg:
        msg = tr("admin_cancel")
    return r.returncode == 0, msg


# =========================================================================== plan

def usage_label(k):
    return tr("u_" + k)


def merge_usages(keys):
    ps = [USAGES[k] for k in keys]
    return dict(
        keys=keys,
        ctx=max(p["ctx"] for p in ps),
        ctx_big=max(p["ctx_big"] for p in ps),
        parallel=max(p["parallel"] for p in ps),
        keep=max((p["keep"] for p in ps), key=KEEP_ORDER.index),
        batch=max(p["batch"] for p in ps),
        loaded=max(p["loaded"] for p in ps),
    )


def sampling_profile(keys):
    cands = [SAMPLING[k] for k in keys if SAMPLING.get(k)]
    if not cands:
        return None
    return dict(min(cands, key=lambda d: d["temperature"]))


def server_plan(hw, prof):
    budget = hw.gpu_budget()
    target = prof["ctx_big"] if budget >= 48 * GiB else prof["ctx"]
    par = prof["parallel"]
    if par > 1:
        par = 4 if budget >= 32 * GiB else (2 if budget >= 12 * GiB else 1)
    loaded = min(prof["loaded"], 1 if budget < 14 * GiB else (2 if budget < 48 * GiB else 3))
    kv = "q4_0" if (budget < 10 * GiB and target >= 16384) else "q8_0"
    default_ctx = target
    if budget < 12 * GiB:
        default_ctx = min(target, 8192)
    elif budget < 24 * GiB:
        default_ctx = min(target, 16384)
    env = {
        "OLLAMA_FLASH_ATTENTION": "1",
        "OLLAMA_KV_CACHE_TYPE": kv,
        "OLLAMA_NUM_PARALLEL": str(par),
        "OLLAMA_MAX_LOADED_MODELS": str(loaded),
        "OLLAMA_KEEP_ALIVE": prof["keep"],
        "OLLAMA_CONTEXT_LENGTH": str(default_ctx),
    }
    if hw.apple:
        if par == 1:
            env["OLLAMA_NUM_PARALLEL"] = "0"  # 0 = MLX choisit lui-même ; les GGUF restent à 1
        env["OLLAMA_KV_CACHE_POLICY"] = ("lean" if hw.ram <= 16 * GiB else
                                         "warm" if hw.ram >= 48 * GiB else "balanced")
        try:
            total = shutil.disk_usage(Path.home()).total
        except OSError:
            total = 0
        # Ollama garde sinon jusqu'à 10 % du disque ; plafond 20 Gio, 5 % du disque, au moins 2 Gio
        env["OLLAMA_KV_CACHE_DISK_SIZE"] = f"{max(2, min(20, total * 5 // 100 // GiB))}GiB"
    return env, target


def propose_wired_limit(hw):
    if not hw.apple or hw.ram < 24 * GiB:
        return None
    ram_mb = hw.ram // MiB
    proposed = ram_mb - max(8192, int(ram_mb * 0.2))
    current = hw.wired_limit_mb or hw.default_metal_budget() // MiB
    return proposed if proposed > current + 1024 else None


def all_backups():
    return sorted(BACKUP_DIR.glob("*.json")) if BACKUP_DIR.exists() else []


def wired_revert_value(hw):
    for f in all_backups():
        try:
            d = json.loads(f.read_text())
            if "wired_before_obl_mb" in d:
                return int(d["wired_before_obl_mb"])
        except Exception:
            continue
    return 0 if WIRED_DAEMON.exists() else hw.wired_limit_mb


def wired_revert_cmd(prev_mb):
    return (f"sudo launchctl bootout system/{WIRED_LABEL}; "
            f"sudo rm -f {WIRED_DAEMON}; "
            f"sudo sysctl iogpu.wired_limit_mb={prev_mb}")


@dataclass
class ModelPlan:
    name: str
    variant: str = ""
    size: int = 0
    params_b: float = 0.0
    quant: str = ""
    fmt: str = ""
    engine: str = ""
    arch: str = ""
    caps: list = field(default_factory=list)
    max_ctx: int = 0
    kv_tok: float = 0.0
    target_ctx: int = 0
    chosen_ctx: int = 0
    params: dict = field(default_factory=dict)
    sampling: dict = field(default_factory=dict)
    sampling_note: tuple = ()
    status: str = ""
    note: tuple = ()
    mlx_alt: str = ""
    bench_before: dict = field(default_factory=dict)
    bench_after: dict = field(default_factory=dict)

    @property
    def selectable(self):
        return self.status in ("ok", "limited")

    def to_client(self):
        perf = {k: self.params[k] for k in ("num_ctx", "num_thread", "num_batch") if k in self.params}
        return dict(name=self.name, variant=self.variant, size=self.size, engine=self.engine, quant=self.quant,
                    max_ctx=self.max_ctx, target_ctx=self.target_ctx, chosen_ctx=self.chosen_ctx,
                    status=self.status, note=trn(self.note), mlx_alt=self.mlx_alt, perf=perf,
                    sampling=self.sampling, sampling_note=trn(self.sampling_note), selectable=self.selectable)


def split_name(name):
    last = name.split("/")[-1]
    if ":" in last:
        repo, _, tag = name.rpartition(":")
    else:
        repo, tag = name, "latest"
    return repo, tag


def variant_name(name):
    repo, tag = split_name(name)
    first = repo.split("/")[0]
    if "/" in repo and "." in first:
        repo = repo.split("/", 1)[1]                 # sans l'hôte (hf.co...), mais avec l'espace de noms
    return f"{repo}:{SUFFIX if tag == 'latest' else tag + '-' + SUFFIX}"


def is_variant(name):
    _, tag = split_name(name or "")
    return tag == SUFFIX or tag.endswith("-" + SUFFIX)


def parse_param_size(s):
    m = re.match(r"([\d.]+)\s*([KMBT])", (s or "").upper())
    if not m:
        return 0.0
    return float(m.group(1)) * {"K": 1e-6, "M": 1e-3, "B": 1.0, "T": 1e3}[m.group(2)]


def parse_modelfile_params(text):
    out = {}
    for line in (text or "").splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) != 2:
            continue
        k, v = parts[0], parts[1].strip()
        if len(v) >= 2 and v[0] == v[-1] == '"':
            try:
                v = json.loads(v)
            except json.JSONDecodeError:
                v = v[1:-1]
        else:
            try:
                v = int(v)
            except ValueError:
                try:
                    v = float(v)
                except ValueError:
                    pass
        if k in out:
            out[k] = out[k] if isinstance(out[k], list) else [out[k]]
            out[k].append(v)
        elif k == "stop":
            out[k] = [v]
        else:
            out[k] = v
    return out


def kv_bytes_per_token(mi, arch, params_b, elem_bytes):
    def g(key):
        return mi.get(f"{arch}.{key}")

    def scalar(x):
        if isinstance(x, list):
            vals = [v for v in x if v]
            return max(vals) if vals else 0
        return x

    layers = g("block_count")
    n_head = scalar(g("attention.head_count"))
    n_kv = g("attention.head_count_kv") or n_head
    emb = g("embedding_length")
    klen = g("attention.key_length")
    vlen = g("attention.value_length")
    if not klen and emb and n_head:
        klen = emb // n_head
    vlen = vlen or klen
    total_heads = sum(v for v in n_kv if v) if isinstance(n_kv, list) else (layers or 0) * (n_kv or 0)
    if total_heads and klen:
        return total_heads * (klen + vlen) * elem_bytes
    return 131072 * max(params_b, 1.0) / 8 * elem_bytes / 2


def overhead_bytes(weights, ctx):
    return int(0.6 * GiB + 0.04 * weights + ctx * 4096)


def pick_ctx(weights, kv_tok, budget, target, model_max, parallel):
    limit = min(target, model_max) if model_max else target
    best = None
    for c in CTX_STEPS:
        if c > limit:
            break
        if weights + kv_tok * c * parallel + overhead_bytes(weights, c) <= budget:
            best = c
    return best


def find_mlx_alt(name):
    repo, tag = split_name(name)
    if "/" in repo or tag.endswith("mlx"):
        return ""
    cands = []
    for t in (f"{tag}-mlx", f"{tag.split('-')[0]}-mlx"):
        if t not in cands and not t.startswith("latest"):
            cands.append(t)
    for t in cands:
        r = urllib.request.Request(f"{REGISTRY}/v2/library/{repo}/manifests/{t}", method="HEAD",
                                   headers={"Accept": "application/vnd.docker.distribution.manifest.v2+json"})
        try:
            with urllib.request.urlopen(r, timeout=4) as resp:
                if resp.status == 200:
                    return f"{repo}:{t}"
        except Exception:
            continue
    return ""


def sampling_for_model(base_params, caps, profile):
    if profile is None:
        return {}, ("s_api", {})
    if "thinking" in caps:
        return {}, ("s_thinking", {})
    fixed = sorted(k for k in base_params if k in SAMPLING_KEYS)
    if fixed:
        return {}, ("s_fixed", {"keys": ", ".join(fixed)})
    return dict(profile), ("s_adjusted", {})


@dataclass
class Plan:
    usages: list
    prof: dict
    env: dict
    prev_env: dict
    target: int
    sampling_on: bool
    wired_mb: int | None
    models: list
    missing: list = field(default_factory=list)
    imported: str = ""

    @property
    def env_changed(self):
        return any(self.prev_env.get(k) != v for k, v in self.env.items())

    @property
    def label(self):
        return " + ".join(usage_label(k) for k in self.usages)


def compute_plan(ctx, usage_keys, sampling_on, only=None, offline=False):
    hw, api = ctx.hw, ctx.api
    inst = detect_install()
    ctx.inst = inst
    prof = merge_usages(usage_keys)
    env, target = server_plan(hw, prof)
    prev_env = read_current_env(inst)
    budget = hw.gpu_budget()
    parallel = int(env["OLLAMA_NUM_PARALLEL"]) or 1
    kv_type = env["OLLAMA_KV_CACHE_TYPE"]
    sprof = sampling_profile(usage_keys) if sampling_on else None
    version_mlx = parse_version(api.version()) >= (0, 19, 0)
    models = []
    for t in api.tags():
        name = t.get("name") or t.get("model")
        if not name or is_variant(name):
            continue
        if only and not any(o in name for o in only):
            continue
        p = ModelPlan(name=name, variant=variant_name(name), size=int(t.get("size") or 0))
        models.append(p)
        if t.get("remote_host") or name.endswith(":cloud") or name.endswith("-cloud"):
            p.status, p.note = "skipped", ("n_cloud", {})
            continue
        try:
            info = api.show(name)
        except Exception as e:
            p.status, p.note = "skipped", ("n_read_fail", {"e": str(e)})
            continue
        mi = info.get("model_info") or {}
        det = info.get("details") or {}
        p.caps = info.get("capabilities") or []
        p.arch = mi.get("general.architecture", "") or det.get("family", "")
        p.fmt = (det.get("format") or "gguf").lower()
        p.quant = det.get("quantization_level", "")
        p.params_b = parse_param_size(det.get("parameter_size")) or (mi.get("general.parameter_count", 0) / 1e9)
        p.engine = "llama.cpp" if p.fmt == "gguf" else ("MLX" if hw.apple else p.fmt)
        p.max_ctx = int(mi.get(f"{p.arch}.context_length") or 0)
        if "completion" not in p.caps and "embedding" in p.caps:
            p.status, p.note = "skipped", ("n_embed", {})
            continue
        elem = KV_BYTES["f16"] if p.engine == "MLX" else KV_BYTES.get(kv_type, 2.0)
        p.kv_tok = kv_bytes_per_token(mi, p.arch, p.params_b, elem)
        p.target_ctx = target
        c = pick_ctx(p.size, p.kv_tok, budget, target, p.max_ctx, parallel)
        if c is None:
            over = p.size + overhead_bytes(p.size, 2048) - budget
            p.status = "too_big"
            p.note = ("n_too_big", {"where": "where_gpu" if hw.gpu_kind != "none" else "where_mem",
                                    "over": int(max(over, 0))})
            continue
        p.chosen_ctx = c
        base = parse_modelfile_params(info.get("parameters", ""))
        new = dict(base)
        new["num_ctx"] = c
        new["num_thread"] = hw.cpu_perf if hw.apple else hw.cpu_physical
        free_after = budget - (p.size + p.kv_tok * c * parallel + overhead_bytes(p.size, c))
        if prof["batch"] > 512 and free_after > 1.5 * GiB:
            new["num_batch"] = prof["batch"]
        if sampling_on:
            p.sampling, p.sampling_note = sampling_for_model(base, p.caps, sprof)
            new.update(p.sampling)
        p.params = new
        cap = min(target, p.max_ctx) if p.max_ctx else target
        if c < cap:
            p.status, p.note = "limited", ("n_limited", {"c": c, "cap": cap})
        else:
            p.status = "ok"
    if hw.apple and version_mlx and not offline:
        todo = [p for p in models if p.fmt == "gguf" and p.status in ("ok", "limited", "too_big")]
        if todo:
            with ThreadPoolExecutor(max_workers=6) as ex:
                for p, alt in zip(todo, ex.map(lambda m: find_mlx_alt(m.name), todo)):
                    p.mlx_alt = alt
    return Plan(usage_keys, prof, env, prev_env, target, sampling_on, propose_wired_limit(hw), models)


def plan_to_client(ctx, plan):
    hw = ctx.hw
    rows = [dict(var=k, current=plan.prev_env.get(k), proposed=v, why=tr("why_" + k),
                 changed=plan.prev_env.get(k) != v) for k, v in plan.env.items()]
    wired = None
    if hw.apple:
        wired = dict(proposed_mb=plan.wired_mb, current_budget=hw.gpu_budget(),
                     proposed_budget=(plan.wired_mb * MiB) if plan.wired_mb else None,
                     persistent=WIRED_DAEMON.exists(), revert_cmd=wired_revert_cmd(wired_revert_value(hw)))
    inst = ctx.inst or detect_install()
    return dict(usages=plan.usages, label=plan.label, env=rows, env_changed=plan.env_changed,
                target=plan.target, sampling_on=plan.sampling_on, wired=wired,
                install=inst.kind, install_label=inst.label, models=[m.to_client() for m in plan.models],
                missing=plan.missing, imported=plan.imported)


# =========================================================================== application

def backup_state(inst, prev_env, extra):
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    data = {"date": datetime.now().isoformat(timespec="seconds"), "install": inst.kind,
            "container": inst.container, "previous_env": prev_env}
    if inst.kind == "systemd" and Path(SYSTEMD_DROPIN).exists():
        try:
            data["previous_dropin"] = Path(SYSTEMD_DROPIN).read_text()
        except OSError:
            pass
    data.update(extra)
    path = BACKUP_DIR / (now_id() + ".json")
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    return path


def update_backup(path, **kw):
    data = json.loads(path.read_text())
    data.update(kw)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False))


def write_env_file(env):
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    lines = [f"# {APP_NAME}: source {ENV_FILE}  (avant/before « ollama serve »)"]
    lines += [f'export {k}="{v}"' for k, v in env.items()]
    ENV_FILE.write_text("\n".join(lines) + "\n")


def write_launch_agent(env):
    cmd = "; ".join(f"/bin/launchctl setenv {k} {shlex.quote(v)}" for k, v in env.items())
    LAUNCH_AGENT.parent.mkdir(parents=True, exist_ok=True)
    with open(LAUNCH_AGENT, "wb") as f:
        plistlib.dump({"Label": LAUNCH_AGENT_LABEL, "ProgramArguments": ["/bin/sh", "-c", cmd],
                       "RunAtLoad": True}, f)


def restart_server(ctx, inst, log):
    api = ctx.api
    k = inst.kind
    if k == "macos-app":
        sh(["osascript", "-e", 'quit app "Ollama"'], timeout=20)
        for _ in range(30):
            if not api.up():
                break
            time.sleep(0.5)
        if api.up():
            sh(["pkill", "-f", "ollama serve"])
            time.sleep(2)
        sh(["open", "-a", "Ollama"])
    elif k == "brew":
        sh(["brew", "services", "restart", "ollama"], timeout=90)
    elif k == "systemd":
        ok, msg = run_admin("systemctl restart ollama", ctx.cli)
        if not ok:
            log.err(tr("l_restart_refused", msg=msg))
            return False
    else:
        return False
    if api.wait_up(90):
        log.ok(tr("l_restarted"))
        return True
    log.err(tr("l_no_response"))
    return False


def apply_env(ctx, inst, env, log, result):
    """Applique des variables (None = retirer) en conservant les autres réglages déjà posés."""
    current = read_current_env(inst)
    merged = {k: v for k, v in current.items() if v is not None and k in ALL_VARS}
    for k, v in env.items():
        if v is None:
            merged.pop(k, None)
        else:
            merged[k] = v
    k = inst.kind
    if k in ("macos-app", "brew", "macos-manual"):
        for var, val in env.items():
            sh(["launchctl", "unsetenv", var] if val is None else ["launchctl", "setenv", var, val])
        if merged:
            write_launch_agent(merged)
        elif LAUNCH_AGENT.exists():
            LAUNCH_AGENT.unlink()
        log.ok(tr("l_env_saved"))
        if k == "macos-manual":
            write_env_file(merged)
            result["instructions"].append(tr("i_manual", file=ENV_FILE))
            return False
        return restart_server(ctx, inst, log)
    if k == "systemd":
        content = "[Service]\n" + "".join(f'Environment="{a}={b}"\n' for a, b in merged.items())
        log(tr("l_systemd_writing"))
        ok, msg = run_admin(b64_write_cmd(SYSTEMD_DROPIN, content) + " && systemctl daemon-reload", ctx.cli)
        if not ok:
            log.err(tr("l_systemd_refused", msg=msg))
            return False
        log.ok(tr("l_systemd_written", path=SYSTEMD_DROPIN))
        return restart_server(ctx, inst, log)
    if k == "windows":
        for var, val in env.items():
            if val is None:
                sh(["reg", "delete", r"HKCU\Environment", "/v", var, "/f"])
            else:
                sh(["setx", var, val])
        log.ok(tr("l_win_saved"))
        result["instructions"].append(tr("i_win"))
        return False
    if k == "docker":
        log.warn(tr("l_docker_cant"))
        flags = " ".join(f"-e {a}={b}" for a, b in merged.items())
        result["instructions"].append(tr("i_docker", flags=flags))
        return False
    write_env_file(merged)
    result["instructions"].append(tr("i_unknown", file=ENV_FILE))
    return False


def apply_wired_persistent(ctx, mb, log):
    prev = wired_revert_value(ctx.hw)
    plist = plistlib.dumps({"Label": WIRED_LABEL,
                            "ProgramArguments": ["/usr/sbin/sysctl", f"iogpu.wired_limit_mb={mb}"],
                            "RunAtLoad": True}).decode()
    p = str(WIRED_DAEMON)
    script = (b64_write_cmd(p, plist) + f" && chown root:wheel {p} && chmod 644 {p}"
              f" && (launchctl bootout system/{WIRED_LABEL} 2>/dev/null; true)"
              f" && launchctl bootstrap system {p}"
              f" && sysctl iogpu.wired_limit_mb={mb}")
    log(tr("l_wired_asking"))
    ok, msg = run_admin(script, ctx.cli)
    if not ok:
        log.err(tr("l_wired_unchanged", msg=msg))
        return None
    ctx.hw.wired_limit_mb = mb
    cmd = wired_revert_cmd(prev)
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    # le fichier de retour arrière est toujours écrit dans les deux langues
    REVERT_FILE.write_text(MSG["revert_txt"][0].format(app=APP_NAME, mb=mb, cmd=cmd) + "\n---\n\n"
                           + MSG["revert_txt"][1].format(app=APP_NAME, mb=mb, cmd=cmd))
    log.ok(tr("l_wired_done", size=gb(mb * MiB)))
    return cmd


def bench(api, model, unload=True):
    try:
        r = api.generate(model, BENCH_PROMPT, {"num_predict": 128, "temperature": 0, "seed": 1})
    except Exception as e:
        return {"error": str(e)}
    res = {"load_s": round(r.get("load_duration", 0) / 1e9, 1)}
    pe, ped = r.get("prompt_eval_count", 0), r.get("prompt_eval_duration", 0)
    ec, ed = r.get("eval_count", 0), r.get("eval_duration", 0)
    res["prefill_tps"] = round(pe / (ped / 1e9), 1) if ped else None
    res["gen_tps"] = round(ec / (ed / 1e9), 1) if ed else None
    for m in api.ps():
        if m.get("name") == model or m.get("model") == model:
            size, vram = m.get("size") or 0, m.get("size_vram") or 0
            res["mem"] = size
            res["gpu_pct"] = round(100 * vram / size) if size else None
            if m.get("context_length"):
                res["ctx"] = m["context_length"]
    note_seen([model])
    if unload:
        api.unload(model)
    return res


def fmt_bench(b):
    if not b:
        return "-"
    if "error" in b:
        return tr("b_err")
    v = b.get("gen_tps")
    s = (str(v).replace(".", ",") if LANG == "fr" and v else str(v or "?")) + " " + tr("b_tps")
    if b.get("gpu_pct") is not None:
        s += f", GPU {b['gpu_pct']} %" if LANG == "fr" else f", GPU {b['gpu_pct']}%"
    if b.get("ctx"):
        s += f", ctx {b['ctx']}"
    return s


def run_apply(ctx, plan, sel, log):
    api, hw = ctx.api, ctx.hw
    inst = ctx.inst or detect_install()
    result = {"models": [], "wired_revert": None, "server_env": None, "instructions": [], "report": ""}
    todo = [m for m in plan.models if m.name in set(sel.get("models", [])) and m.selectable]
    do_server = bool(sel.get("server")) and plan.env_changed
    do_wired = bool(sel.get("wired")) and bool(sel.get("wired_ack")) and bool(plan.wired_mb)
    do_bench = bool(sel.get("bench")) and bool(todo)

    if do_bench:
        log.step(tr("step_bench_before"))
        for p in todo:
            log(f"{p.name}...")
            p.bench_before = bench(api, p.name)
            log(f"   {fmt_bench(p.bench_before)}")

    log.step(tr("step_backup"))
    extra = {"variants": []}
    if do_wired and not WIRED_DAEMON.exists():
        extra["wired_before_obl_mb"] = hw.wired_limit_mb
    backup = backup_state(inst, plan.prev_env, extra)
    log.ok(tr("l_backup", name=backup.name))

    restarted = False
    if do_wired or do_server:
        log.step(tr("step_server"))
    if do_wired:
        cmd = apply_wired_persistent(ctx, plan.wired_mb, log)
        if cmd:
            result["wired_revert"] = cmd
            update_backup(backup, wired_changed=True)
    if do_server:
        restarted = apply_env(ctx, inst, plan.env, log, result)
        result["server_env"] = plan.env
    if result["wired_revert"] and not restarted and inst.kind in ("macos-app", "brew"):
        restart_server(ctx, inst, log)

    created = []
    if todo:
        log.step(tr("step_variants"))
        for p in todo:
            try:
                api.create(p.variant, p.name, p.params)
                created.append(p.variant)
                log.ok(tr("l_variant", v=p.variant, ctx=p.chosen_ctx, extra=tr("l_variant_s") if p.sampling else ""))
            except Exception as e:
                p.status, p.note = "error", ("n_create_fail", {"e": str(e)})
                log.err(f"{p.variant} : {e}")
        update_backup(backup, variants=created)

    if do_bench and created:
        log.step(tr("step_bench_after"))
        for p in todo:
            if p.variant not in created:
                continue
            log(f"{p.variant}...")
            for attempt in range(4):
                b = bench(api, p.variant)
                p.bench_after = b
                gpu = b.get("gpu_pct")
                if hw.gpu_kind == "none" or gpu is None or gpu >= 98 or "error" in b:
                    break
                idx = CTX_STEPS.index(p.chosen_ctx) if p.chosen_ctx in CTX_STEPS else 0
                if idx == 0 or attempt == 3:
                    log.warn(tr("l_still_cpu", gpu=gpu, ctx=p.chosen_ctx))
                    p.note = ("n_still_cpu", {})
                    break
                prev_ctx = p.chosen_ctx
                p.chosen_ctx = CTX_STEPS[idx - 1]
                p.params["num_ctx"] = p.chosen_ctx
                log.warn(tr("l_overflow", gpu=gpu, ctx=p.chosen_ctx))
                try:
                    api.create(p.variant, p.name, p.params)
                except Exception as e:
                    # la variante déjà créée reste en place, avec son contexte précédent
                    p.chosen_ctx = p.params["num_ctx"] = prev_ctx
                    p.note = ("n_create_fail", {"e": str(e)})
                    log.err(f"{p.variant} : {e}")
                    break
                p.status, p.note = "limited", ("n_adjusted", {"c": p.chosen_ctx})
            log(f"   {fmt_bench(p.bench_after)}")

    for p in todo:
        if p.variant in created:
            result["models"].append(dict(variant=p.variant, base=p.name, ctx=p.chosen_ctx, sampling=p.sampling,
                                         before=fmt_bench(p.bench_before), after=fmt_bench(p.bench_after),
                                         note=trn(p.note)))
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report = REPORT_DIR / (now_id() + ".json")
    report.write_text(json.dumps({
        "app": APP_NAME, "version": VERSION, "date": datetime.now().isoformat(timespec="seconds"),
        "hardware": hw.to_dict(), "install": inst.kind, "ollama_version": api.version(),
        "usage": plan.usages, "sampling_on": plan.sampling_on, "server_env": result["server_env"], "wired_revert": result["wired_revert"],
        "models": [dict(p.__dict__) for p in plan.models],
    }, indent=2, ensure_ascii=False, default=str))
    result["report"] = str(report)
    log.step(tr("step_done"))
    log.ok(tr("l_report", path=report))
    return result


# =========================================================================== restauration

def restore_info(ctx):
    files = all_backups()
    variants = []
    for f in files:
        try:
            for v in json.loads(f.read_text()).get("variants", []):
                if v not in variants:
                    variants.append(v)
        except Exception:
            pass
    try:
        existing = [t.get("name") for t in ctx.api.tags() if is_variant(t.get("name"))]
        reachable = True
    except Exception:
        existing, reachable = [], False
    for v in existing:
        if v not in variants:
            variants.append(v)
    if reachable:
        variants = [v for v in variants if v in existing]
    first = json.loads(files[0].read_text()) if files else None
    return dict(has_backup=bool(files), date=first.get("date") if first else None,
                install=first.get("install") if first else None, variants=variants,
                wired_persistent=WIRED_DAEMON.exists(),
                wired_revert_cmd=wired_revert_cmd(wired_revert_value(ctx.hw)) if WIRED_DAEMON.exists() else None)


def run_restore(ctx, opts, log):
    api = ctx.api
    files = all_backups()
    did_env = False
    if opts.get("server") and files:
        data = json.loads(files[0].read_text())
        log.step(tr("step_restore_env", date=data.get("date")))
        inst = Install(data.get("install", "unknown"), "", data.get("container", ""))
        prev = data.get("previous_env", {})
        k = inst.kind
        if k in ("macos-app", "brew", "macos-manual"):
            for var in ALL_VARS:
                if var not in prev:
                    continue
                if prev.get(var) is None:
                    sh(["launchctl", "unsetenv", var])
                else:
                    sh(["launchctl", "setenv", var, prev[var]])
            if LAUNCH_AGENT.exists():
                sh(["launchctl", "bootout", f"gui/{os.getuid()}/{LAUNCH_AGENT_LABEL}"])
                LAUNCH_AGENT.unlink()
            log.ok(tr("l_env_restored"))
            restart_server(ctx, inst, log)
        elif k == "systemd":
            script = (b64_write_cmd(SYSTEMD_DROPIN, data["previous_dropin"]) if data.get("previous_dropin")
                      else f"rm -f {SYSTEMD_DROPIN}")
            ok, msg = run_admin(script + " && systemctl daemon-reload && systemctl restart ollama", ctx.cli)
            log.ok(tr("l_systemd_restored")) if ok else log.err(tr("l_fail", msg=msg))
            api.wait_up(60)
        elif k == "windows":
            for var in ALL_VARS:
                if var not in prev:
                    continue
                if prev.get(var) is None:
                    sh(["reg", "delete", r"HKCU\Environment", "/v", var, "/f"])
                else:
                    sh(["setx", var, prev[var]])
            log.ok(tr("l_win_restored"))
        elif k == "docker":
            log(tr("l_docker_nothing"))
        else:
            log(tr("l_relaunch_without", file=ENV_FILE))
        if ENV_FILE.exists():
            ENV_FILE.unlink()
        did_env = True

    if opts.get("wired") and WIRED_DAEMON.exists():
        log.step(tr("step_gpu"))
        prev = wired_revert_value(ctx.hw)
        script = (f"(launchctl bootout system/{WIRED_LABEL} 2>/dev/null; true) && rm -f {WIRED_DAEMON}"
                  f" && sysctl iogpu.wired_limit_mb={prev}")
        ok, msg = run_admin(script, ctx.cli)
        if ok:
            ctx.hw.wired_limit_mb = prev
            if REVERT_FILE.exists():
                REVERT_FILE.unlink()
            log.ok(tr("l_gpu_default") if prev == 0 else tr("l_gpu_value", mb=prev))
        else:
            log.err(tr("l_wired_unchanged", msg=msg))

    if opts.get("variants"):
        names = opts.get("variant_names") or restore_info(ctx)["variants"]
        if names:
            log.step(tr("step_variants_r"))
        for v in names:
            try:
                api.delete(v)
                log.ok(tr("l_deleted", v=v))
            except Exception as e:
                log.warn(f"{v} : {e}")

    if did_env and files:
        archive = STATE_DIR / ("backups-restored-" + now_id())
        BACKUP_DIR.rename(archive)
        log(tr("l_archived", path=archive))
    log.step(tr("step_done"))
    return {}


# =========================================================================== dépendances

def venv_python():
    return VENV_DIR / ("Scripts/python.exe" if OS == "Windows" else "bin/python")


def install_webview(log):
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    vpy = venv_python()
    if not vpy.exists():
        log(tr("l_venv_create"))
        cmd = [sys.executable, "-m", "venv", str(VENV_DIR)]
        if OS == "Linux":
            # sous Linux, pywebview affiche la fenêtre avec GTK ou Qt, que seul le Python du système fournit
            cmd.insert(3, "--system-site-packages")
        r = subprocess.run(cmd, capture_output=True, text=True, creationflags=NO_WINDOW)
        if r.returncode != 0:
            log.err(tr("l_venv_fail", e=(r.stderr.strip().splitlines() or ["?"])[-1]))
            return False
    log(tr("l_webview_dl"))
    p = subprocess.Popen([str(vpy), "-m", "pip", "install", "--disable-pip-version-check", "pywebview"],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, creationflags=NO_WINDOW)
    for line in p.stdout:
        line = line.strip()
        if line.startswith(("Collecting", "Successfully", "ERROR")):
            log(line)
    if p.wait() != 0:
        log.err(tr("l_webview_fail"))
        return False
    ok = subprocess.run([str(vpy), "-c", "import webview"], capture_output=True,
                        creationflags=NO_WINDOW).returncode == 0
    log.ok(tr("l_webview_ok")) if ok else log.err(tr("l_webview_bad"))
    return ok


def dependencies(ctx):
    inst = ctx.inst
    installed = inst.kind != "none"
    running = ctx.api.up()
    deps = [dict(id="python", name="Python", status="ok", detail=tr("dep_python", v=platform.python_version()),
                 actions=[])]
    acts = []
    if not installed:
        acts.append("open_download")
        if OS == "Darwin" and which("brew"):
            acts.append("install_ollama_brew")
        if OS == "Linux":
            acts.append("install_ollama_linux")
    elif not running:
        acts.append("start_ollama")
    deps.append(dict(id="ollama", name="Ollama", status="ok" if running else ("warn" if installed else "missing"),
                     detail=tr("dep_ollama_ok" if running else ("dep_ollama_stopped" if installed else "dep_ollama_missing")),
                     actions=acts))
    deps.append(dict(id="pywebview", name="pywebview", status="ok" if ctx.window else "optional",
                     detail=tr("dep_webview_ok" if ctx.window else "dep_webview_missing"),
                     actions=[] if ctx.window else ["install_webview"]))
    return deps


def start_ollama(ctx, log):
    inst = ctx.inst
    if OS == "Darwin" and inst.kind in ("macos-app", "unknown"):
        sh(["open", "-a", "Ollama"])
    elif inst.kind == "brew":
        sh(["brew", "services", "start", "ollama"], timeout=60)
    elif inst.kind == "systemd":
        ok, msg = run_admin("systemctl start ollama", ctx.cli)
        if not ok:
            log.err(msg)
    elif which("ollama"):
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        with open(STATE_DIR / "ollama-serve.log", "a") as logf:
            subprocess.Popen(["ollama", "serve"], stdout=logf, stderr=logf, start_new_session=True,
                             creationflags=NO_WINDOW)
    log(tr("l_starting"))
    if ctx.api.wait_up(60):
        log.ok(tr("l_started", v=ctx.api.version()))
    else:
        log.err(tr("l_start_fail"))


def install_ollama(ctx, how, log):
    if how == "brew":
        log("brew install ollama ...")
        p = subprocess.Popen(["brew", "install", "ollama"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            if line.strip():
                log(line.strip())
        if p.wait() == 0:
            log.ok(tr("l_installed"))
            sh(["brew", "services", "start", "ollama"], timeout=60)
        else:
            log.err(tr("l_install_fail"))
    elif how == "linux":
        log(tr("l_linux_script"))
        ok, msg = run_admin("curl -fsSL https://ollama.com/install.sh | sh", ctx.cli)
        log.ok(tr("l_installed")) if ok else log.err(tr("l_fail", msg=msg))
    ctx.inst = detect_install()
    if ctx.api.wait_up(30):
        log.ok(tr("l_responds"))


def ollama_status(ctx):
    v = ctx.api.version() if ctx.api.up() else ""
    warnings = []
    if v and ctx.hw.apple and parse_version(v) < (0, 19, 0):
        warnings.append(tr("w_old"))
    if ctx.inst.kind == "docker" and OS == "Darwin":
        warnings.append(tr("w_docker_mac"))
    if ctx.inst.kind == "macos-app":
        warnings.append(tr("w_app_ctx"))
    if any(read_current_env(ctx.inst, ["HTTP_PROXY", "http_proxy"]).values()):
        warnings.append(tr("w_http_proxy"))
    return dict(installed=ctx.inst.kind != "none", running=bool(v), version=v, host=ctx.api.base,
                install=ctx.inst.kind, install_label=ctx.inst.label, warnings=warnings)


# =========================================================================== contexte et tâches

class Ctx:
    def __init__(self, api, cli=False):
        self.api = api
        self.cli = cli
        self.hw = detect_hardware()
        self.inst = detect_install()
        self.plan = None
        self.window = False
        self.job = None
        self.job_lock = threading.Lock()
        self.last_seen = time.time()


class Job:
    def __init__(self, kind):
        self.id = secrets.token_hex(4)
        self.kind = kind
        self.log = Logger()
        self.status = "running"
        self.result = {}

    def to_dict(self):
        return dict(id=self.id, kind=self.kind, status=self.status, logs=self.log.lines, result=self.result)


def start_job(ctx, kind, fn):
    with ctx.job_lock:
        if ctx.job and ctx.job.status == "running":
            raise RuntimeError(tr("e_busy"))
        job = Job(kind)
        ctx.job = job

    def runner():
        try:
            job.result = fn(job.log) or {}
            job.status = "done"
        except Exception as e:
            job.log.err(tr("l_unexpected", e=e))
            job.status = "error"
        ctx.inst = detect_install()
    threading.Thread(target=runner, daemon=True).start()
    return job


REPO_URL = "https://github.com/nj376/openboostllm"
UPDATE_FILE = STATE_DIR / "update.json"


def check_update(fetch=True):
    """Dernière release GitHub si plus récente que VERSION, sinon None. Une requête par jour au plus."""
    try:
        d = json.loads(UPDATE_FILE.read_text())
    except Exception:
        d = {}
    if fetch and not 0 <= time.time() - d.get("checked", 0) < 86400:
        try:
            req = urllib.request.Request("https://api.github.com/repos/nj376/openboostllm/releases/latest",
                                         headers={"Accept": "application/vnd.github+json", "User-Agent": APP_NAME})
            with urllib.request.urlopen(req, timeout=4) as resp:
                j = json.loads(resp.read().decode())
            d = dict(tag=str(j.get("tag_name") or ""), notes=str(j.get("body") or "")[:4000])
        except Exception:
            pass  # injoignable : on garde l'ancienne réponse et on réessaie demain
        d["checked"] = time.time()
        try:
            STATE_DIR.mkdir(parents=True, exist_ok=True)
            UPDATE_FILE.write_text(json.dumps(d))
        except OSError:
            pass
    tag = d.get("tag") or ""
    if not re.fullmatch(r"v?\d+(\.\d+){0,2}", tag) or parse_version(tag) <= parse_version(VERSION):
        return None
    return dict(version=tag.lstrip("v"), url=f"{REPO_URL}/releases/tag/{tag}", notes=d.get("notes", ""))


def app_state(ctx):
    ctx.inst = detect_install()
    try:
        variants = [t.get("name") for t in ctx.api.tags() if is_variant(t.get("name"))]
    except Exception:
        variants = []
    return dict(app={"name": APP_NAME, "version": VERSION, "author": AUTHOR}, lang=LANG,
                hw=ctx.hw.to_dict(), ollama=ollama_status(ctx), deps=dependencies(ctx), window=ctx.window,
                usages=[dict(id=k, label=tr("u_" + k), desc=tr("u_" + k + "_d")) for k in USAGES],
                variants=variants, backups=len(all_backups()), shortcut=shortcut_status(),
                update=check_update(fetch=False),
                job=ctx.job.to_dict() if ctx.job else None)


# =========================================================================== outils / tools

import socket
import ipaddress

MSG.update({
    # recommandations
    "fit_comfortable": ("Confortable", "Comfortable"),
    "fit_tight": ("Juste", "Tight"),
    "fit_too_big": ("Trop gros", "Too big"),
    "l_pull_pct": ("{name} : {pct} % ({done} sur {total})", "{name}: {pct}% ({done} of {total})"),
    "l_pull_start": ("Téléchargement de {name}...", "Downloading {name}..."),
    "l_pull_done": ("{name} téléchargé.", "{name} downloaded."),
    "l_pull_fail": ("Téléchargement de {name} impossible : {e}", "Could not download {name}: {e}"),
    "l_disk_low": ("Espace disque insuffisant : {need} nécessaires, {free} libres.",
                   "Not enough disk space: {need} needed, {free} free."),
    # comparaison
    "step_compare": ("Comparaison : {name}", "Comparing: {name}"),
    "l_quality": ("   qualité : {s}/{n} bonnes réponses", "   quality: {s}/{n} correct answers"),
    "l_speed": ("   vitesse : {b}", "   speed: {b}"),
    "e_compare_none": ("Choisissez au moins deux versions à comparer.", "Pick at least two versions to compare."),
    # ménage
    "l_deleted_model": ("Supprimé : {v}", "Deleted: {v}"),
    # profils
    "e_profile": ("Ce fichier n'est pas un profil OpenBoostLLM valide.", "This file is not a valid OpenBoostLLM profile."),
    "n_imported": ("Réglage repris du profil importé.", "Setting taken from the imported profile."),
    "n_import_over": ("Réglage repris du profil, mais il dépasse probablement la mémoire de cette machine.",
                      "Setting taken from the profile, but it probably exceeds this machine's memory."),
    "c_exported": ("Profil exporté : {path}", "Profile exported: {path}"),
    "c_missing": ("Modèles du profil absents ici : {v}", "Profile models missing here: {v}"),
    # réseau
    "net_private": ("Ollama n'accepte que les connexions venant de cet ordinateur.",
                    "Ollama only accepts connections from this computer."),
    "net_exposed": ("Ollama est accessible depuis le réseau local ({ip}:{port}). Toute personne sur ce réseau peut "
                    "utiliser vos modèles : Ollama n'a pas de mot de passe.",
                    "Ollama can be reached from the local network ({ip}:{port}). Anyone on this network can use your "
                    "models: Ollama has no password."),
    "net_exposed_bind": ("Ollama écoute sur toutes les interfaces ({addr}).", "Ollama listens on all interfaces ({addr})."),
    "net_docker": ("Le port {port} du conteneur Docker est publié pour toutes les adresses.",
                   "The Docker container publishes port {port} on all addresses."),
    "net_origins_any": ("OLLAMA_ORIGINS vaut « * » : n'importe quel site web ouvert dans votre navigateur peut "
                        "envoyer des requêtes à Ollama.",
                        "OLLAMA_ORIGINS is “*”: any website open in your browser can send requests to Ollama."),
    "net_origins_set": ("OLLAMA_ORIGINS autorise : {v}", "OLLAMA_ORIGINS allows: {v}"),
    "net_fw_off": ("Le pare-feu de macOS est désactivé.", "The macOS firewall is off."),
    "net_fw_on": ("Le pare-feu de macOS est activé.", "The macOS firewall is on."),
    "net_app_hint": ("Dans l'app Ollama, l'option « Expose Ollama to the network » doit aussi être décochée.",
                     "In the Ollama app, the “Expose Ollama to the network” option must also be unticked."),
    "net_self": ("L'interface d'OpenBoostLLM n'écoute que sur cet ordinateur, protégée par un jeton.",
                 "OpenBoostLLM's interface only listens on this computer, protected by a token."),
    "net_share_tip": ("Si vous partagez Ollama volontairement : uniquement sur un réseau de confiance, de préférence "
                      "derrière un proxy avec mot de passe.",
                      "If you share Ollama on purpose: only on a trusted network, ideally behind a proxy with a password."),
    "step_net_fix": ("Sécurisation réseau", "Network hardening"),
    "c_net_t": ("Réseau", "Network"),
    "c_q_restrict": ("Limiter Ollama à cet ordinateur ?", "Restrict Ollama to this computer?"),
    "c_q_origins": ("Retirer OLLAMA_ORIGINS=* ?", "Remove OLLAMA_ORIGINS=*?"),
    # moniteur
    "mon_pressure_warn": ("Pression mémoire élevée : le système commence à manquer de mémoire.",
                          "High memory pressure: the system is running short of memory."),
    "mon_pressure_crit": ("Pression mémoire critique : fermez des applis ou déchargez un modèle.",
                          "Critical memory pressure: close apps or unload a model."),
    "mon_swap": ("L'ordinateur utilise {v} de swap : un modèle est probablement trop gros.",
                 "The computer is using {v} of swap: a model is probably too big."),
    "mon_spill": ("{name} tourne en partie sur le CPU ({pct} % GPU) : il est plus lent qu'il ne pourrait.",
                  "{name} runs partly on the CPU ({pct}% GPU): it is slower than it could be."),
    "c_mon_t": ("Moniteur (Ctrl+C pour quitter)", "Monitor (Ctrl+C to quit)"),
    "c_mon_mem": ("Mémoire", "Memory"), "c_mon_gpu": ("GPU", "GPU"), "c_mon_swap": ("Swap", "Swap"),
    "c_mon_cpu": ("CPU (charge)", "CPU (load)"), "c_mon_none": ("Aucun modèle chargé.", "No model loaded."),
    "c_reco_t": ("Modèles conseillés pour {u}", "Recommended models for {u}"),
    "c_update": ("Nouvelle version {v} disponible : {url}", "New version {v} available: {url}"),
    "c_reco_offline": ("Registre injoignable : tailles estimées.", "Registry unreachable: sizes are estimates."),
    "c_q_pull": ("Numéro à télécharger (vide pour aucun) :", "Number to download (empty for none):"),
    "c_installed": ("installé", "installed"),
    "c_cmp_t": ("Versions disponibles de {name}", "Available versions of {name}"),
    "c_q_cmp": ("Numéros à comparer (ex : 1,2,3) :", "Numbers to compare (e.g. 1,2,3):"),
    "c_q_keep": ("Supprimer les versions téléchargées pour la comparaison ({v}) ?",
                 "Delete the versions downloaded for the comparison ({v})?"),
    "c_cleanup_t": ("Modèles installés", "Installed models"),
    "c_disk": ("Espace réel occupé : {used}, libre : {free}", "Actual space used: {used}, free: {free}"),
    "c_q_delete": ("Numéros à supprimer (vide pour aucun) :", "Numbers to delete (empty for none):"),
    "c_q_delete_confirm": ("Supprimer définitivement {n} modèle(s), {size} ? Il faudra les retélécharger.",
                           "Permanently delete {n} model(s), {size}? They will have to be downloaded again."),
    "c_dup": ("doublon de {v}", "duplicate of {v}"),
    "c_h_modified": ("modifié", "modified"), "c_h_seen": ("vu chargé", "seen loaded"),
    "c_h_fit": ("verdict", "verdict"), "c_h_ctxpos": ("contexte possible", "possible context"),
    "c_h_quality": ("qualité", "quality"), "c_h_speed": ("vitesse", "speed"), "c_h_mem": ("mémoire", "memory"),
})

# ----------------------------------------------------------------- catalogue

CATALOG_DATE = "2026-12"
# (famille, tailles, usages, capacités). Chaque version est vérifiée en ligne avant d'être proposée.
CATALOG = [
    ("qwen3.6", ["27b", "35b"], ["code", "chat", "mixte"], ["tools", "thinking", "vision"]),
    ("qwen3.5", ["4b", "9b", "27b"], ["chat", "mixte", "docs"], ["tools", "thinking", "vision"]),
    ("gemma4", ["e4b", "12b", "26b", "31b"], ["chat", "mixte", "docs"], ["tools", "thinking", "vision"]),
    ("gpt-oss", ["20b", "120b"], ["chat", "code", "mixte"], ["tools", "thinking"]),
    ("qwen3-coder", ["30b"], ["code"], ["tools"]),
    ("devstral-small-2", ["24b"], ["code"], ["tools", "vision"]),
    ("ministral-3", ["3b", "8b", "14b"], ["chat", "api", "mixte"], ["tools", "vision"]),
    ("mistral-small3.2", ["24b"], ["chat", "docs"], ["tools", "vision"]),
    ("granite4.1", ["3b", "8b", "30b"], ["api", "docs"], ["tools"]),
    ("nemotron-3-nano", ["4b", "30b"], ["api", "chat"], ["tools", "thinking"]),
    ("qwen3", ["4b", "8b", "14b", "30b", "32b"], ["chat", "code", "api", "mixte"], ["tools", "thinking"]),
    ("llama3.1", ["8b"], ["chat", "api"], ["tools"]),
    ("llama3.2", ["3b"], ["api"], ["tools"]),
    ("embeddinggemma", ["300m"], ["docs"], ["embedding"]),
    ("qwen3-embedding", ["0.6b", "4b", "8b"], ["docs"], ["embedding"]),
    ("nomic-embed-text", ["latest"], ["docs"], ["embedding"]),
]
_REG_CACHE = {}


def registry_manifest(name, timeout=5):
    if name in _REG_CACHE:
        return _REG_CACHE[name]
    repo, tag = split_name(name)
    if "/" in repo and "." in repo.split("/")[0]:
        return None
    path = repo if "/" in repo else "library/" + repo
    req = urllib.request.Request(f"{REGISTRY}/v2/{path}/manifests/{tag}",
                                 headers={"Accept": "application/vnd.docker.distribution.manifest.v2+json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            m = json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        m = {} if e.code == 404 else None
    except Exception:
        m = None
    if m is not None:
        _REG_CACHE[name] = m
    return m


def manifest_size(m):
    if not m:
        return None
    return sum(int(l.get("size", 0)) for l in m.get("layers", [])) + int((m.get("config") or {}).get("size", 0))


def tag_params(tag):
    m = re.match(r"^e?([\d.]+)([mb])", tag or "")
    if not m:
        return 0.0
    v = float(m.group(1))
    return v / 1000 if m.group(2) == "m" else v


def models_dir(ctx=None):
    d = os.environ.get("OLLAMA_MODELS")
    return Path(d).expanduser() if d else Path.home() / ".ollama" / "models"


def disk_free():
    d = models_dir()
    try:
        return shutil.disk_usage(d if d.exists() else Path.home()).free
    except Exception:
        return None


def installed_names(api):
    try:
        return {t.get("name") for t in api.tags()}
    except Exception:
        return set()


def recommend(ctx, usages, online=True):
    hw, api = ctx.hw, ctx.api
    budget = hw.gpu_budget()
    prof = merge_usages(usages)
    env, target = server_plan(hw, prof)
    par = int(env["OLLAMA_NUM_PARALLEL"]) or 1
    elem = KV_BYTES.get(env["OLLAMA_KV_CACHE_TYPE"], 2.0)
    inst = installed_names(api)
    cands = []
    for repo, tags, uses, caps in CATALOG:
        if set(uses) & set(usages):
            for tag in tags:
                cands.append(dict(name=f"{repo}:{tag}", uses=uses, caps=caps, params=tag_params(tag)))
    manifests = {}
    if online:
        with ThreadPoolExecutor(max_workers=8) as ex:
            for c, m in zip(cands, ex.map(lambda c: registry_manifest(c["name"]), cands)):
                manifests[c["name"]] = m
    reachable = any(m is not None for m in manifests.values())
    out = []
    for c in cands:
        m = manifests.get(c["name"])
        emb = "embedding" in c["caps"]
        if reachable and m == {}:
            continue                               # n'existe pas (ou plus) dans le registre
        size = manifest_size(m) if m else None
        c["verified"] = bool(size)
        if not size:
            size = int(c["params"] * (2.0 if emb else 0.62) * GiB)
        c["size"] = size
        # estimation du cache de contexte sans lire le modèle : les modèles récents partagent leurs têtes
        # d'attention (GQA), donc ce coût croît bien moins vite que le nombre de paramètres
        kv = 0 if emb else 131072 * (max(c["params"], 0.5) / 8) ** 0.6 * elem / 2
        need_ctx = 8192 if emb else target
        need = size + kv * need_ctx * par + overhead_bytes(size, need_ctx)
        c["fit"] = "comfortable" if need <= 0.8 * budget else ("tight" if need <= budget else "too_big")
        c["ctx_possible"] = None if emb else pick_ctx(size, kv, budget, 131072, 0, par)
        c["installed"] = c["name"] in inst or (c["name"].endswith(":latest") and c["name"][:-7] in inst)
        c["embedding"] = emb
        out.append(c)
    rank = {"comfortable": 0, "tight": 1, "too_big": 2}
    groups = {}
    for u in usages:
        lst = [c for c in out if u in c["uses"]]
        lst.sort(key=lambda c: (c["embedding"], rank[c["fit"]], -c["params"]))
        fit_gen = [c for c in lst if not c["embedding"] and c["fit"] != "too_big"][:5]
        big = [c for c in lst if not c["embedding"] and c["fit"] == "too_big"][:1]
        gen = fit_gen + big
        emb = [c for c in lst if c["embedding"] and c["fit"] != "too_big"][:2] if u == "docs" else []
        groups[u] = gen + emb
    if hw.apple and reachable:
        tops = {c["name"] for g in groups.values() for c in g[:2] if not c["embedding"]}
        with ThreadPoolExecutor(max_workers=6) as ex:
            alts = dict(zip(tops, ex.map(lambda n: manifest_size(registry_manifest(n + "-mlx")), tops)))
        for g in groups.values():
            for c in g:
                if alts.get(c["name"]):
                    c["mlx"] = c["name"] + "-mlx"
    return dict(online=reachable, catalog_date=CATALOG_DATE, budget=budget, target=target, free=disk_free(),
                groups=[dict(usage=u, label=usage_label(u), models=groups[u]) for u in usages])


def pull_model(api, name, log, size_hint=None):
    free = disk_free()
    if size_hint and free is not None and size_hint * 1.05 > free:
        log.err(tr("l_disk_low", need=gb(size_hint), free=gb(free)))
        return False
    log(tr("l_pull_start", name=name))
    body = json.dumps({"model": name, "stream": True}).encode()
    req = urllib.request.Request(api.base + "/api/pull", data=body, method="POST",
                                 headers={"Content-Type": "application/json"})
    marks = {}
    try:
        with urllib.request.urlopen(req, timeout=7200) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line:
                    continue
                d = json.loads(line)
                if d.get("error"):
                    raise RuntimeError(d["error"])
                tot, done, dg = d.get("total"), d.get("completed"), d.get("digest", "")
                if tot and done is not None and tot > 50 * MiB:
                    pct = int(100 * done / tot)
                    if pct >= marks.get(dg, -10) + 10 or (pct == 100 and marks.get(dg) != 100):
                        marks[dg] = pct
                        log(tr("l_pull_pct", name=name, pct=pct, done=gb(done), total=gb(tot)))
    except Exception as e:
        log.err(tr("l_pull_fail", name=name, e=e))
        return False
    log.ok(tr("l_pull_done", name=name))
    return True


# ----------------------------------------------------------------- comparaison des quantifications

QUALITY_TESTS = [
    ("What is 17 multiplied by 23? Reply with the number only.", "num", 391),
    ("What is the capital city of Australia? Reply with one word.", "word", "canberra"),
    ("Write the word 'stressed' backwards. Reply with the word only.", "word", "desserts"),
    ("How many times does the letter r appear in the word 'strawberry'? Reply with the number only.", "num", 3),
    ("A train leaves at 14:40 and the trip takes 2 hours 35 minutes. At what time does it arrive? "
     "Reply in HH:MM format only.", "word", "17:15"),
    ("Reply with a JSON object where key a is the number 1 and key b is the string x. Output only the JSON.",
     "json", {"a": 1, "b": "x"}),
    ("What is the smallest prime number greater than 89? Reply with the number only.", "num", 97),
    ("Sort these numbers in ascending order: 42, 7, 19, 3. Reply with the numbers separated by commas.",
     "list", [3, 7, 19, 42]),
    ("Translate 'good morning' into French. Reply with the translation only.", "word", "bonjour"),
    ("Which number is larger: 9.11 or 9.9? Reply with the number only.", "num", 9.9),
]


def _clean_answer(a):
    a = re.sub(r"<think>.*?</think>", "", a or "", flags=re.S)
    return a.strip()


def _check(kind, expected, ans):
    a = _clean_answer(ans)
    if kind == "word":
        return expected in a.lower()
    nums = re.findall(r"-?\d+(?:\.\d+)?", a)
    if kind == "num":
        return bool(nums) and float(nums[0]) == float(expected)
    if kind == "list":
        return [float(x) for x in nums[:4]] == [float(x) for x in expected]
    if kind == "json":
        m = re.search(r"\{.*\}", a, re.S)
        try:
            return json.loads(m.group(0)) == expected if m else False
        except Exception:
            return False
    return False


def quality_score(api, model, caps):
    extra = {"think": False} if "thinking" in caps else {}
    ok = 0
    for prompt, kind, exp in QUALITY_TESTS:
        try:
            r = api.generate(model, prompt, {"temperature": 0, "seed": 1,
                                             "num_predict": 512 if extra else 96}, timeout=300, **extra)
            ok += 1 if _check(kind, exp, r.get("response", "")) else 0
        except Exception:
            pass
    return ok, len(QUALITY_TESTS)


def quant_of(tag):
    t = tag.lower()
    for q in ("mlx", "fp16", "bf16", "q8_0", "q6_k", "q5_k_m", "q5_k_s", "q4_k_m", "q4_k_s", "q4_0", "q3_k_m", "qat"):
        if q in t:
            return q.upper() if q not in ("mlx", "qat") else q.upper()
    return ""


def compare_candidates(ctx, name):
    api, hw = ctx.api, ctx.hw
    repo, tag = split_name(name)
    base = tag.split("-")[0]
    inst = installed_names(api)
    names = [n for n in inst if split_name(n)[0] == repo and not is_variant(n)]
    guesses = [base, f"{base}-q4_K_M", f"{base}-q8_0", f"{base}-instruct-q4_K_M", f"{base}-instruct-q8_0",
               f"{base}-it-q4_K_M", f"{base}-it-q8_0", f"{base}-it-qat", f"{base}-fp16", f"{base}-mlx"]
    for g in guesses:
        n = f"{repo}:{g}"
        if n not in names:
            names.append(n)
    with ThreadPoolExecutor(max_workers=8) as ex:
        mans = dict(zip(names, ex.map(registry_manifest, names)))
    sizes = {}
    try:
        for t in api.tags():
            sizes[t.get("name")] = (int(t.get("size") or 0), t.get("digest", ""))
    except Exception:
        pass
    out, seen = [], {}
    budget = hw.gpu_budget()
    for n in names:
        m = mans.get(n)
        installed = n in inst
        if not installed and not m:
            continue
        digest = ((m or {}).get("config") or {}).get("digest") or sizes.get(n, (0, ""))[1]
        size = sizes[n][0] if installed else manifest_size(m)
        if not size:
            continue
        dup = seen.get(digest) if digest else None
        if digest and not dup:
            seen[digest] = n
        out.append(dict(name=n, size=size, installed=installed, quant=quant_of(split_name(n)[1]),
                        fits=size + overhead_bytes(size, 4096) <= budget, same_as=dup))
    out.sort(key=lambda c: (c["same_as"] is not None, c["size"]))
    return dict(name=name, candidates=out, free=disk_free(), budget=budget)


def dedupe_same_file(names):
    """Retire les noms qui désignent le même fichier qu'un nom déjà retenu."""
    keep, digests = [], set()
    for n in names:
        m = registry_manifest(n)
        d = ((m or {}).get("config") or {}).get("digest")
        if d and d in digests:
            continue
        if d:
            digests.add(d)
        keep.append(n)
    return keep


def run_compare(ctx, names, log):
    api = ctx.api
    names = dedupe_same_file(names)
    inst = installed_names(api)
    rows, downloaded = [], []
    for n in names:
        log.step(tr("step_compare", name=n))
        if n not in inst:
            m = registry_manifest(n)
            if not pull_model(api, n, log, manifest_size(m)):
                rows.append(dict(name=n, error=True))
                continue
            downloaded.append(n)
        try:
            caps = api.show(n).get("capabilities") or []
        except Exception:
            caps = []
        b = bench(api, n, unload=False)
        log(tr("l_speed", b=fmt_bench(b)))
        q, tot = quality_score(api, n, caps)
        log(tr("l_quality", s=q, n=tot))
        api.unload(n)
        size = 0
        try:
            size = next((int(t.get("size") or 0) for t in api.tags() if t.get("name") == n), 0)
        except Exception:
            pass
        rows.append(dict(name=n, size=size, quant=quant_of(split_name(n)[1]), gen_tps=b.get("gen_tps"),
                         prefill_tps=b.get("prefill_tps"), gpu_pct=b.get("gpu_pct"), mem=b.get("mem"),
                         quality=q, quality_total=tot))
    log.step(tr("step_done"))
    return dict(rows=rows, downloaded=downloaded)


# ----------------------------------------------------------------- ménage

def seen_file():
    return STATE_DIR / "seen.json"


_SEEN_LOCK = threading.Lock()


def note_seen(names):
    if not names:
        return
    with _SEEN_LOCK:
        _note_seen(names)


def _note_seen(names):
    try:
        sf = seen_file()
        data = json.loads(sf.read_text()) if sf.exists() else {}
    except Exception:
        data = {}
    now = datetime.now().isoformat(timespec="seconds")
    for n in names:
        data[n] = now
    try:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = seen_file().with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1))
        os.replace(tmp, seen_file())
    except OSError:
        pass


def cleanup_info(ctx):
    api = ctx.api
    try:
        sf = seen_file()
        seen = json.loads(sf.read_text()) if sf.exists() else {}
    except Exception:
        seen = {}
    tags = api.tags()
    by_digest = {}
    rows = []
    for t in sorted(tags, key=lambda x: -(x.get("size") or 0)):
        n = t.get("name")
        d = t.get("digest", "")
        if t.get("remote_host"):
            continue
        dup = by_digest.get(d)
        if d and not dup:
            by_digest[d] = n
        rows.append(dict(name=n, size=int(t.get("size") or 0), modified=t.get("modified_at", ""),
                         variant=is_variant(n), duplicate_of=dup if dup != n else None, seen=seen.get(n)))
    used = None
    blobs = models_dir() / "blobs"
    if blobs.exists():
        try:
            used = sum(e.stat().st_size for e in os.scandir(blobs) if e.is_file())
        except OSError:
            used = None
    return dict(models=rows, disk_used=used, free=disk_free())


def delete_models(ctx, names, log):
    for n in names:
        try:
            ctx.api.delete(n)
            log.ok(tr("l_deleted_model", v=n))
        except Exception as e:
            log.warn(f"{n} : {e}")
    log.step(tr("step_done"))
    return {}


# ----------------------------------------------------------------- moniteur

def _mac_metrics():
    out = {}
    rc, vm, _ = sh(["vm_stat"], timeout=5)
    if rc == 0:
        ps = int((re.search(r"page size of (\d+)", vm) or [0, 4096])[1])
        def pages(label):
            m = re.search(label + r":\s+(\d+)", vm)
            return int(m.group(1)) if m else 0
        out["mem_used"] = (pages("Pages active") + pages("Pages wired down")
                           + pages("Pages occupied by compressor")) * ps
    rc, lvl, _ = sh(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], timeout=5)
    out["pressure"] = {"1": "normal", "2": "warn", "4": "critical"}.get(lvl.strip(), "normal") if rc == 0 else None
    rc, sw, _ = sh(["sysctl", "-n", "vm.swapusage"], timeout=5)
    if rc == 0:
        def mb(label):
            m = re.search(label + r"\s*=\s*([\d.]+)M", sw)
            return int(float(m.group(1)) * MiB) if m else 0
        out["swap_used"], out["swap_total"] = mb("used"), mb("total")
    rc, io, _ = sh(["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"], timeout=5)
    m = re.search(r'"Device Utilization %"\s*=\s*(\d+)', io or "")
    out["gpu_util"] = int(m.group(1)) if m else None
    return out


def _linux_metrics(hw):
    out = {}
    try:
        info = {l.split(":")[0]: int(l.split()[1]) * 1024 for l in Path("/proc/meminfo").read_text().splitlines()
                if len(l.split()) >= 2 and l.split()[1].isdigit()}
        out["mem_used"] = info.get("MemTotal", 0) - info.get("MemAvailable", 0)
        out["swap_total"] = info.get("SwapTotal", 0)
        out["swap_used"] = info.get("SwapTotal", 0) - info.get("SwapFree", 0)
    except OSError:
        pass
    try:
        m = re.search(r"some avg10=([\d.]+)", Path("/proc/pressure/memory").read_text())
        v = float(m.group(1)) if m else 0
        out["pressure"] = "critical" if v > 30 else ("warn" if v > 10 else "normal")
    except OSError:
        out["pressure"] = None
    out.update(_nvidia_metrics(hw))
    return out


def _nvidia_metrics(hw):
    out = {}
    if hw.gpu_kind == "nvidia":
        rc, o, _ = sh(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"])
        if rc == 0 and o:
            parts = [p.strip() for p in o.splitlines()[0].split(",")]
            out["gpu_util"] = int(parts[0]) if parts[0].isdigit() else None
            out["gpu_mem_used"] = int(parts[1]) * MiB if len(parts) > 1 and parts[1].isdigit() else None
    return out


_CPU_PREV = []


def _win_cpu():
    """Charge CPU en % depuis l'appel précédent (None au premier appel)."""
    import ctypes
    from ctypes import wintypes
    t = [wintypes.FILETIME() for _ in range(3)]                     # inactif, noyau (inactif compris), utilisateur
    ctypes.windll.kernel32.GetSystemTimes(*(ctypes.byref(f) for f in t))
    now = [(f.dwHighDateTime << 32) | f.dwLowDateTime for f in t]
    prev = _CPU_PREV[:]
    _CPU_PREV[:] = now
    if not prev:
        return None
    idle, kernel, user = (a - b for a, b in zip(now, prev))
    total = kernel + user
    return round(100 * (total - idle) / total) if total > 0 else None


def _win_metrics(hw):
    out = {}
    try:
        st = _win_memory()
        out["mem_used"] = st.ullTotalPhys - st.ullAvailPhys
        load = st.dwMemoryLoad
        out["pressure"] = "critical" if load >= 95 else ("warn" if load >= 85 else "normal")
        out["cpu"] = _win_cpu()
    except Exception:
        pass
    out.update(_nvidia_metrics(hw))
    return out


def monitor_snapshot(ctx):
    hw, api = ctx.hw, ctx.api
    snap = {"t": time.time(), "ram": hw.ram, "gpu_kind": hw.gpu_kind, "budget": hw.gpu_budget()}
    if OS == "Darwin":
        snap.update(_mac_metrics())
    elif OS == "Linux":
        snap.update(_linux_metrics(hw))
    elif OS == "Windows":
        snap.update(_win_metrics(hw))
    if "cpu" not in snap:
        try:
            load = os.getloadavg()[0]
            snap["cpu"] = min(100, round(100 * load / max(1, os.cpu_count() or 1)))
        except (OSError, AttributeError):
            snap["cpu"] = None
    models = []
    for m in api.ps():
        size, vram = int(m.get("size") or 0), int(m.get("size_vram") or 0)
        models.append(dict(name=m.get("name") or m.get("model"), size=size, vram=vram,
                           gpu_pct=round(100 * vram / size) if size else None,
                           ctx=m.get("context_length"), expires=m.get("expires_at")))
    note_seen([m["name"] for m in models])
    snap["models"] = models
    alerts = []
    if snap.get("pressure") == "critical":
        alerts.append(("err", tr("mon_pressure_crit")))
    elif snap.get("pressure") == "warn":
        alerts.append(("warn", tr("mon_pressure_warn")))
    if (snap.get("swap_used") or 0) > 512 * MiB:
        alerts.append(("warn", tr("mon_swap", v=gb(snap["swap_used"]))))
    for m in models:
        if hw.gpu_kind != "none" and m["gpu_pct"] is not None and m["gpu_pct"] < 98:
            alerts.append(("warn", tr("mon_spill", name=m["name"], pct=m["gpu_pct"])))
    snap["alerts"] = [{"l": l, "m": m} for l, m in alerts]
    return snap


# ----------------------------------------------------------------- profils

PROFILE_KIND = "openboostllm-profile"
PROFILE_MODEL_KEYS = {"num_ctx", "num_batch", "num_thread", "temperature", "top_p", "top_k", "min_p",
                      "repeat_penalty", "presence_penalty", "frequency_penalty"}
_ENV_VALUE = re.compile(r"^[A-Za-z0-9_.:\-]{1,32}$")


def latest_report():
    files = sorted(REPORT_DIR.glob("*.json")) if REPORT_DIR.exists() else []
    for f in reversed(files):
        try:
            return json.loads(f.read_text())
        except Exception:
            continue
    return {}


def base_of_variant(v):
    repo, tag = split_name(v)
    if tag == SUFFIX:
        return f"{repo}:latest"
    return f"{repo}:{tag[:-(len(SUFFIX) + 1)]}"


def build_profile(ctx):
    api, hw = ctx.api, ctx.hw
    inst = detect_install()
    env = {k: v for k, v in read_current_env(inst).items() if k in MANAGED_VARS and v is not None}
    rep = latest_report()
    models = {}
    names = [t.get("name") for t in api.tags()]
    bases = {variant_name(b): b for b in names if not is_variant(b)}
    for n in names:
        if not is_variant(n):
            continue
        try:
            params = parse_modelfile_params(api.show(n).get("parameters", ""))
        except Exception:
            continue
        keep = {k: v for k, v in params.items() if k in PROFILE_MODEL_KEYS and isinstance(v, (int, float))}
        if keep:
            models[bases.get(n) or base_of_variant(n)] = keep
    return {
        "kind": PROFILE_KIND, "format": 1, "app": APP_NAME, "app_version": VERSION,
        "created": datetime.now().isoformat(timespec="seconds"),
        "source": {"host": platform.node(), "os": hw.os, "chip": hw.cpu_name, "ram": hw.ram},
        "usages": [u for u in (rep.get("usage") or []) if u in USAGES] or None,
        "sampling": bool(rep.get("sampling_on")),
        "server_env": env, "models": models,
    }


def export_profile(ctx, path=None):
    data = build_profile(ctx)
    if not path:
        d = Path.home() / "Downloads"
        if not d.is_dir():
            d = STATE_DIR / "profiles"
        d.mkdir(parents=True, exist_ok=True)
        host = re.sub(r"[^A-Za-z0-9_-]+", "-", platform.node().split(".")[0] or "machine")[:40]
        path = d / f"OpenBoostLLM-profil-{host}-{datetime.now().strftime('%Y-%m-%d')}.json"
    path = Path(path).expanduser()
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    return str(path), data


def validate_profile(d):
    if not isinstance(d, dict) or d.get("kind") != PROFILE_KIND:
        raise ValueError(tr("e_profile"))
    usages = [u for u in (d.get("usages") or []) if isinstance(u, str) and u in USAGES]
    env = {}
    for k, v in (d.get("server_env") or {}).items():
        if k in MANAGED_VARS and isinstance(v, str) and _ENV_VALUE.match(v):
            env[k] = v
    models = {}
    for n, p in (d.get("models") or {}).items():
        if not isinstance(n, str) or not isinstance(p, dict) or len(n) > 200:
            continue
        keep = {k: v for k, v in p.items() if k in PROFILE_MODEL_KEYS and isinstance(v, (int, float))
                and not isinstance(v, bool) and 0 <= v <= 1_048_576}
        if keep:
            models[n] = keep
    src = d.get("source") or {}
    return dict(usages=usages or ["mixte"], sampling=bool(d.get("sampling")), env=env, models=models,
                source=str(src.get("host", ""))[:60], created=str(d.get("created", ""))[:25])


def import_plan(ctx, raw, mode="adapt", offline=False):
    prof = validate_profile(raw)
    plan = compute_plan(ctx, prof["usages"], prof["sampling"], offline=offline)
    plan.imported = prof["source"] or "?"
    if mode == "exact":
        plan.env.update(prof["env"])
        budget = ctx.hw.gpu_budget()
        par = int(plan.env.get("OLLAMA_NUM_PARALLEL") or 0) or 1
        for p in plan.models:
            pm = prof["models"].get(p.name)
            if not pm or not p.params:
                continue
            p.params.update(pm)
            if "num_ctx" in pm:
                p.chosen_ctx = int(pm["num_ctx"])
            need = p.size + p.kv_tok * p.chosen_ctx * par + overhead_bytes(p.size, p.chosen_ctx)
            if need > budget:
                p.status, p.note = "limited", ("n_import_over", {})
            else:
                p.note = ("n_imported", {})
    local = {m.name for m in plan.models}
    plan.missing = [n for n in prof["models"] if n not in local]
    return plan


# ----------------------------------------------------------------- réseau

def listen_addrs(port):
    addrs = []
    if which("lsof"):
        rc, out, _ = sh(["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN"], timeout=8)
        for line in out.splitlines()[1:]:
            parts = line.split()
            if len(parts) >= 9:
                addrs.append(parts[8])
    elif which("ss"):
        rc, out, _ = sh(["ss", "-ltnH", f"sport = :{port}"], timeout=8)
        for line in out.splitlines():
            parts = line.split()
            if len(parts) >= 4:
                addrs.append(parts[3])
    elif OS == "Windows":
        addrs = parse_netstat(sh(["netstat", "-an", "-p", "TCP"], timeout=8)[1]
                              + "\n" + sh(["netstat", "-an", "-p", "TCPv6"], timeout=8)[1], port)
    return sorted(set(addrs))


def parse_netstat(out, port):
    """Adresses en écoute sur ce port, d'après « netstat -an » sous Windows."""
    addrs = []
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[0].startswith("TCP") and parts[-1] == "LISTENING" \
                and parts[1].rsplit(":", 1)[-1] == str(port):
            addrs.append(parts[1])
    return addrs


def _is_loopback_addr(a):
    host = a.rsplit(":", 1)[0].strip("[]")
    if host in ("localhost",):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def lan_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("192.0.2.1", 80))          # adresse de documentation : aucun paquet n'est envoyé
        ip = s.getsockname()[0]
        return None if ip.startswith("127.") else ip
    except OSError:
        return None
    finally:
        s.close()


def tcp_open(ip, port, timeout=0.8):
    try:
        with socket.create_connection((ip, port), timeout=timeout):
            return True
    except OSError:
        return False


def network_check(ctx):
    api = ctx.api
    port = int(api.base.rsplit(":", 1)[1])
    inst = detect_install()
    env = read_current_env(inst)
    addrs = listen_addrs(port)
    bind_all = [a for a in addrs if not _is_loopback_addr(a)]
    ip = lan_ip()
    reachable = bool(ip) and tcp_open(ip, port)
    docker_exposed = False
    if inst.kind == "docker":
        rc, out, _ = sh(["docker", "port", inst.container], timeout=8)
        docker_exposed = rc == 0 and any(("0.0.0.0:" in l or "[::]:" in l) for l in out.splitlines())
    exposed = reachable or bool(bind_all) or docker_exposed
    origins = env.get("OLLAMA_ORIGINS")
    firewall = None
    if OS == "Darwin":
        rc, out, _ = sh(["/usr/libexec/ApplicationFirewall/socketfilterfw", "--getglobalstate"], timeout=5)
        if rc == 0:
            firewall = "on" if re.search(r"enabled|State = 1|State = 2", out, re.I) else "off"
    findings = []
    if exposed:
        findings.append(("warn", tr("net_exposed", ip=ip or "?", port=port)))
        if bind_all:
            findings.append(("warn", tr("net_exposed_bind", addr=", ".join(bind_all))))
        if docker_exposed:
            findings.append(("warn", tr("net_docker", port=port)))
        if firewall == "off":
            findings.append(("info", tr("net_fw_off")))
        if inst.kind == "macos-app":
            findings.append(("info", tr("net_app_hint")))
        findings.append(("info", tr("net_share_tip")))
    else:
        findings.append(("ok", tr("net_private")))
        if firewall == "on":
            findings.append(("ok", tr("net_fw_on")))
    if origins and origins.strip() == "*":
        findings.append(("warn", tr("net_origins_any")))
    elif origins:
        findings.append(("info", tr("net_origins_set", v=origins)))
    findings.append(("ok", tr("net_self")))
    can_fix = inst.kind not in ("none",)
    return dict(status="exposed" if exposed else ("cors" if origins and origins.strip() == "*" else "private"),
                ip=ip, port=port, addrs=addrs, reachable=reachable, host_env=env.get("OLLAMA_HOST"),
                origins=origins, firewall=firewall, install=inst.kind, install_label=inst.label,
                fix_restrict=exposed and can_fix, fix_origins=bool(origins and origins.strip() == "*") and can_fix,
                findings=[{"l": l, "m": m} for l, m in findings])


def network_fix(ctx, opts, log):
    inst = detect_install()
    port = int(ctx.api.base.rsplit(":", 1)[1])
    env = {}
    if opts.get("restrict"):
        env["OLLAMA_HOST"] = f"127.0.0.1:{port}"
    if opts.get("origins"):
        env["OLLAMA_ORIGINS"] = None
    if not env:
        return {}
    log.step(tr("step_net_fix"))
    backup = backup_state(inst, read_current_env(inst), {"variants": [], "network_fix": True})
    log.ok(tr("l_backup", name=backup.name))
    result = {"instructions": []}
    apply_env(ctx, inst, env, log, result)
    for i in result["instructions"]:
        log.warn(i)
    log.step(tr("step_done"))
    return {"instructions": result["instructions"], "check": network_check(ctx)}


# =========================================================================== raccourcis / shortcuts

MSG.update({
    "sc_created": ("Raccourci créé : {where}.", "Shortcut created: {where}."),
    "sc_where_mac": ("{path}, visible dans le Launchpad et Spotlight", "{path}, visible in Launchpad and Spotlight"),
    "sc_where_win": ("sur le Bureau et dans le menu Démarrer", "on the Desktop and in the Start menu"),
    "sc_where_linux": ("dans le menu des applications", "in the applications menu"),
    "sc_removed": ("Raccourci retiré.", "Shortcut removed."),
    "sc_none": ("Aucun raccourci à retirer.", "No shortcut to remove."),
    "sc_fail": ("Impossible de créer le raccourci : {e}", "Could not create the shortcut: {e}"),
    "sc_foreign": ("Une autre application nommée OpenBoostLLM existe déjà dans {path} : elle n'a pas été touchée.",
                   "Another application named OpenBoostLLM already exists in {path}: it was left untouched."),
    "sc_moved": ("Si vous déplacez le dossier d'OpenBoostLLM, recréez le raccourci.",
                 "If you move the OpenBoostLLM folder, create the shortcut again."),
})

ICON_512_PNG = """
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
C42OjioMQ150EAAAIAgCTUxM6Oijj1Yul1Mcx6kKANX5/5/+9KfM/4MAAACacRLgeeedpzRObTjn9NRTT2n16tVqb2+n/Q8CAAAE
QaCRkRG94Q1v0IknnqgkSVK1R75a7G+//XZt2bJF2WyWDgAIAABQLYZXXnllKo/HDYJAcRzr5ptvZvEfCAAAIEmZTEaDg4O67LLL
dMIJJyiO41SN/qtrGVauXKk1a9bQ/kdTYskrANWu+g/DUFu2bNHSpUt15ZVXKo7j1F2RW13I+KUvfSl1CxsBOgAAXtRq+DAMFUWR
tmzZor//+7/XsmXLZGZyzqWqQFYDzapVq7R8+XJ1d3crjmPeBKADAGB2i2o97y333itJEhWLRY2Pj2u//fbTpz/9aX3wgx+c/v/T
Ojq++uqrFUURo38QAADMrvHxcUVRpK1btyqKoroNKW1tbTr44IN15pln6uKLL9aCBQuUJInMLHXFsbqW4ZZbbtGdd96pfD7P6B8E
AACze7jMG97wBl166aXq6OiouyJTLfz77befDj30UC1evHj6sp+0LfjTjH3/g4OD+sQnPqHW1la2/YEAAGD2A8AxxxyjY445puHm
xtNY/KsBIAxDXXbZZXr88cfV19dXt50ZgAAANHjBaYStZdVFfmkt/JIURZHCMNS3vvUtLVu2TL29vRR/EAB4BMDcFda0bZ9r5OK/
atUqffSjH1VXVxd7/gG2AQJohuL/xz/+URdccMH0+gbm/gECAICUF/+nnnpKZ599tjZt2qTW1lZG/wABAEDai/+6det02mmnad26
derq6mLLH0AAAKCUXmAUx7HCMNQDDzygv/3bv9W6devU3d3Noj+AAAAgjapn+gdBoBtvvFGnnXaaNm/erM7OToo/QAAAoBRut6wu
7hsdHdWHP/xhvec971GSJGptbaXtD4htgACUzna/JN111136+Mc/rocfflh9fX0Ncw4DQAAAgF0c8XvvFQSBwjDU448/rmuuuUY3
3XSTzEz9/f20/AECAIC0jParFxRVD1d69tlndd111+mb3/ymNm/erHw+L0kUf4AAACANRV+SgiCYPqr497//vZYtW6bvfOc72rhx
o7q6ujjXHyAAAEiL2vsJRkdHdc899+jmm2/W3XffraGhIXV2dqq/v19xHFP8AQIAgLQYHh7WmjVrtHz5cv30pz/VY489Ju+9Ojo6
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
"""
ICON_256_PNG = """
iVBORw0KGgoAAAANSUhEUgAAAQAAAAEACAYAAABccqhmAAAb3UlEQVR42u2de5ScdZnnv8/vfevSl+rqW+4ZwIkOBBkgu6gTFYZL
AkRBT+a4Dpc1xlnYdcKuwoAcWV2UixzPHsFFIyfDLDsGR8ARiZIDGW7GMLghRocWgUnohJAxcZO0famu6nRVV72/Z//I+xaVNkCH
7nqr6q3v55w6BwKnO1VvPd/fc/8BhBBCCCGEEEIIIYQQQgghhBBCCCGEEEIIIYQQQgghhBBCCCGEEEIIIYQQQgghhBBCCCGEEEII
CQfhR8DPpMlQfgT8sov/MhV/Zv0XiT5m0rNX/9krBSD6Bv92hu6k0+kO2kj0yGQyOQDFKQhD0whC1AXA8d9jqfIP58yZ05bP59/j
OM67rbWniMgiVV0IYJ6IJAD00FwiybCqFkTkIIB9APYA2GGM6bfWvjo8PJw5xvcHURYDieh7ciYZfay7u3uJqp6vqucA+FMRWShy
7LevyjAxkl/2t37eBwG8BOA5Vd3c3t7+i3379o1X/G9uFMNEiVhcJwC84A86OzvPFpG/ALACwMnBF6DCwL0KZZeKz4OJQEQ6AaiT
nrs5og9SKQqvq+qTIvLI8PDwTytCB6ciRKAA1Ml7MIHht7W1zY7FYn8pIqtE5KxJKl96kwQgIZVxvzNJEF621n4fwAMjIyN7oyQE
EoEY3wOAdDr9Lsdx/quq/kcRme0bvfr/3dDgyXESuPtGRIz/fcqIyA9V9e7h4eGXKkIDr1FzBNLA7r4C0Pb29lmu614vIn8tIh0V
Jz2Nnsy0GLgiAlWdEJG/9zzv65lM5vXJh1GjnaCNRqC46OrqutpxnAeNMSsAJCpcfIdxPKlCmBl4lDEROUtEVre0tCCfz//SzxG4
jRYSSCPG+p2dnaeLyN0icm7FiU+jJ2HmC7wKj6BPVa8dGRnZUpFjsvQAZvbvaQFod3f3dQAeFJH3qCpPfFJzj0BE5gNY3dLSksjn
85v976rTCHkBaRCXv5ROp7tE5G+NMf/BP/W9Bg1hSDRzBCIioqqbVfUzfrXAndyERgF4B8bvu/z/KCIn+6c+T3xSj5RExFXVA9ba
KzKZzOZ6FwGn3o2/o6NjuYj8kzFmgW/8Lo2foH6rUyUR6RCRK5PJ5Ov5fL6vnpOD9SoAMQClrq6uy4wxG0QkGSRd+B0jDSACFoAx
xvxFMpnM5vP5n9erCDj1evJ3dXVdJiIP4o22Tcb7BA1WXbMicnE9i4BTz8avqrZCVQlpxBF0T0RW1KsI1JMAOAC8dDq9zBjzExo/
iZoIJBKJ1/P5/Av1JAJST3FTd3f3qar6PIB23+2n8RNEaNDIWGuXZzKZZ+qldVjqxPiRTqc7jDHbReTdqsoaP0EUewUADFlrz/Jn
CEytPQFTL6e/iNznG3+Jxk8Q0eqAiPSIyEMV5Wxp5hyA4/f2f94Yc11FnZ+QyPYJGGNOSCQSqXw+/0+1zgdIHcT9i1W1zxcDwyYf
gibpGPQ874JMJvPTWuYDTI2zo7DW/p2IxLmKizSZJ6DGmL+bN29eq58klGYKAYKS31/5W3zo+hM0WXnQE5GeUqmk+Xz+p7WaHpRa
nf7pdDptjNmJN1Zws+RH0ISlwZLnee8dHR19rRZ7BGphdEE29IsiMiuoj/L7QJqxXVhEEsaYO2oVBkgtYp/u7u4FqroTQLIeSiGE
1BArIsbzvLMymcy/VG64jqIHYACotfZvRKS1ojmCkGZuEIIx5ktRzwEIAE2lUj2u674KoIuZf0LKRl8qlUp/ms1md4bZIWjCrjg4
jnO5iHT7bg6NnzAXcKQiEHMc5z+HbZdhCoDnX7Lwn2pZ9ySkDjH+nsvL58yZ01ax3j4yAuAA0K6urj8TkTP9G3vY70/IG3boGWPm
TUxMXBpmj44JOdfwSVQkPgghR+UCFMBfTsoNNLwAiO/SuAAuYdMPIcf2klVVVPX8jo6O0HJkYRiiAYCOjo4zASzy3X8KACHHSAYa
YzpE5M/Dss+wPAA4jrPMv27Z47Mm5M3DABG5KKwSuQmr0UFVz2bdn5C3tUcRkaWBR1BtezEhnP524cKFLQCW+KUOuv+EvIm9+DZy
cnd394IwyuVhCAByudyfiMi8RrgskZA6aApKqOoZYXjM1RYA4y/9ONmP/9n7T8gUWoOttadGQQDgDzqcHGZtk5CGTwYYc0pkGoFE
5I/5SAk5rqa5kxBC05wJowIA4I9YASBk6gKgqvMn3SfQcAIgFSXAORQAQqZeCRCRnu7u7g6EcBknQhgEauFzJWTqqGqiWCwmGj4H
kE6nO0Sk269v0gMgZGp5s45EItFdbc+ZTTmEoLlbDwkhFABCCAWAEEIBIIRQAAghFABCCAWAEEIBIIRQAAghFABCSKPi8iPAdHu2
0WRDKnzoFAASGIO1tqnETkRgjIEx5qjPgMJAAWg643ddF7FYDP78duTfb6lUQqFQQKFQQLFYhKoiHo8jmUwiHo8DAMWAAtAEH5rr
YnBwEGvWrMEXv/hFlEoluK4beQGYmJhALpfDwMAA9u7dix07duDFF1/Eyy+/jAMHDsBai/b2diQSCXieRyGgAEQXay3S6TQWLFjQ
9J/FgQMHsHXrVjz66KN46qmnsH//frS3t6OlpYVCQAGILqVSCaqKYrEYeQ9gsjcQGLXjOJg7dy5WrlyJlStXYv/+/XjggQdw3333
YefOnUin04jFYvA83ggHlgER6aRYs7wcx4HrunBdFyICVYXnefA8DwsWLMAXvvAFPP/887j99tsRj8eRyWSaSiApAKTphNBxHDiO
U04WdnZ24ktf+hKeffZZXHDBBRgYGIAxpunKphQA0nRi4LpuWQhOOeUUbNq0CV/+8pcxMjLSlL0TFADStEJgrYW1FrfddhvWrVuH
XC7XFGVTCgAhR664goigVCrhqquuwr333otsNksBoACQZvMGisUiPv3pT+NrX/saBgcHmRikABA0WQNVqVTCjTfeiMsvv5wiQAEg
zeYJGGOgqrj77rtxwgknIJ/PMxygAJBmygl4nodZs2bh1ltvRS6Xg+M4/GAoAKRZcBwH1lpcccUVWLp0KbLZbHm6kFAASBOEAtZa
OI6DNWvWoFAoUAAoAKTZvABVxcc+9jEsWrQI4+PjzAVQAEizeQGpVArLli3D2NgYcwEUAIImW6qiqjj//PPLQ0UEHAcm4a0gC9py
a3H6Bl2CZ5xxBtLpNEeGKQBkKlN3qNKCk2C8OeyFqgsXLsScOXPw29/+FolEgp4ABYBMNk5jDPr7+3HbbbfNmJE4joMFCxZg+fLl
WLp06VG/K0wBaG1txezZs7Fnzx4kk0kKAAWAHGsV94EDB/C9732vPGU3U+Jyxx13YOXKlVi7di16enpCndYLBKejo6PshRAKADkG
sVgMqVQKLS0tMyYAQfLtoYcewp49e/D444+js7Mz9Ln9eDzOkx+sApAprOYO1m/NxCv4eXPnzsW2bdtw/fXXl/v1ww5zCAWA1IhC
oYCenh784Ac/QF9fH4wxoRhl4GVwKIgCQOpgUGd8fBybNm0K7VQOjD6TyZS7AwkFgNQoxDDG4LXXXgslBxAY+9jYGIaGhigAFABS
D0xMTIRa3Th48CAGBwcRi8X44VMACJrkxuNAAPr7+8t3B9ADoACQGhq+qpbLgNU2xuDnb9++HcVikUlACgCpB5YsWYKwRoIBYMuW
LYjH4ywFUgBILU//QqGA+fPnY8WKFUcZKKpY9+/v78evfvUrtLW1UQAoAAQ1Ws7hui5GR0dx0003Yfbs2fA8r6ouedD2+9BDD2F4
eJjbgcFWYDLFrbozOayjqhgbG8P4+DhuuOEGXHPNNfA8r6qnf1BuHBkZwfr169He3s5RYAoAwRSuIx8bG4PneTPiLosIkskkTjvt
NHz+85/HlVdeWd7VV008z4PruvjWt76F3bt3Y9asWSiVSnzAFADyZh16AHDaaafhySefnHbDTJDtdxwHs2fPxuLFi8sruqo9ChwY
/29+8xvcdddd6Orq4ulPASBTqct3dnZi+fLlVTPMap/8gXeRy+Xwmc98BoVCge4/BYDUciVYsAUoDLffcRyUSiV86lOfQl9fH7q7
u+n6UwBIPawEq6ZoBW5/LpfDqlWr8JOf/AS9vb00fpYBSZS9laCUGMT8y5Yto/FTAEiUCRaNBN7K+Pg4vvGNb+C8885DX18fenp6
aPwMAQgi3FQEHJnvf/jhh/Gd73wHfX19SKfTSKVSNH4KAInq0tLR0VE8//zzeOaZZ/D4449j586diMfj6O3tLXsGhAJAIigAIoKd
O3fiq1/9Kvr6+pDP55FMJtHS0sIRX+YASNQblUQE73//+7F161bs2rUL69evx/Lly1EqlTA4OFhuPCIUABLxu/4WLFiAVatW4dFH
H8WWLVvw2c9+FqqKkZERuK7LuX8KAEFE+xSCluJgXuGMM87APffcgy1btuCjH/0oBgcHQ719iFAASA1CAsdxyqvFPc/D6aefjh//
+Mf49re/DWstCoUCQwIKAGkWMQiEYM2aNdi4cSNSqRTGx8cpAhQA0kxCUCwWcc455+Cxxx5DKpVCoVBgOEABIGii+w2LxSKWLFmC
Bx54AJ7nhXoZKaEAoNHvBqzWK6xGnUAEzjvvPNxyyy3lS0EI2AhE8JZZ9mrvzguadqp9IruuC8/zcN1112Hjxo3Ytm0b2tvbuRiU
AkBwjEUawZVdd95554xfpe04DubNm4ezzz4bH/jAB476ndVecuI4Dm655RZcdNFFfNAUAPJWp/L+/ftxzz33lLPqM/07kskkPvKR
j2Dt2rWYN29e1UUgeB/nnnsuLrjgAjz99NNIp9OcGaAAkDeLnVOpFFpbW6viKqsqHnnkEezatQtPPvkkZs+eXXURCH7+6tWr8cQT
TzAZCCYBSQ2TgHPnzsWLL76Ia6+9NhRjDJJ/F154IU488UTk83mKAAWA1IpCoYDe3l5s2LAB27dvhzGmqi65iMDzPHR2duKDH/wg
Dh8+zL4ACgBBHVwTtmnTptAuCVVVfPjDH676jUSEAkCmYJCO42DXrl2hlASDIaIzzzwTLS0tTAJSAEg9eAHj4+OhCEDg8p900kno
6upCqVSiF0ABIPVyIUlY9PT0lK8JowBQAAhq23zU1tYWSg4guKosFovxshAKAKmHk99ai8WLF4ciAJW/I51Ol68OJ2AjEEFNdvu3
t7fjkksuOSpGD0MAwlgiagAE8hL8JvFf1n9RAEhTnvzxeBwHDhzA5z73OZx66qmhXBqKYzQGVeVn+8Y9JsAEFAaA60tBCQrr/3ub
Hvl/PQoAqcdpQNd1qzILUCqVcODAAVx88cW44447arK7rxrxf3C6Z0QRV8FZRYMPlAze7RnMsgIBMGQUux2LX7oW212LUVGkVcpe
AQWA1JxisYhsNouxsbEZFwDHcdDT04MbbrgBt956a9kVDysWD35PLpebUdExAIoAxgW4ZMLFVXkX/65k0AqBAvD8IMBAYAAUoHjZ
UXw3WcQPEx4MgKRG1xugAKAx1mkBwKJFi/DNb34TsVhsRuNkYwzmzZuH973vfVi4cOFRl32E+R5VFYODg3AcZ0ben+MbfrsF7hyL
4xMTLjwoxgCMQ8uewZFcgEJ9wXivJ/jWWAKXTni4sW0CvzOK9oiKAAWggerx8+fPx7XXXotqJwCDiz4Q8s1Co6OjOHToEFzXnbYA
GN/4e63g/mwCSzyDQd/ozdt88Q8DyEGxrOhgw2gCq9oL2OlGUwQoAGi8K7er2Y5bi9VcgQDs3bsXhw4dmraHI34CL6bAumwcZ3oG
A1DEjkM8DIBBKBZawf/OJbCyI4+MALGKygEFgERuJRhq1HQkInjhhReQy+XQ29s7rWSgwZGE361jcZztOTh4HMZfSQzACIA/sQa3
jcXxX1ITiGu0BICNQKRubhTavHlzuStwOl/owwKcXjJYVXAx9A6Nv1IEhqC4tOjivKJBVqJlNBQAUheTh8PDw9iyZQva2tqmVeEQ
AHkoPlVw0QGZsZjdQLE6HwNbgQnBzCYdAWDjxo3Yu3cvksnkO/YABEdKfrNUcHbRwWG/2WcmjOQwgLNKBu/yBIWK6gEFgJBplv88
z8O9996LeDw+7dN/QoB3eYL5VjAxQ4YaCEu3Aid7goJQAAiZsZLjhg0bsHXrVqRSqWk3OBUBLLQGLZj5Dj4XghM9A88vJ1IACJlm
6S+bzeIrX/nKjAwBid/Qk9IjnX3VoEPBHAAhM3X633zzzXjllVdmbNW5AChI9Up1eaEAEDLtmQbXdfGjH/0Ia9eunXbdHxWjvQ4E
+0VRmKEEYCUWwD5HWQYkBNOY9ovFYti+fTuuvvrqaZf9JgtAXIHXHcXvReHOYNeeAyALRb+xiPuDRBQAQt7Byf/rX/8aK1euxMTE
xIz0/VcKQALA74zFr1yLVsiMJAItgBYA/+pYvOookhqdEWEKAEEYrb6e5yEWi2HLli1YsWIFhoeH0dLSMvN7DQAIBA8mSzPWBGQB
xCF4KFHCuDAEIOS4lowYY+A4DtatW4dLL70U2WwWra2tVRlssgBSCmyOWTwRK6ELgulkFzwAHQB+6Xj4UcJDh0qkJgIpAKQqJ36w
2tt1XezZsweXXXYZrrnmGriui0QiUfXLP2IAvtpaxO9E0Qa8IxHwAMQBjAP4721FTEj0DIYCQGbUzQ/WiLmui6GhIXz961/Hhz70
ITz88MPo6ekpbxyu6t8FR7b47HUUf91eQF6AlN8kNNVsQwlA0heA69om8EvXQ7tGbz0Yx4Gn6eJaa8uvZnrfqGjmcRznqDVeu3fv
xoMPPoj7778f/f396OjoCH3fv+c37fzfmMUnUwXcPRbHez2DDLTcIly5ESgQDvW9h14I/s1Y3NA6gafjHroi5vpTAGbCzYzFYIxB
PB5veiHcvXs3nnvuOTz22GN49tlncejQIbS3t2PWrFnwPK8ml314ANIK9LkWH0/l8d/yMXyy4GKOb8xFaNmojW/4LgTDUKxPlHBX
SxH7jEVnRI2fAjDNEdbf//736O/vD311di3fdz6fRzabxcGDB7Fnzx7s2LEDL730Enbt2lXe51drw58sAik90sF3c+sE1idKuLjo
YGnRwQmeoNOPCbJypMlnu+thU9zDK45FqwrSETZ+oLpDTQJA0+l0lzFmN4CucpWGoJFbeCcmJlAsFsvtvPF4HMlksrytyFobym1C
x/tlNADyAA6LwoUgpUC7v/p7TBRZ/76AJASt+kZIELbOBjZijDllcHBwp/9Xt/QA6niopd6+8NXa3OM4Dtra2spbfFS1/Krna721
IqufVCn/+5BoudOvTYF2vPHfwItByFQ39jbTXXaNnPCsNG7x4/7KJCB4NyAhTeTBgbcDE0IoAIQQCgAhhAJACKEAEEIoAIQQCgAh
hAJACKEAEEIoAIQQCgDedFhGOAFICOptWjccARgdHR0FMOwPyyifKSFTOjhzjuMMV3tkIYwQoKSq43ykhBzXlGmhWCzmG9kD0ODn
i8ghDl8RMjW78fcsDA0PD482eggQ/Px9FABCpj6hLCL/r+IQbegQANbaPXyuhBzXioK9YdioCSme2cnnSshxJQF3IAJlQOt7ADsr
LlklhLxN6U9V/zUKAqAAkEgkdlhrB4JNwXzGhLypvTiqWgTw6zBWFYYhAGZgYCAnIi/6vQCWz5mQt6wAvJbJZF4PI3EeRg7A+GHA
c6wEEPL2IbOIPO//sxsFAQjKGs9w/oCQKcX/TyFCw0AWAHp7e39hrd1XzVtOCGn0+N9aOx6LxZ4J66qCsDwAd9euXQUAm0REKQCE
/OFB6dvGPw8MDBwI66A0YTY3WGt/WHFNGyFkUgigqj8M0zZNiMkNGR0d/ZmqvioiDAMI+cPy37CqPoI3LjZGlDwAB0BRVb/bxFex
EXIsPL/89/Do6OhQGNn/WmwEsv6Vx/eras4XBJYECQGMqlpVXRd2qTxsAXCGhob2q+o/ypGuII/PnvD0F6OqmzOZzL/4NulFdSeg
AhDP8/6nqpaqPepISAMN/9yOkNaA1VIALACTzWZ3qup3/WQgvQDSzKe/Y619KpPJ/Czs079WXXkKQBzH+YqfC6AXQJp27t+P/W+s
xemPGo3nKgBnfHx8tKWlxRORC33VY28AabbT3wWwbmRk5D7fFr3IrR1+i98rAJzOzs4+Y8ypqupxXwBBEw39ABgslUqLs9nscK1K
46aG7o8AKIrIVRV/xlCANEvbr7HWXpPNZgd9W6hJX4xT6+6nfD7/b8lkMiEif85QgDQBJRFxVfX7IyMjt9fK9a91CFD5+w0A29XV
9TMROYehAIl61l9VX3Vd998PDAwcrrXna+ogExrsC7hSVQd842ebMEFEs/55a+1lAwMDuXpYkWfqJCFihoaG9qnqJ3x3iPkAEjXj
90TEAfBXmUzmBRzp9/d4O/Abk0/uyMjIs6q62v+gLEWARCzuv2l4ePhB3/hL9fAXc+qsNOLm8/m+eDyeNcZc7AsDbxcmjW78MWvt
XSMjIzfXk/HX455+C8AtFAo/TyaTWRFZQREgDez2Vxr/9fWY33LqtEnCzefzlSKgFb0DhDSC8VsRcSuM363HsNap404pN5/P/zwe
j+8VkY9XDA6xT4DUMx4A44/43uS7/XWb06r3E9UFUOru7r5QVf9BRGb5Y8Quv2ekjpN946p69cjIyPfr2fjRIC61C6DU0dGxyBiz
3hjzIVW1vGOA1KHL76jqK57nrR4dHd1ebwm/RgoB/mCTUKFQGMzn8/cnk8mUiHzQ3yhUYoKQ1MGp7/gu//cAfCKTybzWCMaPBjOc
YG+AdnV1XQTgf4nIKaoaxF1sHya1iPVFVX8H4Aa/xo9a9/dHzQOYPEHo5PP5/lQqtd5aawGcJSKJwA2jR0BCMHz4zWoK4J6JiYkr
RkdHt1XYk22ou8gakLLCdnd3L7bW/g9jzOV+rzV818uhEJCZbOUF4Po3XAPA4wBuHRoa2tZop34UBKBykjAQgj8D8Deq+nERiVeE
BkH4QDEgx53YC4zb39sPEXkCwJ1DQ0NPVRh+w7atR8EoTKXb1dXVdZqIrLbWftIY80cVXkEwZGQYJpC3mEwNwkgnOO1VdUBVHzHG
/J+hoaFfHOt719DXEUeEwLADj6BDVT8K4BMAzhWR7ooVzJWCULmijKLQXMZe+fydCvce1tocgH8WkQ3FYvHHuVxu4FjfM0ThPvKI
YfxXuQTT1tY2O5FIfNhae6GILAXwHhFpOcZudppGE1Bp6BXPfgLAbgDbVPVpY8yWoaGhfTg67xS5m62jfOJV3kJ8lFp3dnaeKCKn
AThFVReLyEmqOl9EegHEAXRULGugVxCdZRw5EZlQ1UEROQDgdVXdoao74vH4iwMDA3smGbipyDNpVI2kKUS/wnV70+aMrq6udLFY
jCcSiW7aTPTI5/MjrusWMpnM6Fuc5E7Fkk7bDIbRjExOBDbFwybHDBUn5wSaKg6ke3vsz4OfS4RDAYR8Ay8hhBBCCCGEEEIIIYQQ
QgghhBBCCCGEEEIIIYQQQgghhBBCCCGEEEIIIYQQQgghhBBCCCGEEEII8P8BCw+yMvqti1gAAAAASUVORK5CYII=
"""
SHORTCUT_MARK = "shortcut.json"
MAC_BUNDLE_ID = "com.openboostllm.launcher"


def _icon_bytes(size=512):
    return base64.b64decode("".join((ICON_512_PNG if size == 512 else ICON_256_PNG).split()))


def _script_path():
    return Path(os.path.abspath(__file__))


def _python_for_shortcut():
    exe = sys.executable
    if str(VENV_DIR) in exe:                      # lancé depuis notre environnement pywebview : on vise le Python
        exe = getattr(sys, "_base_executable", exe)  # d'origine, le script rebasculera tout seul dans le venv
    exe = Path(exe)
    if OS == "Windows":
        w = exe.with_name("pythonw.exe")
        if w.exists():
            return w
    return exe


def _mark_file():
    return STATE_DIR / SHORTCUT_MARK


def shortcut_status():
    try:
        m = json.loads(_mark_file().read_text())
    except Exception:
        return dict(installed=False, paths=[], target_ok=False)
    paths = [p for p in m.get("paths", []) if os.path.exists(p)]
    return dict(installed=bool(paths), paths=paths, target_ok=m.get("script") == str(_script_path()),
                script=m.get("script"))


def _mac_is_ours(app):
    try:
        with open(app / "Contents" / "Info.plist", "rb") as f:
            return plistlib.load(f).get("CFBundleIdentifier") == MAC_BUNDLE_ID
    except Exception:
        return False


def _mac_build_icns(dest):
    """PNG intégré -> .icns, avec sips et iconutil (fournis par macOS). Renvoie True si l'icône a été créée."""
    tmp = STATE_DIR / "iconbuild"
    shutil.rmtree(tmp, ignore_errors=True)
    iconset = tmp / "OpenBoostLLM.iconset"
    iconset.mkdir(parents=True)
    src = tmp / "icon.png"
    src.write_bytes(_icon_bytes(512))
    for n in (16, 32, 128, 256, 512):
        sh(["sips", "-z", str(n), str(n), str(src), "--out", str(iconset / f"icon_{n}x{n}.png")])
        if n * 2 <= 512:
            sh(["sips", "-z", str(n * 2), str(n * 2), str(src), "--out", str(iconset / f"icon_{n}x{n}@2x.png")])
    rc, _, _ = sh(["iconutil", "-c", "icns", str(iconset), "-o", str(dest)])
    shutil.rmtree(tmp, ignore_errors=True)
    return rc == 0 and Path(dest).exists()


def _mac_target_dir():
    for d in (Path("/Applications"), Path.home() / "Applications"):
        if d.is_dir() and os.access(d, os.W_OK):
            return d
    d = Path.home() / "Applications"
    d.mkdir(exist_ok=True)
    return d


def _create_mac():
    """Crée OpenBoostLLM.app : une applet AppleScript (lanceur fourni et signé par Apple) fabriquée sur
    ce Mac. Rien n'étant téléchargé, macOS ne la met pas en quarantaine et Gatekeeper ne la bloque pas.
    Repli : petit paquet dont l'exécutable est un script shell."""
    target_dir = _mac_target_dir()
    app = target_dir / "OpenBoostLLM.app"
    if app.exists():
        if not _mac_is_ours(app):
            raise RuntimeError(tr("sc_foreign", path=target_dir))
        shutil.rmtree(app)
    script = _script_path()
    py = _python_for_shortcut()
    cmd = ('export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"; '
           f"cd {shlex.quote(str(script.parent))}; "
           f"nohup {shlex.quote(str(py))} {shlex.quote(str(script))} >/dev/null 2>&1 &")
    applescript = 'do shell script "' + cmd.replace("\\", "\\\\").replace('"', '\\"') + '"'
    rc, _, err = sh(["osacompile", "-o", str(app), "-e", applescript], timeout=60)
    res = app / "Contents" / "Resources"
    info = app / "Contents" / "Info.plist"
    if rc == 0 and info.exists():
        with open(info, "rb") as f:
            pl = plistlib.load(f)
        pl.update({"CFBundleName": APP_NAME, "CFBundleDisplayName": APP_NAME, "CFBundleIdentifier": MAC_BUNDLE_ID,
                   "CFBundleShortVersionString": VERSION, "CFBundleVersion": VERSION, "OBLScript": str(script),
                   "CFBundleIconFile": "applet", "LSUIElement": True})
        pl.pop("CFBundleIconName", None)          # sinon macOS prend l'icône générique du catalogue Assets.car
        with open(info, "wb") as f:
            plistlib.dump(pl, f)
        if (res / "Assets.car").exists():
            (res / "Assets.car").unlink()
        _mac_build_icns(res / "applet.icns")
    else:
        # repli : exécutable shell
        shutil.rmtree(app, ignore_errors=True)
        macos = app / "Contents" / "MacOS"
        macos.mkdir(parents=True)
        res.mkdir(parents=True)
        launcher = macos / "OpenBoostLLM"
        launcher.write_text("#!/bin/bash\n"
                            'export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"\n'
                            f"cd {shlex.quote(str(script.parent))}\n"
                            f'exec {shlex.quote(str(py))} {shlex.quote(str(script))} "$@"\n')
        launcher.chmod(0o755)
        with open(info, "wb") as f:
            plistlib.dump({"CFBundleName": APP_NAME, "CFBundleDisplayName": APP_NAME, "CFBundleIdentifier": MAC_BUNDLE_ID,
                           "CFBundleExecutable": "OpenBoostLLM", "CFBundlePackageType": "APPL",
                           "CFBundleShortVersionString": VERSION, "CFBundleVersion": VERSION,
                           "CFBundleIconFile": "OpenBoostLLM", "LSMinimumSystemVersion": "10.13",
                           "NSHighResolutionCapable": True, "OBLScript": str(script)}, f)
        _mac_build_icns(res / "OpenBoostLLM.icns")
    # signature locale (ad hoc) : modifier le paquet invalide la signature d'origine de l'applet
    sh(["codesign", "--force", "--deep", "--sign", "-", str(app)], timeout=60)
    sh(["xattr", "-dr", "com.apple.quarantine", str(app)], timeout=10)
    sh(["touch", str(app)])
    sh(["/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister",
        "-f", str(app)])
    return [str(app)], tr("sc_where_mac", path=app)


def _ico_from_png(png):
    import struct
    header = struct.pack("<HHH", 0, 1, 1)
    entry = struct.pack("<BBBBHHII", 0, 0, 0, 0, 1, 32, len(png), 6 + 16)
    return header + entry + png


def _create_windows():
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    ico = STATE_DIR / "OpenBoostLLM.ico"
    ico.write_bytes(_ico_from_png(_icon_bytes(256)))
    script = _script_path()
    q = lambda p: str(p).replace("'", "''")
    ps = (
        "$w = New-Object -ComObject WScript.Shell; $out = @(); "
        "foreach ($d in @([Environment]::GetFolderPath('Desktop'), [Environment]::GetFolderPath('Programs'))) { "
        "$p = Join-Path $d 'OpenBoostLLM.lnk'; $s = $w.CreateShortcut($p); "
        f"$s.TargetPath = '{q(_python_for_shortcut())}'; $s.Arguments = '\"{q(script)}\"'; "
        f"$s.WorkingDirectory = '{q(script.parent)}'; $s.IconLocation = '{q(ico)}'; "
        "$s.Description = 'OpenBoostLLM'; $s.Save(); $out += $p }; $out -join \"`n\""
    )
    rc, out, err = sh(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps], timeout=60)
    if rc != 0:
        raise RuntimeError(err or out or "PowerShell")
    return [l.strip() for l in out.splitlines() if l.strip()] + [str(ico)], tr("sc_where_win")


def _create_linux():
    home = Path.home()
    icon = home / ".local/share/icons/hicolor/512x512/apps/openboostllm.png"
    icon.parent.mkdir(parents=True, exist_ok=True)
    icon.write_bytes(_icon_bytes(512))
    desk = home / ".local/share/applications/openboostllm.desktop"
    desk.parent.mkdir(parents=True, exist_ok=True)
    script = _script_path()
    dq = lambda p: '"' + str(p).replace("\\", "\\\\").replace('"', '\\"').replace("$", "\\$").replace("`", "\\`") + '"'
    desk.write_text("[Desktop Entry]\nType=Application\nName=OpenBoostLLM\n"
                    "Comment=Ollama tuning / Optimisation d'Ollama\n"
                    f"Exec={dq(_python_for_shortcut())} {dq(script)}\n"
                    f"Path={script.parent}\nIcon={icon}\nTerminal=false\nStartupNotify=true\n"
                    "Categories=Utility;Development;\n")
    desk.chmod(0o755)
    sh(["update-desktop-database", str(desk.parent)])
    return [str(desk), str(icon)], tr("sc_where_linux")


def create_shortcut():
    """Renvoie (ok, message)."""
    try:
        old = shortcut_status()
        if old["installed"]:
            remove_shortcut()
        if OS == "Darwin":
            paths, where = _create_mac()
        elif OS == "Windows":
            paths, where = _create_windows()
        else:
            paths, where = _create_linux()
    except Exception as e:
        return False, tr("sc_fail", e=e)
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    _mark_file().write_text(json.dumps({"paths": paths, "script": str(_script_path()), "os": OS,
                                        "created": datetime.now().isoformat(timespec="seconds")}, indent=2))
    return True, tr("sc_created", where=where) + " " + tr("sc_moved")


def remove_shortcut():
    try:
        m = json.loads(_mark_file().read_text())
    except Exception:
        return False, tr("sc_none")
    for p in m.get("paths", []):
        pp = Path(p)
        try:
            if pp.suffix == ".app" and pp.is_dir():
                if _mac_is_ours(pp):
                    shutil.rmtree(pp)
            elif pp.exists() and pp.name.lower().startswith("openboostllm"):
                pp.unlink()
        except OSError:
            pass
    _mark_file().unlink()
    return True, tr("sc_removed")


# =========================================================================== serveur web local

class Handler(BaseHTTPRequestHandler):
    ctx = None
    token = ""
    port = 0

    def log_message(self, *a):
        pass

    def _host_ok(self):
        return self.headers.get("Host", "") in (f"127.0.0.1:{self.port}", f"localhost:{self.port}")

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        if isinstance(body, bytes):
            data = body
        elif isinstance(body, str):
            data = body.encode()
        else:
            data = json.dumps(body, ensure_ascii=False, default=str).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def _authorized(self):
        ok = self._host_ok() and secrets.compare_digest(self.headers.get("X-OBL-Token", ""), self.token)
        if ok:
            self.ctx.last_seen = time.time()
        return ok

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n > 1_000_000:
            return {}
        try:
            return json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError:
            return {}

    def do_GET(self):
        if not self._host_ok():
            return self._send(403, {"error": "host"})
        path, _, query = self.path.partition("?")
        if path == "/":
            q = dict(p.split("=", 1) for p in query.split("&") if "=" in p)
            if not secrets.compare_digest(q.get("t", ""), self.token):
                return self._send(403, f"<p>{tr('e_link')}</p>", "text/html; charset=utf-8")
            html = UI_HTML.replace("__TOKEN__", self.token).replace("__VERSION__", VERSION)
            return self._send(200, html, "text/html; charset=utf-8")
        if not self._authorized():
            return self._send(403, {"error": "forbidden"})
        ctx = self.ctx
        if path == "/api/state":
            return self._send(200, app_state(ctx))
        if path == "/api/job":
            return self._send(200, ctx.job.to_dict() if ctx.job else {})
        if path == "/api/restore_info":
            return self._send(200, restore_info(ctx))
        if path == "/api/plan":
            return self._send(200, plan_to_client(ctx, ctx.plan) if ctx.plan else {})
        if path == "/api/monitor":
            return self._send(200, monitor_snapshot(ctx))
        if path == "/api/network":
            return self._send(200, network_check(ctx))
        if path == "/api/cleanup":
            return self._send(200, cleanup_info(ctx))
        return self._send(404, {"error": "?"})

    def do_POST(self):
        if self.path == "/api/bye":
            # onglet fermé (sendBeacon ne peut pas envoyer d'en-tête : le jeton est dans le corps)
            b = self._body()
            if self._host_ok() and secrets.compare_digest(str(b.get("t", "")), self.token) and not self.ctx.window:
                t = time.time()
                threading.Thread(target=quit_if_abandoned, args=(self.ctx, t), daemon=True).start()
            return self._send(204, b"")
        if not self._authorized():
            return self._send(403, {"error": "forbidden"})
        ctx = self.ctx
        b = self._body()
        path = self.path.split("?")[0]
        try:
            if path == "/api/lang":
                set_lang(b.get("lang"), persist=True)
                return self._send(200, app_state(ctx))
            if path == "/api/plan":
                keys = [k for k in b.get("usages", []) if k in USAGES]
                if not keys:
                    return self._send(400, {"error": tr("e_usage")})
                ctx.plan = compute_plan(ctx, keys, bool(b.get("sampling")))
                return self._send(200, plan_to_client(ctx, ctx.plan))
            if path == "/api/recommend":
                keys = [k for k in b.get("usages", []) if k in USAGES] or ["mixte"]
                return self._send(200, recommend(ctx, keys))
            if path == "/api/compare/candidates":
                return self._send(200, compare_candidates(ctx, str(b.get("name", ""))))
            if path == "/api/compare/run":
                names = [str(n) for n in b.get("names", [])][:6]
                if len(names) < 2:
                    return self._send(400, {"error": tr("e_compare_none")})
                return self._send(200, start_job(ctx, "compare", lambda log: run_compare(ctx, names, log)).to_dict())
            if path == "/api/pull":
                name = str(b.get("name", ""))
                size = b.get("size") if isinstance(b.get("size"), int) else None
                return self._send(200, start_job(ctx, "pull", lambda log: {"ok": pull_model(ctx.api, name, log, size),
                                                                           "name": name}).to_dict())
            if path == "/api/delete_models":
                names = [str(n) for n in b.get("names", [])]
                return self._send(200, start_job(ctx, "delete", lambda log: delete_models(ctx, names, log)).to_dict())
            if path == "/api/unload":
                ctx.api.unload(str(b.get("name", "")))
                return self._send(200, {"ok": True})
            if path == "/api/quickbench":
                return self._send(200, bench(ctx.api, str(b.get("name", "")), unload=False))
            if path == "/api/network/fix":
                opts = {"restrict": bool(b.get("restrict")), "origins": bool(b.get("origins"))}
                return self._send(200, start_job(ctx, "netfix", lambda log: network_fix(ctx, opts, log)).to_dict())
            if path == "/api/profile/export":
                p, data = export_profile(ctx)
                ctx.last_export = p
                return self._send(200, {"path": p, "profile": data})
            if path == "/api/profile/reveal":
                p = getattr(ctx, "last_export", None)
                if p and os.path.exists(p):
                    if OS == "Darwin":
                        sh(["open", "-R", p])
                    elif OS == "Windows":
                        sh(["explorer", "/select,", p])
                    else:
                        sh(["xdg-open", os.path.dirname(p)])
                return self._send(200, {"ok": True})
            if path == "/api/profile/import":
                try:
                    ctx.plan = import_plan(ctx, b.get("profile"), "exact" if b.get("mode") == "exact" else "adapt")
                except ValueError as e:
                    return self._send(400, {"error": str(e)})
                return self._send(200, plan_to_client(ctx, ctx.plan))
            if path == "/api/shortcut":
                ok, msg = remove_shortcut() if b.get("action") == "remove" else create_shortcut()
                return self._send(200, {"ok": ok, "msg": msg, "status": shortcut_status()})
            if path == "/api/apply":
                if not ctx.plan:
                    return self._send(400, {"error": tr("e_plan")})
                plan = ctx.plan
                return self._send(200, start_job(ctx, "apply", lambda log: run_apply(ctx, plan, b, log)).to_dict())
            if path == "/api/restore":
                return self._send(200, start_job(ctx, "restore", lambda log: run_restore(ctx, b, log)).to_dict())
            if path == "/api/action":
                a = b.get("id")
                if a == "open_download":
                    webbrowser.open("https://ollama.com/download")
                    return self._send(200, {"ok": True})
                if a == "open_update":
                    u = check_update(fetch=False)
                    webbrowser.open(u["url"] if u else REPO_URL + "/releases")
                    return self._send(200, {"ok": True})
                if a == "open_site":
                    webbrowser.open("https://www.buschini.com")
                    return self._send(200, {"ok": True})
                fns = {
                    "start_ollama": lambda log: start_ollama(ctx, log),
                    "install_ollama_brew": lambda log: install_ollama(ctx, "brew", log),
                    "install_ollama_linux": lambda log: install_ollama(ctx, "linux", log),
                    "install_webview": lambda log: {"restart": install_webview(log)},
                }
                if a not in fns:
                    return self._send(400, {"error": "?"})
                return self._send(200, start_job(ctx, a, fns[a]).to_dict())
            if path == "/api/quit":
                self._send(200, {"ok": True})
                threading.Thread(target=lambda: (time.sleep(0.3), os._exit(0)), daemon=True).start()
                return None
        except RuntimeError as e:
            return self._send(409, {"error": str(e)})
        except Exception as e:
            return self._send(500, {"error": str(e)})
        return self._send(404, {"error": "?"})


def quit_if_abandoned(ctx, since, grace=15):
    """Mode navigateur : l'onglet a été fermé. On s'arrête si aucune page ne s'est manifestée depuis
    (un rechargement en envoie une aussitôt), une fois le travail en cours terminé."""
    # ponytail: si le navigateur est tué sans prévenir, le serveur reste ouvert comme avant ; une
    # deuxième page ouverte et inactive pendant la fermeture de la première perd aussi le serveur.
    time.sleep(grace)
    while ctx.job and ctx.job.status == "running":
        time.sleep(2)
    if ctx.last_seen <= since:
        os._exit(0)


def run_gui(ctx, args, webview_mod):
    Handler.ctx = ctx
    Handler.token = secrets.token_urlsafe(24)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port or 0), Handler)
    Handler.port = srv.server_address[1]
    url = f"http://127.0.0.1:{Handler.port}/?t={Handler.token}"
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    threading.Thread(target=check_update, daemon=True).start()
    if webview_mod is not None:
        try:
            ctx.window = True
            webview_mod.create_window(APP_NAME, url, width=1200, height=840, min_size=(860, 620))
            webview_mod.start()
            os._exit(0)
        except Exception as e:
            ctx.window = False
            print(tr("g_window_fail", e=e))
    print(tr("g_opened", app=APP_NAME, v=VERSION))
    print(tr("g_url", url=url))
    print(tr("g_quit"))
    if not args.no_open:
        webbrowser.open(url)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n" + tr("g_closed"))
        os._exit(0)


def _webview_findable():
    """Vrai si pywebview est installé, sans le charger (pour pouvoir se détacher du Terminal ensuite)."""
    import importlib.util
    try:
        return importlib.util.find_spec("webview") is not None
    except Exception:
        return False


def prepare_webview(args):
    """Vérifie pywebview et pose la question d'installation si besoin (dans le Terminal).
    Renvoie le Python à utiliser pour la fenêtre, ou None pour le mode navigateur. Ne charge rien."""
    if args.browser:
        return None
    if _webview_findable():
        return sys.executable
    vpy = venv_python()
    if vpy.exists() and not args.from_venv:
        if subprocess.run([str(vpy), "-c", "import importlib.util,sys; sys.exit(0 if importlib.util.find_spec('webview') else 1)"],
                          capture_output=True, creationflags=NO_WINDOW).returncode == 0:
            return str(vpy)
    cfg = load_config()
    if cfg.get("skip_webview") or not is_tty(sys.stdin) or args.from_venv:
        return None
    print("\n" + tr("b_title", app=APP_NAME))
    print("  " + tr("b_l1"))
    print("  " + tr("b_l2"))
    try:
        ans = input("  " + tr("b_ask")).strip().lower()
    except EOFError:
        ans = "n"
    if ans in ("", "o", "oui", "y", "yes"):
        if install_webview(Logger(echo=lambda m, l: print("  " + m))):
            return str(vpy)
        print("  " + tr("b_continue"))
    else:
        cfg["skip_webview"] = True
        save_config(cfg)
        print("  " + tr("b_skip"))
    return None


def _close_terminal_window(tty):
    """Ferme la fenêtre du Terminal (macOS) d'où OpenBoostLLM a été lancé, une fois détaché."""
    time.sleep(1.2)
    tty = tty.replace('"', "")
    sh(["osascript", "-e", f'tell application "Terminal" to close (every window whose selected tab\'s tty is "{tty}")'],
       timeout=15)


def should_detach(args):
    return (OS in ("Darwin", "Linux") and not args.foreground
            and is_tty(sys.stdin))


def spawn_detached():
    """Se détache du Terminal en lançant un NOUVEAU processus (et non une copie par fork : sur Mac,
    une copie ne peut pas afficher de page web, la fenêtre resterait vide)."""
    tty = os.ttyname(0) if os.isatty(0) else None
    close_window = os.environ.pop("OBL_CLOSE_TERMINAL", "") == "1"
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    log = open(STATE_DIR / "last-run.log", "a", buffering=1)
    log.write(f"--- {datetime.now().isoformat(timespec='seconds')} {APP_NAME} {VERSION}\n")
    env = dict(os.environ)
    if close_window and tty and OS == "Darwin":
        env["OBL_CLOSE_TTY"] = tty
    argv = [sys.executable, os.path.abspath(__file__)] + sys.argv[1:] + ["--foreground"]
    subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                     start_new_session=True, close_fds=True, env=env)
    if not close_window:
        print(tr("g_detached"))
        print(tr("g_log", path=STATE_DIR / "last-run.log"))
    return 0


# =========================================================================== mode terminal (CLI)

def _c(code):
    return (lambda s: f"\033[{code}m{s}\033[0m") if is_tty(sys.stdout) else (lambda s: s)


BOLD, DIM, GREEN, YELLOW, RED = _c("1"), _c("2"), _c("32"), _c("33"), _c("31")
BRAND = _c("38;5;160")


def cli_echo(msg, level):
    if level == "step":
        print("\n" + BOLD(msg) + BRAND("."))
    elif level == "ok":
        print("  " + GREEN("OK ") + msg)
    elif level == "warn":
        print("  " + YELLOW("! ") + msg)
    elif level == "err":
        print("  " + RED("x ") + msg)
    else:
        print("  " + msg)


class CLI:
    def __init__(self, ctx, args):
        self.ctx, self.args = ctx, args
        self.log = Logger(echo=cli_echo)

    def ask(self, q, default=""):
        if self.args.yes:
            return default
        try:
            r = input(f"  {q} " + (DIM(f"[{default}] ") if default else ""))
        except EOFError:
            return default
        return r.strip() or default

    def confirm(self, q, default=True):
        if self.args.yes:
            return default
        r = self.ask(f"{q} ({tr('c_yes_no') if default else tr('c_no_yes')})").lower()
        return default if not r else r[0] in ("o", "y")

    def title(self, s):
        print("\n" + BOLD(s) + BRAND("."))

    def table(self, rows, headers):
        widths = [max(len(str(r[i])) for r in rows + [headers]) for i in range(len(headers))]
        print(BOLD("  " + "  ".join(str(h).ljust(w) for h, w in zip(headers, widths))))
        for r in rows:
            print("  " + "  ".join(str(c).ljust(w) for c, w in zip(r, widths)))

    def check_deps(self):
        self.title(tr("c_deps"))
        ctx = self.ctx
        print(f"  Python      {platform.python_version()}  " + GREEN("OK"))
        if ctx.inst.kind == "none":
            print("  Ollama      " + RED(tr("c_absent")))
            if OS == "Darwin" and which("brew") and self.confirm(tr("c_ask_brew"), True):
                install_ollama(ctx, "brew", self.log)
            elif OS == "Linux" and self.confirm(tr("c_ask_linux"), True):
                install_ollama(ctx, "linux", self.log)
            else:
                print("  " + tr("c_download"))
                if not self.args.yes:
                    webbrowser.open("https://ollama.com/download")
                return False
        if not ctx.api.up():
            print("  Ollama      " + YELLOW(tr("c_stopped")))
            if self.confirm(tr("c_ask_start"), True):
                start_ollama(ctx, self.log)
            if not ctx.api.up():
                self.log.err(tr("c_no_answer", host=ctx.api.base))
                return False
        print(f"  Ollama      {ctx.api.version()}  " + GREEN(tr("c_running")) + DIM(f"  ({ctx.inst.label})"))
        for w in ollama_status(ctx)["warnings"]:
            self.log.warn(w)
        return True

    def show_hw(self):
        hw = self.ctx.hw
        d = hw.to_dict()
        self.title(tr("c_machine"))
        lw = 12
        print(f"  {tr('c_system'):<{lw}}{d['os_label']} {hw.os_version} ({hw.arch})")
        if hw.apple:
            chip = tr("c_chip_v", cpu=hw.cpu_name, n=hw.cpu_physical, p=hw.cpu_perf)
            if hw.gpu_cores:
                chip += tr("c_gpu_cores", n=hw.gpu_cores)
            print(f"  {tr('c_chip'):<{lw}}{chip}")
            print(f"  {tr('c_memory'):<{lw}}{tr('c_mem_v', ram=gb(hw.ram), b=gb(hw.gpu_budget()))}")
        else:
            print(f"  {'CPU':<{lw}}{tr('c_cpu_v', cpu=hw.cpu_name, n=hw.cpu_physical)}")
            print(f"  {'RAM':<{lw}}{gb(hw.ram)}")
            for n, v in hw.gpus:
                print(f"  {'GPU':<{lw}}{n}, {gb(v)}")
            if not hw.gpus:
                self.log.warn(tr("c_no_gpu"))

    def ask_usage(self):
        if self.args.usage:
            keys = [u.strip() for u in self.args.usage.split(",") if u.strip()]
            bad = [k for k in keys if k not in USAGES]
            if bad:
                raise SystemExit(tr("c_bad_usage", bad=", ".join(bad), ok=", ".join(USAGES)))
            return keys
        self.title(tr("c_usage_q"))
        keys = list(USAGES)
        for i, k in enumerate(keys, 1):
            print(f"  {i}. {tr('u_' + k)}  " + DIM(tr("u_" + k + "_d")))
        print(DIM("  " + tr("c_usage_hint")))
        while True:
            r = self.ask(tr("c_choice"), "5")
            try:
                chosen = [keys[int(x) - 1] for x in re.split(r"[,\s]+", r) if x and 1 <= int(x) <= len(keys)]
                if chosen:
                    return chosen
            except ValueError:
                pass
            self.log.warn(tr("c_not_understood"))

    def run(self):
        print(BOLD(f"\n{APP_NAME} {VERSION}") + BRAND(".") + DIM("  " + tr("c_mode", host=self.ctx.api.base)))
        u = None if self.args.offline else check_update()
        if u:
            self.log.warn(tr("c_update", v=u["version"], url=u["url"]))
        if self.args.restore:
            return self.restore()
        a = self.args
        if a.network:
            return self.network()
        if a.export is not None:
            p, data = export_profile(self.ctx, a.export or None)
            self.log.ok(tr("c_exported", path=p))
            return 0
        if not self.check_deps():
            return 1
        if a.monitor:
            return self.monitor()
        if a.recommend:
            return self.recommend()
        if a.compare:
            return self.compare(a.compare)
        if a.cleanup:
            return self.cleanup()
        if a.import_file:
            try:
                raw = json.loads(Path(a.import_file).expanduser().read_text())
                plan = import_plan(self.ctx, raw, a.import_mode, offline=a.offline)
            except (OSError, ValueError) as e:
                self.log.err(str(e) if isinstance(e, ValueError) else tr("e_profile"))
                return 1
            self.show_plan(plan)
            if plan.missing:
                self.log.warn(tr("c_missing", v=", ".join(plan.missing)))
            if a.dry_run:
                self.title(tr("c_dry"))
                return 0
            sel = self.choose(plan)
            if sel["server"] or sel["wired"] or sel["models"]:
                self.summary(run_apply(self.ctx, plan, sel, self.log))
            return 0
        self.show_hw()
        keys = self.ask_usage()
        sampling = self.args.sampling
        if not self.args.usage and not self.args.yes and not sampling:
            print("\n" + DIM("  " + tr("c_sampling_hint")))
            sampling = self.confirm(tr("c_sampling_q"), False)
        print("\n  " + tr("c_analyse"))
        only = [m.strip() for m in self.args.models.split(",")] if self.args.models else None
        plan = compute_plan(self.ctx, keys, sampling, only=only, offline=self.args.offline)
        self.show_plan(plan)
        if self.args.dry_run:
            self.title(tr("c_dry"))
            return 0
        sel = self.choose(plan)
        if not (sel["server"] or sel["wired"] or sel["models"]):
            print("  " + tr("c_nothing"))
            return 0
        result = run_apply(self.ctx, plan, sel, self.log)
        self.summary(result)
        return 0

    def show_plan(self, plan):
        hw = self.ctx.hw
        self.title(tr("c_server_t", label=plan.label))
        rows = [[k, plan.prev_env.get(k) or tr("c_default"), v, tr("why_" + k)] for k, v in plan.env.items()]
        self.table(rows, [tr("c_h_var"), tr("c_h_cur"), tr("c_h_new"), tr("c_h_why")])
        if plan.wired_mb:
            self.title(tr("c_gpu_t"))
            print("  " + tr("c_gpu_line", a=gb(hw.gpu_budget()), b=gb(plan.wired_mb * MiB)))
        elif WIRED_DAEMON.exists():
            print("\n  " + DIM(tr("c_gpu_already")))
        self.title(tr("c_models_t"))
        rows = [[p.name, gb(p.size) if p.size else "", p.engine, p.quant, str(p.max_ctx or ""),
                 str(p.chosen_ctx or "-"), tr("st_" + p.status)] for p in plan.models]
        if rows:
            self.table(rows, [tr("c_h_model"), tr("c_h_size"), tr("c_h_engine"), tr("c_h_quant"),
                              tr("c_h_max"), tr("c_h_ctx"), tr("c_h_status")])
        for p in plan.models:
            if p.note:
                print("  " + DIM(f"{p.name} : {trn(p.note)}" if LANG == "fr" else f"{p.name}: {trn(p.note)}"))
            if plan.sampling_on and p.selectable:
                s = ", ".join(f"{k}={v}" for k, v in p.sampling.items()) if p.sampling else tr("c_gen_same")
                print("  " + DIM(tr("c_gen", name=p.name, s=s, note=trn(p.sampling_note))))
            if p.mlx_alt:
                print("  " + GREEN(tr("c_mlx", name=p.name, alt=p.mlx_alt)))

    def choose(self, plan):
        self.title(tr("c_apply_t"))
        server = plan.env_changed and self.confirm(tr("c_q_server"), True)
        wired = ack = False
        if plan.wired_mb:
            print()
            print("  " + YELLOW(BOLD(tr("c_perm1"))))
            print("  " + YELLOW(tr("c_perm2")))
            print("  " + YELLOW(tr("c_perm3")))
            if self.args.yes:
                print("  " + DIM(tr("c_perm_yes")))
            else:
                wired = self.confirm(tr("c_q_gpu", b=gb(plan.wired_mb * MiB)), False)
                if wired:
                    ack = self.ask(tr("c_type_perm"), "").strip().upper() == "PERMANENT"
                    if not ack:
                        print("  " + DIM(tr("c_perm_no")))
                        wired = False
        sel_models = [p.name for p in plan.models if p.selectable]
        if sel_models and not self.confirm(tr("c_q_variants", n=len(sel_models), s=SUFFIX), True):
            sel_models = []
        bench_ = bool(sel_models) and not self.args.no_bench and self.confirm(tr("c_q_bench"), True)
        return dict(server=server, wired=wired, wired_ack=ack, models=sel_models, bench=bench_)

    def summary(self, result):
        self.title(tr("c_summary"))
        if result["models"]:
            rows = [[m["variant"], str(m["ctx"]), m["before"], m["after"]] for m in result["models"]]
            self.table(rows, [tr("c_h_use"), tr("c_h_ctx2"), tr("c_h_before"), tr("c_h_after")])
            print("\n  " + tr("c_use_names", v=BOLD(result["models"][0]["variant"])))
        for i in result["instructions"]:
            self.log.warn(i)
        if result["wired_revert"]:
            print()
            print("  " + YELLOW(BOLD(tr("c_gpu_perm"))))
            print("  " + tr("c_gpu_revert"))
            print("\n    " + BOLD(result["wired_revert"]) + "\n")
            print("  " + DIM(tr("c_gpu_saved", file=REVERT_FILE)))
        print("  " + DIM(tr("c_undo_all")))

    def pick_numbers(self, q, n):
        r = self.ask(q, "")
        out = []
        for x in re.split(r"[,\s]+", r):
            if x.isdigit() and 1 <= int(x) <= n and int(x) - 1 not in out:
                out.append(int(x) - 1)
        return out

    def recommend(self):
        keys = self.ask_usage()
        print("\n  " + tr("c_analyse"))
        rec = recommend(self.ctx, keys, online=not self.args.offline)
        if not rec["online"]:
            self.log.warn(tr("c_reco_offline"))
        flat = []
        for g in rec["groups"]:
            self.title(tr("c_reco_t", u=g["label"]))
            rows = []
            for c in g["models"]:
                flat.append(c)
                rows.append([str(len(flat)), c["name"], ("" if c["verified"] else "≈ ") + gb(c["size"]),
                             tr("fit_" + c["fit"]), nfmt(c["ctx_possible"]) if c["ctx_possible"] else "-",
                             tr("c_installed") if c["installed"] else (c.get("mlx") or "")])
            if rows:
                self.table(rows, ["#", tr("c_h_model"), tr("c_h_size"), tr("c_h_fit"), tr("c_h_ctxpos"), ""])
        if flat and not self.args.yes:
            for i in self.pick_numbers(tr("c_q_pull"), len(flat)):
                c = flat[i]
                if not c["installed"]:
                    pull_model(self.ctx.api, c["name"], self.log, c["size"])
        return 0

    def compare(self, name):
        info = compare_candidates(self.ctx, name)
        self.title(tr("c_cmp_t", name=name))
        cands = info["candidates"]
        rows = [[str(i + 1), c["name"], gb(c["size"]), c["quant"],
                 tr("c_installed") if c["installed"] else "", tr("c_dup", v=c["same_as"]) if c["same_as"] else ""]
                for i, c in enumerate(cands)]
        if rows:
            self.table(rows, ["#", tr("c_h_model"), tr("c_h_size"), tr("c_h_quant"), "", ""])
        idx = [] if self.args.yes else self.pick_numbers(tr("c_q_cmp"), len(cands))
        if len(idx) < 2:
            print("  " + tr("e_compare_none"))
            return 0
        res = run_compare(self.ctx, [cands[i]["name"] for i in idx], self.log)
        self.title(tr("c_summary"))
        rows = [[r["name"], r.get("quant", ""), gb(r.get("size") or 0),
                 fmt_bench({"gen_tps": r.get("gen_tps")}), f"{r.get('quality', '?')}/{r.get('quality_total', '?')}",
                 f"{r.get('gpu_pct', '?')} %"] for r in res["rows"] if not r.get("error")]
        self.table(rows, [tr("c_h_model"), tr("c_h_quant"), tr("c_h_size"), tr("c_h_speed"), tr("c_h_quality"), "GPU"])
        if res["downloaded"] and self.confirm(tr("c_q_keep", v=", ".join(res["downloaded"])), False):
            delete_models(self.ctx, res["downloaded"], self.log)
        return 0

    def cleanup(self):
        info = cleanup_info(self.ctx)
        self.title(tr("c_cleanup_t"))
        ms = info["models"]
        rows = [[str(i + 1), m["name"], gb(m["size"]), (m["modified"] or "")[:10], (m["seen"] or "-")[:10],
                 tr("c_dup", v=m["duplicate_of"]) if m["duplicate_of"] else ""] for i, m in enumerate(ms)]
        if rows:
            self.table(rows, ["#", tr("c_h_model"), tr("c_h_size"), tr("c_h_modified"), tr("c_h_seen"), ""])
        if info["disk_used"] is not None:
            print("\n  " + tr("c_disk", used=gb(info["disk_used"]), free=gb(info["free"] or 0)))
        if self.args.yes:
            return 0
        idx = self.pick_numbers(tr("c_q_delete"), len(ms))
        if idx:
            names = [ms[i]["name"] for i in idx]
            size = sum(ms[i]["size"] for i in idx)
            print("  " + ", ".join(names))
            if self.confirm(tr("c_q_delete_confirm", n=len(names), size=gb(size)), False):
                delete_models(self.ctx, names, self.log)
        return 0

    def monitor(self):
        try:
            while True:
                s = monitor_snapshot(self.ctx)
                if is_tty(sys.stdout):
                    print("\033[2J\033[H", end="")
                self.title(tr("c_mon_t"))
                ram = s.get("ram") or 1
                if s.get("mem_used") is not None:
                    print(f"  {tr('c_mon_mem'):<14}{gb(s['mem_used'])} / {gb(ram)}  ({round(100 * s['mem_used'] / ram)} %)"
                          + (f"  [{s['pressure']}]" if s.get("pressure") else ""))
                if s.get("gpu_util") is not None:
                    print(f"  {tr('c_mon_gpu'):<14}{s['gpu_util']} %")
                if s.get("swap_total"):
                    print(f"  {tr('c_mon_swap'):<14}{gb(s.get('swap_used') or 0)} / {gb(s['swap_total'])}")
                if s.get("cpu") is not None:
                    print(f"  {tr('c_mon_cpu'):<14}{s['cpu']} %")
                print()
                if s["models"]:
                    self.table([[m["name"], gb(m["size"]), f"{m['gpu_pct']} %", str(m.get("ctx") or "-")]
                                for m in s["models"]], [tr("c_h_model"), tr("c_h_mem"), "GPU", "ctx"])
                else:
                    print("  " + DIM(tr("c_mon_none")))
                for al in s["alerts"]:
                    cli_echo(al["m"], al["l"])
                time.sleep(2)
        except KeyboardInterrupt:
            print()
            return 0

    def network(self):
        if not self.ctx.api.up():
            self.log.err(tr("c_no_answer", host=self.ctx.api.base))
        n = network_check(self.ctx)
        self.title(tr("c_net_t"))
        for f in n["findings"]:
            cli_echo(f["m"], {"ok": "ok", "warn": "warn", "info": "info"}[f["l"]])
        opts = {}
        if n["fix_restrict"] and not self.args.yes:
            opts["restrict"] = self.confirm(tr("c_q_restrict"), True)
        if n["fix_origins"] and not self.args.yes:
            opts["origins"] = self.confirm(tr("c_q_origins"), True)
        if any(opts.values()):
            network_fix(self.ctx, opts, self.log)
        return 0

    def restore(self):
        info = restore_info(self.ctx)
        self.title(tr("c_restore_t"))
        if not info["has_backup"] and not info["variants"] and not info["wired_persistent"]:
            print("  " + tr("c_nothing_restore"))
            return 0
        opts = {}
        if info["has_backup"]:
            opts["server"] = self.confirm(tr("c_q_r_server", date=info["date"]), True)
        if info["wired_persistent"]:
            opts["wired"] = self.confirm(tr("c_q_r_gpu"), True)
        if info["variants"]:
            print("  " + tr("c_variants_l", v=", ".join(info["variants"])))
            opts["variants"] = self.confirm(tr("c_q_r_variants", n=len(info["variants"])), False)
            opts["variant_names"] = info["variants"]
        run_restore(self.ctx, opts, self.log)
        return 0


# =========================================================================== point d'entrée

def parse_args():
    ap = argparse.ArgumentParser(prog="openboostllm",
                                 description=f"{APP_NAME} {VERSION} : Ollama tuning (FR/EN). (c) {AUTHOR}, MIT.")
    ap.add_argument("--cli", action="store_true", help="terminal mode / mode terminal")
    ap.add_argument("--lang", choices=["fr", "en"], help="language / langue (default: system)")
    ap.add_argument("--browser", action="store_true", help="open in the browser / ouvrir dans le navigateur")
    ap.add_argument("--port", type=int, default=0, help="local UI port / port local")
    ap.add_argument("--no-open", action="store_true", help="don't open the browser / ne pas ouvrir le navigateur")
    ap.add_argument("--host", help="Ollama address (default: OLLAMA_HOST or 127.0.0.1:11434)")
    g = ap.add_argument_group("terminal mode / mode terminal")
    g.add_argument("--usage", help="use(s) / usage(s) : " + ",".join(USAGES))
    g.add_argument("--sampling", action="store_true", help="also tune generation / ajuster la génération")
    g.add_argument("--yes", "-y", action="store_true", help="accept defaults (never the GPU limit)")
    g.add_argument("--dry-run", action="store_true", help="show the plan only / plan seulement")
    g.add_argument("--no-bench", action="store_true", help="no benchmark / sans mesure")
    g.add_argument("--models", help="only these models (name fragments, comma separated)")
    g.add_argument("--offline", action="store_true", help="don't look up MLX versions or updates online")
    g.add_argument("--restore", action="store_true", help="undo OpenBoostLLM changes / tout annuler")
    t = ap.add_argument_group("tools / outils")
    t.add_argument("--shortcut", action="store_true", help="create a desktop shortcut / créer un raccourci")
    t.add_argument("--remove-shortcut", action="store_true", help="remove the shortcut / retirer le raccourci")
    t.add_argument("--recommend", action="store_true", help="recommended models / modèles conseillés")
    t.add_argument("--compare", metavar="MODEL", help="compare quantisations / comparer les quantifications")
    t.add_argument("--cleanup", action="store_true", help="installed models, disk, deletion / ménage")
    t.add_argument("--monitor", action="store_true", help="live monitor / moniteur en direct")
    t.add_argument("--network", action="store_true", help="network exposure check / vérification réseau")
    t.add_argument("--export", nargs="?", const="", metavar="FILE", help="export a profile / exporter un profil")
    t.add_argument("--import", dest="import_file", metavar="FILE", help="import a profile / importer un profil")
    t.add_argument("--import-mode", choices=["adapt", "exact"], default="adapt",
                   help="adapt = recompute for this machine (default), exact = keep the values")
    ap.add_argument("--foreground", action="store_true",
                    help="stay attached to the terminal / rester attaché au terminal")
    ap.add_argument("--prepare", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--from-venv", action="store_true", help=argparse.SUPPRESS)
    return ap.parse_args()


def clear_own_quarantine():
    """Sur Mac, une fois OpenBoostLLM lancé, retire la quarantaine de ses propres fichiers (lanceurs compris)
    pour que les prochains doubles-clics ne soient plus bloqués. Ne touche à rien d'autre."""
    if OS != "Darwin":
        return
    d = Path(os.path.abspath(__file__)).parent
    for name in ("OpenBoostLLM.command", "OpenBoostLLM.sh", "openboostllm.py"):
        f = d / name
        if f.exists():
            sh(["xattr", "-d", "com.apple.quarantine", str(f)], timeout=5)


def main():
    args = parse_args()
    clear_own_quarantine()
    set_lang(args.lang or detect_lang(), persist=bool(args.lang))
    if args.shortcut or args.remove_shortcut:
        ok, msg = remove_shortcut() if args.remove_shortcut else create_shortcut()
        cli_echo(msg, "ok" if ok else "err")
        return 0 if ok else 1
    tools = (args.recommend or args.compare or args.cleanup or args.monitor or args.network
             or args.export is not None or args.import_file)
    if args.cli or args.restore or args.dry_run or args.usage or tools:
        ctx = Ctx(Ollama(args.host), cli=True)
        return CLI(ctx, args).run()
    py = prepare_webview(args)
    if args.prepare:
        return 0
    if py and os.path.realpath(py) != os.path.realpath(sys.executable):
        argv = [py, os.path.abspath(__file__)] + [a for a in sys.argv[1:] if a != "--from-venv"] + ["--from-venv"]
        if OS == "Windows":
            # os.execv ne met pas les arguments entre guillemets sous Windows (chemins avec espaces),
            # et pythonw évite une console ouverte pendant toute la session.
            w = Path(py).with_name("pythonw.exe")
            subprocess.Popen([str(w if w.exists() else py)] + argv[1:], creationflags=NO_WINDOW)
            return 0
        os.execv(py, argv)
    if should_detach(args):
        return spawn_detached()
    tty_to_close = os.environ.pop("OBL_CLOSE_TTY", "")
    if tty_to_close and OS == "Darwin":
        threading.Thread(target=_close_terminal_window, args=(tty_to_close,), daemon=True).start()
    webview_mod = None
    if py:
        try:
            import webview
            webview_mod = webview
        except Exception:
            webview_mod = None
    ctx = Ctx(Ollama(args.host))
    run_gui(ctx, args, webview_mod)
    return 0


# =========================================================================== interface

UI_HTML = r"""<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>OpenBoostLLM</title>
<style>
:root{--bg:#faf8f5;--surface:#fff;--surface2:#f2eee8;--sidebar:#f7f4ef;--field:#fff;--text:#18181b;--muted:#6b665f;--border:#e6e0d7;--brand:#e2001a;--focus:rgba(226,0,26,.14);--ok:#1d7a4f;--okBg:#e5f4ec;--warn:#8a5a0e;--warnBg:#fbf0dc;--danger:#b42318;--errBg:#fdecea;--off:#d6d0c6;--shadow:rgba(24,20,14,.08)}
@media (prefers-color-scheme: dark){:root{--bg:#161514;--surface:#1e1d1b;--surface2:#2b2926;--sidebar:#1a1918;--field:#161514;--text:#f3f1ed;--muted:#a39e97;--border:#33302c;--brand:#ef5350;--focus:rgba(239,83,80,.2);--ok:#6fd3a1;--okBg:#1d3329;--warn:#e7b765;--warnBg:#3a2f1b;--danger:#ff7b72;--errBg:#3a1f1d;--off:#48443f;--shadow:rgba(0,0,0,.3)}}
*{box-sizing:border-box}
html,body{margin:0;height:100%}
body{background:var(--bg);color:var(--text);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif;font-size:15px;line-height:1.55}
button,input,textarea{font:inherit;color:inherit}
button{cursor:pointer}
button:disabled{cursor:not-allowed;opacity:.45}
:focus-visible{outline:2px solid var(--brand);outline-offset:2px}
a{color:inherit}a:hover{color:var(--brand)}
svg.i{width:16px;height:16px;fill:none;stroke:currentColor;stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round;flex:none}
.app{display:flex;height:100vh}
nav{flex:0 0 236px;display:flex;flex-direction:column;gap:2px;padding:22px 12px 16px;background:var(--sidebar);border-right:1px solid var(--border);overflow:auto}
.brand{margin:0 10px 18px;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif;font-weight:800;font-size:23px;letter-spacing:-.015em;line-height:1.1}
.dot{display:inline-block;width:6px;height:6px;margin-left:3px;border-radius:50%;background:var(--brand)}
.nav-btn{display:flex;align-items:center;gap:10px;min-height:40px;padding:0 12px;border:0;border-radius:10px;background:transparent;text-align:left;font-size:14px;font-weight:500;color:var(--muted)}
.nav-btn:hover:not(:disabled){color:var(--text)}
.nav-btn[aria-current=page]{background:var(--surface);box-shadow:0 1px 2px var(--shadow),inset 0 0 0 1px var(--border);font-weight:600;color:var(--text)}
.nav-btn[aria-current=page] svg{color:var(--brand)}
.nav-btn .n{margin-left:auto;display:grid;place-items:center;min-width:20px;height:20px;padding:0 6px;border-radius:999px;background:var(--surface2);font-size:11.5px;font-weight:600;color:var(--muted)}
.nav-sep{height:1px;margin:8px 12px;background:var(--border)}
.nav-group{margin:6px 12px 4px;font-size:11px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:var(--muted)}
.spacer{flex:1;min-height:12px}
.seg{display:flex;gap:2px;margin:0 6px 10px;padding:3px;border-radius:10px;background:var(--surface2)}
.seg button{flex:1;min-height:30px;border:0;border-radius:8px;background:transparent;font-size:12.5px;font-weight:500;color:var(--muted)}
.seg button[aria-checked=true]{background:var(--surface);box-shadow:0 1px 2px var(--shadow);font-weight:700;color:var(--text)}
.side-note{display:flex;gap:8px;margin:0 6px;padding:12px;border-radius:12px;background:var(--surface);border:1px solid var(--border);font-size:12.5px;line-height:1.45;color:var(--muted)}
.side-note svg{width:15px;height:15px;margin-top:2px}
main{flex:1;min-width:0;display:flex;flex-direction:column;background:var(--surface)}
header{display:flex;align-items:flex-start;gap:12px;padding:22px 32px 16px;border-bottom:1px solid var(--border)}
header .grow{flex:1;min-width:0}
header h1{margin:0;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif;font-weight:800;font-size:21px;letter-spacing:-.01em}
header p{margin:2px 0 0;font-size:13.5px;color:var(--muted)}
.content{flex:1;overflow:auto;padding:22px 32px 48px}
.inner{max-width:900px}
h2.label{margin:28px 0 10px;font-size:12px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:var(--muted)}
h2.label:first-child{margin-top:0}
.card{border:1px solid var(--border);border-radius:16px;padding:16px 18px;background:var(--surface)}
.card p{margin:0 0 10px}.card p:last-child{margin-bottom:0}
.card ul,.card ol{margin:0 0 10px;padding-left:20px}.card li{margin:4px 0}
.list{border:1px solid var(--border);border-radius:16px;overflow:hidden;background:var(--surface)}
.row{display:flex;align-items:center;gap:12px;flex-wrap:wrap;padding:12px 16px}
.row+.row{border-top:1px solid var(--border)}
.row.top{align-items:flex-start}
.ic{display:grid;place-items:center;width:36px;height:36px;border-radius:10px;background:var(--surface2);font-weight:700;flex:none}
.grow{flex:1;min-width:180px}
.t{font-weight:700}
.sub{font-size:13px;color:var(--muted)}
.muted{color:var(--muted)}
.mono,code.k{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12.5px}
code.k{padding:1px 6px;border-radius:6px;background:var(--surface2)}
.pill{display:inline-flex;align-items:center;gap:6px;min-height:26px;padding:0 10px;border-radius:999px;font-size:12.5px;font-weight:600;white-space:nowrap;background:var(--surface2);color:var(--muted)}
.pill::before{content:"";width:7px;height:7px;border-radius:50%;background:currentColor}
.pill.ok{background:var(--okBg);color:var(--ok)}
.pill.warn{background:var(--warnBg);color:var(--warn)}
.pill.err{background:var(--errBg);color:var(--danger)}
.tag{display:inline-block;margin-left:6px;padding:1px 7px;border:1px solid var(--border);border-radius:999px;font-size:11.5px;font-weight:500;color:var(--muted);vertical-align:1px}
.btn{display:inline-flex;align-items:center;justify-content:center;gap:6px;min-height:36px;padding:0 14px;border:1px solid var(--border);border-radius:10px;background:var(--surface);font-size:13.5px;font-weight:500}
.btn:hover:not(:disabled){border-color:var(--muted)}
.btn.primary{border:0;background:var(--text);color:var(--surface);font-weight:600}
.btn.big{min-height:44px;padding:0 22px;font-size:14.5px}
.switch{position:relative;flex:none;width:38px;height:22px;padding:0;border:0;border-radius:999px;background:var(--off)}
.switch i{position:absolute;top:3px;left:3px;width:16px;height:16px;border-radius:50%;background:#fff;box-shadow:0 1px 2px rgba(0,0,0,.25);transition:left .15s}
.switch[aria-checked=true]{background:var(--brand)}
.switch[aria-checked=true] i{left:19px}
.toggle-row{display:flex;align-items:center;gap:16px;padding:14px 18px;border:1px solid var(--border);border-radius:16px;background:var(--sidebar)}
.choices{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:10px}
.choice{position:relative;display:grid;gap:2px;justify-items:start;min-height:76px;padding:14px 16px;border:1px solid var(--border);border-radius:14px;background:var(--surface);text-align:left}
.choice .ck{position:absolute;top:12px;right:12px;display:grid;place-items:center;width:20px;height:20px;border-radius:6px;border:1.5px solid var(--border);color:transparent}
.choice[aria-pressed=true]{border-color:transparent;box-shadow:0 0 0 2px var(--brand)}
.choice[aria-pressed=true] .ck{background:var(--brand);border-color:var(--brand);color:#fff}
.choice .t{font-size:14.5px;padding-right:26px}
.kv{display:grid;grid-template-columns:minmax(150px,220px) 1fr;gap:9px 18px;font-size:14px;margin:0}
.kv dt{color:var(--muted)}
.kv dd{margin:0;font-weight:500}
.callout{display:flex;gap:10px;padding:12px 14px;border-radius:12px;font-size:13.5px;line-height:1.5}
.callout svg{margin-top:2px}
.callout.warn{background:var(--warnBg);color:var(--warn)}
.callout.err{background:var(--errBg);color:var(--danger)}
.callout.ok{background:var(--okBg);color:var(--ok)}
.callout.neutral{background:var(--surface2);color:var(--muted)}
.callout.upd{background:var(--brand);color:#fff}.callout.upd a,.callout.upd summary{color:inherit;font-weight:600}
.code{display:flex;align-items:center;gap:10px;margin-top:8px;padding:8px 8px 8px 12px;border-radius:10px;background:var(--surface2);color:var(--text)}
.code code{flex:1;min-width:0;overflow-x:auto;white-space:nowrap;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12.5px}
.code .btn{min-height:30px;padding:0 10px;font-size:12.5px}
.tbl{width:100%;border-collapse:collapse;font-size:13.5px}
.tbl th{padding:10px 16px;text-align:left;font-size:12px;font-weight:600;color:var(--muted);background:var(--sidebar);border-bottom:1px solid var(--border)}
.tbl td{padding:10px 16px;border-top:1px solid var(--border);vertical-align:top}
.tbl tr:first-child td{border-top:0}
.tbl .new{font-weight:700}.tbl .same{color:var(--muted)}
.check{display:flex;align-items:flex-start;gap:10px;font-size:13.5px;font-weight:600;color:var(--text);cursor:pointer}
.check input{width:18px;height:18px;margin:2px 0 0;accent-color:var(--brand);flex:none}
.model-meta{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:12.5px;color:var(--muted)}
.actions{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-top:22px}
.log{max-height:380px;overflow:auto;padding:12px 16px;border-top:1px solid var(--border);font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12.5px;line-height:1.65;background:var(--sidebar)}
.log .step{margin-top:10px;font-family:-apple-system,system-ui,sans-serif;font-size:13px;font-weight:700;color:var(--text)}
.log .step:first-child{margin-top:0}
.log .ok{color:var(--ok)}.log .warn{color:var(--warn)}.log .err{color:var(--danger)}.log .info{color:var(--muted)}
.steps{counter-reset:s;list-style:none;padding:0!important}
.steps li{counter-increment:s;position:relative;padding-left:34px;margin:10px 0!important}
.steps li::before{content:counter(s);position:absolute;left:0;top:0;display:grid;place-items:center;width:22px;height:22px;border-radius:50%;background:var(--surface2);font-size:12px;font-weight:700}
.spin{width:14px;height:14px;border:2px solid currentColor;border-right-color:transparent;border-radius:50%;animation:sp .8s linear infinite;flex:none}
@keyframes sp{to{transform:rotate(360deg)}}
.about{border:1px solid var(--border);border-radius:22px;overflow:hidden;background:var(--surface)}
.ab-hero{padding:32px 36px 30px;background:var(--sidebar);border-bottom:1px solid var(--border)}
.ab-id{display:flex;align-items:center;gap:22px;flex-wrap:wrap}
.ab-icon{position:relative;display:grid;place-items:center;width:84px;height:84px;border-radius:22px;background:#111;box-shadow:0 0 0 1px var(--border);color:#fff;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif;font-weight:800;font-size:46px;line-height:1;flex:none}
.ab-icon i{position:absolute;right:15px;bottom:15px;width:9px;height:9px;border-radius:50%;background:var(--brand)}
.ab-eyebrow{font-size:13px;font-weight:600;letter-spacing:.14em;text-transform:uppercase;color:var(--muted)}
.ab-name{margin:2px 0 10px;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif;font-weight:800;font-size:44px;letter-spacing:-.025em;line-height:1}
.ab-name i{display:inline-block;width:10px;height:10px;margin-left:4px;border-radius:50%;background:var(--brand)}
.ab-pills{display:flex;flex-wrap:wrap;gap:8px}
.ab-pill{display:inline-flex;align-items:center;gap:7px;min-height:30px;padding:0 13px;border:1px solid var(--border);border-radius:999px;background:var(--surface);font-size:13.5px;color:var(--muted)}
.ab-pill strong{font-weight:600;color:var(--text)}
.ab-tag{margin:26px 0 0;font-size:24px;font-weight:500;line-height:1.35;letter-spacing:-.01em}
.ab-body{padding:28px 36px 30px}
.ab-intro{margin:0 0 22px;font-size:16.5px;line-height:1.65;color:var(--muted)}
.ab-intro strong{color:var(--text);font-weight:700}
.ab-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px}
.ab-card{display:flex;gap:14px;padding:18px 18px 18px 16px;border:1px solid var(--border);border-radius:18px}
.ab-card .tile{display:grid;place-items:center;width:44px;height:44px;border-radius:12px;background:var(--surface2);color:var(--brand);flex:none}
.ab-card .tile svg{width:20px;height:20px}
.ab-card h3{margin:0 0 4px;font-size:16.5px;font-weight:700;line-height:1.3}
.ab-card p{margin:0;font-size:14.5px;line-height:1.55;color:var(--muted)}
.ab-foot{display:grid;gap:6px;padding:18px 36px 22px;border-top:1px solid var(--border);font-size:13.5px;color:var(--muted)}
.ab-foot a{color:inherit;text-underline-offset:3px}
.ab-foot .row2{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin-top:6px}
@media (max-width:760px){.ab-hero,.ab-body,.ab-foot{padding-left:20px;padding-right:20px}.ab-name{font-size:34px}.ab-tag{font-size:20px}}
.tabs{display:inline-flex;gap:2px;margin-bottom:18px;padding:3px;border-radius:10px;background:var(--surface2)}
.tabs button{min-height:32px;padding:0 14px;border:0;border-radius:8px;background:transparent;font-size:13.5px;font-weight:500;color:var(--muted)}
.tabs button[aria-selected=true]{background:var(--surface);box-shadow:0 1px 2px var(--shadow);font-weight:600;color:var(--text)}
.chips{display:flex;flex-wrap:wrap;gap:8px}
.chip{min-height:34px;padding:0 14px;border:1px solid var(--border);border-radius:999px;background:var(--surface);font-size:13.5px;font-weight:500}
.chip[aria-pressed=true]{border-color:var(--brand);box-shadow:inset 0 0 0 1px var(--brand);color:var(--brand);font-weight:600}
.select{min-height:40px;min-width:260px;padding:0 12px;border:1px solid var(--border);border-radius:10px;background:var(--field);font-size:14px}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px}
.stat{border:1px solid var(--border);border-radius:16px;padding:14px 16px;background:var(--surface)}
.stat .l{font-size:12px;font-weight:700;letter-spacing:.06em;text-transform:uppercase;color:var(--muted)}
.stat .v{margin-top:2px;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif;font-weight:800;font-size:26px;letter-spacing:-.01em}
.stat .s{font-size:12.5px;color:var(--muted)}
.bar{height:6px;margin-top:10px;border-radius:999px;background:var(--surface2);overflow:hidden}
.bar i{display:block;height:100%;border-radius:inherit;background:var(--ok)}
.bar i.warn{background:var(--warn)}.bar i.err{background:var(--danger)}
.spark{display:block;width:100%;height:34px;margin-top:8px}
.spark path{fill:none;stroke:var(--brand);stroke-width:1.6}
.modal-bg{position:fixed;inset:0;z-index:30;display:grid;place-items:center;padding:20px;background:rgba(24,20,14,.42)}
.modal{width:min(500px,100%);padding:22px 24px;border-radius:20px;background:var(--surface);box-shadow:0 30px 80px -20px rgba(0,0,0,.45),0 0 0 1px var(--border)}
.modal h2{margin:0 0 8px;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif;font-weight:800;font-size:19px}
.modal .acts{display:flex;justify-content:flex-end;gap:10px;margin-top:18px}
.btn.dangerfill{border:0;background:var(--danger);color:#fff;font-weight:600}
.filebtn input{position:absolute;width:1px;height:1px;opacity:0}
.radio{display:flex;align-items:flex-start;gap:10px;padding:12px 14px;border:1px solid var(--border);border-radius:12px;cursor:pointer}
.radio+.radio{margin-top:8px}
.radio input{margin-top:3px;accent-color:var(--brand)}
.radio:has(input:checked){border-color:var(--brand);box-shadow:inset 0 0 0 1px var(--brand)}
.empty{padding:28px;text-align:center;color:var(--muted)}
.toast{position:fixed;bottom:20px;left:50%;transform:translateX(-50%);padding:10px 16px;border-radius:10px;background:var(--text);color:var(--surface);font-size:13.5px;font-weight:600;box-shadow:0 8px 24px var(--shadow)}
.sr{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0)}
@media (max-width:760px){.app{flex-direction:column;height:auto;min-height:100vh}nav{flex:none;flex-direction:row;flex-wrap:wrap;align-items:center;padding:12px}.brand{width:100%;margin-bottom:8px}.side-note,.spacer,.nav-group{display:none}.nav-sep{width:1px;height:24px;margin:0 4px}.seg{margin:0 0 0 auto;width:110px}header,.content{padding-left:18px;padding-right:18px}.kv{grid-template-columns:1fr}}
@media (prefers-reduced-motion: reduce){.switch i{transition:none}.spin{animation:none}}
</style>
</head>
<body>
<div class="app">
<nav id="side">
<div class="brand">OpenBoostLLM<i class="dot" aria-hidden="true"></i></div>
<div id="nav" style="display:contents"></div>
<span class="spacer"></span>
<div class="seg" role="radiogroup" id="langsel"></div>
<div class="side-note"><svg class="i" viewBox="0 0 24 24" aria-hidden="true"><rect x="5" y="11" width="14" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/></svg><span id="sidenote"></span></div>
</nav>
<main>
<header><div class="grow"><h1 id="h-title">OpenBoostLLM</h1><p id="h-sub"></p></div><div id="h-act"></div></header>
<div class="content" id="content"><div class="inner" id="view"><div class="empty"><span class="spin" style="display:inline-block"></span></div></div></div>
</main>
</div>
<div id="live" class="sr" aria-live="polite"></div>
<script>
"use strict";
const TOKEN="__TOKEN__";
const VERSION="__VERSION__";
const I18N={
fr:{
 nav_label:"Navigation",nav_about:"À propos",nav_help:"Aide",nav_machine:"Machine",nav_usage:"Usage",nav_plan:"Plan",nav_apply:"Suivi",nav_restore:"Restaurer",grp_tune:"Optimiser",
 lang_label:"Langue",sidenote:"Tout se passe sur cet ordinateur. Vos originaux ne sont jamais modifiés.",
 v_machine_s:"Ce qu'OpenBoostLLM a détecté sur cet ordinateur.",v_usage_s:"À quoi va servir Ollama ? Les réglages proposés en dépendent.",
 v_plan_s:"Ce qui va changer. Rien n'est modifié avant de cliquer sur Appliquer.",v_apply_s:"Ce qui se passe, en direct, et les résultats.",
 v_restore_s:"Revenir à l'état d'avant OpenBoostLLM.",v_about_s:"OpenBoostLLM {v}, logiciel libre sous licence MIT.",v_help_s:"Comment OpenBoostLLM fonctionne, étape par étape.",
 refresh:"Actualiser",refreshed:"Actualisé",quit:"Quitter",closed:"OpenBoostLLM est fermé. Vous pouvez fermer cet onglet.",unreachable:"Impossible de joindre OpenBoostLLM.",
 sec_computer:"Cet ordinateur",k_system:"Système",k_chip:"Puce",k_cpu:"Processeur",k_memory:"Mémoire",k_graphics:"Graphique",k_gpu_mem:"Mémoire utilisable par le GPU",k_model_mem:"Mémoire pour les modèles",
 cores:"{n} cœurs",cores_perf:"{n} cœurs dont {p} performance",unified:" unifiée",gpu_apple:"GPU intégré{c}, mémoire unifiée",gpu_cores:", {n} cœurs",no_gpu:"Aucun GPU exploitable : calcul sur le CPU",
 about_n:"environ {v}",budget_perm:" (relevée de façon permanente par OpenBoostLLM)",budget_custom:" (limite personnalisée)",budget_default:" (limite par défaut de macOS)",
 o_absent:"Absent",o_stopped:"Arrêté",o_running:"En marche · {v}",sec_deps:"Dépendances",dep_ok:"OK",dep_start:"À démarrer",dep_missing:"Absent",dep_optional:"Facultatif",
 a_start_ollama:"Démarrer Ollama",a_open_download:"Page de téléchargement",a_install_ollama_brew:"Installer avec Homebrew",a_install_ollama_linux:"Installer (script officiel)",a_install_webview:"Télécharger pywebview",
 continue_usage:"Continuer : choisir l'usage",need_ollama:"Ollama doit être en marche pour continuer.",page_opened:"Page ouverte dans le navigateur",
 sec_uses:"Un ou plusieurs usages",sec_gen:"Génération",gen_t:"Ajuster aussi les réglages de génération",gen_d:"Température plus basse pour le code et les documents, plus de naturel pour le chat. Jamais appliqué aux modèles qui raisonnent, ni à ceux dont l'éditeur a déjà fixé ces valeurs.",
 compute:"Calculer le plan",analysing:"Analyse des modèles...",pick_one:"Choisissez au moins un usage.",
 no_plan:"Choisissez d'abord un usage.",usage_line:"Usage : <strong>{l}</strong>. Contexte visé : {c} jetons.",sec_server:"Serveur Ollama",apply_server:"Appliquer ces réglages au serveur",will_restart:"{i}. Ollama sera redémarré.",up_to_date:"Déjà à jour, rien à changer.",
 th_setting:"Réglage",th_current:"Actuel",th_proposed:"Proposé",th_why:"Pourquoi",default:"défaut",
 sec_gpu:"Mémoire du GPU",gpu_t:"Relever la mémoire utilisable par le GPU",gpu_d:"De {a} à {b} : des modèles plus gros ou un contexte plus long tiennent entièrement sur le GPU.",
 gpu_warn:"<strong>Réglage permanent.</strong> Il reste actif après chaque redémarrage du Mac, jusqu'à ce que vous l'annuliez. Il demande le mot de passe administrateur. Gardez au moins 8 Go pour macOS et vos autres applis.",
 gpu_ack:"J'ai compris que ce réglage est permanent",gpu_revert_l:"Pour revenir en arrière plus tard, cette commande (ou le bouton Restaurer d'OpenBoostLLM) :",gpu_done_already:"Déjà relevée de façon permanente par OpenBoostLLM.",gpu_revert_short:"Pour revenir en arrière :",
 upd_avail:"Version {v} disponible",upd_open:"Télécharger",upd_notes:"Nouveautés", sec_models:"Modèles",no_models:"Aucun modèle installé.",ctx_max:"contexte max {n}",ctx_chosen:"choisi {n}",gen_line:"Génération : <strong>{s}</strong>. {n}",gen_same:"inchangée",mlx:"Une version MLX existe, souvent bien plus rapide sur Mac.",create_x:"Créer {v}",
 st_ok:"Prêt",st_limited:"Contexte limité",st_too_big:"Trop gros",st_skipped:"Ignoré",st_error:"Erreur",
 sec_options:"Options",bench_t:"Mesurer les performances avant et après",bench_d:"30 s à 2 min par modèle. Réduit aussi le contexte si un modèle déborde sur le CPU.",
 apply:"Appliquer",sum_server:"réglages du serveur",sum_gpu:"mémoire du GPU (permanent)",sum_variants:"{n} variante(s)",nothing_sel:"Rien de sélectionné.",
 no_job:"Aucune opération pour l'instant.",k_apply:"Optimisation",k_restore:"Restauration",k_start_ollama:"Démarrage d'Ollama",k_install_ollama_brew:"Installation d'Ollama",k_install_ollama_linux:"Installation d'Ollama",k_install_webview:"Installation de pywebview",
 running:"En cours",done:"Terminé",error:"Erreur",job_running:"Vous pouvez laisser cette fenêtre ouverte, le travail continue.",job_log:"Journal complet ci-dessous.",
 gpu_raised:"<strong>Relevée de façon permanente.</strong> Ce réglage survit aux redémarrages. Pour revenir en arrière plus tard, collez cette commande dans le Terminal, ou utilisez Restaurer.",
 sec_variants:"Variantes à utiliser",th_name:"Nom",th_ctx:"Contexte",th_before:"Avant",th_after:"Après",gen_adjusted:"génération ajustée",use_names:"Choisissez ces noms dans vos applis (Open WebUI, éditeur de code...) à la place des originaux.",sec_todo:"À faire",report:"Rapport : {p}",webview_ready:"pywebview est prêt. Relancez OpenBoostLLM pour l'ouvrir dans sa propre fenêtre.",
 nothing_restore:"Rien à restaurer : OpenBoostLLM n'a encore rien modifié sur cette machine.",r_server_t:"Réglages du serveur Ollama",r_server_d:"Revenir à l'état du {d}, avant le premier passage d'OpenBoostLLM.",
 r_gpu_t:"Limite permanente de mémoire du GPU",r_gpu_d:"Supprime le réglage permanent et remet la valeur d'avant. Mot de passe administrateur demandé.",r_var_t:"Supprimer les variantes",r_var_d:"{v}. Les modèles d'origine ne sont pas touchés.",restore:"Restaurer",
 copy:"Copier",copied:"Commande copiée",
 ab_lab:"U-CIE Labs",ab_version:"Version",ab_license:"Licence MIT",ab_local_mac:"Vos données restent sur ce Mac",ab_local:"Vos données restent sur cet ordinateur",
 ab_tag1:"Il y a des logiciels qui font tourner vos modèles.",ab_tag2:"OpenBoostLLM, lui, les fait tourner au mieux.",
 ab_intro:"Un modèle de langage ne donne le meilleur de lui-même que s'il est taillé pour la machine qui l'accueille. OpenBoostLLM fait ce travail d'ajustement, au croisement de votre <strong>machine</strong>, de votre <strong>usage</strong> et de vos <strong>modèles</strong>.",
 ab_c1_t:"Taillé sur mesure",ab_c1_d:"La puce, la mémoire et le GPU sont mesurés pour donner à chaque modèle le plus grand contexte qui tient vraiment.",
 ab_c2_t:"Vos originaux intacts",ab_c2_d:"Chaque modèle reçoit une variante -opt. Les modèles d'origine ne sont jamais modifiés.",
 ab_c3_t:"Mesuré, pas supposé",ab_c3_d:"Les performances sont mesurées avant et après, et le contexte se corrige si un modèle déborde sur le CPU.",
 ab_c4_t:"Vous gardez la main",ab_c4_d:"OpenBoostLLM propose un plan. Rien ne change sans votre accord, et tout s'annule depuis Restaurer.",
 ab_credits:"Avec pywebview (licence BSD)",ab_terms:"Logiciel distribué sous licence MIT, fourni « tel quel », sans garantie. Projet indépendant, sans lien avec Ollama.",
 about_desc:"OpenBoostLLM règle Ollama et vos modèles selon votre machine et votre usage : configuration du serveur, contexte adapté à la mémoire, variantes optimisées, mesures avant et après.",
 k_author:"Auteur",k_version:"Version",k_license:"Licence",k_display:"Affichage",k_files:"Fichiers",disp_window:"fenêtre native",disp_browser:"navigateur",
 license_txt:"Logiciel libre sous <strong>licence MIT</strong> : vous pouvez l'utiliser, le modifier et le redistribuer librement, en conservant la mention de copyright et la licence. Fourni « tel quel », sans garantie.",
 sc_create:"Créer un raccourci",sc_recreate:"Recréer le raccourci",sc_remove:"Retirer le raccourci",sc_installed:"Raccourci installé",sc_elsewhere:"Le raccourci lance une autre copie d'OpenBoostLLM : recréez-le pour qu'il lance celle-ci.",
 grp_tools:"Outils",nav_models:"Modèles",nav_monitor:"Moniteur",nav_network:"Réseau",nav_profiles:"Profils",
 v_models_s:"Choisir, comparer et ranger vos modèles.",v_monitor_s:"Mémoire, GPU et modèles chargés, en direct.",v_network_s:"Qui peut accéder à Ollama sur ce réseau ?",v_profiles_s:"Exporter vos réglages, les importer sur un autre ordinateur.",
 tab_reco:"Recommandés",tab_compare:"Comparer",tab_cleanup:"Ménage",
 reco_intro:"Pour quels usages ?",reco_go:"Afficher les recommandations",reco_info:"Mémoire utilisable : {b}. Contexte visé : {c} jetons. Catalogue intégré de {d}, chaque version est vérifiée en ligne.",reco_offline:"Registre Ollama injoignable : les tailles sont des estimations.",
 fit_comfortable:"Confortable",fit_tight:"Juste",fit_too_big:"Trop gros",ctx_possible:"jusqu'à {n} jetons de contexte",installed:"Installé",download:"Télécharger",est:"≈ ",free_disk:"Espace libre : {v}",embedding_tag:"embedding",
 mlx_avail:"Version MLX disponible : {n}",cap_tools:"outils",cap_thinking:"raisonnement",cap_vision:"vision",cap_embedding:"embedding",
 cmp_intro:"Comparez plusieurs versions d'un même modèle : vitesse, mémoire et un mini-test de qualité.",cmp_pick:"Modèle",cmp_find:"Chercher les versions",cmp_none:"Aucun modèle installé à comparer.",
 cmp_same:"même fichier que {v}",cmp_nofit:"ne tient pas entièrement en mémoire GPU",cmp_dl:"À télécharger : {v} · libre : {f}",cmp_run:"Comparer",cmp_need2:"Choisissez au moins deux versions.",
 cmp_quality_note:"Le test de qualité pose 10 questions à réponse vérifiable (calcul, logique, format JSON, traduction). C'est un indicateur, pas un banc d'essai complet.",
 th_quant:"Quantif",th_size:"Taille",th_speed:"Vitesse",th_quality:"Qualité",th_gpu:"GPU",cmp_dl_delete:"Supprimer les versions téléchargées pour la comparaison",
 cl_disk:"Espace réellement occupé par Ollama : {u} · libre : {f}",cl_shared:"Les variantes -opt partagent les fichiers de leur modèle d'origine : elles ne prennent presque pas de place.",
 th_modified:"Modifié",th_seen:"Vu chargé",tag_variant:"variante",tag_dup:"doublon de {v}",cl_delete:"Supprimer la sélection",cl_none:"Aucun modèle installé.",
 confirm_delete_t:"Supprimer définitivement ?",confirm_delete_b:"{n} modèle(s), {s} au total. Il faudra les retélécharger pour les utiliser à nouveau.",cancel:"Annuler",delete:"Supprimer",
 mon_memory:"Mémoire",mon_gpu:"GPU",mon_swap:"Swap",mon_cpu:"CPU",mon_of:"sur {v}",mon_pressure_normal:"pression normale",mon_pressure_warn:"pression élevée",mon_pressure_critical:"pression critique",
 mon_loaded:"Modèles chargés",mon_none:"Aucun modèle chargé pour l'instant.",mon_quick:"Mesure express",mon_unload:"Décharger",mon_expires:"déchargé à {t}",mon_util:"utilisation",mon_na:"non disponible",
 net_check:"Vérifier",net_status_private:"Privé",net_status_exposed:"Ouvert au réseau",net_status_cors:"Accès web trop large",
 net_details:"Détails",k_listen:"Écoute",k_lan:"Adresse locale",k_host:"OLLAMA_HOST",k_origins:"OLLAMA_ORIGINS",k_fw:"Pare-feu macOS",fw_on:"activé",fw_off:"désactivé",none:"aucune",
 net_fix:"Corriger",net_fix_restrict:"Limiter Ollama à cet ordinateur",net_fix_restrict_d:"OLLAMA_HOST passe à 127.0.0.1. Ollama sera redémarré. Annulable depuis Restaurer.",net_fix_origins:"Retirer OLLAMA_ORIGINS=*",net_fix_origins_d:"Seules les applis locales pourront appeler Ollama depuis un navigateur.",net_apply:"Appliquer",
 pr_export_t:"Exporter",pr_export_d:"Enregistre les réglages du serveur, l'usage choisi et les réglages de chaque variante -opt dans un fichier JSON.",pr_export:"Exporter le profil",pr_saved:"Profil enregistré :",pr_reveal:"Afficher le fichier",
 pr_import_t:"Importer",pr_import_d:"Choisissez un profil exporté depuis un autre ordinateur. Rien n'est appliqué avant l'écran Plan.",pr_choose:"Choisir un fichier...",pr_from:"Profil de {h}, créé le {d}",pr_usages:"Usages : {u}",pr_models:"{n} modèle(s) réglé(s)",
 pr_adapt:"Adapter à cet ordinateur (recommandé)",pr_adapt_d:"Reprend les usages du profil et recalcule les réglages selon la mémoire de cette machine.",pr_exact:"Reprendre les valeurs exactes",pr_exact_d:"Copie les réglages tels quels. Utile entre deux machines identiques.",pr_prepare:"Préparer le plan",pr_bad:"Ce fichier n'est pas lisible.",pr_gpu_note:"La limite de mémoire du GPU n'est jamais importée : elle dépend de chaque Mac.",
 plan_imported:"Plan préparé à partir du profil de {h}.",plan_missing:"Absents sur cet ordinateur : {v}. Téléchargez-les depuis Modèles si besoin.",
 k_compare:"Comparaison",k_pull:"Téléchargement",k_delete:"Suppression",k_netfix:"Sécurisation réseau",pulled_go:"Optimiser ce modèle",
 independent:"Projet indépendant, sans lien avec Ollama.",cli_line:"Mode terminal :"
},
en:{
 nav_label:"Navigation",nav_about:"About",nav_help:"Help",nav_machine:"Machine",nav_usage:"Use",nav_plan:"Plan",nav_apply:"Activity",nav_restore:"Restore",grp_tune:"Tune",
 lang_label:"Language",sidenote:"Everything happens on this computer. Your originals are never changed.",
 v_machine_s:"What OpenBoostLLM found on this computer.",v_usage_s:"What will Ollama be used for? The proposed settings depend on it.",
 v_plan_s:"What will change. Nothing is modified before you click Apply.",v_apply_s:"What is happening, live, and the results.",
 v_restore_s:"Go back to how things were before OpenBoostLLM.",v_about_s:"OpenBoostLLM {v}, free software under the MIT license.",v_help_s:"How OpenBoostLLM works, step by step.",
 refresh:"Refresh",refreshed:"Refreshed",quit:"Quit",closed:"OpenBoostLLM is closed. You can close this tab.",unreachable:"Cannot reach OpenBoostLLM.",
 sec_computer:"This computer",k_system:"System",k_chip:"Chip",k_cpu:"Processor",k_memory:"Memory",k_graphics:"Graphics",k_gpu_mem:"Memory usable by the GPU",k_model_mem:"Memory for models",
 cores:"{n} cores",cores_perf:"{n} cores incl. {p} performance",unified:" unified",gpu_apple:"Integrated GPU{c}, unified memory",gpu_cores:", {n} cores",no_gpu:"No usable GPU: computing on the CPU",
 about_n:"about {v}",budget_perm:" (raised permanently by OpenBoostLLM)",budget_custom:" (custom limit)",budget_default:" (macOS default limit)",
 o_absent:"Missing",o_stopped:"Stopped",o_running:"Running · {v}",sec_deps:"Dependencies",dep_ok:"OK",dep_start:"Needs starting",dep_missing:"Missing",dep_optional:"Optional",
 a_start_ollama:"Start Ollama",a_open_download:"Download page",a_install_ollama_brew:"Install with Homebrew",a_install_ollama_linux:"Install (official script)",a_install_webview:"Download pywebview",
 continue_usage:"Continue: choose the use",need_ollama:"Ollama must be running to continue.",page_opened:"Page opened in the browser",
 sec_uses:"One or more uses",sec_gen:"Generation",gen_t:"Also adjust generation settings",gen_d:"Lower temperature for code and documents, more natural for chat. Never applied to reasoning models, nor to models whose publisher already set these values.",
 compute:"Compute the plan",analysing:"Analysing models...",pick_one:"Pick at least one use.",
 no_plan:"Pick a use first.",usage_line:"Use: <strong>{l}</strong>. Target context: {c} tokens.",sec_server:"Ollama server",apply_server:"Apply these settings to the server",will_restart:"{i}. Ollama will be restarted.",up_to_date:"Already up to date, nothing to change.",
 th_setting:"Setting",th_current:"Current",th_proposed:"Proposed",th_why:"Why",default:"default",
 sec_gpu:"GPU memory",gpu_t:"Raise the memory usable by the GPU",gpu_d:"From {a} to {b}: bigger models or a longer context fit entirely on the GPU.",
 gpu_warn:"<strong>Permanent setting.</strong> It stays active after every Mac restart, until you undo it. It asks for the administrator password. Keep at least 8 GB for macOS and your other apps.",
 gpu_ack:"I understand this setting is permanent",gpu_revert_l:"To undo it later, this command (or OpenBoostLLM's Restore button):",gpu_done_already:"Already raised permanently by OpenBoostLLM.",gpu_revert_short:"To undo it:",
 upd_avail:"Version {v} available",upd_open:"Download",upd_notes:"What's new", sec_models:"Models",no_models:"No model installed.",ctx_max:"max context {n}",ctx_chosen:"chosen {n}",gen_line:"Generation: <strong>{s}</strong>. {n}",gen_same:"unchanged",mlx:"An MLX version exists, often much faster on a Mac.",create_x:"Create {v}",
 st_ok:"Ready",st_limited:"Limited context",st_too_big:"Too big",st_skipped:"Skipped",st_error:"Error",
 sec_options:"Options",bench_t:"Measure performance before and after",bench_d:"30 s to 2 min per model. Also lowers the context if a model spills onto the CPU.",
 apply:"Apply",sum_server:"server settings",sum_gpu:"GPU memory (permanent)",sum_variants:"{n} variant(s)",nothing_sel:"Nothing selected.",
 no_job:"No operation yet.",k_apply:"Tuning",k_restore:"Restore",k_start_ollama:"Starting Ollama",k_install_ollama_brew:"Installing Ollama",k_install_ollama_linux:"Installing Ollama",k_install_webview:"Installing pywebview",
 running:"Running",done:"Done",error:"Error",job_running:"You can leave this window open, the work goes on.",job_log:"Full log below.",
 gpu_raised:"<strong>Raised permanently.</strong> This setting survives restarts. To undo it later, paste this command into Terminal, or use Restore.",
 sec_variants:"Variants to use",th_name:"Name",th_ctx:"Context",th_before:"Before",th_after:"After",gen_adjusted:"generation adjusted",use_names:"Pick these names in your apps (Open WebUI, code editor...) instead of the originals.",sec_todo:"To do",report:"Report: {p}",webview_ready:"pywebview is ready. Start OpenBoostLLM again to open it in its own window.",
 nothing_restore:"Nothing to restore: OpenBoostLLM hasn't changed anything on this machine yet.",r_server_t:"Ollama server settings",r_server_d:"Go back to the state of {d}, before OpenBoostLLM's first run.",
 r_gpu_t:"Permanent GPU memory limit",r_gpu_d:"Removes the permanent setting and puts back the previous value. Administrator password requested.",r_var_t:"Delete the variants",r_var_d:"{v}. The original models are not touched.",restore:"Restore",
 copy:"Copy",copied:"Command copied",
 ab_lab:"U-CIE Labs",ab_version:"Version",ab_license:"MIT License",ab_local_mac:"Your data stays on this Mac",ab_local:"Your data stays on this computer",
 ab_tag1:"Some software runs your models.",ab_tag2:"OpenBoostLLM makes them run at their best.",
 ab_intro:"A language model only gives its best when it is cut to fit the machine it runs on. OpenBoostLLM does that fitting, where your <strong>machine</strong>, your <strong>use</strong> and your <strong>models</strong> meet.",
 ab_c1_t:"Made to measure",ab_c1_d:"The chip, the memory and the GPU are measured to give each model the largest context that really fits.",
 ab_c2_t:"Your originals untouched",ab_c2_d:"Each model gets an -opt variant. The original models are never changed.",
 ab_c3_t:"Measured, not assumed",ab_c3_d:"Performance is measured before and after, and the context corrects itself if a model spills onto the CPU.",
 ab_c4_t:"You stay in charge",ab_c4_d:"OpenBoostLLM proposes a plan. Nothing changes without your consent, and everything can be undone from Restore.",
 ab_credits:"With pywebview (BSD license)",ab_terms:"Software distributed under the MIT license, provided “as is”, without warranty. Independent project, not affiliated with Ollama.",
 about_desc:"OpenBoostLLM tunes Ollama and your models for your machine and your use: server configuration, context sized to memory, optimised variants, before-and-after measurements.",
 k_author:"Author",k_version:"Version",k_license:"License",k_display:"Display",k_files:"Files",disp_window:"native window",disp_browser:"browser",
 license_txt:"Free software under the <strong>MIT license</strong>: you may use, modify and redistribute it freely, keeping the copyright notice and the license. Provided “as is”, without warranty.",
 sc_create:"Create a shortcut",sc_recreate:"Recreate the shortcut",sc_remove:"Remove the shortcut",sc_installed:"Shortcut installed",sc_elsewhere:"The shortcut opens another copy of OpenBoostLLM: recreate it so it opens this one.",
 grp_tools:"Tools",nav_models:"Models",nav_monitor:"Monitor",nav_network:"Network",nav_profiles:"Profiles",
 v_models_s:"Choose, compare and tidy up your models.",v_monitor_s:"Memory, GPU and loaded models, live.",v_network_s:"Who can reach Ollama on this network?",v_profiles_s:"Export your settings, import them on another computer.",
 tab_reco:"Recommended",tab_compare:"Compare",tab_cleanup:"Tidy up",
 reco_intro:"For which uses?",reco_go:"Show recommendations",reco_info:"Usable memory: {b}. Target context: {c} tokens. Built-in catalogue from {d}, each version is checked online.",reco_offline:"Ollama registry unreachable: sizes are estimates.",
 fit_comfortable:"Comfortable",fit_tight:"Tight",fit_too_big:"Too big",ctx_possible:"up to {n} tokens of context",installed:"Installed",download:"Download",est:"≈ ",free_disk:"Free space: {v}",embedding_tag:"embedding",
 mlx_avail:"MLX version available: {n}",cap_tools:"tools",cap_thinking:"reasoning",cap_vision:"vision",cap_embedding:"embedding",
 cmp_intro:"Compare several versions of the same model: speed, memory and a mini quality test.",cmp_pick:"Model",cmp_find:"Find versions",cmp_none:"No installed model to compare.",
 cmp_same:"same file as {v}",cmp_nofit:"does not fit entirely in GPU memory",cmp_dl:"To download: {v} · free: {f}",cmp_run:"Compare",cmp_need2:"Pick at least two versions.",
 cmp_quality_note:"The quality test asks 10 questions with checkable answers (arithmetic, logic, JSON format, translation). It is an indicator, not a full benchmark.",
 th_quant:"Quant",th_size:"Size",th_speed:"Speed",th_quality:"Quality",th_gpu:"GPU",cmp_dl_delete:"Delete the versions downloaded for the comparison",
 cl_disk:"Space actually used by Ollama: {u} · free: {f}",cl_shared:"The -opt variants share their original model's files: they take almost no space.",
 th_modified:"Modified",th_seen:"Seen loaded",tag_variant:"variant",tag_dup:"duplicate of {v}",cl_delete:"Delete selection",cl_none:"No model installed.",
 confirm_delete_t:"Delete permanently?",confirm_delete_b:"{n} model(s), {s} in total. They will have to be downloaded again to be used.",cancel:"Cancel",delete:"Delete",
 mon_memory:"Memory",mon_gpu:"GPU",mon_swap:"Swap",mon_cpu:"CPU",mon_of:"of {v}",mon_pressure_normal:"normal pressure",mon_pressure_warn:"high pressure",mon_pressure_critical:"critical pressure",
 mon_loaded:"Loaded models",mon_none:"No model loaded right now.",mon_quick:"Quick test",mon_unload:"Unload",mon_expires:"unloads at {t}",mon_util:"utilisation",mon_na:"not available",
 net_check:"Check",net_status_private:"Private",net_status_exposed:"Open to the network",net_status_cors:"Web access too broad",
 net_details:"Details",k_listen:"Listening",k_lan:"Local address",k_host:"OLLAMA_HOST",k_origins:"OLLAMA_ORIGINS",k_fw:"macOS firewall",fw_on:"on",fw_off:"off",none:"none",
 net_fix:"Fix",net_fix_restrict:"Restrict Ollama to this computer",net_fix_restrict_d:"OLLAMA_HOST becomes 127.0.0.1. Ollama will be restarted. Can be undone from Restore.",net_fix_origins:"Remove OLLAMA_ORIGINS=*",net_fix_origins_d:"Only local apps will be able to call Ollama from a browser.",net_apply:"Apply",
 pr_export_t:"Export",pr_export_d:"Saves the server settings, the chosen use and each -opt variant's settings to a JSON file.",pr_export:"Export the profile",pr_saved:"Profile saved:",pr_reveal:"Show the file",
 pr_import_t:"Import",pr_import_d:"Pick a profile exported from another computer. Nothing is applied before the Plan screen.",pr_choose:"Choose a file...",pr_from:"Profile from {h}, created on {d}",pr_usages:"Uses: {u}",pr_models:"{n} tuned model(s)",
 pr_adapt:"Adapt to this computer (recommended)",pr_adapt_d:"Takes the profile's uses and recomputes the settings for this machine's memory.",pr_exact:"Keep the exact values",pr_exact_d:"Copies the settings as they are. Useful between two identical machines.",pr_prepare:"Prepare the plan",pr_bad:"This file cannot be read.",pr_gpu_note:"The GPU memory limit is never imported: it depends on each Mac.",
 plan_imported:"Plan prepared from the profile of {h}.",plan_missing:"Missing on this computer: {v}. Download them from Models if needed.",
 k_compare:"Comparison",k_pull:"Download",k_delete:"Deletion",k_netfix:"Network hardening",pulled_go:"Tune this model",
 independent:"Independent project, not affiliated with Ollama.",cli_line:"Terminal mode:"
}};

const HELP={
fr:[
 ["En bref",`<p>OpenBoostLLM règle <strong>Ollama</strong> (le serveur qui fait tourner vos modèles) et crée, pour chaque modèle, une <strong>variante optimisée</strong> pour votre machine et votre usage. Vos modèles d'origine ne sont jamais modifiés, et tout peut être annulé.</p>`],
 ["Lancer OpenBoostLLM",`<p>Pas besoin du Terminal : double-cliquez sur le lanceur de votre système, dans le dossier d'OpenBoostLLM.</p><ul><li><strong>Mac</strong> : <code class="k">OpenBoostLLM.command</code>. La première fois, macOS le bloque car il vient d'Internet et n'est pas signé par Apple. Deux façons de l'autoriser, une seule fois : <br>· <strong>Réglages</strong> (compte administrateur) : cliquez sur Terminé dans l'avertissement, puis <strong>Réglages Système › Confidentialité et sécurité › Ouvrir quand même</strong>. <br>· <strong>Terminal</strong> (fonctionne toujours, même sans droits administrateur) : tapez <code class="k">python3 </code> avec un espace, faites glisser le fichier <code class="k">openboostllm.py</code> sur la fenêtre, puis appuyez sur Entrée. Tapez la commande plutôt que de la coller : les versions récentes de macOS avertissent quand on colle du texte venu d'un navigateur. <br>Ensuite, cliquez sur <strong>Créer un raccourci</strong> dans À propos : ce lanceur est fabriqué sur votre Mac et n'est jamais bloqué.</li><li><strong>Windows</strong> : <code class="k">OpenBoostLLM.bat</code>. Si Python manque, il propose de l'installer.</li><li><strong>Linux</strong> : <code class="k">OpenBoostLLM.sh</code>.</li></ul><p>Une fois lancé, OpenBoostLLM se détache du Terminal : la fenêtre ouverte par le lanceur se ferme toute seule, et si vous l'avez lancé à la main, vous pouvez fermer le Terminal sans l'arrêter. Pour garder le Terminal attaché, ajoutez <code class="k">--foreground</code>.</p><p>Encore plus simple : le bouton <strong>Créer un raccourci</strong>, dans À propos, ajoute OpenBoostLLM au Launchpad et à Spotlight sur Mac, au Bureau et au menu Démarrer sur Windows, et au menu des applications sur Linux. Si vous déplacez le dossier, recréez-le.</p>`],
 ["Les étapes",`<ol class="steps"><li><strong>Machine</strong> : vérifie l'ordinateur, Ollama et les dépendances. Si Ollama manque ou est arrêté, un bouton permet de l'installer ou de le démarrer.</li><li><strong>Usage</strong> : choisissez un ou plusieurs usages (chat, code, documents longs, API...). L'option « génération » ajuste aussi la température.</li><li><strong>Plan</strong> : tout ce qui va changer s'affiche ici. Rien n'est modifié avant de cliquer sur Appliquer. Vous pouvez décocher des modèles ou des réglages.</li><li><strong>Suivi</strong> : le travail en direct, puis les variantes créées avec leurs performances avant et après.</li><li><strong>Restaurer</strong> : revient à l'état d'avant le premier passage d'OpenBoostLLM.</li></ol>`],
 ["Les variantes -opt",`<p>Pour <code class="k">llama3.1:8b</code>, OpenBoostLLM crée <code class="k">llama3.1:8b-opt</code>. La variante réutilise les mêmes fichiers (elle ne prend presque pas de place) et ajoute ses réglages : taille du contexte, nombre de threads, parfois la génération.</p><p>Pour en profiter, choisissez la version <strong>-opt</strong> dans vos applis (Open WebUI, éditeur de code, etc.). Vous pouvez la supprimer à tout moment depuis Restaurer, ou avec <code class="k">ollama rm nom-opt</code>.</p>`],
 ["Les réglages du serveur",`<ul><li><strong>FLASH_ATTENTION</strong> : calcul plus économe en mémoire.</li><li><strong>KV_CACHE_TYPE</strong> : compresse la mémoire du contexte (q8_0 : environ deux fois moins, sans perte visible).</li><li><strong>NUM_PARALLEL</strong> : nombre de requêtes servies en même temps.</li><li><strong>MAX_LOADED_MODELS</strong> : modèles gardés en mémoire simultanément.</li><li><strong>KEEP_ALIVE</strong> : délai avant de décharger un modèle inutilisé.</li><li><strong>CONTEXT_LENGTH</strong> : contexte par défaut des modèles qui n'en ont pas.</li></ul>`],
 ["Mémoire du GPU (Mac)",`<p>macOS limite la part de mémoire que le GPU peut utiliser (environ deux tiers à trois quarts). OpenBoostLLM peut relever cette limite pour faire tenir des modèles plus gros ou un contexte plus long.</p><p><strong>Ce réglage est permanent</strong> : il est réappliqué à chaque démarrage du Mac. Il faut le confirmer explicitement, et la commande pour revenir en arrière s'affiche dès son application. Elle est aussi enregistrée dans <code class="k">~/.openboostllm/revert-gpu-memory.txt</code>.</p>`],
 ["Moteur MLX (Mac)",`<p>Depuis la version 0.19, Ollama dispose d'un moteur MLX bien plus rapide sur les puces Apple, mais seulement pour les modèles publiés au format MLX. Quand une telle version existe pour l'un de vos modèles, le plan vous donne la commande <code class="k">ollama pull</code> correspondante.</p>`],
 ["Mode terminal",`<p>Les mêmes fonctions sont disponibles sans interface :</p><p><code class="k">python3 openboostllm.py --cli</code><br><code class="k">python3 openboostllm.py --cli --usage code,docs --dry-run</code><br><code class="k">python3 openboostllm.py --cli --restore</code><br><code class="k">python3 openboostllm.py --lang en</code></p>`],
 ["Les outils",`<ul><li><strong>Modèles</strong> : <em>Recommandés</em> propose des modèles adaptés à votre mémoire et à votre usage (chaque version est vérifiée en ligne, avec sa taille exacte). <em>Comparer</em> télécharge plusieurs versions d'un même modèle (Q4, Q8, MLX...) et mesure vitesse, mémoire et qualité. <em>Ménage</em> montre la place occupée, les doublons et permet de supprimer.</li><li><strong>Moniteur</strong> : mémoire, GPU, swap et modèles chargés, actualisés toutes les 2 secondes. Une alerte signale un modèle qui déborde sur le CPU ou un Mac qui manque de mémoire.</li><li><strong>Réseau</strong> : vérifie si Ollama est accessible depuis votre réseau local (il n'a pas de mot de passe) et peut le limiter à cet ordinateur.</li><li><strong>Profils</strong> : exporte vos réglages dans un fichier, pour les importer sur un autre Mac, adaptés à sa mémoire ou à l'identique.</li></ul>`],
 ["Où sont les fichiers ?",`<p>Sauvegardes, rapports et préférences sont rangés dans <code class="k">~/.openboostllm/</code>. Pour désinstaller OpenBoostLLM : utilisez d'abord Restaurer, puis supprimez ce dossier et le fichier <code class="k">openboostllm.py</code>.</p>`]
],
en:[
 ["In short",`<p>OpenBoostLLM tunes <strong>Ollama</strong> (the server that runs your models) and creates, for each model, an <strong>optimised variant</strong> for your machine and your use. Your original models are never changed, and everything can be undone.</p>`],
 ["Starting OpenBoostLLM",`<p>No need for Terminal: double-click your system's launcher in the OpenBoostLLM folder.</p><ul><li><strong>Mac</strong>: <code class="k">OpenBoostLLM.command</code>. The first time, macOS blocks it because it comes from the Internet and is not signed by Apple. Two ways to allow it, once: <br>· <strong>Settings</strong> (administrator account): click Done in the warning, then <strong>System Settings › Privacy &amp; Security › Open Anyway</strong>. <br>· <strong>Terminal</strong> (always works, even without administrator rights): type <code class="k">python3 </code> with a space, drag the <code class="k">openboostllm.py</code> file onto the window, then press Enter. Type the command rather than pasting it: recent macOS versions warn when you paste text that comes from a browser. <br>Then click <strong>Create a shortcut</strong> in About: this launcher is made on your Mac and is never blocked.</li><li><strong>Windows</strong>: <code class="k">OpenBoostLLM.bat</code>. If Python is missing, it offers to install it.</li><li><strong>Linux</strong>: <code class="k">OpenBoostLLM.sh</code>.</li></ul><p>Once started, OpenBoostLLM detaches from Terminal: the window opened by the launcher closes by itself, and if you started it by hand, you can close Terminal without stopping it. To stay attached to Terminal, add <code class="k">--foreground</code>.</p><p>Even simpler: the <strong>Create a shortcut</strong> button in About adds OpenBoostLLM to Launchpad and Spotlight on a Mac, to the Desktop and Start menu on Windows, and to the applications menu on Linux. If you move the folder, create it again.</p>`],
 ["The steps",`<ol class="steps"><li><strong>Machine</strong>: checks the computer, Ollama and the dependencies. If Ollama is missing or stopped, a button installs or starts it.</li><li><strong>Use</strong>: pick one or more uses (chat, code, long documents, API...). The “generation” option also adjusts the temperature.</li><li><strong>Plan</strong>: everything that will change is shown here. Nothing is modified before you click Apply. You can untick models or settings.</li><li><strong>Activity</strong>: the work, live, then the variants created with their before-and-after performance.</li><li><strong>Restore</strong>: goes back to how things were before OpenBoostLLM's first run.</li></ol>`],
 ["The -opt variants",`<p>For <code class="k">llama3.1:8b</code>, OpenBoostLLM creates <code class="k">llama3.1:8b-opt</code>. The variant reuses the same files (it takes almost no space) and adds its own settings: context size, thread count, sometimes generation.</p><p>To benefit from it, pick the <strong>-opt</strong> version in your apps (Open WebUI, code editor, etc.). You can delete it at any time from Restore, or with <code class="k">ollama rm name-opt</code>.</p>`],
 ["Server settings",`<ul><li><strong>FLASH_ATTENTION</strong>: leaner computation.</li><li><strong>KV_CACHE_TYPE</strong>: compresses context memory (q8_0: about half, with no visible loss).</li><li><strong>NUM_PARALLEL</strong>: requests served at the same time.</li><li><strong>MAX_LOADED_MODELS</strong>: models kept in memory together.</li><li><strong>KEEP_ALIVE</strong>: delay before an idle model is unloaded.</li><li><strong>CONTEXT_LENGTH</strong>: default context for models that don't set one.</li></ul>`],
 ["GPU memory (Mac)",`<p>macOS limits how much memory the GPU may use (roughly two thirds to three quarters). OpenBoostLLM can raise this limit so bigger models or a longer context fit.</p><p><strong>This setting is permanent</strong>: it is applied again every time the Mac starts. It must be confirmed explicitly, and the command to undo it is shown as soon as it is applied. It is also saved in <code class="k">~/.openboostllm/revert-gpu-memory.txt</code>.</p>`],
 ["MLX engine (Mac)",`<p>Since version 0.19, Ollama has an MLX engine that is much faster on Apple chips, but only for models published in MLX format. When such a version exists for one of your models, the plan gives you the matching <code class="k">ollama pull</code> command.</p>`],
 ["Terminal mode",`<p>The same features are available without the interface:</p><p><code class="k">python3 openboostllm.py --cli</code><br><code class="k">python3 openboostllm.py --cli --usage code,docs --dry-run</code><br><code class="k">python3 openboostllm.py --cli --restore</code><br><code class="k">python3 openboostllm.py --lang fr</code></p>`],
 ["The tools",`<ul><li><strong>Models</strong>: <em>Recommended</em> suggests models suited to your memory and use (each version is checked online, with its exact size). <em>Compare</em> downloads several versions of one model (Q4, Q8, MLX...) and measures speed, memory and quality. <em>Tidy up</em> shows the space used, duplicates, and lets you delete.</li><li><strong>Monitor</strong>: memory, GPU, swap and loaded models, refreshed every 2 seconds. An alert flags a model spilling onto the CPU or a Mac short of memory.</li><li><strong>Network</strong>: checks whether Ollama can be reached from your local network (it has no password) and can restrict it to this computer.</li><li><strong>Profiles</strong>: exports your settings to a file, to import them on another Mac, adapted to its memory or exactly as they are.</li></ul>`],
 ["Where are the files?",`<p>Backups, reports and preferences live in <code class="k">~/.openboostllm/</code>. To uninstall OpenBoostLLM: use Restore first, then delete that folder and the <code class="k">openboostllm.py</code> file.</p>`]
]};

let LANG="fr";
const t=(k,v)=>{let s=(I18N[LANG]&&I18N[LANG][k])||I18N.fr[k]||k;if(v)for(const x in v)s=s.split("{"+x+"}").join(v[x]);return s};
const ICONS={
machine:"M9 3v2M15 3v2M9 19v2M15 19v2M3 9h2M3 15h2M19 9h2M19 15h2M7 5h10a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V7a2 2 0 0 1 2-2z",
usage:"M12 2a10 10 0 1 0 0 20 10 10 0 0 0 0-20zM12 6a6 6 0 1 0 0 12 6 6 0 0 0 0-12zM12 10a2 2 0 1 0 0 4 2 2 0 0 0 0-4z",
plan:"M4 6h16M4 12h16M4 18h10",
apply:"M13 2 3 14h9l-1 8 10-12h-9l1-8z",
restore:"M3 12a9 9 0 1 0 3-6.7L3 8M3 3v5h5",
about:"M12 2a10 10 0 1 0 0 20 10 10 0 0 0 0-20zM12 16v-4M12 8h.01",
help:"M12 2a10 10 0 1 0 0 20 10 10 0 0 0 0-20zM9.1 9a3 3 0 0 1 5.8 1c0 2-3 3-3 3M12 17h.01",
warn:"M12 9v4M12 17h.01M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z",
check:"M20 6 9 17l-5-5",
refresh:"M21 12a9 9 0 1 1-3-6.7L21 8M21 3v5h-5",
copy:"M9 9h10v10H9zM5 15V5h10",
info:"M12 2a10 10 0 1 0 0 20 10 10 0 0 0 0-20zM12 16v-4M12 8h.01",
gauge:"M12 14l4-4M3.3 17a9 9 0 1 1 17.4 0M12 14h.01",layers:"M12 2 2 7l10 5 10-5-10-5zM2 17l10 5 10-5M2 12l10 5 10-5",shield:"M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z",lock:"M7 11V7a5 5 0 0 1 10 0v4M5 11h14v10H5z",
box:"M21 8 12 3 3 8v8l9 5 9-5V8zM3 8l9 5 9-5M12 13v8",
pulse:"M3 12h4l3-8 4 16 3-8h4",
globe:"M12 2a10 10 0 1 0 0 20 10 10 0 0 0 0-20zM2 12h20M12 2c3 3 4 6.5 4 10s-1 7-4 10M12 2C9 5 8 8.5 8 12s1 7 4 10",
file:"M14 3H6a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V9zM14 3v6h6M9 14h6M9 17h4",
download:"M12 3v12M7 10l5 5 5-5M5 21h14",
upload:"M12 21V9M7 14l5-5 5 5M5 3h14",
trash:"M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3",
spark:"M12 3v4M12 17v4M3 12h4M17 12h4M6 6l2.5 2.5M15.5 15.5 18 18M6 18l2.5-2.5M15.5 8.5 18 6"
};
const ic=(n,st="")=>`<svg class="i" viewBox="0 0 24 24" aria-hidden="true"${st?` style="${st}"`:""}><path d="${ICONS[n]}"/></svg>`;
const esc=s=>String(s==null?"":s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const loc=()=>LANG==="fr"?"fr-FR":"en-US";
const gb=b=>b==null?"?":(b/1073741824).toLocaleString(loc(),{minimumFractionDigits:1,maximumFractionDigits:1})+(LANG==="fr"?" Go":" GB");
const nf=n=>n==null||n===""?"":Number(n).toLocaleString(loc());
async function api(path,body){
  const r=await fetch(path,{method:body===undefined?"GET":"POST",headers:{"X-OBL-Token":TOKEN,"Content-Type":"application/json"},body:body===undefined?undefined:JSON.stringify(body)});
  let j={};try{j=await r.json()}catch(e){}
  if(!r.ok)throw new Error(j.error||("HTTP "+r.status));
  return j;
}
let S=null,P=null,R=null,view="machine",busy="",error="";
const usages=new Set();let sampling=false;
const sel={server:true,wired:false,ack:false,bench:true,models:new Set()};
const rsel={server:true,wired:true,variants:false};
let pollT=null;

const VIEWS={
 about:{t:"nav_about",s:"v_about_s",r:vAbout},
 help:{t:"nav_help",s:"v_help_s",r:vHelp},
 machine:{t:"nav_machine",s:"v_machine_s",r:vMachine},
 usage:{t:"nav_usage",s:"v_usage_s",r:vUsage},
 plan:{t:"nav_plan",s:"v_plan_s",r:vPlan},
 apply:{t:"nav_apply",s:"v_apply_s",r:vApply},
 restore:{t:"nav_restore",s:"v_restore_s",r:vRestore},
 models:{t:"nav_models",s:"v_models_s",r:vModels},
 monitor:{t:"nav_monitor",s:"v_monitor_s",r:vMonitor},
 network:{t:"nav_network",s:"v_network_s",r:vNetwork},
 profiles:{t:"nav_profiles",s:"v_profiles_s",r:vProfiles}
};
let mtab="reco",REC=null,CMP=null,CMPSEL=new Set(),CMPNAME="",CL=null,CLSEL=new Set(),MON=null,MONH={mem:[],gpu:[]},monT=null,QB={},NET=null,NETSEL={restrict:true,origins:true},EXP=null,IMP=null,IMPMODE="adapt",MODAL=null;
function navBtn(id,iconKey,dis,badge){
  return `<button type="button" class="nav-btn" data-a="go" data-v="${id}" aria-current="${view===id?"page":"false"}" ${dis?"disabled":""}>${ic(iconKey)}${esc(t("nav_"+id))}${badge||""}</button>`;
}
function renderNav(){
  const ready=S&&S.ollama.running;
  let badgeA="",badgeR="";
  if(S&&S.job&&S.job.status==="running")badgeA=`<span class="n"><span class="spin" style="width:10px;height:10px"></span></span>`;
  if(S&&S.variants.length)badgeR=`<span class="n">${S.variants.length}</span>`;
  document.getElementById("side").setAttribute("aria-label",t("nav_label"));
  document.getElementById("nav").innerHTML=
    navBtn("about","about")+navBtn("help","help")+
    `<div class="nav-sep" role="presentation"></div><div class="nav-group" aria-hidden="true">${esc(t("grp_tune"))}</div>`+
    navBtn("machine","machine")+navBtn("usage","usage",!ready)+navBtn("plan","plan",!P)+
    navBtn("apply","apply",!(S&&S.job),badgeA)+navBtn("restore","restore",false,badgeR)+
    `<div class="nav-sep" role="presentation"></div><div class="nav-group" aria-hidden="true">${esc(t("grp_tools"))}</div>`+
    navBtn("models","box",!ready)+navBtn("monitor","pulse",!ready)+navBtn("network","globe")+navBtn("profiles","file",!ready);
  const ls=document.getElementById("langsel");ls.setAttribute("aria-label",t("lang_label"));
  ls.innerHTML=["fr","en"].map(l=>`<button type="button" role="radio" aria-checked="${LANG===l}" data-a="lang" data-v="${l}" lang="${l}">${l==="fr"?"Français":"English"}</button>`).join("");
  document.getElementById("sidenote").textContent=t("sidenote");
}
function render(){
  document.documentElement.lang=LANG;
  renderNav();
  const v=VIEWS[view];
  document.querySelector("main > header").style.display=view==="about"?"none":"";
  document.getElementById("h-title").textContent=t(v.t);
  document.getElementById("h-sub").textContent=t(v.s,{v:VERSION});
  document.getElementById("h-act").innerHTML=view==="machine"?`<button type="button" class="btn" data-a="refresh">${ic("refresh")}${esc(t("refresh"))}</button>`:"";
  if(view==="network")document.getElementById("h-act").innerHTML=`<button type="button" class="btn" data-a="net-check">${ic("refresh")}${esc(t("net_check"))}</button>`;
  if(view==="monitor"&&!monT){monT=setInterval(pollMonitor,2000);pollMonitor()}
  if(view!=="monitor"&&monT){clearInterval(monT);monT=null}
  const errHtml=error?`<div class="callout err" role="alert" style="margin-bottom:16px">${ic("warn")}<span>${esc(error)}</span></div>`:"";
  const u=S&&S.update;
  const updHtml=u&&view!=="about"?`<div class="callout upd" role="status" style="margin-bottom:16px">${ic("info")}<div class="grow"><strong>${esc(t("upd_avail",{v:u.version}))}</strong> <a href="#" data-a="update">${esc(t("upd_open"))}</a>${u.notes?`<details style="margin-top:6px"><summary>${esc(t("upd_notes"))}</summary><pre style="white-space:pre-wrap;font:inherit;margin:6px 0 0">${esc(u.notes)}</pre></details>`:""}</div></div>`:"";
  document.getElementById("view").innerHTML=errHtml+updHtml+v.r();
  renderModal();
}
function renderModal(){
  let m=document.getElementById("modal");
  if(!MODAL){if(m)m.remove();return}
  if(!m){m=document.createElement("div");m.id="modal";document.body.appendChild(m)}
  m.innerHTML=`<div class="modal-bg"><div class="modal" role="dialog" aria-modal="true" aria-labelledby="mt"><h2 id="mt">${esc(MODAL.title)}</h2><p class="sub" style="margin:0">${esc(MODAL.body)}</p><p class="mono" style="margin:12px 0 0;font-size:12px;color:var(--muted)">${esc(MODAL.detail||"")}</p><div class="acts"><button type="button" class="btn" data-a="modal-no">${esc(t("cancel"))}</button><button type="button" class="btn dangerfill" data-a="modal-yes">${esc(MODAL.ok)}</button></div></div></div>`;
  const yes=m.querySelector("[data-a=modal-no]");if(yes)yes.focus();
}
const pill=(kind,txt)=>`<span class="pill ${kind}">${esc(txt)}</span>`;
const sw=(a,on,label,dis)=>`<button type="button" class="switch" role="switch" aria-checked="${on}" aria-label="${esc(label)}" data-a="${a}" ${dis?"disabled":""}><i></i></button>`;
const codeBox=cmd=>`<div class="code"><code>${esc(cmd)}</code><button type="button" class="btn" data-a="copy" data-v="${esc(cmd)}">${ic("copy")}${esc(t("copy"))}</button></div>`;

function vAbout(){
  const mac=S&&S.hw&&S.hw.os==="Darwin";
  const cards=[["machine","ab_c1"],["layers","ab_c2"],["gauge","ab_c3"],["shield","ab_c4"]];
  return `<article class="about" aria-labelledby="ab-name">
  <div class="ab-hero"><div class="ab-id"><div class="ab-icon" aria-hidden="true">B<i></i></div>
  <div><div class="ab-eyebrow">${esc(t("ab_lab"))}</div><h2 class="ab-name" id="ab-name">OpenBoostLLM<i aria-hidden="true"></i></h2>
  <div class="ab-pills"><span class="ab-pill"><strong>${esc(t("ab_version"))} ${esc(VERSION)}</strong></span><span class="ab-pill">${esc(t("ab_license"))}</span><span class="ab-pill">${ic("lock","width:14px;height:14px")}${esc(t(mac?"ab_local_mac":"ab_local"))}</span></div></div></div>
  <p class="ab-tag">${esc(t("ab_tag1"))}<br>${esc(t("ab_tag2"))}</p></div>
  <div class="ab-body"><p class="ab-intro">${t("ab_intro")}</p>
  <div class="ab-grid">${cards.map(([i,k])=>`<div class="ab-card"><span class="tile" aria-hidden="true">${ic(i)}</span><div><h3>${esc(t(k+"_t"))}</h3><p>${esc(t(k+"_d"))}</p></div></div>`).join("")}</div></div>
  <footer class="ab-foot"><div>© 2026 Philippe Buschini · <a href="https://www.buschini.com" data-a="site">www.buschini.com</a></div><div>${esc(t("ab_credits"))}</div><div>${esc(t("ab_terms"))}</div>
  ${scRow()}</footer></article>`;
}
function scRow(){
  const sc=(S&&S.shortcut)||{};
  let h=`<div class="row2">`;
  if(sc.installed){
    h+=pill("ok",t("sc_installed"))+`<button type="button" class="btn" data-a="sc" data-v="create">${esc(t("sc_recreate"))}</button><button type="button" class="btn" data-a="sc" data-v="remove">${esc(t("sc_remove"))}</button>`;
  }else{
    h+=`<button type="button" class="btn primary" data-a="sc" data-v="create">${ic("download")}${esc(t("sc_create"))}</button>`;
  }
  if(S&&!S.window)h+=`<button type="button" class="btn" data-a="quit">${esc(t("quit"))}</button>`;
  h+=`</div>`;
  if(sc.installed&&!sc.target_ok)h+=`<div class="callout warn" style="margin-top:8px">${ic("warn")}<span>${esc(t("sc_elsewhere"))}</span></div>`;
  return h;
}
function vHelp(){
  return HELP[LANG].map(([h,body])=>`<h2 class="label">${esc(h)}</h2><div class="card">${body}</div>`).join("");
}
function vMachine(){
  const h=S.hw,o=S.ollama;
  const gpu=h.gpu_kind==="apple"?esc(t("gpu_apple",{c:h.gpu_cores?t("gpu_cores",{n:h.gpu_cores}):""})):(h.gpus.length?h.gpus.map(g=>esc(g.name)+" ("+gb(g.vram)+")").join(", "):esc(t("no_gpu")));
  const budgetNote=h.gpu_kind==="apple"?t(h.wired_persistent?"budget_perm":(h.wired_limit_mb?"budget_custom":"budget_default")):"";
  const oPill=!o.installed?pill("err",t("o_absent")):(!o.running?pill("warn",t("o_stopped")):pill("ok",t("o_running",{v:o.version})));
  let html=`<h2 class="label">${esc(t("sec_computer"))}</h2><div class="card"><dl class="kv">
  <dt>${esc(t("k_system"))}</dt><dd>${esc(h.os_label)} ${esc(h.os_version)} <span class="muted">(${esc(h.arch)})</span></dd>
  <dt>${esc(t(h.gpu_kind==="apple"?"k_chip":"k_cpu"))}</dt><dd>${esc(h.cpu)}, ${esc(h.gpu_kind==="apple"?t("cores_perf",{n:h.cores,p:h.perf}):t("cores",{n:h.cores}))}</dd>
  <dt>${esc(t("k_memory"))}</dt><dd>${gb(h.ram)}${h.gpu_kind==="apple"?esc(t("unified")):""}</dd>
  <dt>${esc(t("k_graphics"))}</dt><dd>${gpu}</dd>
  <dt>${esc(t(h.gpu_kind==="none"?"k_model_mem":"k_gpu_mem"))}</dt><dd>${esc(t("about_n",{v:gb(h.budget)}))}<span class="muted">${esc(budgetNote)}</span></dd></dl></div>`;
  html+=`<h2 class="label">Ollama</h2><div class="card"><div class="row" style="padding:0"><span class="ic" aria-hidden="true">O</span><div class="grow"><div class="t">Ollama</div><div class="sub">${esc(o.install_label)} · ${esc(o.host)}</div></div>${oPill}</div>`;
  html+=o.warnings.map(w=>`<div class="callout neutral" style="margin-top:12px">${ic("info")}<span>${esc(w)}</span></div>`).join("")+`</div>`;
  html+=`<h2 class="label">${esc(t("sec_deps"))}</h2><div class="list">`+S.deps.map(d=>{
    const k=d.status==="ok"?["ok","dep_ok"]:d.status==="warn"?["warn","dep_start"]:d.status==="missing"?["err","dep_missing"]:["","dep_optional"];
    const acts=d.actions.map(a=>`<button type="button" class="btn${a==="start_ollama"||a==="install_ollama_brew"?" primary":""}" data-a="act" data-v="${a}" ${busy?"disabled":""}>${esc(t("a_"+a))}</button>`).join("");
    return `<div class="row"><div class="grow"><div class="t">${esc(d.name)}</div><div class="sub">${esc(d.detail)}</div></div>${acts}${pill(k[0],t(k[1]))}</div>`;
  }).join("")+`</div>`;
  html+=`<div class="actions"><button type="button" class="btn primary big" data-a="go" data-v="usage" ${o.running?"":"disabled"}>${esc(t("continue_usage"))}</button>${o.running?"":`<span class="sub">${esc(t("need_ollama"))}</span>`}</div>`;
  return html;
}
function vUsage(){
  let html=`<h2 class="label">${esc(t("sec_uses"))}</h2><div class="choices">`+S.usages.map(u=>`<button type="button" class="choice" aria-pressed="${usages.has(u.id)}" data-a="usage" data-v="${u.id}"><span class="ck">${ic("check","width:13px;height:13px;stroke-width:3")}</span><span class="t">${esc(u.label)}</span><span class="sub">${esc(u.desc)}</span></button>`).join("")+`</div>`;
  html+=`<h2 class="label">${esc(t("sec_gen"))}</h2><div class="toggle-row"><div class="grow"><div style="font-weight:600">${esc(t("gen_t"))}</div><div class="sub">${esc(t("gen_d"))}</div></div>${sw("sampling",sampling,t("gen_t"))}</div>`;
  html+=`<div class="actions"><button type="button" class="btn primary big" data-a="plan" ${usages.size&&!busy?"":"disabled"}>${busy==="plan"?`<span class="spin"></span>${esc(t("analysing"))}`:esc(t("compute"))}</button><span class="sub">${usages.size?"":esc(t("pick_one"))}</span></div>`;
  return html;
}
function vPlan(){
  if(!P)return `<div class="empty">${esc(t("no_plan"))}</div>`;
  const nSel=sel.models.size;
  let html=`<div class="callout neutral" style="margin-bottom:4px">${ic("info")}<span>${t("usage_line",{l:esc(P.label),c:nf(P.target)})}</span></div>`;
  if(P.imported)html+=`<div class="callout ok" style="margin-top:8px">${ic("file")}<span>${esc(t("plan_imported",{h:P.imported}))}</span></div>`;
  if(P.missing&&P.missing.length)html+=`<div class="callout warn" style="margin-top:8px">${ic("warn")}<span>${esc(t("plan_missing",{v:P.missing.join(", ")}))}</span></div>`;
  html+=`<h2 class="label">${esc(t("sec_server"))}</h2><div class="list"><div class="row" style="background:var(--sidebar)"><div class="grow"><div style="font-weight:600">${esc(t("apply_server"))}</div><div class="sub">${esc(P.env_changed?t("will_restart",{i:P.install_label}):t("up_to_date"))}</div></div>${sw("sel-server",sel.server&&P.env_changed,t("apply_server"),!P.env_changed)}</div>
  <div class="row" style="padding:0;display:block;overflow-x:auto"><table class="tbl"><thead><tr><th>${esc(t("th_setting"))}</th><th>${esc(t("th_current"))}</th><th>${esc(t("th_proposed"))}</th><th>${esc(t("th_why"))}</th></tr></thead><tbody>`+P.env.map(e=>`<tr><td class="mono">${esc(e.var.replace("OLLAMA_",""))}</td><td class="muted">${esc(e.current||t("default"))}</td><td class="${e.changed?"new":"same"}">${esc(e.proposed)}</td><td class="sub">${esc(e.why)}</td></tr>`).join("")+`</tbody></table></div></div>`;
  const w=P.wired;
  if(w&&(w.proposed_mb||w.persistent)){
    html+=`<h2 class="label">${esc(t("sec_gpu"))}</h2><div class="card">`;
    if(w.proposed_mb){
      html+=`<div class="row" style="padding:0"><div class="grow"><div style="font-weight:600">${esc(t("gpu_t"))}</div><div class="sub">${esc(t("gpu_d",{a:gb(w.current_budget),b:gb(w.proposed_budget)}))}</div></div>${sw("sel-wired",sel.wired&&sel.ack,t("gpu_t"),!sel.ack)}</div>
      <div class="callout warn" style="margin-top:14px">${ic("warn")}<div>${t("gpu_warn")}</div></div>
      <label class="check" style="margin-top:12px"><input type="checkbox" data-c="ack" ${sel.ack?"checked":""}><span>${esc(t("gpu_ack"))}</span></label>
      <div class="sub" style="margin-top:12px">${esc(t("gpu_revert_l"))}</div>${codeBox(w.revert_cmd)}`;
    }else{
      html+=`<div class="callout ok">${ic("check")}<span>${esc(t("gpu_done_already"))}</span></div><div class="sub" style="margin-top:12px">${esc(t("gpu_revert_short"))}</div>${codeBox(w.revert_cmd)}`;
    }
    html+=`</div>`;
  }
  html+=`<h2 class="label">${esc(t("sec_models"))}</h2>`;
  if(!P.models.length){html+=`<div class="card empty">${esc(t("no_models"))}</div>`}
  else{
    html+=`<div class="list">`+P.models.map(m=>{
      const kind={ok:"ok",limited:"warn",too_big:"err",skipped:"",error:"err"}[m.status]||"";
      const meta=[m.size?gb(m.size):"",m.engine,m.quant,m.max_ctx?t("ctx_max",{n:nf(m.max_ctx)}):"",m.chosen_ctx?t("ctx_chosen",{n:nf(m.chosen_ctx)}):""].filter(Boolean).map(x=>`<span>${esc(x)}</span>`).join("");
      let extra="";
      if(m.selectable&&P.sampling_on){
        const s=Object.keys(m.sampling).length?Object.entries(m.sampling).map(([k,v])=>k+" "+(LANG==="fr"?String(v).replace(".",","):v)).join(" · "):t("gen_same");
        extra+=`<div class="sub" style="margin-top:4px">${t("gen_line",{s:esc(s),n:esc(m.sampling_note)})}</div>`;
      }
      if(m.note)extra+=`<div class="sub" style="margin-top:4px">${esc(m.note)}</div>`;
      if(m.mlx_alt)extra+=`<div class="callout ok" style="margin-top:8px">${ic("spark")}<div>${esc(t("mlx"))}${codeBox("ollama pull "+m.mlx_alt)}</div></div>`;
      const cb=m.selectable?`<input type="checkbox" data-c="model" data-v="${esc(m.name)}" ${sel.models.has(m.name)?"checked":""} aria-label="${esc(t("create_x",{v:m.variant}))}" style="width:18px;height:18px;margin-top:3px;accent-color:var(--brand)">`:`<span style="width:18px"></span>`;
      return `<div class="row top">${cb}<div class="grow"><div class="t">${esc(m.name)}${m.selectable?`<span class="tag">→ ${esc(m.variant)}</span>`:""}</div><div class="model-meta">${meta}</div>${extra}</div>${pill(kind,t("st_"+m.status))}</div>`;
    }).join("")+`</div>`;
  }
  html+=`<h2 class="label">${esc(t("sec_options"))}</h2><div class="toggle-row"><div class="grow"><div style="font-weight:600">${esc(t("bench_t"))}</div><div class="sub">${esc(t("bench_d"))}</div></div>${sw("sel-bench",sel.bench,t("bench_t"))}</div>`;
  const any=(sel.server&&P.env_changed)||(sel.wired&&sel.ack)||nSel;
  const running=S.job&&S.job.status==="running";
  const sum=[sel.server&&P.env_changed?t("sum_server"):"",sel.wired&&sel.ack?t("sum_gpu"):"",nSel?t("sum_variants",{n:nSel}):""].filter(Boolean).join(", ");
  html+=`<div class="actions"><button type="button" class="btn primary big" data-a="apply" ${any&&!running?"":"disabled"}>${esc(t("apply"))}</button><span class="sub">${esc(sum||t("nothing_sel"))}</span></div>`;
  return html;
}
function vApply(){
  const j=S.job;
  if(!j)return `<div class="empty">${esc(t("no_job"))}</div>`;
  const st=j.status==="running"?`<span class="pill warn" style="gap:8px"><span class="spin" style="width:10px;height:10px"></span>${esc(t("running"))}</span>`:(j.status==="done"?pill("ok",t("done")):pill("err",t("error")));
  let html=`<div class="list"><div class="row"><div class="grow"><div class="t">${esc(t("k_"+j.kind))}</div><div class="sub">${esc(t(j.status==="running"?"job_running":"job_log"))}</div></div>${st}</div><div class="log" id="log">`+j.logs.map(l=>`<div class="${esc(l.l)}">${l.l==="ok"?"✓ ":l.l==="err"?"✕ ":l.l==="warn"?"! ":""}${esc(l.m)}</div>`).join("")+`</div></div>`;
  const r=j.result||{};
  if(j.status!=="running"&&j.kind==="apply"){
    if(r.wired_revert)html+=`<h2 class="label">${esc(t("sec_gpu"))}</h2><div class="card"><div class="callout warn">${ic("warn")}<div>${t("gpu_raised")}</div></div>${codeBox(r.wired_revert)}</div>`;
    if(r.models&&r.models.length){
      html+=`<h2 class="label">${esc(t("sec_variants"))}</h2><div class="list" style="overflow-x:auto"><table class="tbl"><thead><tr><th>${esc(t("th_name"))}</th><th>${esc(t("th_ctx"))}</th><th>${esc(t("th_before"))}</th><th>${esc(t("th_after"))}</th></tr></thead><tbody>`+r.models.map(m=>`<tr><td><strong>${esc(m.variant)}</strong>${Object.keys(m.sampling||{}).length?`<div class="sub">${esc(t("gen_adjusted"))}</div>`:""}</td><td>${nf(m.ctx)}</td><td class="muted">${esc(m.before)}</td><td>${esc(m.after)}</td></tr>`).join("")+`</tbody></table></div><p class="sub">${esc(t("use_names"))}</p>`;
    }
    if(r.instructions&&r.instructions.length)html+=`<h2 class="label">${esc(t("sec_todo"))}</h2>`+r.instructions.map(i=>`<div class="callout warn" style="margin-bottom:8px">${ic("warn")}<span>${esc(i)}</span></div>`).join("");
    if(r.report)html+=`<p class="sub mono" style="margin-top:16px">${esc(t("report",{p:r.report}))}</p>`;
  }
  if(j.status!=="running"&&j.kind==="compare"&&r.rows){
    html+=`<h2 class="label">${esc(t("k_compare"))}</h2><div class="list" style="overflow-x:auto"><table class="tbl"><thead><tr><th>${esc(t("th_name"))}</th><th>${esc(t("th_quant"))}</th><th>${esc(t("th_size"))}</th><th>${esc(t("th_speed"))}</th><th>${esc(t("th_quality"))}</th><th>${esc(t("th_gpu"))}</th></tr></thead><tbody>`+r.rows.filter(x=>!x.error).map(x=>`<tr><td><strong>${esc(x.name)}</strong></td><td>${esc(x.quant||"-")}</td><td>${gb(x.size)}</td><td>${x.gen_tps!=null?nf(x.gen_tps)+(LANG==="fr"?" jetons/s":" tokens/s"):"-"}</td><td><strong>${x.quality}/${x.quality_total}</strong></td><td>${x.gpu_pct!=null?x.gpu_pct+" %":"-"}</td></tr>`).join("")+`</tbody></table></div><p class="sub">${esc(t("cmp_quality_note"))}</p>`;
    if(r.downloaded&&r.downloaded.length)html+=`<div class="actions"><button type="button" class="btn" data-a="cmp-cleanup" style="color:var(--danger)">${ic("trash")}${esc(t("cmp_dl_delete"))}</button><span class="sub mono">${esc(r.downloaded.join(", "))}</span></div>`;
  }
  if(j.status!=="running"&&j.kind==="pull"&&r.ok)html+=`<div class="actions"><button type="button" class="btn primary" data-a="go" data-v="usage">${esc(t("pulled_go"))}</button></div>`;
  if(j.status!=="running"&&j.kind==="install_webview"&&r.restart)html+=`<div class="callout ok" style="margin-top:16px">${ic("check")}<span>${esc(t("webview_ready"))}</span></div>`;
  return html;
}
function vRestore(){
  if(!R)return `<div class="empty"><span class="spin" style="display:inline-block"></span></div>`;
  if(!R.has_backup&&!R.variants.length&&!R.wired_persistent)return `<div class="card empty">${esc(t("nothing_restore"))}</div>`;
  let html=`<div class="list">`;
  if(R.has_backup)html+=`<div class="row"><div class="grow"><div style="font-weight:600">${esc(t("r_server_t"))}</div><div class="sub">${esc(t("r_server_d",{d:new Date(R.date).toLocaleString(loc(),{dateStyle:"long",timeStyle:"short"})}))}</div></div>${sw("r-server",rsel.server,t("r_server_t"))}</div>`;
  if(R.wired_persistent)html+=`<div class="row top"><div class="grow"><div style="font-weight:600">${esc(t("r_gpu_t"))}</div><div class="sub">${esc(t("r_gpu_d"))}</div>${codeBox(R.wired_revert_cmd)}</div>${sw("r-wired",rsel.wired,t("r_gpu_t"))}</div>`;
  if(R.variants.length)html+=`<div class="row top"><div class="grow"><div style="font-weight:600">${esc(t("r_var_t"))}</div><div class="sub">${esc(t("r_var_d",{v:R.variants.join(", ")}))}</div></div>${sw("r-variants",rsel.variants,t("r_var_t"))}</div>`;
  html+=`</div>`;
  const any=(R.has_backup&&rsel.server)||(R.wired_persistent&&rsel.wired)||(R.variants.length&&rsel.variants);
  const running=S.job&&S.job.status==="running";
  html+=`<div class="actions"><button type="button" class="btn primary big" data-a="restore" ${any&&!running?"":"disabled"}>${esc(t("restore"))}</button></div>`;
  return html;
}


const capsTags=c=>(c||[]).filter(x=>["tools","thinking","vision","embedding"].includes(x)).map(x=>`<span class="tag" style="margin:0 4px 0 0">${esc(t("cap_"+x))}</span>`).join("");
function vModels(){
  const tabs=["reco","compare","cleanup"].map(k=>`<button type="button" role="tab" aria-selected="${mtab===k}" data-a="mtab" data-v="${k}">${esc(t("tab_"+k))}</button>`).join("");
  let html=`<div class="tabs" role="tablist">${tabs}</div>`;
  if(mtab==="reco")html+=vReco();
  if(mtab==="compare")html+=vCompare();
  if(mtab==="cleanup")html+=vCleanup();
  return html;
}
function vReco(){
  let html=`<h2 class="label">${esc(t("reco_intro"))}</h2><div class="chips">`+S.usages.map(u=>`<button type="button" class="chip" aria-pressed="${usages.has(u.id)}" data-a="usage" data-v="${u.id}">${esc(u.label)}</button>`).join("")+`</div>`;
  html+=`<div class="actions" style="margin-top:14px"><button type="button" class="btn primary" data-a="reco" ${usages.size&&busy!=="reco"?"":"disabled"}>${busy==="reco"?`<span class="spin"></span>`:""}${esc(t("reco_go"))}</button></div>`;
  if(!REC)return html;
  html+=`<div class="callout neutral" style="margin-top:18px">${ic("info")}<span>${esc(t("reco_info",{b:gb(REC.budget),c:nf(REC.target),d:REC.catalog_date}))}${REC.free!=null?" "+esc(t("free_disk",{v:gb(REC.free)})):""}</span></div>`;
  if(!REC.online)html+=`<div class="callout warn" style="margin-top:8px">${ic("warn")}<span>${esc(t("reco_offline"))}</span></div>`;
  const running=S.job&&S.job.status==="running";
  for(const g of REC.groups){
    html+=`<h2 class="label">${esc(g.label)}</h2><div class="list">`+g.models.map(c=>{
      const fit={comfortable:"ok",tight:"warn",too_big:"err"}[c.fit];
      const meta=[(c.verified?"":t("est"))+gb(c.size),c.ctx_possible?t("ctx_possible",{n:nf(c.ctx_possible)}):""].filter(Boolean).map(x=>`<span>${esc(x)}</span>`).join("");
      const act=c.installed?pill("ok",t("installed")):`<button type="button" class="btn" data-a="pull" data-v="${esc(c.name)}" data-s="${c.size}" ${c.fit==="too_big"||running?"disabled":""}>${ic("download")}${esc(t("download"))}</button>`;
      return `<div class="row top"><div class="grow"><div class="t">${esc(c.name)}</div><div class="model-meta">${meta}</div><div style="margin-top:6px">${capsTags(c.caps)}</div>${c.mlx?`<div class="sub" style="margin-top:6px;color:var(--ok)">${esc(t("mlx_avail",{n:c.mlx}))}</div>`:""}</div>${pill(fit,t("fit_"+c.fit))}${act}</div>`;
    }).join("")+`</div>`;
  }
  return html;
}
function vCompare(){
  const names=(CL?CL.models:[]).filter(m=>!m.variant).map(m=>m.name);
  if(!CL)return `<div class="empty"><span class="spin" style="display:inline-block"></span></div>`;
  if(!names.length)return `<div class="card empty">${esc(t("cmp_none"))}</div>`;
  if(!CMPNAME)CMPNAME=names[0];
  let html=`<p class="sub" style="margin:0 0 14px">${esc(t("cmp_intro"))}</p><div class="row" style="padding:0"><label class="sr" for="cmpsel">${esc(t("cmp_pick"))}</label><select id="cmpsel" class="select" data-c="cmpname">${names.map(n=>`<option ${n===CMPNAME?"selected":""}>${esc(n)}</option>`).join("")}</select><button type="button" class="btn primary" data-a="cmp-find" ${busy==="cmp"?"disabled":""}>${busy==="cmp"?`<span class="spin"></span>`:""}${esc(t("cmp_find"))}</button></div>`;
  if(!CMP)return html;
  const running=S.job&&S.job.status==="running";
  html+=`<h2 class="label">${esc(CMP.name)}</h2><div class="list">`+CMP.candidates.map(c=>{
    const dis=!!c.same_as;
    const notes=[c.same_as?t("cmp_same",{v:c.same_as}):"",!c.fits?t("cmp_nofit"):""].filter(Boolean).map(x=>`<span>${esc(x)}</span>`).join("");
    return `<div class="row top"><input type="checkbox" data-c="cmp" data-v="${esc(c.name)}" ${CMPSEL.has(c.name)?"checked":""} ${dis?"disabled":""} aria-label="${esc(c.name)}" style="width:18px;height:18px;margin-top:3px;accent-color:var(--brand)"><div class="grow"><div class="t">${esc(c.name)}${c.quant?`<span class="tag">${esc(c.quant)}</span>`:""}</div><div class="model-meta"><span>${gb(c.size)}</span>${notes}</div></div>${c.installed?pill("ok",t("installed")):""}</div>`;
  }).join("")+`</div>`;
  const dl=CMP.candidates.filter(c=>CMPSEL.has(c.name)&&!c.installed).reduce((a,c)=>a+c.size,0);
  html+=`<p class="sub" style="margin-top:10px">${esc(t("cmp_dl",{v:gb(dl),f:CMP.free!=null?gb(CMP.free):"?"}))}</p><p class="sub">${esc(t("cmp_quality_note"))}</p>`;
  html+=`<div class="actions"><button type="button" class="btn primary big" data-a="cmp-run" ${CMPSEL.size>=2&&!running?"":"disabled"}>${esc(t("cmp_run"))}</button><span class="sub">${CMPSEL.size>=2?"":esc(t("cmp_need2"))}</span></div>`;
  return html;
}
function vCleanup(){
  if(!CL)return `<div class="empty"><span class="spin" style="display:inline-block"></span></div>`;
  if(!CL.models.length)return `<div class="card empty">${esc(t("cl_none"))}</div>`;
  let html=`<div class="callout neutral">${ic("info")}<span>${CL.disk_used!=null?esc(t("cl_disk",{u:gb(CL.disk_used),f:CL.free!=null?gb(CL.free):"?"}))+" ":""}${esc(t("cl_shared"))}</span></div>`;
  const dt=v=>v?new Date(v).toLocaleDateString(loc(),{day:"numeric",month:"short",year:"numeric"}):"-";
  html+=`<div class="list" style="margin-top:14px;overflow-x:auto"><table class="tbl"><thead><tr><th><span class="sr">✓</span></th><th>${esc(t("th_name"))}</th><th>${esc(t("th_size"))}</th><th>${esc(t("th_modified"))}</th><th>${esc(t("th_seen"))}</th></tr></thead><tbody>`+CL.models.map(m=>`<tr><td><input type="checkbox" data-c="cl" data-v="${esc(m.name)}" ${CLSEL.has(m.name)?"checked":""} aria-label="${esc(m.name)}" style="width:17px;height:17px;accent-color:var(--brand)"></td><td><strong>${esc(m.name)}</strong>${m.variant?`<span class="tag">${esc(t("tag_variant"))}</span>`:""}${m.duplicate_of?`<span class="tag">${esc(t("tag_dup",{v:m.duplicate_of}))}</span>`:""}</td><td>${gb(m.size)}</td><td class="muted">${esc(dt(m.modified))}</td><td class="muted">${esc(dt(m.seen))}</td></tr>`).join("")+`</tbody></table></div>`;
  const sel=CL.models.filter(m=>CLSEL.has(m.name));const running=S.job&&S.job.status==="running";
  html+=`<div class="actions"><button type="button" class="btn" data-a="cl-delete" style="color:var(--danger)" ${sel.length&&!running?"":"disabled"}>${ic("trash")}${esc(t("cl_delete"))}</button>${sel.length?`<span class="sub">${sel.length} · ${gb(sel.reduce((a,m)=>a+m.size,0))}</span>`:""}</div>`;
  return html;
}
function spark(arr){
  if(arr.length<2)return "";
  const w=200,h=34,n=arr.length,max=100;
  const d=arr.map((v,i)=>`${i?"L":"M"}${(i*(w/(n-1))).toFixed(1)} ${(h-2-(Math.min(v,max)/max)*(h-4)).toFixed(1)}`).join(" ");
  return `<svg class="spark" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" aria-hidden="true"><path d="${d}"/></svg>`;
}
function statTile(label,value,sub,pct,hist){
  const lvl=pct==null?"":(pct>=90?"err":pct>=75?"warn":"");
  return `<div class="stat"><div class="l">${esc(label)}</div><div class="v">${esc(value)}</div><div class="s">${esc(sub||"")}</div>${pct!=null?`<div class="bar" aria-hidden="true"><i class="${lvl}" style="width:${Math.min(100,pct)}%"></i></div>`:""}${hist?spark(hist):""}</div>`;
}
function vMonitor(){
  const m=MON;
  if(!m)return `<div class="empty"><span class="spin" style="display:inline-block"></span></div>`;
  const memPct=m.mem_used!=null?Math.round(100*m.mem_used/m.ram):null;
  let html=`<div class="stats">`;
  html+=statTile(t("mon_memory"),memPct!=null?memPct+" %":t("mon_na"),memPct!=null?gb(m.mem_used)+" "+t("mon_of",{v:gb(m.ram)})+(m.pressure?" · "+t("mon_pressure_"+m.pressure):""):"",memPct,MONH.mem);
  html+=statTile(t("mon_gpu"),m.gpu_util!=null?m.gpu_util+" %":t("mon_na"),m.gpu_util!=null?t("mon_util"):"",m.gpu_util,MONH.gpu);
  if(m.swap_total)html+=statTile(t("mon_swap"),gb(m.swap_used||0),t("mon_of",{v:gb(m.swap_total)}),Math.round(100*(m.swap_used||0)/m.swap_total));
  if(m.cpu!=null)html+=statTile(t("mon_cpu"),m.cpu+" %","",m.cpu);
  html+=`</div>`;
  html+=(m.alerts||[]).map(a=>`<div class="callout ${a.l==="err"?"err":"warn"}" style="margin-top:12px">${ic("warn")}<span>${esc(a.m)}</span></div>`).join("");
  html+=`<h2 class="label">${esc(t("mon_loaded"))}</h2>`;
  if(!m.models.length)return html+`<div class="card empty">${esc(t("mon_none"))}</div>`;
  html+=`<div class="list">`+m.models.map(x=>{
    const k=x.gpu_pct==null?"":(x.gpu_pct>=98?"ok":"warn");
    const exp=x.expires?new Date(x.expires).toLocaleTimeString(loc(),{hour:"2-digit",minute:"2-digit"}):"";
    const q=QB[x.name];
    return `<div class="row"><div class="grow"><div class="t">${esc(x.name)}</div><div class="model-meta"><span>${gb(x.size)}</span>${x.ctx?`<span>ctx ${nf(x.ctx)}</span>`:""}${exp?`<span>${esc(t("mon_expires",{t:exp}))}</span>`:""}${q?`<span style="color:var(--text);font-weight:600">${esc(q)}</span>`:""}</div></div>${x.gpu_pct!=null?pill(k,"GPU "+x.gpu_pct+" %"):""}<button type="button" class="btn" data-a="quick" data-v="${esc(x.name)}">${esc(t("mon_quick"))}</button><button type="button" class="btn" data-a="unload" data-v="${esc(x.name)}">${esc(t("mon_unload"))}</button></div>`;
  }).join("")+`</div>`;
  return html;
}
function vNetwork(){
  const n=NET;
  if(!n)return `<div class="empty"><span class="spin" style="display:inline-block"></span></div>`;
  const st={private:["ok","net_status_private"],exposed:["err","net_status_exposed"],cors:["warn","net_status_cors"]}[n.status];
  let html=`<div class="card"><div class="row" style="padding:0"><span class="ic" aria-hidden="true" style="color:var(--${st[0]==="ok"?"ok":st[0]==="err"?"danger":"warn"})">${ic("globe","width:20px;height:20px")}</span><div class="grow"><div class="t" style="font-size:17px">${esc(t(st[1]))}</div><div class="sub">${esc(n.install_label)} · ${esc((n.addrs||[]).join(", ")||"127.0.0.1:"+n.port)}</div></div>${pill(st[0],t(st[1]))}</div></div>`;
  html+=`<div class="list" style="margin-top:12px">`+n.findings.map(f=>`<div class="row"><span style="color:var(--${f.l==="ok"?"ok":f.l==="warn"?"warn":"muted"})">${ic(f.l==="ok"?"check":f.l==="warn"?"warn":"info")}</span><div class="grow" style="min-width:0">${esc(f.m)}</div></div>`).join("")+`</div>`;
  html+=`<h2 class="label">${esc(t("net_details"))}</h2><div class="card"><dl class="kv">
  <dt>${esc(t("k_listen"))}</dt><dd class="mono">${esc((n.addrs||[]).join(", ")||"-")}</dd>
  <dt>${esc(t("k_lan"))}</dt><dd class="mono">${esc(n.ip||"-")}</dd>
  <dt>${esc(t("k_host"))}</dt><dd class="mono">${esc(n.host_env||t("none"))}</dd>
  <dt>${esc(t("k_origins"))}</dt><dd class="mono">${esc(n.origins||t("none"))}</dd>
  ${n.firewall?`<dt>${esc(t("k_fw"))}</dt><dd>${esc(t(n.firewall==="on"?"fw_on":"fw_off"))}</dd>`:""}</dl></div>`;
  if(n.fix_restrict||n.fix_origins){
    const running=S.job&&S.job.status==="running";
    html+=`<h2 class="label">${esc(t("net_fix"))}</h2><div class="list">`;
    if(n.fix_restrict)html+=`<div class="row"><div class="grow"><div style="font-weight:600">${esc(t("net_fix_restrict"))}</div><div class="sub">${esc(t("net_fix_restrict_d"))}</div></div>${sw("net-restrict",NETSEL.restrict,t("net_fix_restrict"))}</div>`;
    if(n.fix_origins)html+=`<div class="row"><div class="grow"><div style="font-weight:600">${esc(t("net_fix_origins"))}</div><div class="sub">${esc(t("net_fix_origins_d"))}</div></div>${sw("net-origins",NETSEL.origins,t("net_fix_origins"))}</div>`;
    html+=`</div><div class="actions"><button type="button" class="btn primary big" data-a="net-fix" ${((n.fix_restrict&&NETSEL.restrict)||(n.fix_origins&&NETSEL.origins))&&!running?"":"disabled"}>${esc(t("net_apply"))}</button></div>`;
  }
  return html;
}
function vProfiles(){
  let html=`<h2 class="label">${esc(t("pr_export_t"))}</h2><div class="card"><p class="sub">${esc(t("pr_export_d"))}</p><div class="row" style="padding:0;margin-top:12px"><button type="button" class="btn primary" data-a="pr-export" ${busy==="exp"?"disabled":""}>${ic("download")}${esc(t("pr_export"))}</button></div>`;
  if(EXP)html+=`<div class="callout ok" style="margin-top:12px">${ic("check")}<div>${esc(t("pr_saved"))} <span class="mono">${esc(EXP.path)}</span><div style="margin-top:8px"><button type="button" class="btn" data-a="pr-reveal">${esc(t("pr_reveal"))}</button></div></div></div>`;
  html+=`</div><h2 class="label">${esc(t("pr_import_t"))}</h2><div class="card"><p class="sub">${esc(t("pr_import_d"))}</p><label class="btn filebtn" style="position:relative;margin-top:12px">${ic("upload")}${esc(t("pr_choose"))}<input type="file" accept=".json,application/json" data-c="pr-file"></label>`;
  if(IMP){
    const src=IMP.source||{};const d=IMP.created?new Date(IMP.created).toLocaleDateString(loc(),{dateStyle:"long"}):"?";
    const us=(IMP.usages||[]).map(u=>(S.usages.find(x=>x.id===u)||{label:u}).label).join(", ")||"-";
    html+=`<div class="callout neutral" style="margin-top:14px">${ic("file")}<div><strong>${esc(t("pr_from",{h:src.host||"?",d:d}))}</strong><div>${esc(t("pr_usages",{u:us}))} · ${esc(t("pr_models",{n:Object.keys(IMP.models||{}).length}))}</div></div></div>`;
    html+=`<div style="margin-top:12px"><label class="radio"><input type="radio" name="impmode" data-c="impmode" value="adapt" ${IMPMODE==="adapt"?"checked":""}><span><strong>${esc(t("pr_adapt"))}</strong><br><span class="sub">${esc(t("pr_adapt_d"))}</span></span></label><label class="radio"><input type="radio" name="impmode" data-c="impmode" value="exact" ${IMPMODE==="exact"?"checked":""}><span><strong>${esc(t("pr_exact"))}</strong><br><span class="sub">${esc(t("pr_exact_d"))}</span></span></label></div>`;
    html+=`<p class="sub" style="margin-top:10px">${esc(t("pr_gpu_note"))}</p><div class="actions" style="margin-top:12px"><button type="button" class="btn primary big" data-a="pr-import" ${busy==="imp"?"disabled":""}>${busy==="imp"?`<span class="spin"></span>`:""}${esc(t("pr_prepare"))}</button></div>`;
  }
  return html+`</div>`;
}
async function pollMonitor(){
  try{MON=await api("/api/monitor");const memPct=MON.mem_used!=null?100*MON.mem_used/MON.ram:null;
    if(memPct!=null)MONH.mem.push(memPct);if(MON.gpu_util!=null)MONH.gpu.push(MON.gpu_util);
    MONH.mem=MONH.mem.slice(-60);MONH.gpu=MONH.gpu.slice(-60);if(view==="monitor")document.getElementById("view").innerHTML=VIEWS.monitor.r()}catch(e){}
}
async function loadCleanup(){try{CL=await api("/api/cleanup")}catch(e){error=e.message}render()}

function toast(msg){const el=document.createElement("div");el.className="toast";el.textContent=msg;document.body.appendChild(el);document.getElementById("live").textContent=msg;setTimeout(()=>el.remove(),msg.length>60?4500:1800)}
async function copy(text){
  try{await navigator.clipboard.writeText(text)}catch(e){const ta=document.createElement("textarea");ta.value=text;document.body.appendChild(ta);ta.select();document.execCommand("copy");ta.remove()}
  toast(t("copied"));
}
async function loadState(){try{S=await api("/api/state");LANG=S.lang||LANG;error=""}catch(e){error=e.message}}
function startPoll(){
  clearInterval(pollT);
  pollT=setInterval(async()=>{
    try{const j=await api("/api/job");S.job=j;if(view==="apply")render();else renderNav();const lg=document.getElementById("log");if(lg)lg.scrollTop=lg.scrollHeight;
      if(j.status!=="running"){clearInterval(pollT);if(j.kind==="apply"&&j.status==="done"){P=null}
      if(["pull","delete","compare"].includes(j.kind)){CL=null;REC=null}
      if(j.kind==="netfix"&&j.result&&j.result.check)NET=j.result.check;await loadState();if(view==="restore"){R=await api("/api/restore_info")}render()}}catch(e){}
  },700);
}
async function startJob(path,body){
  error="";
  try{const j=await api(path,body);S.job=j;view="apply";render();startPoll()}catch(e){error=e.message;render()}
}
const A={
  go:async v=>{view=v;error="";if(v==="restore"){R=null;render();try{R=await api("/api/restore_info")}catch(e){error=e.message}}
    if(v==="network"){NET=null;render();try{NET=await api("/api/network")}catch(e){error=e.message}}
    if(v==="models"&&mtab!=="reco"&&!CL){render();await loadCleanup()}render();document.getElementById("content").scrollTop=0},
  lang:async v=>{if(v===LANG)return;try{S=await api("/api/lang",{lang:v});LANG=S.lang;if(P){const p=await api("/api/plan");if(p&&p.models)P=p}}catch(e){error=e.message}render()},
  refresh:async()=>{await loadState();render();toast(t("refreshed"))},
  usage:v=>{usages.has(v)?usages.delete(v):usages.add(v);render()},
  sampling:()=>{sampling=!sampling;render()},
  plan:async()=>{busy="plan";error="";render();try{P=await api("/api/plan",{usages:[...usages],sampling});sel.models=new Set(P.models.filter(m=>m.selectable).map(m=>m.name));sel.server=P.env_changed;sel.wired=false;sel.ack=false;view="plan"}catch(e){error=e.message}busy="";render();document.getElementById("content").scrollTop=0},
  "sel-server":()=>{sel.server=!sel.server;render()},
  "sel-wired":()=>{if(sel.ack){sel.wired=!sel.wired;render()}},
  "sel-bench":()=>{sel.bench=!sel.bench;render()},
  apply:()=>startJob("/api/apply",{server:sel.server&&P.env_changed,wired:sel.wired&&sel.ack,wired_ack:sel.ack,models:[...sel.models],bench:sel.bench}),
  "r-server":()=>{rsel.server=!rsel.server;render()},
  "r-wired":()=>{rsel.wired=!rsel.wired;render()},
  "r-variants":()=>{rsel.variants=!rsel.variants;render()},
  restore:()=>startJob("/api/restore",{server:R.has_backup&&rsel.server,wired:R.wired_persistent&&rsel.wired,variants:R.variants.length>0&&rsel.variants,variant_names:R.variants}),
  act:async v=>{if(v==="open_download"){await api("/api/action",{id:v});toast(t("page_opened"));return}startJob("/api/action",{id:v})},
  copy:v=>copy(v),
  sc:async v=>{try{const r=await api("/api/shortcut",{action:v});S.shortcut=r.status;render();toast(r.msg);if(!r.ok){error=r.msg;render()}}catch(e){error=e.message;render()}},
  mtab:v=>{mtab=v;if((v==="cleanup"||v==="compare")&&!CL)loadCleanup();render()},
  reco:async()=>{busy="reco";error="";render();try{REC=await api("/api/recommend",{usages:[...usages]})}catch(e){error=e.message}busy="";render()},
  pull:(v,b)=>startJob("/api/pull",{name:v,size:parseInt(b.dataset.s,10)||null}),
  "cmp-find":async()=>{busy="cmp";error="";CMPSEL=new Set();render();try{CMP=await api("/api/compare/candidates",{name:CMPNAME});CMP.candidates.filter(c=>c.installed&&!c.same_as).forEach(c=>CMPSEL.add(c.name))}catch(e){error=e.message}busy="";render()},
  "cmp-run":()=>startJob("/api/compare/run",{names:[...CMPSEL]}),
  "cmp-cleanup":()=>{const r=S.job.result||{};const names=r.downloaded||[];const size=(r.rows||[]).filter(x=>names.includes(x.name)).reduce((a,x)=>a+(x.size||0),0);MODAL={title:t("confirm_delete_t"),body:t("confirm_delete_b",{n:names.length,s:gb(size)}),detail:names.join(", "),ok:t("delete"),run:()=>startJob("/api/delete_models",{names})};render()},
  "cl-delete":()=>{const sel=CL.models.filter(m=>CLSEL.has(m.name));MODAL={title:t("confirm_delete_t"),body:t("confirm_delete_b",{n:sel.length,s:gb(sel.reduce((a,m)=>a+m.size,0))}),detail:sel.map(m=>m.name).join(", "),ok:t("delete"),run:()=>{CLSEL=new Set();CL=null;startJob("/api/delete_models",{names:sel.map(m=>m.name)})}};render()},
  "modal-no":()=>{MODAL=null;render()},
  "modal-yes":()=>{const f=MODAL&&MODAL.run;MODAL=null;render();if(f)f()},
  quick:async v=>{QB[v]="…";render();try{const b=await api("/api/quickbench",{name:v});QB[v]=b.gen_tps!=null?nf(b.gen_tps)+(LANG==="fr"?" jetons/s":" tokens/s"):"-"}catch(e){QB[v]="-"}render()},
  unload:async v=>{try{await api("/api/unload",{name:v})}catch(e){}pollMonitor()},
  "net-check":async()=>{NET=null;render();try{NET=await api("/api/network")}catch(e){error=e.message}render()},
  "net-restrict":()=>{NETSEL.restrict=!NETSEL.restrict;render()},
  "net-origins":()=>{NETSEL.origins=!NETSEL.origins;render()},
  "net-fix":()=>startJob("/api/network/fix",{restrict:NET.fix_restrict&&NETSEL.restrict,origins:NET.fix_origins&&NETSEL.origins}),
  "pr-export":async()=>{busy="exp";render();try{EXP=await api("/api/profile/export",{})}catch(e){error=e.message}busy="";render()},
  "pr-reveal":async()=>{try{await api("/api/profile/reveal",{})}catch(e){}},
  "pr-import":async()=>{busy="imp";error="";render();try{P=await api("/api/profile/import",{profile:IMP,mode:IMPMODE});sel.models=new Set(P.models.filter(m=>m.selectable).map(m=>m.name));sel.server=P.env_changed;sel.wired=false;sel.ack=false;view="plan"}catch(e){error=e.message}busy="";render()},
  update:async()=>{try{await api("/api/action",{id:"open_update"})}catch(e){window.open(S.update.url,"_blank","noopener")}},
  site:async()=>{try{await api("/api/action",{id:"open_site"})}catch(e){window.open("https://www.buschini.com","_blank","noopener")}},
  quit:async()=>{try{await api("/api/quit",{})}catch(e){}document.body.innerHTML=`<div class="empty" style="padding:80px">${esc(t("closed"))}</div>`}
};
document.addEventListener("click",e=>{const b=e.target.closest("[data-a]");if(!b||b.disabled)return;if(b.tagName==="A")e.preventDefault();const f=A[b.dataset.a];if(f)f(b.dataset.v,b)});
document.addEventListener("change",e=>{const c=e.target.closest("[data-c]");if(!c)return;
  if(c.dataset.c==="ack"){sel.ack=c.checked;if(!sel.ack)sel.wired=false;render()}
  if(c.dataset.c==="model"){c.checked?sel.models.add(c.dataset.v):sel.models.delete(c.dataset.v);render()}
  if(c.dataset.c==="cmp"){c.checked?CMPSEL.add(c.dataset.v):CMPSEL.delete(c.dataset.v);render()}
  if(c.dataset.c==="cl"){c.checked?CLSEL.add(c.dataset.v):CLSEL.delete(c.dataset.v);render()}
  if(c.dataset.c==="cmpname"){CMPNAME=c.value;CMP=null;CMPSEL=new Set();render()}
  if(c.dataset.c==="impmode"){IMPMODE=c.value}
  if(c.dataset.c==="pr-file"&&c.files&&c.files[0]){const f=c.files[0];if(f.size>1000000){error=t("pr_bad");render();return}
    const rd=new FileReader();rd.onload=()=>{try{IMP=JSON.parse(rd.result);error=""}catch(e){IMP=null;error=t("pr_bad")}render()};rd.readAsText(f)}});
document.addEventListener("keydown",e=>{if(e.key==="Escape"&&MODAL){MODAL=null;render()}});
addEventListener("pagehide",()=>navigator.sendBeacon("/api/bye",JSON.stringify({t:TOKEN})));
(async()=>{await loadState();if(S){if(S.job&&S.job.status==="running"){view="apply";startPoll()}render()}else{document.getElementById("view").innerHTML=`<div class="callout err">${ic("warn")}<span>${esc(error||t("unreachable"))}</span></div>`}})();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n" + tr("c_interrupted"))
        sys.exit(130)
