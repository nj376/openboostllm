"""Tests des calculs et des pièges multiplateformes. Lancer : python -m unittest -v"""
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import openboostllm as o

GiB = o.GiB


class Calculs(unittest.TestCase):
    def test_pick_ctx(self):
        kv = 100 * 1024                                       # 100 Kio par jeton
        self.assertEqual(o.pick_ctx(4 * GiB, kv, 64 * GiB, 32768, 0, 1), 32768)
        self.assertEqual(o.pick_ctx(4 * GiB, kv, 64 * GiB, 32768, 8192, 1), 8192)   # plafond du modèle
        self.assertIsNone(o.pick_ctx(60 * GiB, kv, 16 * GiB, 32768, 0, 1))          # trop gros
        self.assertLess(o.pick_ctx(4 * GiB, kv, 8 * GiB, 131072, 0, 4),
                        o.pick_ctx(4 * GiB, kv, 8 * GiB, 131072, 0, 1))             # parallèle = moins de contexte

    def test_noms_de_variantes(self):
        for name, var, base in [("llama3.1:8b", "llama3.1:8b-opt", "llama3.1:8b"),
                                ("qwen3", "qwen3:opt", "qwen3:latest"),
                                ("user/m:q4", "user/m:q4-opt", "user/m:q4")]:
            self.assertEqual(o.variant_name(name), var)
            self.assertTrue(o.is_variant(var))
            self.assertFalse(o.is_variant(name))
            self.assertEqual(o.base_of_variant(var), base)
        # hors registre Ollama : on retire l'hôte mais on garde l'espace de noms (pas de collision)
        self.assertEqual(o.variant_name("hf.co/alice/Model-GGUF:Q4_K_M"), "alice/Model-GGUF:Q4_K_M-opt")
        self.assertNotEqual(o.variant_name("hf.co/alice/m:q4"), o.variant_name("hf.co/bob/m:q4"))

    def test_plan_serveur_mac_et_pc(self):
        prof = o.merge_usages(["chat"])
        mac = lambda ram: o.Hardware("Darwin", "arm64", "", ram=ram * GiB, gpu_kind="apple")
        env, _ = o.server_plan(mac(16), prof)
        self.assertEqual(env["OLLAMA_NUM_PARALLEL"], "0")          # MLX choisit lui-même
        self.assertEqual(env["OLLAMA_KV_CACHE_POLICY"], "lean")
        self.assertRegex(env["OLLAMA_KV_CACHE_DISK_SIZE"], r"^([2-9]|1[0-9]|20)GiB$")
        self.assertTrue(all(o._ENV_VALUE.match(v) for v in env.values()))
        self.assertEqual(o.server_plan(mac(64), prof)[0]["OLLAMA_KV_CACHE_POLICY"], "warm")
        pc, _ = o.server_plan(o.Hardware("Linux", "x86_64", "", ram=32 * GiB), prof)
        self.assertNotEqual(pc["OLLAMA_NUM_PARALLEL"], "0")
        self.assertNotIn("OLLAMA_KV_CACHE_POLICY", pc)

    def test_parse_modelfile_params(self):
        p = o.parse_modelfile_params('num_ctx 4096\ntemperature 0.7\nstop "<|end|>"\nstop "</s>"\n')
        self.assertEqual(p, {"num_ctx": 4096, "temperature": 0.7, "stop": ["<|end|>", "</s>"]})

    def test_merge_usages(self):
        m = o.merge_usages(["chat", "code"])
        self.assertEqual((m["ctx"], m["keep"], m["loaded"]), (32768, "1h", 2))

    def test_validate_profile(self):
        with self.assertRaises(ValueError):
            o.validate_profile({"kind": "autre"})
        d = o.validate_profile({"kind": o.PROFILE_KIND, "usages": ["code", "pirate"],
                                "server_env": {"OLLAMA_KEEP_ALIVE": "1h", "OLLAMA_HOST": "0.0.0.0",
                                               "OLLAMA_NUM_PARALLEL": "1; rm -rf /"},
                                "models": {"m:1": {"num_ctx": 8192, "evil": 1, "top_k": True}}})
        self.assertEqual(d["usages"], ["code"])
        self.assertEqual(d["env"], {"OLLAMA_KEEP_ALIVE": "1h"})    # ni OLLAMA_HOST, ni valeur douteuse
        self.assertEqual(d["models"], {"m:1": {"num_ctx": 8192}})

    def test_mini_test_qualite(self):
        self.assertTrue(o._check("num", 391, "<think>hmm 12</think>391"))
        self.assertTrue(o._check("word", "canberra", "Canberra."))
        self.assertTrue(o._check("list", [3, 7, 19, 42], "3, 7, 19, 42"))
        self.assertTrue(o._check("json", {"a": 1, "b": "x"}, '```json\n{"a": 1, "b": "x"}\n```'))
        self.assertFalse(o._check("num", 9.9, "9.11"))


class Application(unittest.TestCase):
    def test_mise_a_jour(self):
        import json
        with tempfile.TemporaryDirectory() as d:
            saved = o.STATE_DIR, o.UPDATE_FILE
            o.STATE_DIR, o.UPDATE_FILE = Path(d), Path(d) / "update.json"
            try:
                def cache(tag):
                    o.UPDATE_FILE.write_text(json.dumps({"checked": time.time(), "tag": tag, "notes": "n"}))
                    return o.check_update()                      # vérifié aujourd'hui : pas de réseau
                self.assertIsNone(cache("v" + o.VERSION))
                self.assertIsNone(cache("v0.1"))
                self.assertIsNone(cache("v99/../x"))             # étiquette invalide ignorée
                u = cache("v99.0")
                self.assertEqual(u["version"], "99.0")
                self.assertEqual(u["url"], o.REPO_URL + "/releases/tag/v99.0")
            finally:
                o.STATE_DIR, o.UPDATE_FILE = saved

    def test_echec_du_reajustement_apres_mesure(self):
        """Si la recréation à contexte réduit échoue, le travail continue et le rapport reste juste."""
        class FakeApi:
            creates = 0

            def create(self, *a):
                FakeApi.creates += 1
                if FakeApi.creates > 1:
                    raise RuntimeError("disque plein")

            def generate(self, *a, **k):
                return {}

            def ps(self):
                return [{"name": "m:1-opt", "size": 100, "size_vram": 50}]     # 50 % GPU : déborde

            def unload(self, m):
                pass

            def version(self):
                return "0.0.0"

        with tempfile.TemporaryDirectory() as d:
            saved = o.STATE_DIR, o.BACKUP_DIR, o.REPORT_DIR
            o.STATE_DIR, o.BACKUP_DIR, o.REPORT_DIR = (Path(d), Path(d) / "b", Path(d) / "r")
            try:
                ctx = SimpleNamespace(api=FakeApi(), cli=True, inst=o.Install("unknown", ""),
                                      hw=o.Hardware(os="Linux", arch="x86_64", os_version="", gpu_kind="nvidia"))
                m = o.ModelPlan(name="m:1", variant="m:1-opt", status="ok", chosen_ctx=8192,
                                params={"num_ctx": 8192})
                plan = o.Plan(usages=["chat"], prof={}, env={}, prev_env={}, target=8192, sampling_on=False,
                              wired_mb=None, models=[m])
                res = o.run_apply(ctx, plan, {"models": ["m:1"], "bench": True}, o.Logger())
            finally:
                o.STATE_DIR, o.BACKUP_DIR, o.REPORT_DIR = saved
        self.assertEqual(res["models"][0]["ctx"], 8192)
        self.assertIn("disque plein", res["models"][0]["note"])
        self.assertTrue(res["report"])


class ModeNavigateur(unittest.TestCase):
    def test_arret_apres_fermeture_de_l_onglet(self):
        from unittest import mock
        ctx = SimpleNamespace(job=None, last_seen=100.0)
        with mock.patch("os._exit") as quit_:
            o.quit_if_abandoned(ctx, 100.0, grace=0)       # aucune page depuis : on s'arrête
            quit_.assert_called_once()
        ctx.last_seen = 101.0                                # la page a été rechargée : on reste
        with mock.patch("os._exit") as quit_:
            o.quit_if_abandoned(ctx, 100.0, grace=0)
            quit_.assert_not_called()


class Multiplateforme(unittest.TestCase):
    def test_netstat_windows(self):
        out = ("  Proto  Adresse locale         Adresse distante       État\n"
               "  TCP    0.0.0.0:11434          0.0.0.0:0              LISTENING\n"
               "  TCP    127.0.0.1:114340       0.0.0.0:0              LISTENING\n"
               "  TCP    127.0.0.1:11434        127.0.0.1:50000        ESTABLISHED\n"
               "  TCP    [::1]:11434            [::]:0                 LISTENING\n")
        self.assertEqual(o.parse_netstat(out, 11434), ["0.0.0.0:11434", "[::1]:11434"])

    def test_moniteur(self):
        """Le moniteur mesure la mémoire sur les trois systèmes (sous Windows aussi, désormais)."""
        ctx = SimpleNamespace(hw=o.detect_hardware(), api=SimpleNamespace(ps=lambda: []))
        o.monitor_snapshot(ctx)
        time.sleep(0.5)                                     # Windows mesure la charge CPU entre deux appels
        snap = o.monitor_snapshot(ctx)                      # 2e appel : la charge CPU a une référence
        self.assertGreater(snap.get("mem_used") or 0, 0)
        self.assertIsNotNone(snap.get("cpu"))
        self.assertGreater(ctx.hw.cpu_physical, 0)

    def test_import_sans_console(self):
        """Sous pythonw (Windows), stdin et stdout valent None : le module doit quand même se charger."""
        code = "import sys; sys.stdin = sys.stdout = None; import openboostllm as o; assert not o.is_tty(None)"
        r = subprocess.run([sys.executable, "-c", code], cwd=os.path.dirname(os.path.abspath(__file__)),
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_sh_commande_absente(self):
        self.assertEqual(o.sh(["commande-qui-n-existe-pas-obl"])[0], 127)

    @unittest.skipIf(o.ollama_installed(), "Ollama est installé sur cette machine")
    def test_ollama_absent_detecte(self):
        self.assertEqual(o.detect_install().kind, "none")


if __name__ == "__main__":
    unittest.main()
