"""Monta a pasta pronta para publicar no Hugging Face Spaces (SDK Gradio).

Uso:
    python scripts/montar_space.py --saida dist/space [--zerogpu]

Depois:
    hf upload <usuario>/<nome-do-space> dist/space . --repo-type space

O checkpoint NÃO vai junto: publique-o num repositório de modelo (de preferência privado) e
configure, nas variáveis do Space: AVCI_MODEL_REPO, AVCI_MODEL_SHA256 e (se privado) o segredo HF_TOKEN.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

HEADER = """---
title: Piloto AVCi MONAI
emoji: 🧠
colorFrom: gray
colorTo: red
sdk: gradio
sdk_version: {gradio}
python_version: "3.12"
app_file: app.py
pinned: false
license: apache-2.0
short_description: Pesquisa - segmentação de AVC isquêmico em TC (não clínico)
---

# Piloto AVCi (pesquisa)

Ferramenta de PESQUISA. Não é dispositivo médico. Envie somente exames anonimizados.
Código-fonte e documentação: repositório do projeto.
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", default="dist/space")
    ap.add_argument("--zerogpu", action="store_true", help="inclui o pacote 'spaces' (requer conta PRO/Team)")
    a = ap.parse_args()

    out = (ROOT / a.saida).resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    shutil.copy2(ROOT / "app.py", out / "app.py")
    for d in ("src", "configs"):
        shutil.copytree(ROOT / d, out / d, ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
    (out / "docs").mkdir()
    shutil.copy2(ROOT / "docs" / "COMO_USAR_APP.md", out / "docs" / "COMO_USAR_APP.md")

    reqs = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    gradio_version = next(r.split("==")[1] for r in reqs if r.startswith("gradio=="))
    # O Space instala o gradio pela versão do cabeçalho; removemos daqui para não conflitar.
    reqs = [r for r in reqs if not r.startswith("gradio==")]
    if a.zerogpu:
        reqs.append("spaces")
    (out / "requirements.txt").write_text("\n".join(reqs) + "\n", encoding="utf-8")
    (out / "README.md").write_text(HEADER.format(gradio=gradio_version), encoding="utf-8")
    print(f"Space montado em {out}")


if __name__ == "__main__":
    main()
