"""Valida um checkpoint e publica num repositório de modelo do Hugging Face Hub.

Uso (após `hf auth login` ou com HF_TOKEN definido):
    python scripts/publicar_modelo.py --checkpoint runs/exp01/best.pt --repo <usuario>/avci-modelo

Imprime o SHA-256 para configurar AVCI_MODEL_SHA256 no Space.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from avci.model import load_checkpoint  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--publico", action="store_true", help="por padrão o repositório é privado")
    ap.add_argument("--avaliacao", help="resumo_test.json gerado por `avci evaluate` (recomendado)")
    a = ap.parse_args()

    m = load_checkpoint(a.checkpoint)  # recusa arquivos inválidos antes de publicar
    if "best_val_dice" not in m.train_info:
        sys.exit("Checkpoint sem métricas de validação. Publique apenas modelos treinados (best.pt).")

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(a.repo, repo_type="model", private=not a.publico, exist_ok=True)
    api.upload_file(path_or_fileobj=a.checkpoint, path_in_repo="model.pt", repo_id=a.repo)
    card = {"sha256": m.sha256, "criado_utc": m.created_utc, "treino": m.train_info, "ambiente": m.environment}
    if a.avaliacao:
        card["avaliacao_teste"] = json.loads(Path(a.avaliacao).read_text(encoding="utf-8"))
    api.upload_file(path_or_fileobj=json.dumps(card, indent=2, ensure_ascii=False).encode(),
                    path_in_repo="model_info.json", repo_id=a.repo)
    print(f"Publicado em {a.repo}\nAVCI_MODEL_REPO={a.repo}\nAVCI_MODEL_SHA256={m.sha256}")


if __name__ == "__main__":
    main()
