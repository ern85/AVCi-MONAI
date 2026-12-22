"""Converte o relatório de processamento (dict/JSON) em Markdown para a interface."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any


def _fmt_value(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, (list, tuple)):
        if not all(isinstance(x, (int, float)) for x in v):
            return ", ".join(map(str, v))
        # 2 números = faixa (ex.: janela de HU); 3 números = dimensões/espaçamento
        sep = " a " if len(v) == 2 else "×"
        return sep.join(_fmt_value(x) for x in v)
    if isinstance(v, dict):
        return "; ".join(f"{k}={_fmt_value(x)}" for k, x in v.items())
    return str(v)


def _params(p: dict) -> str:
    return "<br>".join(f"`{k}`: {_fmt_value(v)}" for k, v in p.items()) or "—"


def processing_md(report: dict) -> str:
    lines = [f"**ID:** `{report.get('id_processamento', '')}` · **Data (UTC):** {report.get('data_utc', '')} · "
             f"**Tempo total:** {report.get('tempo_total_s', 0):.2f} s", ""]
    ent = report.get("entrada", {})
    lines += ["#### Entrada",
              f"- Formato: {ent.get('formato', '').upper()} · dimensões {_fmt_value(ent.get('forma_voxels', []))} voxels · "
              f"espaçamento {_fmt_value(ent.get('espacamento_mm', []))} mm",
              f"- SHA-256 do arquivo: `{ent.get('sha256', '')}`"]
    for w in ent.get("avisos", []):
        lines.append(f"- ⚠️ {w}")
    lines += ["", "#### Etapas", "| # | Etapa | O que foi feito | Parâmetros | Tempo (s) |", "|---|---|---|---|---:|"]
    for i, st in enumerate(report.get("etapas", []), 1):
        lines.append(f"| {i} | **{st['etapa']}** | {st['descricao']} | {_params(st.get('parametros', {}))} | "
                     f"{st['duracao_s']:.3f} |")
    sw = report.get("software", {})
    lines += ["", f"**Software:** avci {sw.get('avci', '')} · MONAI {sw.get('monai', '')} · PyTorch {sw.get('torch', '')} · "
                  f"Python {sw.get('python', '')}"]
    return "\n".join(lines)


def model_md(report: dict, pretty: Callable[[str], str] = str) -> str:
    m = report.get("modelo")
    if not m:
        return "_Nenhum modelo carregado: o exame foi apenas visualizado._"
    tr = m.get("treino") if isinstance(m.get("treino"), dict) else {}
    lines = [
        f"- **Arquitetura:** {m['arquitetura']} · {format(m['parametros_treinaveis'], ',').replace(',', '.')} "
        "parâmetros treináveis",
        f"- **Hiperparâmetros da rede:** {_fmt_value(m['hiperparametros_arquitetura'])}",
        f"- **Saídas:** {m['canais_saida']} canais ({', '.join(pretty(c) if c != 'fundo' else 'fundo' for c in m['classes'])})",
        f"- **Valores de máscara usados no treino:** {_fmt_value(m['valores_de_mascara_por_classe'])}"
        + (f" · ignorados: {_fmt_value(m['valores_de_mascara_ignorados_no_treino'])}"
           if m.get("valores_de_mascara_ignorados_no_treino") else ""),
        f"- **Pesos (checkpoint):** SHA-256 `{m['checkpoint_sha256']}` · criado em {m['checkpoint_criado_utc']}",
    ]
    if not tr or "best_val_dice" not in tr:
        lines.append("- ⚠️ **Checkpoint sem métricas de validação: provavelmente não treinado.**")
    else:
        lines.append(f"- **Validação:** Dice médio {tr['best_val_dice']:.3f} na época {tr.get('best_epoch')}"
                     + "".join(f" · {pretty(k)} {v:.3f}" for k, v in (tr.get("val_dice_por_classe") or {}).items()))
        if tr.get("val_dice_casos_com_a_classe"):
            lines.append("  - Só nos casos em que a classe existe (comparável à literatura): "
                         + " · ".join(f"{pretty(k)} {v:.3f}" for k, v in tr["val_dice_casos_com_a_classe"].items()))
        prov = tr.get("procedencia")
        if prov:
            lines += [
                f"- **Dados de treino:** {prov['dataset']} · casos {_fmt_value(prov['n_casos'])} · divisão "
                f"{_fmt_value(prov['divisao'])} (hash `{tr.get('split_hash', '')}`)",
                f"- **Algoritmo de treino:** perda {prov['perda']}; otimizador {prov['otimizador']}; {prov['agendador_lr']}",
                f"- **Amostragem e aumentos:** recortes {_fmt_value(prov['recorte_treino'])}; {prov['aumentos_de_dados']}",
                f"- **Seleção do modelo:** {prov['selecao_do_modelo']} · semente {prov['semente']}",
            ]
        else:
            lines.append("- Procedência do treino: não registrada neste checkpoint.")
    env = m.get("ambiente_do_treino") or {}
    if env:
        lines.append(f"- **Ambiente do treino:** MONAI {env.get('monai')} · PyTorch {env.get('torch')}")
    return "\n".join(lines)


def explanation_md(report: dict, pretty: Callable[[str], str] = str) -> str:
    xai = report.get("explicabilidade")
    if not xai:
        return "_Sem explicação: nenhum modelo foi executado._"
    lines = ["#### Estabilidade da predição (incerteza por espelhamento)"]
    unc = xai.get("incerteza_tta")
    if isinstance(unc, dict):
        lines += [
            "O exame foi analisado duas vezes: normal e espelhado (esquerda-direita). Onde as duas predições "
            "discordam, o modelo está instável. Escala de 0 (concordância total) a 1 (discordância total).",
            "",
            "| Classe | Incerteza média na região | Voxels com incerteza alta (> "
            f"{unc['limiar_alta_incerteza']}) |",
            "|---|---:|---:|",
        ]
        for name, v in unc["classes"].items():
            lines.append(f"| {pretty(name)} | {v['media']:.3f} | {v['percentual_voxels_alta_incerteza']:.1f}% |"
                         if v else f"| {pretty(name)} | — | — |")
        lines.append("\nUse a sobreposição **Incerteza (TTA)** no visualizador para ver onde está a instabilidade.")
    else:
        lines.append(f"_{unc}_")

    lines += ["", "#### Comparação com o hemisfério oposto"]
    mir = xai.get("comparacao_hemisferica") or {}
    lines.append("Densidade média da região segmentada comparada com a região espelhada no outro hemisfério "
                 f"(faixa considerada: {_fmt_value(mir.get('faixa_hu_considerada', []))} HU).")
    lines += ["", "| Classe | HU na região | HU no espelho | Diferença | Região comparada |", "|---|---:|---:|---:|---:|"]
    for name, v in (mir.get("classes") or {}).items():
        if not v:
            lines.append(f"| {pretty(name)} | — | — | — | não detectada |")
        elif not v.get("comparavel"):
            lines.append(f"| {pretty(name)} | — | — | — | {v['motivo']} |")
        else:
            lines.append(f"| {pretty(name)} | {v['hu_media_regiao']:.1f} ± {v['hu_dp_regiao']:.1f} | "
                         f"{v['hu_media_espelho']:.1f} ± {v['hu_dp_espelho']:.1f} | **{v['diferenca_hu']:+.1f}** | "
                         f"{v['percentual_regiao_comparada']:.0f}% |")
    refs = mir.get("referencias_gerais_hu") or {}
    if refs:
        lines.append("\nReferências gerais aproximadas em TC sem contraste: "
                     + "; ".join(f"{k} {v}" for k, v in refs.items())
                     + ". Infartos antigos tendem à densidade do líquor; infartos agudos mostram redução discreta.")
    lim = report.get("limitacoes") or []
    if lim:
        lines += ["", "#### Limitações desta explicação"] + [f"- {x}" for x in lim]
    return "\n".join(lines)


def report_json(report: dict) -> str:
    return json.dumps(report, indent=2, ensure_ascii=False, default=str)
