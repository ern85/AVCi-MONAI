"""Interface web do piloto AVCi (Gradio).

Execução local:   python app.py            -> http://127.0.0.1:7860
Hugging Face:     este arquivo é o ponto de entrada do Space (SDK Gradio).
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # sem telemetria
import gradio as gr  # noqa: E402

from avci import __version__  # noqa: E402
from avci.ingest import InputError  # noqa: E402
from avci.service import AnalysisService  # noqa: E402
from avci.viz import DEFAULT_WINDOW, WINDOW_PRESETS, color_hex, render_axial  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("avci.app")

SERVICE = AnalysisService()

# ZeroGPU (Hugging Face): a GPU só é alocada durante a chamada decorada. Fora do HF, não faz nada.
try:
    import spaces  # type: ignore

    def _gpu_predict(nifti_path, out_dir):
        return SERVICE.predictor.predict(nifti_path, out_dir)

    SERVICE._predict = spaces.GPU(duration=180)(_gpu_predict)
    log.info("ZeroGPU habilitado")
except ImportError:
    pass

DISCLAIMER = (
    "⚠️ **Ferramenta de pesquisa.** Não é dispositivo médico, não foi validada clinicamente e não deve "
    "orientar diagnóstico ou tratamento. **Envie somente exames anonimizados.**"
)

CLASS_NAMES: list[str] = SERVICE.cfg.data.class_names
PRETTY = {"agudo": "Infarto agudo", "antigo": "Infarto antigo", "lesao": "Lesão"}


def pretty(name: str) -> str:
    return PRETTY.get(name, name.replace("_", " ").capitalize())


def legend_markdown() -> str:
    chips = [
        f'<span style="display:inline-block;width:12px;height:12px;background:{color_hex(i)};'
        f'border-radius:2px;margin:0 4px -1px 10px"></span>{pretty(n)}'
        for i, n in enumerate(CLASS_NAMES, start=1)
    ]
    return "**Legenda:**" + "".join(chips)


def _model_markdown() -> str:
    info = SERVICE.model_info()
    if not info.available:
        return f"🟡 **Sem modelo.** {info.message}"
    ti = info.train_info
    lines = [
        "🟢 **Modelo carregado**",
        f"- SHA-256: `{info.sha256[:16]}…`",
        f"- Criado (UTC): {info.created_utc}",
        f"- Arquitetura: {info.config['model']['name']}",
        f"- Classes: {', '.join(pretty(n) for n in info.class_names)}",
        f"- Dispositivo: {info.device}",
    ]
    if "best_val_dice" in ti:
        lines.append(f"- Dice médio de validação: {ti['best_val_dice']:.3f} (época {ti.get('best_epoch')})")
        for name, value in (ti.get("val_dice_por_classe") or {}).items():
            lines.append(f"  - {pretty(name)}: {value:.3f}")
    else:
        lines.insert(0, "⚠️ **Checkpoint sem métricas de validação — provavelmente não treinado. "
                        "Resultados não têm significado.**")
    if "split_hash" in ti:
        lines.append(f"- Divisão de dados: `{ti['split_hash']}`")
    return "\n".join(lines)


def _untrained_model() -> bool:
    info = SERVICE.model_info()
    return info.available and "best_val_dice" not in info.train_info


def _visible(selected: list[str] | None) -> set[int]:
    return {i for i, n in enumerate(CLASS_NAMES, start=1) if pretty(n) in (selected or [])}


def analyze(file_obj, state, window, selected):
    if file_obj is None:
        raise gr.Error("Selecione um arquivo primeiro.")
    path = file_obj if isinstance(file_obj, str) else getattr(file_obj, "name", None)
    try:
        res = SERVICE.analyze(path)
    except InputError as exc:
        raise gr.Error(str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        log.exception("Erro na análise")
        raise gr.Error("Erro interno ao processar o exame. Consulte o log do servidor.") from exc

    for w in res.warnings:
        gr.Warning(w)

    ct, p = res.ct, res.prediction
    blocks = [
        f"**Exame** ({ct.source_type.upper()}): {ct.shape_xyz[0]}×{ct.shape_xyz[1]}×{ct.shape_xyz[2]} voxels, "
        f"espaçamento {ct.spacing_xyz[0]:.2f}×{ct.spacing_xyz[1]:.2f}×{ct.spacing_xyz[2]:.2f} mm",
        f"**ID do processamento:** `{res.job_id}`",
    ]
    files = None
    if p is not None:
        if _untrained_model():
            blocks.insert(0, "⚠️ **Modelo sem métricas de validação: este resultado não tem significado.**")
        rows = ["| Classe | Volume (mL) | Regiões | Cortes |", "|---|---:|---:|---:|"]
        for i, c in enumerate(p.classes, start=1):
            rows.append(
                f'| <span style="color:{color_hex(i)}">■</span> {pretty(c.name)} | **{c.volume_ml:.1f}** | '
                f"{c.n_components} | {len(res.display.lesion_slices(i))} |"
            )
        blocks.append("\n".join(rows))
        blocks.append(
            "Maior região: " + "; ".join(f"{pretty(c.name).lower()} {c.largest_component_ml:.1f} mL" for c in p.classes)
            + f"  \nTempo: {p.runtime_s:.1f} s em {p.device}"
        )
        files = [str(p.mask_path)] + [str(c.probability_path) for c in p.classes]
    else:
        blocks.append("_Somente visualização (nenhum modelo carregado)._")

    first = res.display.best_slice(1)
    k = first if first is not None else res.display.best_slice()
    img = render_axial(res.display, k, window, True, _visible(selected))
    slider = gr.Slider(minimum=1, maximum=res.display.n_slices, value=k + 1, step=1, interactive=True)
    return res.display, img, slider, "\n\n".join(blocks), files


def redraw(state, k, window, selected):
    if state is None:
        return None
    return render_axial(state, int(k) - 1, window, True, _visible(selected))


def make_jump(class_index: int):
    def jump(state, window, selected):
        if state is None:
            return gr.Slider(), None
        k = state.best_slice(class_index)
        if k is None:
            gr.Info(f"Nenhuma região de {pretty(CLASS_NAMES[class_index - 1]).lower()} neste exame.")
            return gr.Slider(), gr.Image()
        return gr.Slider(value=k + 1), render_axial(state, k, window, True, _visible(selected))

    return jump


with gr.Blocks(title="Piloto AVCi · MONAI", delete_cache=(1800, 3600), analytics_enabled=False) as demo:
    state = gr.State(None)
    gr.Markdown(f"# Piloto de segmentação de AVC isquêmico (TC sem contraste) · v{__version__}")
    gr.Markdown(DISCLAIMER)

    with gr.Tab("Análise"), gr.Row():
        with gr.Column(scale=1, min_width=340):
            upload = gr.File(label="Exame de TC (.nii, .nii.gz ou .zip com série DICOM)",
                             file_types=[".nii", ".gz", ".zip"], type="filepath")
            run_btn = gr.Button("Analisar", variant="primary")
            results = gr.Markdown()
            downloads = gr.File(label="Downloads (máscara de classes e probabilidades, NIfTI)",
                                file_count="multiple", interactive=False)
            with gr.Accordion("Modelo", open=False):
                gr.Markdown(_model_markdown())
        with gr.Column(scale=2):
            viewer = gr.Image(label="Corte axial (direita do paciente à esquerda)", type="numpy",
                              interactive=False, height=560)
            gr.Markdown(legend_markdown())
            slider = gr.Slider(1, 2, value=1, step=1, label="Corte", interactive=False)
            with gr.Row():
                window = gr.Dropdown(list(WINDOW_PRESETS), value=DEFAULT_WINDOW, label="Janela")
                shown = gr.CheckboxGroup([pretty(n) for n in CLASS_NAMES],
                                         value=[pretty(n) for n in CLASS_NAMES], label="Mostrar")
            with gr.Row():
                jump_buttons = [gr.Button(f"Ir para maior área: {pretty(n).lower()}", size="sm")
                                for n in CLASS_NAMES]

    with gr.Tab("Como usar"):
        gr.Markdown(Path(__file__).with_name("docs").joinpath("COMO_USAR_APP.md").read_text(encoding="utf-8"))

    run_btn.click(analyze, [upload, state, window, shown], [state, viewer, slider, results, downloads],
                  concurrency_limit=1, concurrency_id="gpu")
    for comp in (slider, window, shown):
        comp.change(redraw, [state, slider, window, shown], viewer, show_progress="hidden")
    for idx, btn in enumerate(jump_buttons, start=1):
        btn.click(make_jump(idx), [state, window, shown], [slider, viewer])


if __name__ == "__main__":
    demo.queue(max_size=20).launch(
        # None => Gradio usa GRADIO_SERVER_NAME/PORT (definidos no Hugging Face) ou 127.0.0.1:7860.
        server_name=os.environ.get("AVCI_HOST") or None,
        server_port=int(os.environ["AVCI_PORT"]) if os.environ.get("AVCI_PORT") else None,
        max_file_size=f"{SERVICE.cfg.input_limits.max_upload_mb}mb",
        show_error=False,
    )
