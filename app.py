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
from avci.viz import DEFAULT_WINDOW, WINDOW_PRESETS, render_axial  # noqa: E402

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
        f"- Dispositivo: {info.device}",
    ]
    if "best_val_dice" in ti:
        lines.append(f"- Dice de validação: {ti['best_val_dice']:.3f} (época {ti.get('best_epoch')})")
    else:
        lines.insert(0, "⚠️ **Checkpoint sem métricas de validação — provavelmente não treinado. "
                        "Resultados não têm significado.**")
    if "split_hash" in ti:
        lines.append(f"- Divisão de dados: `{ti['split_hash']}`")
    return "\n".join(lines)


def _untrained_model() -> bool:
    info = SERVICE.model_info()
    return info.available and "best_val_dice" not in info.train_info


def analyze(file_obj, state):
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
        blocks.append(f"### Volume segmentado: **{p.volume_ml:.1f} mL**")
        blocks.append("\n".join([
            f"- Regiões separadas: {p.n_components} (maior: {p.largest_component_ml:.1f} mL)",
            f"- Probabilidade máxima: {p.max_probability:.2f}",
            f"- Cortes com lesão: {len(res.display.lesion_slices())}",
            f"- Tempo: {p.runtime_s:.1f} s em {p.device}",
        ]))
        files = [str(p.mask_path), str(p.probability_path)]
    else:
        blocks.append("_Somente visualização (nenhum modelo carregado)._")

    k = res.display.best_slice()
    img = render_axial(res.display, k, DEFAULT_WINDOW, True)
    slider = gr.Slider(minimum=1, maximum=res.display.n_slices, value=k + 1, step=1, interactive=True)
    return res.display, img, slider, "\n\n".join(blocks), files


def redraw(state, k, window, overlay):
    if state is None:
        return None
    return render_axial(state, int(k) - 1, window, overlay)


def jump_to_lesion(state, window, overlay):
    if state is None:
        return gr.Slider(), None
    k = state.best_slice()
    return gr.Slider(value=k + 1), render_axial(state, k, window, overlay)


with gr.Blocks(title="Piloto AVCi · MONAI", delete_cache=(1800, 3600), analytics_enabled=False) as demo:
    state = gr.State(None)
    gr.Markdown(f"# Piloto de segmentação de AVC isquêmico (TC sem contraste) · v{__version__}")
    gr.Markdown(DISCLAIMER)

    with gr.Tab("Análise"), gr.Row():
        with gr.Column(scale=1, min_width=320):
            upload = gr.File(label="Exame de TC (.nii, .nii.gz ou .zip com série DICOM)",
                             file_types=[".nii", ".gz", ".zip"], type="filepath")
            run_btn = gr.Button("Analisar", variant="primary")
            results = gr.Markdown()
            downloads = gr.File(label="Downloads (máscara e probabilidade, NIfTI)", file_count="multiple",
                                interactive=False)
            with gr.Accordion("Modelo", open=False):
                gr.Markdown(_model_markdown())
        with gr.Column(scale=2):
            viewer = gr.Image(label="Corte axial (direita do paciente à esquerda)", type="numpy",
                              interactive=False, height=560)
            slider = gr.Slider(1, 2, value=1, step=1, label="Corte", interactive=False)
            with gr.Row():
                window = gr.Dropdown(list(WINDOW_PRESETS), value=DEFAULT_WINDOW, label="Janela")
                overlay = gr.Checkbox(value=True, label="Mostrar segmentação")
                jump = gr.Button("Ir para maior área de lesão")

    with gr.Tab("Como usar"):
        gr.Markdown(Path(__file__).with_name("docs").joinpath("COMO_USAR_APP.md").read_text(encoding="utf-8"))

    run_btn.click(analyze, [upload, state], [state, viewer, slider, results, downloads],
                  concurrency_limit=1, concurrency_id="gpu")
    for comp in (slider, window, overlay):
        comp.change(redraw, [state, slider, window, overlay], viewer, show_progress="hidden")
    jump.click(jump_to_lesion, [state, window, overlay], [slider, viewer])


if __name__ == "__main__":
    demo.queue(max_size=20).launch(
        # None => Gradio usa GRADIO_SERVER_NAME/PORT (definidos no Hugging Face) ou 127.0.0.1:7860.
        server_name=os.environ.get("AVCI_HOST") or None,
        server_port=int(os.environ["AVCI_PORT"]) if os.environ.get("AVCI_PORT") else None,
        max_file_size=f"{SERVICE.cfg.input_limits.max_upload_mb}mb",
        show_error=False,
    )
