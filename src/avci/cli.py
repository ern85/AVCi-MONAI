"""Linha de comando: `avci <subcomando> --help`."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
from pathlib import Path

DISCLAIMER = "Ferramenta de PESQUISA. Não é dispositivo médico e não deve orientar decisões clínicas."


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")


def cmd_prepare(a) -> int:
    from avci.data import check_geometry, pair_cases, split_cases, write_datalist

    cases, problems = pair_cases(Path(a.images_dir), Path(a.labels_dir), a.image_pattern, a.label_pattern,
                                 a.id_mode, a.id_regex)
    for p in problems:
        logging.warning("Pareamento: %s", p)
    if not a.skip_geometry_check:
        geo = check_geometry(cases)
        for p in geo:
            logging.error("Geometria: %s", p)
        if geo:
            logging.error("Corrija as inconsistências (ou use --skip-geometry-check por sua conta e risco).")
            return 2
    split = split_cases(cases, a.val, a.test, a.seed)
    write_datalist(split, Path(a.out), meta={"dataset_name": a.dataset_name, "seed": a.seed,
                                              "val_frac": a.val, "test_frac": a.test,
                                              "images_dir": str(a.images_dir), "labels_dir": str(a.labels_dir)})
    logging.info("Datalist gravado em %s: treino=%d validação=%d teste=%d", a.out,
                 len(split["training"]), len(split["validation"]), len(split["test"]))
    return 0


def cmd_inspect_labels(a) -> int:
    from avci.data import inspect_labels, read_datalist

    dl = read_datalist(a.datalist)
    cases = dl["training"] + dl["validation"] + dl["test"]
    print(json.dumps(inspect_labels(cases, a.max_cases), indent=2, ensure_ascii=False))
    print("\nAjuste data.classes na configuração: quais valores correspondem a infarto agudo e quais a antigo.")
    print("Valores não listados em nenhuma classe são tratados como fundo.")
    return 0


def cmd_convert_dicom(a) -> int:
    import SimpleITK as sitk

    from avci.config import Config
    from avci.ingest import InputError, read_dicom_series, validate_geometry

    limits = Config.load(a.config).input_limits if a.config else Config().input_limits
    root, out = Path(a.input), Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    case_dirs = sorted(p for p in root.iterdir() if p.is_dir())
    ok = 0
    for d in case_dirs:
        try:
            image, warnings = read_dicom_series(d, limits)
            validate_geometry(image, limits)
            for w in warnings:
                logging.warning("%s: %s", d.name, w)
            for k in image.GetMetaDataKeys():
                image.EraseMetaData(k)
            sitk.WriteImage(sitk.Cast(image, sitk.sitkFloat32), str(out / f"{d.name}.nii.gz"), useCompression=True)
            ok += 1
        except InputError as exc:
            logging.error("%s: %s", d.name, exc)
    logging.info("Convertidos %d/%d casos para %s", ok, len(case_dirs), out)
    return 0 if ok == len(case_dirs) else 1


def cmd_convert_aisd(a) -> int:
    from collections import Counter

    from avci.aisd import convert_aisd

    reports = convert_aisd(a.aisd_root, a.output, limit=a.limit)
    ok = [r for r in reports if r.status == "ok"]
    bad = [r for r in reports if r.status != "ok"]
    legend = {1: "remoto (antigo)", 2: "agudo nítido", 3: "agudo borrado", 4: "agudo invisível", 5: "infarto"}
    cases_with = Counter(v for r in ok for v in r.voxels_por_valor)
    voxels = Counter()
    for r in ok:
        voxels.update(r.voxels_por_valor)
    spacing_z = Counter(r.espacamento_mm.split("×")[2][:4] for r in ok if r.espacamento_mm)
    print(f"\nConvertidos: {len(ok)} de {len(reports)} casos -> {a.output}")
    print("Casos (e voxels) com cada valor de máscara:")
    for v in sorted(legend):
        print(f"  {v} = {legend[v]:<17} {cases_with.get(v, 0):>4} casos  {voxels.get(v, 0):>10} voxels")
    print("Espessura de corte (mm) nos casos convertidos:", dict(sorted(spacing_z.items())))
    if bad:
        print(f"\nRecusados ({len(bad)}):")
        for r in bad:
            print(f"  {r.id}: {r.motivo}")
    print(f"\nRelatório por caso: {Path(a.output) / 'relatorio_conversao.csv'}")
    return 0


def cmd_train(a) -> int:
    from avci.config import Config
    from avci.train import train

    best = train(Config.load(a.config), a.datalist, a.output, resume=a.resume, device=a.device,
                 overwrite=a.overwrite)
    logging.info("Melhor checkpoint: %s", best)
    return 0


def cmd_evaluate(a) -> int:
    from avci.evaluate import evaluate

    summary = evaluate(a.checkpoint, a.datalist, a.output, split=a.split, device=a.device)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def cmd_evaluate_intervals(a) -> int:
    from avci.evaluate import evaluate_intervals

    summary = evaluate_intervals(a.checkpoint, a.datalist, a.output, split=a.split, hu_delta=a.hu_delta,
                                 spacing_rel_tol=a.spacing_tol, device=a.device)
    print(json.dumps(summary["classes"], indent=2, ensure_ascii=False))
    return 0


def cmd_predict(a) -> int:
    from avci.inference import Predictor
    from avci.ingest import load_ct

    predictor = Predictor.from_checkpoint(a.checkpoint, device=a.device, expected_sha256=a.sha256)
    out = Path(a.output)
    with tempfile.TemporaryDirectory() as tmp:
        vol = load_ct(a.input, tmp, predictor.cfg.input_limits)
        for w in vol.warnings:
            logging.warning(w)
        pred = predictor.predict(vol.nifti_path, out)
    print(json.dumps({
        "classes": {c.name: {"volume_ml": c.volume_ml, "componentes": c.n_components,
                             "probabilidade": str(c.probability_path)} for c in pred.classes},
        "volume_total_ml": pred.total_volume_ml,
        "mascara": str(pred.mask_path),
        "legenda_mascara": {0: "fundo", **{i: n for i, n in enumerate(predictor.cfg.data.class_names, 1)}},
        "tempo_s": round(pred.runtime_s, 2),
        "aviso": DISCLAIMER,
    }, indent=2, ensure_ascii=False))
    return 0


def cmd_info(a) -> int:
    from avci.model import load_checkpoint

    m = load_checkpoint(a.checkpoint)
    print(json.dumps({"sha256": m.sha256, "criado_utc": m.created_utc, "ambiente": m.environment,
                      "treino": m.train_info, "config": m.cfg.to_dict()}, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="avci", description=f"Piloto MONAI para AVCi em TC. {DISCLAIMER}")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("prepare", help="pareia imagens/máscaras, checa geometria e divide por paciente")
    s.add_argument("--images-dir", required=True)
    s.add_argument("--labels-dir", required=True)
    s.add_argument("--image-pattern", default="**/*.nii.gz")
    s.add_argument("--label-pattern", default="**/*.nii.gz")
    s.add_argument("--id-mode", choices=["parent", "stem"], default="parent")
    s.add_argument("--id-regex", help="regex com 1 grupo para extrair o ID do caminho relativo")
    s.add_argument("--val", type=float, default=0.15)
    s.add_argument("--test", type=float, default=0.15)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--out", default="data/datalist.json")
    s.add_argument("--dataset-name", default="não informado", help="ex.: AISD (gravado no checkpoint)")
    s.add_argument("--skip-geometry-check", action="store_true")
    s.set_defaults(func=cmd_prepare)

    s = sub.add_parser("inspect-labels", help="mostra os valores presentes nas máscaras")
    s.add_argument("--datalist", required=True)
    s.add_argument("--max-cases", type=int)
    s.set_defaults(func=cmd_inspect_labels)

    s = sub.add_parser("convert-dicom", help="converte pastas de casos DICOM em NIfTI (uma pasta por caso)")
    s.add_argument("--input", required=True)
    s.add_argument("--output", required=True)
    s.add_argument("--config")
    s.set_defaults(func=cmd_convert_dicom)

    s = sub.add_parser("convert-aisd", help="converte o AISD (DICOM + máscaras PNG) em NIfTI, conferindo o alinhamento")
    s.add_argument("--aisd-root", required=True, help="pasta com image/, mask/ e dicom/")
    s.add_argument("--output", required=True, help="pasta de saída (cria images/ e masks/)")
    s.add_argument("--limit", type=int, help="converte só os N primeiros casos (teste rápido)")
    s.set_defaults(func=cmd_convert_aisd)

    s = sub.add_parser("train", help="treina o modelo")
    s.add_argument("--config", default="configs/baseline.yaml")
    s.add_argument("--datalist", required=True)
    s.add_argument("--output", required=True)
    s.add_argument("--resume", help="caminho para last.pt para retomar")
    s.add_argument("--overwrite", action="store_true", help="recomeça do zero numa pasta que já tem treino")
    s.add_argument("--device")
    s.set_defaults(func=cmd_train)

    s = sub.add_parser("evaluate", help="avalia um checkpoint com o mesmo pipeline do app")
    s.add_argument("--checkpoint", required=True)
    s.add_argument("--datalist", required=True)
    s.add_argument("--output", required=True)
    s.add_argument("--split", default="test", choices=["training", "validation", "test"])
    s.add_argument("--device")
    s.set_defaults(func=cmd_evaluate)

    s = sub.add_parser("evaluate-intervals",
                       help="mede a cobertura dos intervalos de volume (volume de referência dentro de [mín, máx]?)")
    s.add_argument("--checkpoint", required=True)
    s.add_argument("--datalist", required=True)
    s.add_argument("--output", required=True)
    s.add_argument("--split", default="validation", choices=["training", "validation", "test"])
    s.add_argument("--hu-delta", type=float, default=5.0, help="deslocamento de HU das perturbações (padrão 5)")
    s.add_argument("--spacing-tol", type=float, default=0.0,
                   help="tolerância relativa do espaçamento do voxel, ex.: 0.02 = ±2%% (padrão 0)")
    s.add_argument("--device")
    s.set_defaults(func=cmd_evaluate_intervals)

    s = sub.add_parser("predict", help="segmenta um exame (.nii/.nii.gz/.zip DICOM)")
    s.add_argument("--checkpoint", required=True)
    s.add_argument("--input", required=True)
    s.add_argument("--output", required=True)
    s.add_argument("--sha256", help="SHA-256 esperado do checkpoint")
    s.add_argument("--device")
    s.set_defaults(func=cmd_predict)

    s = sub.add_parser("info", help="mostra metadados de um checkpoint")
    s.add_argument("--checkpoint", required=True)
    s.set_defaults(func=cmd_info)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _setup_logging(args.verbose)
    try:
        return int(args.func(args) or 0)
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError) as exc:
        logging.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
