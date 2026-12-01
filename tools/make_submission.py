"""모듈형 연구 코드를 사람이 읽을 수 있는 단일 Python 파일로 내보낸다."""
import base64
import io
import sys
import textwrap
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from build_dashboard import static_page_files


def model_section(module, function, end, parameters="dataset, output"):
    source = (ROOT / module).read_text(encoding="utf-8")
    # prepared_csv is included once in the shared helpers of the standalone script.
    source = source.replace("from build_dashboard import prepared_csv\n", "")
    code = source.split('if __name__ == "__main__":')[0].rstrip()
    return f"def {function}({parameters}):\n" + textwrap.indent(code + "\n" + end + "\n", "    ")


def build():
    ui = io.BytesIO()
    names = [path.name for path in static_page_files(ROOT)]
    assets = ROOT / "assets"
    names += [p.relative_to(ROOT).as_posix() for p in assets.rglob("*")
              if p.is_file() and p.relative_to(assets).parts[0] != "products"]
    with zipfile.ZipFile(ui, "w") as archive:
        for name in sorted(names):
            entry = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            archive.writestr(entry, (ROOT / name).read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    encoded = base64.b64encode(ui.getvalue()).decode("ascii")
    helpers = (ROOT / "build_dashboard.py").read_text(encoding="utf-8")
    helpers = helpers[helpers.index("import argparse"):helpers.index("def copy_static_assets(")]
    pieces = [
        '"""AI 응용제조 3팀. RG3 우측 몰딩 텍스트 36조합·이미지 6조합을 학습해 발표 HTML을 만든다.\n\n'
        '실행: python rg3_experiment.py --dataset "팀프로젝트 자료" --output "발표사이트"\n'
        '필요 패키지: numpy pandas scikit-learn scipy torch Pillow threadpoolctl\n'
        '웹 화면 리소스만 파일 끝에 압축되어 있다. 두 모델의 실제 Python 학습 코드는 아래에 있다.\n"""\n',
        helpers,
        model_section("sensor_experiment.py", "train_sensor_models",
                      "from types import SimpleNamespace\nwith threadpool_limits(limits=1):\n    run(dataset, output)\nreturn SimpleNamespace(**locals())"),
        model_section("vision_experiment.py", "train_image_models", "return run(dataset, output)"),
        model_section("analysis_experiment.py", "build_interpretation", "return run(dataset, output, sensor_api)", "dataset, output, sensor_api"),
        '''def main():
    import io
    import zipfile
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True, help="v6 원본 또는 df3 CSV와 images 폴더가 있는 위치")
    parser.add_argument("--output", type=Path, default=Path("발표사이트"), help="사이트와 오프라인 HTML을 저장할 위치")
    args = parser.parse_args()
    dataset, site = args.dataset.resolve(), args.output.resolve()
    ensure_split_manifest(dataset)
    site.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(WEB_RESOURCES))) as archive:
        archive.extractall(site)
    source, download = Path(__file__).resolve(), site / "rg3_experiment.py"
    if source != download.resolve():
        shutil.copy2(source, download)
    sensor_api = train_sensor_models(dataset, site)
    train_image_models(dataset, site)
    build_interpretation(dataset, site, sensor_api)
    validate(site)
    print("사이트:", site / "index.html")
    print("오프라인 발표 파일:", offline_html(site))
''',
        "WEB_RESOURCES = (\n" + "\n".join("    b'" + line + "'" for line in textwrap.wrap(encoded, 100)) + "\n)",
        'if __name__ == "__main__":\n    main()\n',
    ]
    dest = ROOT / "rg3_experiment.py"
    dest.write_text("\n\n".join(pieces), encoding="utf-8")
    print(dest)


if __name__ == "__main__":
    build()
