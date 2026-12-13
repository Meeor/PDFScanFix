# Windows x64 포터블 빌드

빌드 환경에 CPython 3.12 x64와 Tcl/Tk, 그리고 Visual Studio의 공식 데스크톱 x64 CRT REDIST 파일이 필요합니다. Visual Studio 설치에서 REDIST를 자동으로 찾습니다. 별도 설치 경로를 사용하면 `-VCRedistDirectory`에 `x64\Microsoft.VC145.CRT` 폴더 경로를 지정하세요. EXE는 Python과 필요한 VC 런타임을 포함하고 Windows 10/11의 시스템 UCRT를 사용합니다. 프로젝트 폴더에서 PowerShell로 아래 명령을 실행합니다.

```powershell
& .\build_portable.ps1
```

스크립트는 프로젝트 내부에 격리된 가상환경을 만들고 `requirements-win64.lock`에 기록된 버전과 SHA-256 검사를 적용합니다. OpenOCR의 개발용 의존성을 유지하고, `requirements-opencv-headless-win64.lock`에서 고정한 헤드리스 OpenCV를 별도 위치에 설치해 실행 파일에 포함합니다. 공식 OpenOCR 검출 모델의 원본 바이트도 SHA-256으로 확인합니다. `dist/PDFScanFix.exe`가 생성되고 실행 파일 해시가 출력됩니다. 의존성 버전과 모델이 고정되며 컴파일러 타임스탬프 등으로 인해 개별 EXE의 해시는 빌드 간 달라질 수 있습니다.

오프라인 빌드에는 같은 운영체제와 아키텍처용 wheel 저장소와 검출 모델이 필요합니다. 인터넷 사용이 가능한 빌드 환경에서 아래 명령으로 wheel을 준비할 수 있습니다. 모델 원본은 공식 릴리스에서 받을 수 있습니다. [공식 모델 릴리스](https://github.com/Topdu/OpenOCR/releases/tag/develop0.0.1)

```powershell
py -3.12 -m pip download --only-binary=:all: --require-hashes -r .\packaging\requirements-win64.lock -d .\wheelhouse
py -3.12 -m pip download --only-binary=:all: --require-hashes --no-deps -r .\packaging\requirements-opencv-headless-win64.lock -d .\wheelhouse
```

```powershell
& .\build_portable.ps1 -Wheelhouse .\wheelhouse -ModelPath .\wheelhouse\openocr_det_model.onnx
```

소스 개발 환경에서 `.venv-build\Scripts\python.exe .\pdfscanfix_app.py`로 같은 화면을 실행할 수 있습니다. `packaging-cache/openocr_det_model.onnx`가 있는 경우 개발 실행 역시 해당 모델을 오프라인에서 사용합니다.

EXE는 실행 시 임시 폴더에 런타임과 모델을 푼 뒤 일반 창을 엽니다. Windows 검사나 임시 압축 해제로 첫 창이 표시되기까지 시간이 걸릴 수 있습니다. 사용자용 전달물은 EXE, 사용 설명서 및 제3자 고지입니다. `build`, `packaging-cache`, 가상환경, 테스트 입력과 작업 로그는 사용자용 배포에서 제외합니다.

이 빌드의 CPU 기준은 번들 NumPy가 사용하는 x86-64-v2입니다. SSE4.1/SSE4.2 및 POPCNT가 없는 일부 구형 x64 CPU는 지원 범위 밖입니다. [NumPy CPU 빌드 옵션](https://numpy.org/doc/stable/reference/simd/build-options.html)
