# 대응 소스 안내

PDFScanFix의 해당 릴리스 태그에는 자체 코드, 빌드 스크립트, PyInstaller 설정 및 정확한 의존성 버전과 해시가 포함됩니다. Windows에서 재현하는 명령은 [빌드 안내](BUILD.md)에 있습니다.

- PDF 읽기와 저장에는 PyMuPDF 1.28.2를 사용합니다. [PyMuPDF 1.28.2 릴리스](https://github.com/pymupdf/PyMuPDF/releases/tag/1.28.2) · [소스 배포 파일](https://pypi.org/project/PyMuPDF/1.28.2/#files) · [MuPDF 1.28.2 소스](https://github.com/ArtifexSoftware/mupdf/tree/1.28.2)
- 글자 위치 검출은 OpenOCR 0.1.5와 공식 검출 모델을 사용합니다. [OpenOCR 소스와 라이선스](https://github.com/Topdu/OpenOCR) · [공식 검출 모델 릴리스](https://github.com/Topdu/OpenOCR/releases/tag/develop0.0.1) · [동일 가중치의 Apache-2.0 모델 저장소](https://modelscope.cn/models/topdktu/OpenOCR)
- 의존성 버전은 [Windows 빌드 목록](requirements-win64.lock)과 [헤드리스 OpenCV 목록](requirements-opencv-headless-win64.lock)에 고정되어 있습니다. [제3자 고지](THIRD-PARTY-NOTICES.md)
- 이미지 처리는 [OpenCV Headless 5.0.0.93 소스 배포 파일](https://pypi.org/project/opencv-python-headless/5.0.0.93/#files)을 사용합니다.
- Windows의 C++ 런타임 파일은 공식 Visual Studio x64 REDIST에서 제공합니다. [Microsoft 재배포 목록](https://learn.microsoft.com/en-us/visualstudio/releases/2026/redistribution#visual-c-runtime-files)
