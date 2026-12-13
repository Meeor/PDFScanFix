# PDFScanFix 라이선스 및 제3자 구성요소 고지

PDFScanFix는 GNU AGPL v3로 제공됩니다. OpenAI Codex를 활용해 개발했습니다. 대응 소스는 프로젝트 저장소에서 받을 수 있습니다. 실행 파일의 `licenses/pdfscanfix/application.json`에도 소스 주소와 라이선스를 기록했습니다. [PDFScanFix 소스](https://github.com/Meeor/PDFScanFix) · [GNU AGPL v3 전문](https://www.gnu.org/licenses/agpl-3.0.html)

- OpenOCR 0.1.5 코드는 Apache-2.0 조건으로 제공됩니다. 빌드 시 실행 파일에 원본 저작권 및 라이선스 사본을 포함합니다. OCR Team, FVL Laboratory, Fudan University의 OpenOCR를 사용합니다. [OpenOCR 코드 및 라이선스](https://github.com/Topdu/OpenOCR/blob/main/LICENSE)
- 문서의 글자 영역에는 OpenOCR 공식 `develop0.0.1` 릴리스의 `openocr_det_model.onnx` 원본을 사용했습니다. SHA-256 `51d2362ddefd987328e852b8196058d1cf11909a0d30bba8207eabf1f18f0881`은 게시자가 Apache-2.0으로 표시한 ModelScope 저장소의 동일 파일과 일치합니다. [공식 모델 릴리스](https://github.com/Topdu/OpenOCR/releases/tag/develop0.0.1) · [OpenOCR ModelScope 저장소](https://modelscope.cn/models/topdktu/OpenOCR)
- PyMuPDF와 MuPDF는 GNU AGPL v3 및 상용 조건으로 제공됩니다. 실행 파일 내부 `licenses/pymupdf/AGPL-3.0.txt`에 GNU AGPL v3 전문을 포함했습니다. 외부 제공 시 대응 소스 및 관련 고지 제공을 포함해 적용되는 조건을 검토해야 합니다. [PyMuPDF 라이선스](https://pymupdf.readthedocs.io/en/latest/about.html#license-and-copyright) · [GNU AGPL v3 전문](https://www.gnu.org/licenses/agpl-3.0.html)
- Python, Tcl/Tk, ONNX Runtime, NumPy, OpenCV Headless, Pillow, TkinterDnD2, PyYAML, Shapely, Pyclipper 등 각 패키지가 제공하는 라이선스와 고지를 빌드 시 실행 파일 내부 `licenses` 자료에 포함합니다. 빌드 도구인 PyInstaller에는 패키징을 위한 부트로더 예외가 적용됩니다. [Tcl 라이선스](https://github.com/tcltk/tcl/blob/core-8-6-15/license.terms) · [PyInstaller 라이선스](https://pyinstaller.org/en/stable/license.html)
- Microsoft Visual C++ 런타임 4개 파일은 Visual Studio의 공식 데스크톱 x64 REDIST에서 가져온 미수정 바이너리입니다. 이 파일에는 Microsoft의 별도 라이선스 조건이 적용됩니다. [Microsoft 런타임 조건](https://visualstudio.microsoft.com/license-terms/vs2026-ga-visualcpp-v14-redist-runtime/) · [Microsoft 재배포 가능 파일](https://learn.microsoft.com/en-us/visualstudio/releases/2026/redistribution#visual-c-runtime-files)

빌드 스크립트는 코드 서명을 적용하지 않습니다. Windows 버전과 평판 상태에 따라 Microsoft Defender SmartScreen 안내가 표시될 수 있습니다.
