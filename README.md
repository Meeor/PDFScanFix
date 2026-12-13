# PDFScanFix

스캔 PDF와 촬영한 문서를 보정하는 Windows x64용 프로그램입니다. 기울기와 중앙정렬, 선명도, 가장자리와 그림자를 조정하고 촬영한 종이의 외곽과 원근을 보정할 수 있습니다.

## 실행하기

[릴리스](https://github.com/Meeor/PDFScanFix/releases)의 Windows x64 배포 파일로 실행합니다. EXE 배포 파일에는 Python과 OCR 추론 리소스가 포함됩니다. 빠른 설정 또는 단계별 상세 설정을 선택하고 파일을 지정하면, 보정한 PDF가 원본 폴더에 새 파일로 저장됩니다.

- [사용 설명서](사용설명서.md)
- [변경과 검증 기록](작업기록.md)
- [Windows 빌드 방법](packaging/BUILD.md)
- [합성 테스트 PDF 생성 코드](examples/make_sample_pdf.py)

## 제작 및 검증

Meeor가 제공한 작업 지시와 테스트 피드백을 바탕으로, 기존 PDFScanFix 소스의 개선·구현·테스트·Windows 패키징에 [OpenAI Codex](https://openai.com/codex/)를 사용했습니다.

## 소스와 라이선스

이 저장소의 PDFScanFix 소스는 [GNU AGPL-3.0](LICENSE)으로 제공됩니다. 외부 구성요소는 각자의 조건을 따릅니다. 릴리스의 태그에서 해당 버전의 앱 소스와 빌드 스크립트를 받을 수 있습니다. [제3자 저작권 고지](packaging/THIRD-PARTY-NOTICES.md) · [대응 소스 안내](packaging/CORRESPONDING-SOURCE.md)
