# 내 관심종목 대시보드 설치 (PC, 1회)
1. github.com 에서 새 저장소 생성 (무료 계정의 Pages는 Public 저장소 필요. 보유수량·단가는 넣지 마세요)
2. 압축을 푼 파일 전부 업로드. `.github/workflows/daily.yml` 경로가 그대로여야 합니다
   (웹 업로드에서 빠지면 Add file > Create new file 로 같은 경로를 입력해 붙여넣기)
3. Settings > Pages > Source: **GitHub Actions**
4. Actions 탭 > daily > **Run workflow**
5. 표시된 페이지 주소를 휴대폰에서 열고 '홈 화면에 추가'

화~토 06:30 KST 자동 갱신 (GitHub 사정으로 다소 늦을 수 있음). 종목 변경: build.py 의 WATCH.
데이터: yfinance (Yahoo Finance 비공식 라이브러리, 가끔 실패할 수 있음)
